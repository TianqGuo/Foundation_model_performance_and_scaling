"""Observe native SFT trainer/loader restoration without opening an iterator.

The pinned torchdata 0.11 StatefulDataLoader defers applying the saved state
until its next native iterator creation. Calling state_dict() before fit()
would create that iterator early, before verl sets the sampler epoch. Verify
the queued state instead; actual next-batch equivalence is a separate gate.
"""
from functools import wraps
from importlib import import_module
import hashlib
import json
from pathlib import Path
import re

contract = import_module("infrastructure.7e_sft.recovery_audit")
checkpoint = import_module("infrastructure.7e_sft.checkpoint")


def verified_loader_path(root, rank, step, manifest_sha256):
    """Return the local DP-rank data file after checking the bound manifest."""
    contract._validate_identity(rank, 2, step, manifest_sha256)
    root = Path(root)
    manifest = root / checkpoint.MANIFEST
    if root.is_symlink() or manifest.is_symlink() or root.name != f"global_step_{step}":
        raise ValueError("Unexpected trainer resume checkpoint")
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest_sha256:
        raise ValueError("Trainer resume manifest changed")
    value = json.loads(raw)
    if (value.get("schema"), value.get("trainer"), value.get("step"),
            value.get("world_size"), value.get("fsdp_version")) != (1, "verl_sft_engine", step, 2, 2):
        raise ValueError("Unexpected trainer manifest identity")
    name = f"data_{rank}.pt"
    path = root / name
    entry = value["files"][name]
    if path.is_symlink() or path.stat().st_size != entry["bytes"] or checkpoint.common.digest(path) != entry["sha256"]:
        raise ValueError("Native SFT loader payload changed")
    return path


def loader_digest(state, encoder):
    """Hash a nonempty saved or queued loader state using the shared encoder."""
    if not isinstance(state, dict) or not state:
        raise ValueError("Missing nonempty native SFT loader state")
    return contract.shared.fingerprint(state, encoder)


def install_handler_hook(handler_class, *, root, step, manifest_sha256, load_payload,
                         encoder, persist, any_rank_failed):
    """Wrap pinned CheckpointHandler.load_checkpoint exactly once per worker.

    Precheck local DP identity and saved data bytes before native load. After
    native returns, compare its returned/stored global step and the deferred
    loader state, without invoking state_dict(), iter(), or next(). Native-load
    errors use process supervision; post-load failures are reduced across ranks.
    The helper is injectable for tiny CPU tests; native GPU execution is pending.
    """
    contract._validate_identity(0, 2, step, manifest_sha256)
    root = Path(root).resolve()
    original = handler_class.load_checkpoint
    if getattr(original, "_part7e_trainer_audit", False):
        raise ValueError("Native SFT trainer audit already installed")

    @wraps(original)
    def audited_load(self):
        rank = self.rank
        contract._validate_identity(rank, 2, step, manifest_sha256)
        identity = dict(schema=1, rank=rank, world_size=2, step=step,
                        manifest_sha256=manifest_sha256)
        try:
            if (type(self.dp_rank) is not int or self.dp_rank != rank
                    or self.resume_mode != "resume_path" or Path(self.resume_from_path).resolve() != root):
                raise ValueError("Unexpected native SFT trainer resume topology/path")
            loader = self.train_dataloader
            # This is a fresh native loader, not an already-started iterator.
            if loader._iterator is not None or loader.next_iter_state is not None:
                raise ValueError("Native SFT loader already initialized")
            saved = verified_loader_path(root, rank, step, manifest_sha256)
            expected = loader_digest(load_payload(saved), encoder)
            result = original(self)
        except Exception as exc:
            # Native engine may already be inside a failed collective.
            try:
                persist(dict(identity, outcome="native-load-error", error_type=type(exc).__name__))
            except Exception as persist_error:
                exc.add_note(f"Could not persist trainer load failure: {type(persist_error).__name__}")
            raise
        error = None
        try:
            verified_loader_path(root, rank, step, manifest_sha256)
            if (self.train_dataloader is not loader or loader._iterator is not None
                    or loader._initial_iter_for_state_dict):
                raise ValueError("Native SFT loader initialized before fit")
            actual = loader_digest(loader.next_iter_state, encoder)
            if type(result) is not int or result != step or type(self.resume_global_step) is not int or self.resume_global_step != step:
                raise ValueError("Native SFT trainer restored wrong step")
            record = dict(identity, dp_rank=self.dp_rank, returned_step=result,
                          handler_step=self.resume_global_step,
                          loader=dict(expected=expected, actual=actual),
                          outcome="matched" if expected == actual else "mismatch")
            if expected != actual:
                raise RuntimeError("Native SFT queued loader state differs")
        except Exception as exc:
            error = exc
            if "record" not in locals():
                record = dict(identity, outcome="capture-error", error_type=type(exc).__name__)
        try:
            persist(record)
        except Exception as exc:
            error = exc
        if any_rank_failed(error is not None):
            raise RuntimeError("At least one rank failed native SFT trainer/loader audit") from error
        if error is not None:
            raise RuntimeError("Local trainer/loader audit failed despite collective result") from error
        return result

    audited_load._part7e_trainer_audit = True
    handler_class.load_checkpoint = audited_load


def verify_trainer_receipts(directory, *, step, manifest_sha256):
    """Require two independent same-checkpoint step/queued-state receipts.

    No claim of applied iterator state, next-batch continuity or resumed updates.
    """
    contract._validate_identity(0, 2, step, manifest_sha256)
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Missing trainer/loader audit directory")
    paths = sorted(directory.glob("rank_*.json"))
    if [p.name for p in paths] != ["rank_0.json", "rank_1.json"]:
        raise ValueError("Require exactly two trainer/loader audit receipts")
    for rank, path in enumerate(paths):
        if path.is_symlink():
            raise ValueError("Trainer receipt symlink rejected")
        value = json.loads(path.read_text())
        contract._validate_identity(value.get("rank"), value.get("world_size"),
                                    value.get("step"), value.get("manifest_sha256"))
        if (type(value.get("schema")) is not int or value["schema"] != 1
                or value["rank"] != rank or value["step"] != step
                or value["manifest_sha256"] != manifest_sha256 or value.get("outcome") != "matched"
                or any(type(value.get(k)) is not int or value[k] != v for k, v in
                       (("dp_rank", rank), ("returned_step", step), ("handler_step", step)))):
            raise ValueError("Trainer receipt identity or restored step differs")
        pair = value.get("loader")
        if (not isinstance(pair, dict) or set(pair) != {"expected", "actual"}
                or any(not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v) for v in pair.values())
                or pair["expected"] != pair["actual"]):
            raise ValueError("Queued loader receipt differs")
    return dict(trainer_step_match=True, queued_loader_state_match=True,
                next_batch_match=False, training_state_recovery_verified=False)
