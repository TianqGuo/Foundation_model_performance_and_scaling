"""Opt-in audit at the pinned native FSDP2 manager's load boundary.

No training loop changes. Install only in the explicitly configured resume
worker after the parent verifies its trusted local manifest.
CPU tests inject inert payload and collective seams; real GPU capture is pending.
"""
from functools import wraps
from importlib import import_module
import hashlib
import json
from pathlib import Path

contract = import_module("infrastructure.7e_sft.recovery_audit")
checkpoint = import_module("infrastructure.7e_sft.checkpoint")


def _local_payloads(root, rank, step, digest):
    """Bind this rank's trusted local payload paths to the parent-verified manifest.

    Verify the same manifest bytes and each local payload immediately before
    deserialization. The parent must already have checked the complete manifest
    and trusted producer/identity; hashes alone do not establish pickle safety.
    """
    root = Path(root)
    manifest_path = root / checkpoint.MANIFEST
    if root.is_symlink() or manifest_path.is_symlink() or root.name != f"global_step_{step}":
        raise ValueError("Unexpected local SFT resume checkpoint")
    raw = manifest_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Native SFT resume manifest changed")
    manifest = json.loads(raw)
    if (manifest.get("schema"), manifest.get("trainer"), manifest.get("step"),
            manifest.get("world_size"), manifest.get("fsdp_version")) != (1, "verl_sft_engine", step, 2, 2):
        raise ValueError("Unexpected native SFT manifest identity")
    for kind in ("model", "optim", "extra_state"):
        name = f"{kind}_world_size_2_rank_{rank}.pt"
        path = root / name
        entry = manifest["files"][name]
        if path.is_symlink() or path.stat().st_size != entry["bytes"] or checkpoint.common.digest(path) != entry["sha256"]:
            raise ValueError(f"Native SFT rank payload changed: {kind}")
        yield path


def capture_rank(manager, root, *, step, manifest_sha256, load_payload, state_context, encoder):
    """Compare the just-restored native model, Adam, scheduler and RNG for one rank.

    Read one saved shard at a time; retain only typed digests, not tensor copies.
    Snapshot actual RNG immediately (before file loading/hash work) and restore
    it even if capture fails. Native state-context and payload-loader seams are
    injectable for CPU tests. Return the same receipt schema as PR #2.
    """
    rank, world_size = manager.rank, manager.world_size
    contract._validate_identity(rank, world_size, step, manifest_sha256)
    if manager.optimizer is None or manager.lr_scheduler is None:
        raise ValueError("Native SFT audit requires optimizer and scheduler")
    rng = manager.get_rng_state()
    parts = {}
    try:
        paths = _local_payloads(root, rank, step, manifest_sha256)
        with state_context(manager):
            for name, current in (("model", manager.model.state_dict),
                                  ("optimizer", manager.optimizer.state_dict)):
                saved = load_payload(next(paths))
                expected = contract.component_digest(name, saved, encoder)
                del saved
                parts[name] = dict(expected=expected,
                                   actual=contract.component_digest(name, current(), encoder))
        extra = load_payload(next(paths))
        for name, saved, actual in (("scheduler", extra["lr_scheduler"], manager.lr_scheduler.state_dict()),
                                    ("rng", extra["rng"], rng)):
            parts[name] = dict(expected=contract.component_digest(name, saved, encoder),
                               actual=contract.component_digest(name, actual, encoder))
    finally:
        manager.load_rng_state(rng)
    return dict(schema=1, rank=rank, world_size=world_size, step=step,
                manifest_sha256=manifest_sha256, components=parts)


def write_rank_event(directory, record):
    """Persist one JSON receipt or failure per rank; never overwrite prior evidence."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"rank_{record['rank']}.json").open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")


def install_load_hook(manager_class, *, root, step, manifest_sha256, capture, persist, any_rank_failed):
    """Install one exact-checkpoint native load wrapper, without changing training.

    Delegate the pinned signature once; audit immediately on return, before the
    engine or handler advances state. Every surviving rank reports its local
    post-load outcome through the supplied collective even when capture or
    persistence fails. Native-loader/collective crashes may still abort/hang;
    torchrun/process-group supervision is required. Install only on resume workers.
    """
    contract._validate_identity(0, 2, step, manifest_sha256)
    original = manager_class.load_checkpoint
    if getattr(original, "_part7e_load_audit", False):
        raise ValueError("Native SFT load audit already installed")
    root = Path(root).resolve()

    @wraps(original)
    def audited_load(self, local_path, hdfs_path=None, del_local_after_load=False):
        """Audit the expected local checkpoint exactly once after native load."""
        identity = dict(schema=1, rank=self.rank, world_size=self.world_size,
                        step=step, manifest_sha256=manifest_sha256)
        contract._validate_identity(self.rank, self.world_size, step, manifest_sha256)
        if local_path is None or Path(local_path).resolve() != root or hdfs_path is not None:
            raise ValueError("Native load does not match the audited local checkpoint")
        # The native engine defaults del_local_after_load=True; a sealed local
        # checkpoint must remain available for the independent post-load audit.
        try:
            result = original(self, local_path, hdfs_path=hdfs_path, del_local_after_load=False)
        except Exception as exc:
            # Native code may have failed inside a collective. Do not enter a new
            # collective on this path; retain failure and let torchrun abort.
            try:
                persist(dict(identity, outcome="native-load-error", error_type=type(exc).__name__))
            except Exception as persist_error:
                exc.add_note(f"Could not persist native load failure: {type(persist_error).__name__}")
            raise
        error = None
        try:
            receipt = capture(self, root, step=step, manifest_sha256=manifest_sha256)
            rank, components = contract.validate_rank_receipt(receipt, step=step, manifest_sha256=manifest_sha256)
            if rank != self.rank:
                raise ValueError("Capture receipt belongs to another rank")
            contract.shared.require_matches(components)
            record = dict(receipt, outcome="matched")
        except Exception as exc:
            error = exc
            if isinstance(exc, RuntimeError) and 'receipt' in locals():
                record = dict(receipt, outcome="mismatch", error_type=type(exc).__name__)
            else:
                record = dict(identity, outcome="capture-error", error_type=type(exc).__name__)
        try:
            persist(record)
        except Exception as exc:
            error = exc
        if any_rank_failed(error is not None):
            raise RuntimeError("At least one rank failed native SFT load audit") from error
        if error is not None:
            raise RuntimeError("Local native SFT audit failed despite collective result") from error
        return result

    audited_load._part7e_load_audit = True
    manager_class.load_checkpoint = audited_load


def install_cloud_hook(*, root, step, manifest_sha256, directory):
    """Opt-in adapters for pinned FSDP2 GPU manager and trainer load in resume workers.

    Parent must verify source, trusted checkpoint and provenance first. Use local
    DTensor shards and CUDA rank device, never gather full parameters or update RNG.
    CPU execution is rejected; actual two-rank integration remains unverified.
    """
    import torch
    from importlib.metadata import version
    from verl.utils.checkpoint import CheckpointHandler
    if version("torchdata") != "0.11.0":
        raise RuntimeError("Trainer audit requires pinned torchdata 0.11.0")
    from torch.distributed.fsdp import StateDictType, ShardedStateDictConfig, ShardedOptimStateDictConfig
    from verl.utils.fsdp_utils import fsdp_version, get_fsdp_state_ctx
    from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager

    def capture(manager, path, **identity):
        """Only inspect the pinned FSDP2 topology using the native state context."""
        if (not torch.cuda.is_available() or not torch.distributed.is_initialized()
                or torch.distributed.get_world_size() != 2 or torch.distributed.get_rank() != manager.rank
                or fsdp_version(manager.model) != 2):
            raise RuntimeError("Expected two native cloud FSDP2 ranks")
        return capture_rank(manager, path, **identity,
                            load_payload=lambda p: torch.load(p, weights_only=False, map_location="cpu"),
                            state_context=lambda m: get_fsdp_state_ctx(m.model, StateDictType.SHARDED_STATE_DICT,
                                ShardedStateDictConfig(offload_to_cpu=True), ShardedOptimStateDictConfig(offload_to_cpu=True)),
                            encoder=contract.shared.tensor_encoder)

    def any_rank_failed(failed):
        """Reduce local post-load failure flags on the current CUDA rank device."""
        flag = torch.tensor(int(failed), device=torch.device("cuda", torch.cuda.current_device()))
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        return bool(flag.item())

    install_load_hook(FSDPCheckpointManager, root=root, step=step, manifest_sha256=manifest_sha256,
                      capture=capture, persist=lambda record: write_rank_event(directory, record),
                      any_rank_failed=any_rank_failed)

    # Native handler restores the loader after the FSDP manager returns. Inspect
    # only its deferred state, not an iterator initialized before sampler.set_epoch.
    trainer = import_module("infrastructure.7e_sft.trainer_load_audit")
    trainer.install_handler_hook(CheckpointHandler, root=root, step=step, manifest_sha256=manifest_sha256,
        load_payload=lambda p: torch.load(p, weights_only=False, map_location="cpu"),
        encoder=contract.shared.tensor_encoder,
        persist=lambda record: write_rank_event(Path(directory)/"trainer", record),
        any_rank_failed=any_rank_failed)
