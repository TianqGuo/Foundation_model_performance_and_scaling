"""Apply the verified two-rank epoch decision at native SFT loader restoration.

Install only for the parent-bound resume worker. Keep native engine restoration
and fit unchanged; replace only the pinned handler's loader-state call. Evidence
describes the saved cursor and the deferred policy outcome, not consumed batches.
"""
from functools import wraps
from importlib import import_module
import hashlib
import json
from pathlib import Path
import re

audit = import_module("infrastructure.7e_sft.trainer_load_audit")
geometry = import_module("infrastructure.7e_sft.epoch_geometry")
policy = import_module("infrastructure.7e_sft.epoch_resume")


def bound_geometry(root, *, step, manifest_sha256):
    """Read exact parent-approved manifest and require producer geometry.

    The parent owns complete model/runtime/byte checks. Legacy manifests can be
    verified as archives, but cannot authorize this native resume policy.
    """
    audit.contract._validate_identity(0, 2, step, manifest_sha256)
    root = Path(root)
    path = root / audit.checkpoint.MANIFEST
    if root.is_symlink() or path.is_symlink() or root.name != f"global_step_{step}":
        raise ValueError("Unexpected native epoch resume checkpoint")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest_sha256:
        raise ValueError("Native epoch resume manifest changed")
    manifest = json.loads(raw)
    if (manifest.get("schema"), manifest.get("trainer"), manifest.get("step"),
            manifest.get("world_size"), manifest.get("fsdp_version")) != (1,"verl_sft_engine",step,2,2):
        raise ValueError("Unexpected native epoch resume manifest identity")
    workload = manifest["identity"]["workload"]
    return geometry.validate_geometry(manifest.get("epoch_geometry"), workload), workload


def install_epoch_hook(handler_class, *, root, step, manifest_sha256, load_payload,
                       encoder, persist, any_rank_failed):
    """Wrap the pinned handler with rank-wide preflight and one loader decision.

    Check both trusted loader files on every rank before entering native engine
    collectives. All surviving ranks reduce failures before native load and
    after policy capture. Do not enter a new collective after a failed native
    engine call; torchrun owns abort supervision. Never eager-create an iterator.
    """
    root = Path(root).resolve()
    original = handler_class.load_checkpoint
    if getattr(original, "_part7e_trainer_audit", False):
        raise ValueError("Native SFT trainer audit already installed")
    audit.contract._validate_identity(0, 2, step, manifest_sha256)

    @wraps(original)
    def audited_load(self):
        rank = self.rank
        identity = dict(schema=2, rank=rank, world_size=2, step=step,
                        manifest_sha256=manifest_sha256)
        error = None
        try:
            audit.contract._validate_identity(rank, 2, step, manifest_sha256)
            if (type(self.dp_rank) is not int or self.dp_rank != rank
                    or self.resume_mode != "resume_path" or Path(self.resume_from_path).resolve() != root
                    or "_load_dataloader_state" in vars(self)):
                raise ValueError("Unexpected native epoch resume topology/path or handler override")
            saved_geometry, workload = bound_geometry(root, step=step, manifest_sha256=manifest_sha256)
            loader = self.train_dataloader
            current_length = geometry.validate_current_loader(loader, rank=rank,
                geometry=saved_geometry, workload=workload)
            position = dict(saved_step=step, saved_epoch_batches=saved_geometry["epoch_batches"],
                current_epoch_batches=current_length, rank_batch_size=saved_geometry["rank_batch_size"])
            paths = {r:audit.verified_loader_path(root,r,step,manifest_sha256) for r in (0,1)}
            states = {r:load_payload(paths[r]) for r in (0,1)}
            for r in (0,1):
                audit.verified_loader_path(root,r,step,manifest_sha256)
            decision = policy.plan_resume(states, **position)
            digests = [audit.loader_digest(states[r], encoder) for r in (0,1)]
        except Exception as exc:
            error = exc
        if any_rank_failed(error is not None) or error is not None:
            persist(dict(identity,outcome="preflight-error",error_type=type(error).__name__ if error else "PeerFailure"))
            raise RuntimeError("Native epoch resume preflight failed on at least one rank") from error

        calls = 0
        policy_error = None

        def load_position(checkpoint_path):
            """Replace only native loader-state application, after engine load."""
            nonlocal calls, policy_error
            calls += 1
            # Pinned handler returns directly after this call. Defer a policy
            # error to the shared post-load gate so peers do not hang there.
            try:
                if calls != 1 or Path(checkpoint_path).resolve() != root or self.train_dataloader is not loader:
                    raise ValueError("Unexpected native loader application")
                for r in (0,1):
                    audit.verified_loader_path(root,r,step,manifest_sha256)
                geometry.validate_current_loader(loader,rank=rank,geometry=saved_geometry,workload=workload)
                policy.apply_verified_position(loader, states[rank], decision=decision, **position)
            except Exception as exc:
                policy_error = exc

        # The pinned handler calls this instance method after native engine load.
        # Scope the replacement to this call; no mutation of native class/fit.
        self._load_dataloader_state = load_position
        try:
            result = original(self)
        except Exception as exc:
            try:
                persist(dict(identity,outcome="native-load-error",error_type=type(exc).__name__))
            except Exception as persist_error:
                exc.add_note(f"Could not persist epoch load failure: {type(persist_error).__name__}")
            raise
        finally:
            del self._load_dataloader_state

        error = None
        try:
            if policy_error is not None:
                raise policy_error
            if (calls != 1 or self.train_dataloader is not loader or loader._iterator is not None
                    or loader._initial_iter_for_state_dict or type(result) is not int or result != step
                    or type(self.resume_global_step) is not int or self.resume_global_step != step):
                raise ValueError("Native epoch resume did not apply at the expected step")
            actual = None if loader.next_iter_state is None else audit.loader_digest(loader.next_iter_state,encoder)
            if (decision=="restore-cursor" and actual!=digests[rank]) or (decision=="fresh-next-epoch" and actual is not None):
                raise ValueError("Native epoch resume queued cursor differs from policy")
            record = dict(identity,dp_rank=self.dp_rank,returned_step=result,handler_step=self.resume_global_step,
                geometry=saved_geometry,decision=decision,saved_rank_digests=digests,
                loader=dict(expected=digests[rank],actual=actual),outcome="matched")
        except Exception as exc:
            error=exc
            record=dict(identity,outcome="capture-error",error_type=type(exc).__name__)
        try:
            persist(record)
        except Exception as exc:
            error=exc
        if any_rank_failed(error is not None) or error is not None:
            raise RuntimeError("Native epoch resume receipt failed on at least one rank") from error
        return result

    audited_load._part7e_trainer_audit = True
    handler_class.load_checkpoint = audited_load


def verify_epoch_receipts(directory, *, root, step, manifest_sha256):
    """Require both exact manifest-bound policy receipts without claiming iteration."""
    expected_geometry,workload = bound_geometry(root,step=step,manifest_sha256=manifest_sha256)
    decision = "fresh-next-epoch" if step % expected_geometry["epoch_batches"] == 0 else "restore-cursor"
    directory=Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Missing native epoch audit directory")
    paths=sorted(directory.glob("rank_*.json"))
    if [p.name for p in paths]!=["rank_0.json","rank_1.json"]:
        raise ValueError("Require exactly two native epoch receipts")
    both=[]
    for rank,path in enumerate(paths):
        if path.is_symlink():
            raise ValueError("Native epoch receipt symlink rejected")
        value=json.loads(path.read_text())
        audit.contract._validate_identity(value.get("rank"),value.get("world_size"),value.get("step"),value.get("manifest_sha256"))
        if (type(value.get("schema")) is not int or value["schema"]!=2 or value["rank"]!=rank
                or value["step"]!=step or value["manifest_sha256"]!=manifest_sha256
                or value.get("outcome")!="matched" or value.get("decision")!=decision
                or value.get("geometry")!=expected_geometry
                or any(type(value.get(k)) is not int or value[k]!=v for k,v in
                       (("dp_rank",rank),("returned_step",step),("handler_step",step)))):
            raise ValueError("Native epoch receipt identity/decision differs")
        geometry.validate_geometry(value.get("geometry"),workload)
        digests=value.get("saved_rank_digests")
        if (not isinstance(digests,list) or len(digests)!=2
                or any(not isinstance(x,str) or not re.fullmatch(r"[0-9a-f]{64}",x) for x in digests)):
            raise ValueError("Both saved rank cursor digests required")
        if value.get("loader")!=dict(expected=digests[rank],
            actual=digests[rank] if decision=="restore-cursor" else None):
            raise ValueError("Native epoch queued state differs from decision")
        both.append(digests)
    if both[0]!=both[1]:
        raise ValueError("Ranks disagree on saved cursor digests")
    return dict(trainer_step_match=True,queued_loader_state_match=decision=="restore-cursor",
        loader_position_policy_verified=True,epoch_resume_decision=decision,
        next_batch_match=False,training_state_recovery_verified=False)
