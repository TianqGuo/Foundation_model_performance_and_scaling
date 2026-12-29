"""Resume-only bootstrap for the native verl SFT entrypoint.

The parent verifies the complete sealed checkpoint, workload and runtime before
torchrun. Each fresh worker binds to that exact manifest and resolved config,
installs the load-boundary hook, then delegates to the unchanged native CLI.
"""
import argparse
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import sys

checkpoint = import_module("infrastructure.7e_sft.checkpoint")
audit = import_module("infrastructure.7e_sft.recovery_audit")
epoch_handler = import_module("infrastructure.7e_sft.epoch_handler")


def bind_resume(root, provenance, final_step, directory):
    """Return verified native resume settings and the worker audit identity.

    Hash the same manifest before and after the parent's full byte/identity
    verification; an altered manifest cannot silently redefine the audit.
    No checkpoint tensors are loaded here.
    """
    root = Path(root)
    manifest = root / checkpoint.MANIFEST
    if root.is_symlink() or manifest.is_symlink():
        raise ValueError("Native SFT resume symlinks rejected")
    before = hashlib.sha256(manifest.read_bytes()).hexdigest()
    settings = checkpoint.resume_settings(root, provenance, final_step)
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != before:
        raise ValueError("Native SFT resume manifest changed during verification")
    step = json.loads(raw)["step"]
    epoch_handler.bound_geometry(root,step=step,manifest_sha256=before)
    return settings, dict(root=str(root.resolve()), step=step,
                          manifest_sha256=before, directory=str(Path(directory).resolve()))


def validate_worker_config(*, root, step, manifest_sha256, directory, config_directory, trainer):
    """Ensure a rank will load the exact parent-approved checkpoint, not a fallback.

    Validate manifest identity before the native trainer can deserialize anything.
    The parent owns full byte checks; this lightweight worker check avoids hashing
    multi-GB shards on both ranks a second time before the native load.
    """
    audit._validate_identity(0, 2, step, manifest_sha256)
    root, directory, config_directory = map(Path, (root, directory, config_directory))
    manifest = root / checkpoint.MANIFEST
    if (not root.is_absolute() or root.is_symlink() or manifest.is_symlink()
            or root.name != f"global_step_{step}"):
        raise ValueError("Unexpected worker resume checkpoint")
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest_sha256:
        raise ValueError("Native SFT resume manifest changed before worker launch")
    saved = json.loads(raw)
    if (saved.get("schema"), saved.get("trainer"), saved.get("step"),
            saved.get("world_size"), saved.get("fsdp_version")) != (1, "verl_sft_engine", step, 2, 2):
        raise ValueError("Native SFT worker manifest identity differs")
    epoch_handler.bound_geometry(root,step=step,manifest_sha256=manifest_sha256)
    if (trainer["resume_mode"] != "resume_path"
            or Path(trainer["resume_from_path"]) != root
            or type(trainer["total_training_steps"]) is not int
            or trainer["total_training_steps"] <= step):
        raise ValueError("Resolved native config does not match the requested audited resume")
    if directory != config_directory / "resume_audit" or directory.is_symlink():
        raise ValueError("Unexpected native SFT audit receipt directory")


def run_worker(*, root, step, manifest_sha256, directory, config_directory, environ=None):
    """Install the cloud hook in one torchrun child and call native Hydra main.

    Both ranks receive the same checkpoint identity and output path. No separate
    training/data-loader loop is introduced, and ordinary non-resume launches
    never import this worker.
    """
    from omegaconf import OmegaConf
    env = os.environ if environ is None else environ
    if (env.get("WORLD_SIZE") != "2" or env.get("RANK") not in ("0", "1")
            or env.get("LOCAL_RANK") != env["RANK"]):
        raise RuntimeError("Audited SFT resume requires two same-node torchrun ranks")
    config_directory = Path(config_directory)
    config_path = config_directory / "resolved_config.yaml"
    if not config_directory.is_absolute() or config_path.is_symlink():
        raise ValueError("Use the parent's resolved native config")
    cfg = OmegaConf.load(config_path)
    validate_worker_config(root=root, step=step, manifest_sha256=manifest_sha256,
                           directory=directory, config_directory=config_directory,
                           trainer=cfg.trainer)
    hook = import_module("infrastructure.7e_sft.native_load_audit")
    hook.install_cloud_hook(root=root, step=step, manifest_sha256=manifest_sha256,
                            directory=directory)
    # Keep Hydra's native CLI behavior/context. Strip only our bootstrap args.
    native = import_module("verl.trainer.sft_trainer")
    argv = sys.argv
    try:
        sys.argv = [argv[0], "--config-path", str(config_directory),
                    "--config-name", "resolved_config"]
        native.main()
    finally:
        sys.argv = argv


def verify_receipts(*, directory, root, step, manifest_sha256):
    """Validate rank-0 and rank-1 matched receipts after successful torchrun.

    Missing, duplicate, stale, malformed or failed receipts are not successful
    rank evidence; also require both native handler step and epoch-policy receipts.
    Do not claim applied iterator state, next-batch equivalence or full recovery.
    """
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Missing native SFT rank audit receipt directory")
    paths = sorted(directory.glob("rank_*.json"))
    if [p.name for p in paths] != ["rank_0.json", "rank_1.json"]:
        raise ValueError("Require exactly two native SFT rank audit files")
    receipts = []
    for rank, path in enumerate(paths):
        if path.is_symlink():
            raise ValueError("Native SFT rank audit receipt symlink rejected")
        receipt = json.loads(path.read_text())
        if receipt.get("rank") != rank or receipt.get("outcome") != "matched":
            raise ValueError("Native SFT receipt missing a matching rank outcome")
        receipts.append(receipt)
    result = audit.verify_rank_receipts(receipts, step=step, manifest_sha256=manifest_sha256)
    result.update(epoch_handler.verify_epoch_receipts(directory/"trainer", root=root,step=step,
                                                   manifest_sha256=manifest_sha256))
    return result


def main():
    """Parse the parent's resume-only bootstrap arguments and run a native worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-root", type=Path, required=True)
    parser.add_argument("--saved-step", type=int, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--receipt-dir", type=Path, required=True)
    parser.add_argument("--config-path", type=Path, required=True)
    args = parser.parse_args()
    run_worker(root=args.resume_root, step=args.saved_step, manifest_sha256=args.manifest_sha256,
               directory=args.receipt_dir, config_directory=args.config_path)


if __name__ == "__main__":
    main()
