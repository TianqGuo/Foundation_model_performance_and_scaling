"""Opt-in native next-batch evidence, for uninterrupted and resumed cloud runs."""
import argparse
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import re
import sys

audit = import_module("infrastructure.7e_sft.consumed_batch_audit")
native_audit = import_module("infrastructure.7e_sft.native_load_audit")
resume_worker = import_module("infrastructure.7e_sft.resume_worker")
SPEC = "batch_audit.json"


def workload_digest(provenance, trainer):
    """Bind the checkpoint identity plus fixed final/saving/evaluation schedule."""
    controls = {key: trainer[key] for key in
                ("total_training_steps", "total_epochs", "save_freq", "test_freq")}
    return hashlib.sha256(json.dumps(dict(identity=provenance, controls=controls),
                                     sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def rng_fingerprints():
    """Read the RNG state at native train_batch entry, without drawing or reseeding."""
    import random
    import numpy as np
    import torch
    if not torch.cuda.is_initialized():
        raise RuntimeError("Native cloud RNG audit requires initialized CUDA")
    states = dict(python=random.getstate(), numpy=np.random.get_state(),
                  torch_cpu=torch.get_rng_state(), torch_cuda=torch.cuda.get_rng_state())
    return {name: audit.contract.shared.fingerprint(value, audit.contract.shared.tensor_encoder)
            for name, value in states.items()}


def read_receipts(directory, spec):
    """Require exactly two non-symlink, identity-bound batch and RNG receipts."""
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Missing native batch receipt directory")
    paths = sorted(directory.glob("rank_*.json"))
    if [p.name for p in paths] != ["rank_0.json", "rank_1.json"]:
        raise ValueError("Require exactly two native batch receipts")
    records = []
    for rank, path in enumerate(paths):
        if path.is_symlink():
            raise ValueError("Native batch receipt symlink rejected")
        record = json.loads(path.read_text())
        rng = record.get("pre_batch_rng")
        if (type(record.get("rank")) is not int or record["rank"] != rank or
                not isinstance(rng, dict) or set(rng) != {"python","numpy","torch_cpu","torch_cuda"} or
                any(not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v) for v in rng.values())):
            raise ValueError("Invalid native batch rank or RNG receipt")
        records.append(record)
    audit.validate_receipts(records, mode=spec["mode"], manifest=spec["manifest_sha256"],
                            saved_step=spec["saved_step"], workload_sha256=spec["workload_sha256"])
    return records


def baseline_receipts(output, spec):
    """Read only a finished baseline whose receipt specification matches this resume."""
    output = Path(output)
    if output.is_symlink() or any((output / name).is_symlink() for name in (SPEC, "run_status.json")):
        raise ValueError("Baseline evidence symlink rejected")
    status = json.loads((output/"run_status.json").read_text())
    expected = dict(spec, mode="baseline", manifest_sha256=None)
    observed = json.loads((output/SPEC).read_text())
    if (observed != expected or status.get("native_exit_code") != 0 or
            status.get("checkpoint_integrity_verified") is not True or
            status.get("batch_audit_receipts_verified") is not True or
            status.get("resume_requested") is not False):
        raise ValueError("Baseline must be a matching successful uninterrupted run")
    return read_receipts(output/"batch_audit", expected)


def compare(baseline, resumed, spec):
    """Compare data and pre-call RNG separately; neither proves update equivalence."""
    batch = audit.compare_consumed_batches(baseline, resumed, saved_step=spec["saved_step"],
        workload_sha256=spec["workload_sha256"], manifest_sha256=spec["manifest_sha256"])
    first = {r["rank"]:r["pre_batch_rng"] for r in baseline}
    second = {r["rank"]:r["pre_batch_rng"] for r in resumed}
    batch["pre_batch_rng_match"] = first == second
    batch["pre_batch_rng_mismatch"] = {
        str(rank): sorted(k for k in first[rank] if first[rank][k] != second[rank][k])
        for rank in first if first[rank] != second[rank]}
    return batch


def run_worker(config_directory):
    """Install passive hook in both native phases; delegate resume to existing bootstrap."""
    from omegaconf import OmegaConf
    directory = Path(config_directory)
    if not directory.is_absolute() or directory.is_symlink():
        raise ValueError("Use absolute native output directory")
    spec = json.loads((directory/SPEC).read_text())
    launch = json.loads((directory/"launch.json").read_text())
    cfg = OmegaConf.load(directory/"resolved_config.yaml")
    if (spec != launch["batch_audit"] or spec["workload_sha256"] != workload_digest(
            launch["checkpoint_identity"],cfg.trainer) or
            cfg.trainer.total_training_steps <= spec["saved_step"]):
        raise ValueError("Worker batch audit identity differs from resolved launch")
    env = os.environ
    if (env.get("WORLD_SIZE") != "2" or env.get("RANK") not in ("0","1") or
            env.get("LOCAL_RANK") != env["RANK"]):
        raise ValueError("Native batch audit requires two same-node ranks")
    resume = launch["resume_audit"]
    if resume is None:
        if spec["mode"] != "baseline" or cfg.trainer.resume_mode != "disable" or spec["manifest_sha256"] is not None:
            raise ValueError("Baseline cannot silently resume")
    elif (spec["mode"] != "resume" or spec["saved_step"] != resume["step"] or
          spec["manifest_sha256"] != resume["manifest_sha256"]):
        raise ValueError("Native batch audit checkpoint differs")
    native = import_module("verl.trainer.sft_trainer")
    audit.install_consumed_batch_hook(native.SFTTrainer, rank=int(env["RANK"]),
        saved_step=spec["saved_step"], workload_sha256=spec["workload_sha256"],
        mode=spec["mode"], manifest_sha256=spec["manifest_sha256"],
        capture_rng=rng_fingerprints,
        persist=lambda record: native_audit.write_rank_event(directory/"batch_audit",record))
    if resume is not None:
        resume_worker.run_worker(root=resume["root"], step=resume["step"],
            manifest_sha256=resume["manifest_sha256"], directory=resume["directory"],
            config_directory=directory)
    else:
        argv = sys.argv
        try:
            sys.argv = [argv[0], "--config-path", str(directory), "--config-name", "resolved_config"]
            native.main()
        finally:
            sys.argv = argv


def main():
    """Parse parent-resolved output (not arbitrary trainer overrides)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-path", type=Path, required=True)
    run_worker(parser.parse_args().config_path)


if __name__ == "__main__":
    main()
