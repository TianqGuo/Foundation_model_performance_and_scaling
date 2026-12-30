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
_RUN_ID = re.compile(r"[0-9a-f]{32}")


def evidence_digest(value):
    """Hash canonical JSON evidence, independent of key order/whitespace."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _valid_run_id(value):
    """Require an independent launch identifier rather than workload identity."""
    return isinstance(value, str) and _RUN_ID.fullmatch(value) is not None


def _read_regular(path):
    """Read retained small evidence only; refuse missing/nonregular/symlink paths."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or unsafe baseline evidence: " + path.name)
    return path.read_bytes()


def _json_evidence(path):
    """Decode a retained evidence object without accepting ambiguous file types."""
    value = json.loads(_read_regular(path))
    if not isinstance(value, dict):
        raise ValueError("Expected baseline evidence object")
    return value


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
    if not _valid_run_id(spec.get("run_id")):
        raise ValueError("Missing unique native batch launch identity")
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
        if (record.get("run_id") != spec["run_id"] or
                type(record.get("rank")) is not int or record["rank"] != rank or
                not isinstance(rng, dict) or set(rng) != {"python","numpy","torch_cpu","torch_cuda"} or
                any(not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v) for v in rng.values())):
            raise ValueError("Invalid native batch rank or RNG receipt")
        records.append(record)
    audit.validate_receipts(records, mode=spec["mode"], manifest=spec["manifest_sha256"],
                            saved_step=spec["saved_step"], workload_sha256=spec["workload_sha256"])
    return records


def baseline_completion_digest(output, spec, records, geometry, provenance, status, *,
                               launched_hashes=None):
    """Bind a completed baseline to its original evidence and final sealed manifest.

    Called only after joined success and sealing, then again before resume. The
    final manifest must remain present; verify its bytes, identity and geometry,
    not the large baseline tensor payloads (which resume never loads). This is
    integrity against stale/mixed/accidentally changed artifacts, not a signature
    against an actor able to rewrite both evidence and completion status.
    """
    from omegaconf import OmegaConf
    checkpoint = import_module("infrastructure.7e_sft.checkpoint")
    output = Path(output).absolute()
    if output.is_symlink() or not output.is_dir():
        raise ValueError("Baseline output must be a real directory")
    launch_raw = _read_regular(output/"launch.json")
    launch = json.loads(launch_raw)
    config_raw = _read_regular(output/"resolved_config.yaml")
    cfg = OmegaConf.create(config_raw.decode())
    launch_hashes = dict(launch_sha256=hashlib.sha256(launch_raw).hexdigest(),
                         config_sha256=hashlib.sha256(config_raw).hexdigest())
    if launched_hashes is not None and launched_hashes != launch_hashes:
        raise ValueError("Baseline launch/config changed during training")
    if (_json_evidence(output/SPEC) != spec
            or spec.get("mode") != "baseline" or not _valid_run_id(spec.get("run_id"))
            or spec.get("manifest_sha256") is not None
            or launch.get("batch_audit") != spec
            or launch.get("checkpoint_identity") != provenance
            or any(key not in launch or launch[key] is not None
                   for key in ("resume_from", "resume_audit", "baseline_output"))
            or cfg.trainer.get("resume_mode") != "disable"
            or workload_digest(provenance, cfg.trainer) != spec["workload_sha256"]):
        raise ValueError("Baseline launch provenance differs")
    final_step = cfg.trainer.total_training_steps
    if type(final_step) is not int or final_step <= spec["saved_step"]:
        raise ValueError("Invalid completed baseline schedule")
    checkpoint_root = output/"checkpoints"
    final = checkpoint_root/f"global_step_{final_step}"
    if checkpoint_root.is_symlink() or final.is_symlink():
        raise ValueError("Unsafe baseline final checkpoint path")
    manifest_raw = _read_regular(final/checkpoint.MANIFEST)
    manifest = json.loads(manifest_raw)
    if (type(manifest.get("step")) is not int or manifest["step"] != final_step
            or manifest.get("identity") != provenance
            or manifest.get("epoch_geometry") != geometry):
        raise ValueError("Baseline final checkpoint identity differs")
    sealed = status.get("sealed_checkpoints")
    if (not isinstance(sealed, list) or
            sum(isinstance(item, dict) and type(item.get("step")) is int
                and item["step"] == final_step and item.get("path") == str(final)
                for item in sealed) != 1):
        raise ValueError("Missing completed baseline final checkpoint record")
    return evidence_digest(dict(schema=1, output=str(output.resolve()), spec=spec,
                                receipts=records, geometry=geometry,
                                **launch_hashes,
                                final_manifest_sha256=hashlib.sha256(manifest_raw).hexdigest(),
                                sealed_checkpoints=sealed))


def baseline_receipts(output, spec, *, provenance, train_sha256):
    """Verify a sealed, identity-bound successful baseline before any resume worker.

    Returns receipts and accepted geometry from the very snapshot that was
    verified. Legacy audited baselines must be rerun; never bless old receipts.
    """
    geometry_reader = import_module("infrastructure.7e_sft.epoch_geometry")
    output = Path(output).absolute()
    if output.is_symlink():
        raise ValueError("Baseline evidence symlink rejected")
    status = _json_evidence(output/"run_status.json")
    observed = _json_evidence(output/SPEC)
    expected = dict(spec, mode="baseline", manifest_sha256=None,
                    run_id=observed.get("run_id"))
    if (observed != expected or not _valid_run_id(observed.get("run_id"))
            or type(status.get("native_exit_code")) is not int
            or status["native_exit_code"] != 0
            or status.get("checkpoint_integrity_verified") is not True
            or status.get("batch_audit_receipts_verified") is not True
            or status.get("resume_requested") is not False):
        raise ValueError("Baseline must be a matching successful uninterrupted run")
    records = read_receipts(output/"batch_audit", observed)
    geometry = geometry_reader.producer_geometry(output/"dataset_reports",
        workload=provenance["workload"], train_sha256=train_sha256)
    digest = baseline_completion_digest(output, observed, records, geometry, provenance, status)
    if status.get("baseline_completion_sha256") != digest:
        raise ValueError("Baseline completion checksum differs or is missing")
    return records, geometry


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
    if (not _valid_run_id(spec.get("run_id")) or spec != launch["batch_audit"] or spec["workload_sha256"] != workload_digest(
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
        persist=lambda record: native_audit.write_rank_event(directory/"batch_audit",
            dict(record, run_id=spec["run_id"])))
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
