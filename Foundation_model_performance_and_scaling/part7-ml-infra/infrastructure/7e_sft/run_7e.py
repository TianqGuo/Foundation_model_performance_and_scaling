"""Thin torchrun launcher for pinned native verl SFT; no custom training loop.

CPU: part7E.sh train --check-config --bundle PATH --verl-source SOURCE
Cloud launch is internal until image/recovery/E2E validation is complete.
"""
from dataclasses import asdict, replace
from importlib import import_module
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
settings = import_module("infrastructure.7e_sft.config")
workload = import_module("workloads.sft_workload")
SNAPSHOT_RECEIPT = "part7_model_snapshot.json"


def read_bundle(root):
    """Verify a prepared bundle's bytes/config/order; return data, config and identity.

    Inputs: existing directory written by prepare.py. Rejects symlinks, changed
    adapter/files, split overlap and inconsistent provenance/counts. No model or
    tokenizer loading. Identity is the manifest byte hash for later checkpointing.
    """
    root = Path(root)
    manifest_path = root/"manifest.json"
    if root.is_symlink() or manifest_path.is_symlink():
        raise ValueError("Bundle symlinks are not accepted")
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    if manifest["schema_version"] != 1 or set(manifest["files"]) != {"train.jsonl","evaluation.jsonl"}:
        raise ValueError("Unsupported SFT bundle schema/files")
    adapter = hashlib.sha256(Path(workload.__file__).read_bytes()).hexdigest()
    if manifest["adapter_sha256"] != adapter:
        raise ValueError("SFT adapter changed; prepare a fresh data bundle")
    config = settings.SFTConfig(**manifest["config"]).validate()
    data = {}
    for split, count, indices_key in (("train",config.train_count,"train_indices"),
                                     ("evaluation",config.eval_count,"evaluation_indices")):
        path = root/(split+".jsonl")
        if path.is_symlink():
            raise ValueError("Bundle files must not be symlinks")
        content = path.read_bytes()
        identity = manifest["files"][path.name]
        if hashlib.sha256(content).hexdigest() != identity["sha256"]:
            raise ValueError("Prepared SFT file hash changed")
        rows = [json.loads(line) for line in content.splitlines()]
        if len(rows) != count or identity["rows"] != count or [row["source_index"] for row in rows] != manifest[indices_key]:
            raise ValueError("SFT split counts/order differ from provenance")
        if any(not isinstance(row.get(key),str) or not row[key].strip() for row in rows for key in ("prompt","response")):
            raise ValueError("Invalid SFT text")
        data[split] = rows
    prompts = [row["prompt"] for rows in data.values() for row in rows]
    source_indices = [row["source_index"] for rows in data.values() for row in rows]
    if len(set(prompts)) != len(prompts) or len(set(source_indices)) != len(source_indices):
        raise ValueError("Prepared split has duplicate/overlapping prompt groups")
    return data, config, hashlib.sha256(raw).hexdigest()


def snapshot_inventory(root):
    """Hash local model/tokenizer assets and validate complete safetensors references.

    Ignores Hub download-cache metadata and this module's receipt. Rejects symlinks,
    missing config/tokenizer/weights and shard paths escaping the model directory.
    Reads bytes only; never deserializes tensors or constructs a tokenizer/model.
    """
    root = Path(root)
    if root.is_symlink():
        raise ValueError("Model snapshot must not be a symlink")
    files = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if ".cache" in relative.parts or relative.as_posix() == SNAPSHOT_RECEIPT:
            continue
        if path.is_symlink():
            raise ValueError("Model snapshot contains a symlink")
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(8*1024*1024), b""):
                    digest.update(chunk)
            files[relative.as_posix()] = digest.hexdigest()
    if not {"config.json","tokenizer_config.json","tokenizer.json"}.issubset(files):
        raise ValueError("Complete model config/tokenizer assets required")
    weights = [name for name in files if name.endswith(".safetensors")]
    if not weights:
        raise ValueError("Safetensors model weights required")
    index = root/"model.safetensors.index.json"
    if index.exists():
        references = set(json.loads(index.read_text())["weight_map"].values())
        if not references or any(not isinstance(name,str) or not name.endswith(".safetensors") or name not in files for name in references):
            raise ValueError("Missing or unsafe model shard reference")
    return files


def verify_snapshot(root, config):
    """Verify pinned repo/commit and every local snapshot asset; return receipt."""
    config.validate(cloud=True)
    receipt_path = Path(root)/SNAPSHOT_RECEIPT
    if receipt_path.is_symlink():
        raise ValueError("Snapshot receipt must not be a symlink")
    receipt = json.loads(receipt_path.read_text())
    if (receipt["repo_id"],receipt["revision"]) != (config.model_repo,config.model_revision):
        raise ValueError("Snapshot identity differs from requested model")
    if receipt["files"] != snapshot_inventory(root):
        raise ValueError("Model snapshot integrity check failed")
    return receipt


def stage_model(root, config, api):
    """Download an immutable Hub snapshot on cloud, hash it and publish atomically.

    Inputs: fresh or previously completed PVC snapshot directory, pinned model
    config and authenticated Hub API. Reuses same-identity partial downloads;
    records exact assets without loading model tensors. Returns snapshot receipt.
    Caller must enforce cloud/pod context before supplying the API/network client.
    """
    config.validate(cloud=True)
    root = Path(root)
    if root.exists():
        return verify_snapshot(root,config)
    if api.model_info(config.model_repo,revision=config.model_revision).sha != config.model_revision:
        raise ValueError("Hub did not resolve requested model commit")
    partial = root.with_name(root.name+".download")
    identity = dict(repo_id=config.model_repo,revision=config.model_revision)
    source = partial/"part7_download_source.json"
    if partial.exists():
        if json.loads(source.read_text()) != identity:
            raise ValueError("Partial snapshot belongs to another model")
    else:
        partial.mkdir(parents=True)
        source.write_text(json.dumps(identity))
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=config.model_repo, revision=config.model_revision, token=api.token,
        local_dir=str(partial), allow_patterns=["*.json","*.safetensors","*.model","*.txt","*.jinja","*.tiktoken"])
    receipt = dict(**identity, files=snapshot_inventory(partial))
    (partial/SNAPSHOT_RECEIPT).write_text(json.dumps(receipt,indent=2)+"\n")
    partial.rename(root)
    return receipt


def verify_verl_source(source):
    """Verify reviewed upstream source/config bytes against the pinned contract.

    Allows an offline source fixture for CPU composition. A Git checkout must also
    have the expected HEAD. No upstream code is imported or executed. Returns the
    contract; rejects missing/changed sources before configuration or training.
    """
    import subprocess
    source = Path(source).resolve()
    contract = json.loads((Path(__file__).parent/"environment/source_contract.json").read_text())
    if contract["commit"] != settings.VERL_COMMIT:
        raise ValueError("7E contract differs from accepted verl pin")
    if (source/".git").exists():
        commit = subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()
        if commit != contract["commit"]:
            raise ValueError("Unexpected verl commit")
    for name, expected in contract["files"].items():
        path = source/name
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Reviewed verl source changed: {name}")
    return contract


def compose_config(source, bundle, model, output, config):
    """Compose native upstream SFT defaults plus bounded overrides without model loads.

    Inputs: verified source, prepared split directory, future model/output paths
    and validated proposal settings. Returns resolved OmegaConf; custom dataset
    preserves raw text/masking while native verl handles shuffling/loss/checkpoints.
    No dataclass targets, model/tokenizer or process groups are instantiated.
    """
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    verify_verl_source(source)
    _, prepared, _ = read_bundle(bundle)
    config.validate()
    if prepared.model_repo != config.model_repo or (prepared.model_revision is not None and prepared.model_revision != config.model_revision):
        raise ValueError("Requested model differs from prepared bundle")
    if (prepared.epoch_batches is not None or config.epoch_batches is not None) and replace(
            config, model_revision=prepared.model_revision) != prepared:
        raise ValueError("Cross-epoch configuration differs from prepared bundle")
    if config.eval_count < config.global_batch_size():
        raise ValueError("Native held-out evaluation requires at least one complete global batch")
    with initialize_config_dir(config_dir=str(Path(__file__).parent/"config"), version_base="1.3"):
        native = compose(config_name="sft_smoke", overrides=[
            "hydra.searchpath="+json.dumps(["file://"+str(Path(source)/"verl/trainer/config")])])
    OmegaConf.set_struct(native,False)
    native.data.train_files = [str(Path(bundle)/"train.jsonl")]
    native.data.val_files = [str(Path(bundle)/"evaluation.jsonl")]
    native.data.train_batch_size = config.global_batch_size()
    native.data.micro_batch_size_per_gpu = config.micro_batch_size
    native.data.max_length = config.max_sequence_length
    native.data.part7.file_hashes = {str((Path(bundle)/name).resolve()):hashlib.sha256((Path(bundle)/name).read_bytes()).hexdigest()
        for name in ("train.jsonl","evaluation.jsonl")}
    native.data.part7.min_examples_per_file = {"train.jsonl":config.min_train_examples(),
                                              "evaluation.jsonl":config.global_batch_size()}
    native.data.part7.report_dir = str(Path(output)/"dataset_reports")
    native.model.path = str(model)
    native.engine.seed = config.seed
    native.optim.lr = config.learning_rate
    native.trainer.total_epochs = config.native_epochs()
    native.trainer.total_training_steps = config.total_steps
    native.trainer.save_freq = config.checkpoint_step
    native.trainer.test_freq = config.checkpoint_step
    native.trainer.seed = config.seed
    native.trainer.default_local_dir = str(Path(output)/"checkpoints")
    OmegaConf.resolve(native)
    return native


def native_command(config_directory, *, python=sys.executable, resume_audit=None, batch_audit=None):
    """Return two-rank torchrun argv; opt-in batch mode wraps either phase.

    The bootstrap installs the native load hook in each worker process before
    delegating to the unchanged native Hydra entrypoint.
    """
    command = [python,"-m","torch.distributed.run","--standalone","--nnodes=1",
               "--nproc_per_node=2","-m"]
    if batch_audit is not None:
        return command + ["infrastructure.7e_sft.batch_worker","--config-path",str(config_directory)]
    if resume_audit is None:
        return command + ["verl.trainer.sft_trainer","--config-path",str(config_directory),
                          "--config-name","resolved_config"]
    return command + ["infrastructure.7e_sft.resume_worker",
                      "--resume-root",resume_audit["root"],
                      "--saved-step",str(resume_audit["step"]),
                      "--manifest-sha256",resume_audit["manifest_sha256"],
                      "--receipt-dir",resume_audit["directory"],
                      "--config-path",str(config_directory)]


def require_cloud_context():
    """Require a prepared cloud pod or full cloud host; reject WSL/local execution.

    Returns the immutable image identity for pods, or host mode marker. Actual GPU
    count is checked before model loading. This is an execution guard, not host
    attestation; caller must also require the explicit --cloud CLI flag.
    """
    if "microsoft" in Path("/proc/sys/kernel/osrelease").read_text().lower():
        raise RuntimeError("Local WSL model execution is not supported")
    if os.environ.get("POD_UID") and os.environ.get("NODE_NAME"):
        image = os.environ.get("PART7_IMAGE", "")
        if not re.fullmatch(r"[a-z0-9][a-z0-9./:_-]*@sha256:[0-9a-f]{64}",image):
            raise ValueError("Prepared pod must record its immutable image")
        return image
    import_module("infrastructure.7d_serve.service_control").require_cloud_host()
    return "cloud-host; image identity pending packaging"


def launch(bundle, output, *, source, model_revision=None, resume_from=None, stop_after_step=None, audit_next_batch=None, baseline_output=None, expected_image=None):
    """Validate/stage model on cloud, persist native config and delegate to torchrun.

    Uses pinned source and accepted dependency identities before any model download.
    Captures native stdout/stderr and exit status. Native verl saves complete
    model/optimizer/extra and dataloader state. Optional resume_from requires a
    complete byte-verified matching manifest; stop_after_step supports a bounded
    checkpoint-boundary producer. Seal checkpoints only after joined success.
    Optional baseline/resume capture compares actual native batch and pre-call
    RNG receipts; default launch remains unchanged. Expected image, if supplied,
    must match the prepared pod reference before inspecting input or loading.
    Real GPU evidence pending.
    """
    import subprocess
    image = require_cloud_context()
    # The renderer binds the same immutable reference into both pod images,
    # PART7_IMAGE and the driver argv. This is consistency, not registry attestation.
    if expected_image is not None:
        if (not os.environ.get("POD_UID") or not os.environ.get("NODE_NAME") or
                not isinstance(expected_image, str) or
                not re.fullmatch(r"[a-z0-9][a-z0-9./:_-]*@sha256:[0-9a-f]{64}", expected_image) or
                expected_image != image):
            raise ValueError("Rendered RayJob image differs from prepared pod identity")
    source, bundle, output = map(lambda path:Path(path).resolve(), (source,bundle,output))
    _, config, bundle_hash = read_bundle(bundle)
    if config.model_revision is not None and model_revision is not None and config.model_revision != model_revision:
        raise ValueError("CLI revision differs from prepared configuration")
    checkpoint = import_module("infrastructure.7e_sft.checkpoint")
    if stop_after_step is not None and (type(stop_after_step) is not int or not 1 <= stop_after_step <= config.total_steps):
        raise ValueError("Stop step must be within the bounded total-step limit")
    if baseline_output is not None and (resume_from is None or audit_next_batch is not None):
        raise ValueError("Baseline comparison requires resume and derives its audit step")
    if audit_next_batch is not None and (resume_from is not None or stop_after_step is not None or
            type(audit_next_batch) is not int or not 1 <= audit_next_batch < config.total_steps):
        raise ValueError("Next-batch baseline must be uninterrupted and reach its target")
    if config.epoch_batches is not None:
        # Keep the intended three-phase boundary experiment explicit. Do not
        # silently turn it into a midpoint test or shorten resumed training.
        if (audit_next_batch is not None and audit_next_batch != config.epoch_batches
                or stop_after_step is not None and (resume_from is not None
                                                    or stop_after_step != config.epoch_batches)):
            raise ValueError("Cross-epoch audit/producer stop must use the declared boundary")
    saved = checkpoint.verify(resume_from) if resume_from is not None else None
    if saved is not None:
        if config.epoch_batches is not None and saved["step"] != config.epoch_batches:
            raise ValueError("Cross-epoch resume requires the declared boundary checkpoint")
        if "epoch_geometry" not in saved:
            raise ValueError("Native epoch resume requires producer geometry; regenerate legacy checkpoint")
        if saved["identity"]["bundle_sha256"] != bundle_hash or saved["identity"]["workload"]["model_repo"] != config.model_repo:
            raise ValueError("Prepared data/model differs from checkpoint")
        if (stop_after_step or config.total_steps) <= saved["step"]:
            raise ValueError("Final total-step limit must exceed saved checkpoint step")
        saved_revision = saved["identity"]["workload"]["model_revision"]
        if any(value is not None and value != saved_revision for value in (model_revision,config.model_revision)):
            raise ValueError("Requested model revision differs from checkpoint")
        model_revision = saved_revision
    contract = verify_verl_source(source)
    runtime = import_module("infrastructure.7e_sft.runtime_check").check_runtime(source)
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != config.world_size:
        raise RuntimeError("Expose exactly two cloud GPUs for native SFT")
    if os.environ.get("POD_UID"):
        api = import_module("infrastructure.7c_kuberay.checkpoint_transfer").credentials()
    else:
        from huggingface_hub import HfApi
        api = HfApi()
    requested = model_revision or config.model_revision
    if requested is not None:
        replace(config,model_revision=requested).validate(cloud=True)
    resolved = api.model_info(config.model_repo,revision=requested).sha
    config = replace(config,model_revision=resolved).validate(cloud=True)
    if output.exists():
        raise FileExistsError("Native SFT output must be fresh")
    model_root = Path("/workspace/models/7e") if os.environ.get("POD_UID") else ROOT/"assets/models/7e"
    identity = hashlib.sha256((config.model_repo+"@"+config.model_revision).encode()).hexdigest()[:24]
    model = model_root/identity
    output.mkdir(parents=True)
    snapshot = stage_model(model,config,api)
    native = compose_config(source,bundle,model,output,config)
    provenance = checkpoint.identity(config,bundle_hash,snapshot["files"],runtime,image=image)
    final_step = stop_after_step or config.total_steps
    native.trainer.total_training_steps = final_step
    resume_audit = None
    if resume_from is not None:
        worker = import_module("infrastructure.7e_sft.resume_worker")
        resume_controls, resume_audit = worker.bind_resume(resume_from, provenance, final_step,
                                                            output/"resume_audit")
        if resume_audit["step"] != saved["step"]:
            raise ValueError("Resume checkpoint changed after the initial identity check")
        for key,value in resume_controls.items():
            native.trainer[key] = value
    from omegaconf import OmegaConf
    OmegaConf.save(native, output/"resolved_config.yaml")
    batch_spec, baseline, baseline_geometry = None, None, None
    if audit_next_batch is not None or baseline_output is not None:
        batch_worker = import_module("infrastructure.7e_sft.batch_worker")
        batch_spec = dict(mode="resume" if resume_audit else "baseline",
                          saved_step=resume_audit["step"] if resume_audit else audit_next_batch,
                          manifest_sha256=resume_audit["manifest_sha256"] if resume_audit else None,
                          workload_sha256=batch_worker.workload_digest(provenance,native.trainer),
                          run_id=uuid.uuid4().hex)
        if baseline_output is not None:
            baseline, baseline_geometry = batch_worker.baseline_receipts(
                baseline_output,batch_spec, provenance=provenance,
                train_sha256=native.data.part7.file_hashes[str(bundle/"train.jsonl")])
            if baseline_geometry != saved["epoch_geometry"]:
                raise ValueError("Baseline dataset geometry differs from checkpoint")
        (output/batch_worker.SPEC).write_text(json.dumps(batch_spec,indent=2)+"\n")
    command = native_command(output, resume_audit=resume_audit, batch_audit=batch_spec)
    (output/"launch.json").write_text(json.dumps(dict(config=asdict(config),bundle_sha256=bundle_hash,
        source_commit=contract["commit"],image=image,runtime=runtime,model=snapshot,command=command,
        checkpoint_identity=provenance,resume_from=str(resume_from) if resume_from is not None else None,
        resume_audit=resume_audit,batch_audit=batch_spec,
        baseline_output=str(Path(baseline_output).resolve()) if baseline_output is not None else None,
        baseline_receipts_sha256=hashlib.sha256(json.dumps(baseline,sort_keys=True).encode()).hexdigest() if baseline is not None else None,
        training_state_recovery_verified=False),indent=2)+"\n")
    launched_hashes = None
    if batch_spec is not None and batch_spec["mode"] == "baseline":
        launched_hashes = dict(launch_sha256=hashlib.sha256((output/"launch.json").read_bytes()).hexdigest(),
                               config_sha256=hashlib.sha256((output/"resolved_config.yaml").read_bytes()).hexdigest())
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT),str(source),os.environ.get("PYTHONPATH", "")]),
               HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONUNBUFFERED="1")
    print(f"Launching native verl SFT; retained log: {output/'training.log'}",flush=True)
    with (output/"training.log").open("w") as stream:
        with subprocess.Popen(command,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,bufsize=1) as process:
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                print(line,end="",flush=True)
            code = process.wait()
    status = dict(native_exit_code=code,training_state_recovery_verified=False,
                  checkpoint_integrity_verified=False, resume_requested=resume_audit is not None,
                  rank_state_match=False, trainer_step_match=False, queued_loader_state_match=False,
                  loader_position_policy_verified=False,
                  next_batch_match=False, pre_batch_rng_match=False, batch_audit_receipts_verified=False,
                  scope="native rank-state, trainer step, epoch cursor and optional actual batch/RNG evidence; complete recovery requires GPU review")
    (output/"run_status.json").write_text(json.dumps(status,indent=2)+"\n")
    if code:
        raise RuntimeError("Native SFT failed; inspect retained training.log")
    if resume_audit is not None:
        try:
            evidence = worker.verify_receipts(directory=resume_audit["directory"],root=resume_audit["root"],
                        step=resume_audit["step"], manifest_sha256=resume_audit["manifest_sha256"])
        except Exception as exc:
            status["resume_audit_error"] = type(exc).__name__
            (output/"run_status.json").write_text(json.dumps(status,indent=2)+"\n")
            raise RuntimeError("Native resume exited without both rank and trainer/loader audit receipts") from exc
        status.update(evidence)
        (output/"run_status.json").write_text(json.dumps(status,indent=2)+"\n")
    geometry = import_module("infrastructure.7e_sft.epoch_geometry")
    epoch_geometry = geometry.producer_geometry(output/"dataset_reports",
        workload=provenance["workload"],
        train_sha256=native.data.part7.file_hashes[str(bundle/"train.jsonl")])
    if saved is not None and "epoch_geometry" in saved and saved["epoch_geometry"] != epoch_geometry:
        raise ValueError("Joined resume dataset geometry differs from producer")
    if batch_spec is not None:
        try:
            records = batch_worker.read_receipts(output/"batch_audit",batch_spec)
            status["batch_audit_receipts_verified"] = True
            if baseline is not None:
                if baseline_geometry != epoch_geometry:
                    raise ValueError("Baseline dataset geometry differs")
                status.update(batch_worker.compare(baseline,records,batch_spec))
                if not status["pre_batch_rng_match"]:
                    raise RuntimeError("Native pre-batch RNG differs; inspect per-rank mismatch")
        except Exception as exc:
            status["batch_audit_error"] = type(exc).__name__
            (output/"run_status.json").write_text(json.dumps(status,indent=2)+"\n")
            raise RuntimeError("Native next-batch/RNG audit did not pass; inspect receipts") from exc
    sealed = []
    for path in sorted((output/"checkpoints").glob("global_step_*")):
        manifest = checkpoint.seal(path,provenance,epoch_geometry=epoch_geometry)
        sealed.append(dict(path=str(path),step=manifest["step"]))
    if not any(item["step"] == final_step for item in sealed):
        raise RuntimeError("Native run exited without its expected final checkpoint")
    status["checkpoint_integrity_verified"] = True
    status["sealed_checkpoints"] = sealed
    status["resume_requested"] = resume_from is not None
    if batch_spec is not None and batch_spec["mode"] == "baseline":
        status["baseline_completion_sha256"] = batch_worker.baseline_completion_digest(
            output, batch_spec, records, epoch_geometry, provenance, status,
            launched_hashes=launched_hashes)
    # Publish successful completion only after every evidence gate and seal.
    temporary = output/"run_status.json.tmp"
    with temporary.open("x") as stream:
        json.dump(status, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(output/"run_status.json")
    return status


def main():
    """Parse CPU preview/native configuration or an explicit internal cloud launch."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--check-config",action="store_true")
    mode.add_argument("--cloud",action="store_true")
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--verl-source",type=Path,default=ROOT/".venv-7a/src/verl")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--model-revision")
    parser.add_argument("--expected-image",help="RayJob immutable image reference; cloud pod only")
    parser.add_argument("--resume-from",type=Path,help="Sealed native global_step_N; cloud only")
    parser.add_argument("--stop-after-step",type=int,help="Bounded checkpoint-boundary producer; cloud only")
    parser.add_argument("--audit-next-batch",type=int,help="Uninterrupted run: observe step N+1; cloud only")
    parser.add_argument("--baseline-output",type=Path,help="Resume: compare against completed audited run; cloud only")
    args = parser.parse_args()
    if (args.resume_from is not None or args.stop_after_step is not None or args.audit_next_batch is not None or args.baseline_output is not None or args.expected_image is not None) and not args.cloud:
        parser.error("Resume/stop and image controls require the explicit cloud path")
    if args.check or args.check_config:
        _, config, identity = read_bundle(args.bundle)
        if args.check_config:
            from omegaconf import OmegaConf
            native = compose_config(args.verl_source.resolve(),args.bundle.resolve(),Path("/MODEL_PENDING_CLOUD"),
                                    args.output or Path("/OUTPUT_PENDING_CLOUD"),config)
            print(OmegaConf.to_yaml(native))
        else:
            print(json.dumps(dict(**config.preview(),bundle_sha256=identity,entrypoint="verl.trainer.sft_trainer",
                source_commit=settings.VERL_COMMIT,native_checkpoint_save=True,guarded_resume_implemented=True,training_state_recovery_verified=False),indent=2))
    else:
        if args.output is None:
            parser.error("Cloud invocation requires a fresh --output")
        print(json.dumps(launch(args.bundle,args.output,source=args.verl_source,
                               model_revision=args.model_revision,resume_from=args.resume_from,
                               stop_after_step=args.stop_after_step,audit_next_batch=args.audit_next_batch,baseline_output=args.baseline_output,expected_image=args.expected_image),indent=2))


if __name__ == "__main__":
    main()
