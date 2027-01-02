"""Native SFT checkpoint integrity, guarded resume and cloud-only private Hub transfer.

Byte checks do not deserialize tensors or establish successful state restoration.
"""
from dataclasses import asdict, fields
from importlib import import_module
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
common = import_module("infrastructure.7b_ray.checkpoint_bundle")
transfer = import_module("infrastructure.7c_kuberay.checkpoint_transfer")
settings = import_module("infrastructure.7e_sft.config")
geometry = import_module("infrastructure.7e_sft.epoch_geometry")
MANIFEST = "sft_checkpoint_manifest.json"
SCHEDULE_FIELDS = frozenset(("total_steps", "checkpoint_step", "epoch_batches"))
FULL_WORKLOAD_FIELDS = frozenset(field.name for field in fields(settings.SFTConfig))
LEGACY_WORKLOAD_FIELDS = FULL_WORKLOAD_FIELDS - SCHEDULE_FIELDS


def inventory(root):
    """Return a complete nonempty two-rank native SFT payload inventory and step.

    Input is global_step_N. Reject symlinks, unexpected payloads/ranks, missing
    loader shards or FSDP2 metadata; inspect bytes/JSON only, never tensors.
    Hub cache metadata is excluded. Raises ValueError/OSError on invalid state.
    """
    root = Path(root)
    match = re.fullmatch(r"global_step_([1-9][0-9]*)", root.name)
    if root.is_symlink() or not match:
        raise ValueError("Use a real global_step_N checkpoint directory")
    required = {"fsdp_config.json", "huggingface/config.json",
                "huggingface/tokenizer.json", "huggingface/tokenizer_config.json"}
    for rank in range(2):
        required.add(f"data_{rank}.pt")
        required.update(f"{kind}_world_size_2_rank_{rank}.pt" for kind in ("model", "optim", "extra_state"))
    files = {}
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if path.is_symlink():
            raise ValueError("Checkpoint symlinks are not accepted")
        if ".cache" in relative.parts or relative.as_posix() == MANIFEST or not path.is_file():
            continue
        name = relative.as_posix()
        if name not in required and (relative.parts[0] != "huggingface" or path.suffix == ".pt"):
            raise ValueError("Unexpected native checkpoint payload: " + name)
        if path.stat().st_size == 0:
            raise ValueError("Empty checkpoint payload: " + name)
        files[name] = path
    if required - files.keys():
        raise ValueError("Missing native checkpoint state: " + str(sorted(required-files.keys())))
    if json.loads(files["fsdp_config.json"].read_text()) != {"FSDP_version":2,"world_size":2}:
        raise ValueError("Native checkpoint topology differs from two-rank FSDP2")
    return int(match[1]), files


def identity(config, bundle_sha256, model_files, runtime, *, image):
    """Build portable training identity from config, bundle/assets, runtime and image.

    Exclude paths and the final-step/save-frequency controls for the default
    single-epoch experiment, allowing continuation limits to change. Include adapter/source/dependency hashes and all other bounded
    workload settings. Returns JSON-compatible metadata; rejects unresolved model.
    """
    config.validate(cloud=True)
    workload = asdict(config)
    if config.epoch_batches is None:
        # Preserve legacy single-epoch identity; the boundary experiment instead
        # binds the full planned schedule (not the temporary producer stop).
        for name in SCHEDULE_FIELDS:
            workload.pop(name)
    result = dict(verl_commit=settings.VERL_COMMIT, workload=workload,
                  bundle_sha256=bundle_sha256, model_files=model_files,
                  source_contract_sha256=common.digest(Path(__file__).parent/"environment/source_contract.json"),
                  adapter_sha256=common.digest(ROOT/"workloads/sft_workload.py"),
                  sft_config_sha256=common.digest(Path(__file__).parent/"config/sft_smoke.yaml"),
                  dependency_lock_sha256=common.digest(ROOT/"infrastructure/7a_verl/environment/requirements.lock"),
                  packages=runtime["packages"],image=image)
    validate_identity(result)
    return result


def validate_identity(value):
    """Reject missing/malformed provenance; return None without loading model state.

    Requires current source/adapter/lock hashes, pinned model and nonempty model
    inventory/package versions. Does not attest that a producer actually ran.
    """
    hashes = ("bundle_sha256", "source_contract_sha256", "adapter_sha256", "dependency_lock_sha256", "sft_config_sha256")
    if value.get("verl_commit") != settings.VERL_COMMIT or any(
            not re.fullmatch(r"[0-9a-f]{64}",str(value.get(key,""))) for key in hashes):
        raise ValueError("Incomplete native SFT checkpoint provenance")
    image = value.get("image", "")
    if not isinstance(image,str) or not (re.fullmatch(r"[a-z0-9][a-z0-9./:_-]*@sha256:[0-9a-f]{64}",image)
            or image == "cloud-host; image identity pending packaging"):
        raise ValueError("Checkpoint requires image identity or explicit unpackaged host scope")
    workload = value.get("workload")
    # Check the key set before constructing the dataclass: its defaults are
    # appropriate for preparing a new run, not for reconstructing sealed evidence.
    if not isinstance(workload, dict) or set(workload) not in (FULL_WORKLOAD_FIELDS, LEGACY_WORKLOAD_FIELDS):
        raise ValueError("Incomplete or unsupported native SFT checkpoint workload fields")
    if not re.fullmatch(r"[0-9a-f]{40}",str(workload.get("model_revision",""))) or workload.get("world_size") != 2:
        raise ValueError("Checkpoint requires a pinned model and two ranks")
    if set(workload) == FULL_WORKLOAD_FIELDS:
        if workload["epoch_batches"] is None:
            raise ValueError("Cross-epoch checkpoint requires a declared boundary")
        try:
            settings.SFTConfig(**workload).validate(cloud=True)
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid cross-epoch checkpoint schedule") from exc
    files = value.get("model_files")
    if not isinstance(files,dict) or not files or any(not re.fullmatch(r"[0-9a-f]{64}",str(v)) for v in files.values()):
        raise ValueError("Model asset hashes are required")
    if not isinstance(value.get("packages"),dict) or not value["packages"]:
        raise ValueError("Runtime package identities required")
    current = dict(sft_config_sha256=Path(__file__).parent/"config/sft_smoke.yaml",
                   source_contract_sha256=Path(__file__).parent/"environment/source_contract.json",
                   adapter_sha256=ROOT/"workloads/sft_workload.py",
                   dependency_lock_sha256=ROOT/"infrastructure/7a_verl/environment/requirements.lock")
    if any(common.digest(path) != value[key] for key,path in current.items()):
        raise ValueError("Checkpoint source/adapter/dependency identity differs")


def validate_saved_step(step, workload):
    """Check typed, positive step and the sealed cross-epoch update budget.

    Single-epoch legacy identities intentionally omit the final limit; do not
    infer it from configuration defaults when verifying historical checkpoints.
    """
    if type(step) is not int or step < 1:
        raise ValueError("Invalid native SFT checkpoint step")
    if "epoch_batches" in workload and step > workload["total_steps"]:
        raise ValueError("Cross-epoch checkpoint step exceeds declared total steps")


def seal(root, provenance, *, epoch_geometry=None):
    """Write a new manifest after a successful joined native producer; return metadata.

    Caller must wait for all producer processes to exit successfully. Require its
    latest-step marker and full rank layout, then hash bytes atomically. Refuse
    existing manifests. A marker alone is not a distributed completion proof.
    """
    root = Path(root)
    validate_identity(provenance)
    step, files = inventory(root)
    validate_saved_step(step, provenance["workload"])
    if int((root.parent/"latest_checkpointed_iteration.txt").read_text().strip()) < step:
        raise ValueError("Producer checkpoint tracker is behind saved step")
    target = root/MANIFEST
    if target.exists():
        raise FileExistsError("Verify existing manifest instead of replacing it")
    value = dict(schema=1, trainer="verl_sft_engine", step=step, world_size=2, fsdp_version=2,
                 identity=provenance, files={name:dict(bytes=path.stat().st_size,sha256=common.digest(path))
                                           for name,path in sorted(files.items())})
    if provenance["workload"].get("epoch_batches") is not None and epoch_geometry is None:
        raise ValueError("Cross-epoch checkpoint requires accepted geometry")
    if epoch_geometry is not None:
        value["epoch_geometry"] = geometry.validate_geometry(epoch_geometry, provenance["workload"])
    temporary = root/(MANIFEST+".tmp")
    with temporary.open("x") as stream:
        json.dump(value,stream,indent=2)
    temporary.replace(target)
    return value


def verify(root):
    """Verify complete native layout, provenance and exact file sizes/hashes; return manifest.

    No producer tracker is needed on downloaded copies. Reject unsafe paths,
    inventory drift, edited bytes and missing rank state before native deserialization.
    """
    root = Path(root)
    if root.is_symlink() or (root/MANIFEST).is_symlink():
        raise ValueError("Checkpoint/manifest symlinks rejected")
    value = json.loads((root/MANIFEST).read_text())
    if (value.get("schema"),value.get("trainer"),value.get("world_size"),value.get("fsdp_version")) != (1,"verl_sft_engine",2,2):
        raise ValueError("Native checkpoint manifest schema/topology mismatch")
    validate_identity(value["identity"])
    if value["identity"]["workload"].get("epoch_batches") is not None and "epoch_geometry" not in value:
        raise ValueError("Cross-epoch checkpoint requires accepted geometry")
    if "epoch_geometry" in value:
        geometry.validate_geometry(value["epoch_geometry"], value["identity"]["workload"])
    for name in value["files"]:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or str(path) != name:
            raise ValueError("Unsafe checkpoint manifest path")
    step, files = inventory(root)
    validate_saved_step(value.get("step"), value["identity"]["workload"])
    if step != value.get("step") or set(files) != set(value["files"]):
        raise ValueError("Checkpoint step/file inventory differs")
    for name,path in files.items():
        expected = value["files"][name]
        if path.stat().st_size != expected["bytes"] or common.digest(path) != expected["sha256"]:
            raise ValueError("Checkpoint byte integrity failed: " + name)
    return value


def resume_settings(root, expected_identity, total_steps):
    """Return native resume_path controls only after full integrity/identity checks.

    Require an absolute future step limit beyond the saved step. Does not run the
    trainer or claim RNG/optimizer/data restoration; those need cloud state audits.
    """
    saved = verify(root)
    if saved["identity"] != expected_identity:
        raise ValueError("Current workload/model/runtime differs from checkpoint")
    if type(total_steps) is not int or total_steps <= saved["step"]:
        raise ValueError("Final total-step limit must exceed saved checkpoint step")
    workload = saved["identity"]["workload"]
    if workload.get("epoch_batches") is not None and (
            saved["step"] != workload["epoch_batches"] or total_steps != workload["total_steps"]):
        raise ValueError("Cross-epoch resume must preserve the declared boundary and final schedule")
    return dict(resume_mode="resume_path",resume_from_path=str(Path(root).resolve()),
                total_training_steps=total_steps)


def cloud_api():
    """Require the cloud execution guard and return existing VM/pod Hub credentials.

    No token is printed or persisted. Uses the mounted Secret for prepared pods,
    otherwise the VM's normal Hugging Face authentication; no model is loaded.
    """
    import os
    import_module("infrastructure.7e_sft.run_7e").require_cloud_context()
    if os.environ.get("POD_UID"):
        return transfer.credentials()
    from huggingface_hub import HfApi
    return HfApi()


def upload(root, repo_id):
    """Upload verified native state to a private dataset repo; return pinned receipt.

    Cloud-only; reuse repository/privacy helpers. Verify local state before/after
    upload and committed listing. Listing/byte checks do not prove native restoration.
    """
    transfer.validate_options(upload_repo=repo_id)
    if repo_id == "auto":
        raise ValueError("Use an explicit dedicated owner/repository")
    manifest = verify(root)
    api = cloud_api()
    import_module("infrastructure.7a_verl.hf_artifacts").private_repo(api,repo_id,"dataset")
    if set(api.list_repo_files(repo_id=repo_id,repo_type="dataset")) - {".gitattributes"}:
        raise ValueError("Use a new dedicated checkpoint repository")
    api.upload_large_folder(repo_id=repo_id,repo_type="dataset",folder_path=str(root),
                            ignore_patterns=[".cache/**","**/.cache/**"])
    revision = api.repo_info(repo_id=repo_id,repo_type="dataset").sha
    transfer.validate_options(restore_repo=repo_id,revision=revision)
    if set(manifest["files"]) | {MANIFEST} != (set(api.list_repo_files(repo_id=repo_id,repo_type="dataset",revision=revision)) - {".gitattributes"}):
        raise RuntimeError("Committed native checkpoint inventory differs")
    if verify(root) != manifest:
        raise ValueError("Checkpoint changed during upload")
    return dict(repo_id=repo_id,repo_type="dataset",revision=revision,saved_step=manifest["step"],
                full_checkpoint=True,training_state_recovery_verified=False)


def restore(repo_id, revision, destination):
    """Download private pinned native state into a fresh directory; verify all bytes.

    Cloud-only. Reject public repositories, mutable revisions, reused destinations
    and invalid step names. Preserve partial downloads on failure; no tensor loads.
    """
    transfer.validate_options(restore_repo=repo_id,revision=revision)
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Restore destination must be fresh")
    if not re.fullmatch(r"global_step_[1-9][0-9]*",destination.name):
        raise ValueError("Restore directory must be named global_step_N")
    api = cloud_api()
    info = api.repo_info(repo_id=repo_id,repo_type="dataset",revision=revision)
    if not info.private or info.sha != revision:
        raise ValueError("Use an immutable commit from a private checkpoint repository")
    names = [name for name in api.list_repo_files(repo_id=repo_id,repo_type="dataset",revision=revision) if name != ".gitattributes"]
    if MANIFEST not in names or any(PurePosixPath(n).is_absolute() or ".." in PurePosixPath(n).parts for n in names):
        raise ValueError("Unsafe or missing checkpoint inventory")
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo_id,repo_type="dataset",revision=revision,token=api.token,
                      local_dir=str(destination),allow_patterns=names)
    return verify(destination)


def main():
    """Dispatch byte-only verification or explicit cloud upload/restore; print metadata.

    CLI accepts checkpoint, repo and revision. No generic seal command is exposed:
    only the joined successful launcher seals producer checkpoints.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["verify","upload","restore"])
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--repo")
    parser.add_argument("--revision")
    parser.add_argument("--cloud",action="store_true")
    args = parser.parse_args()
    if args.action != "verify" and (not args.cloud or not args.repo):
        parser.error("Transfers require --cloud and --repo")
    if args.action == "restore" and not args.revision:
        parser.error("Restore requires --revision")
    if args.action == "verify":
        result = verify(args.checkpoint)
    elif args.action == "upload":
        result = upload(args.checkpoint,args.repo)
    else:
        result = restore(args.repo,args.revision,args.checkpoint)
    print(json.dumps({key:value for key,value in result.items() if key not in ("files","identity")},indent=2))


if __name__ == "__main__":
    main()
