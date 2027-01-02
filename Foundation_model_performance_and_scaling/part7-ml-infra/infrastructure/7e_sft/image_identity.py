"""Collect a local native SFT gate receipt and bind it to a registry manifest.

This is an evidence/consistency contract, not remote attestation. It never
pushes an image, contacts a registry or deploys a pod.
"""
import argparse
import hashlib
from importlib import import_module
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
runtime = import_module("infrastructure.7e_sft.runtime_check")
platform = import_module("infrastructure.7c_kuberay.render")
source_manifest = import_module("infrastructure.7e_sft.source_manifest")
MANIFEST_TYPES = {
    "application/vnd.oci.image.manifest.v1+json": "application/vnd.oci.image.config.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json": "application/vnd.docker.container.image.v1+json",
}
# Only the regular image-layer encodings used by a candidate Linux image are
# accepted here, not arbitrary artifact blobs or foreign/non-distributable layers.
LAYER_TYPES = {
    "application/vnd.oci.image.manifest.v1+json": {
        "application/vnd.oci.image.layer.v1.tar",
        "application/vnd.oci.image.layer.v1.tar+gzip",
        "application/vnd.oci.image.layer.v1.tar+zstd",
    },
    "application/vnd.docker.distribution.manifest.v2+json": {
        "application/vnd.docker.image.rootfs.diff.tar.gzip",
    },
}


def digest(raw):
    """Return the SHA-256 content address of exact bytes (no JSON reencoding)."""
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def config_id(value):
    """Require Docker's immutable image configuration ID, not a tag."""
    if not isinstance(value, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", value):
        raise ValueError("Require a full local image configuration ID")
    return value


def descriptor_digest(descriptor, media_types, label):
    """Validate a candidate manifest descriptor and return its SHA-256 digest.

    A descriptor must be an object with an accepted media type, canonical
    SHA-256 content address and nonnegative int64 byte count. Reject booleans
    and floats even if Python compares their numeric values to integers.
    This validates metadata, not the existence or content of the blob.
    """
    if not isinstance(descriptor, dict):
        raise ValueError(f"{label} descriptor must be an object")
    media_type = descriptor.get("mediaType")
    if not isinstance(media_type, str) or media_type not in media_types:
        raise ValueError(f"{label} descriptor has unsupported mediaType")
    address = descriptor.get("digest")
    if not isinstance(address, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", address):
        raise ValueError(f"{label} descriptor requires full lowercase SHA-256 digest")
    size = descriptor.get("size")
    if type(size) is not int or not 0 <= size <= 2**63 - 1:
        raise ValueError(f"{label} descriptor requires nonnegative int64 size")
    return address


def validate_build(build):
    """Require the existing 7C build receipt's exact reviewed recipe and lock."""
    image = config_id(build["local_configuration_id"])
    for relative in ("infrastructure/7c_kuberay/Dockerfile",
                     "infrastructure/7a_verl/environment/requirements.lock"):
        if build["source_hashes"].get(relative) != hashlib.sha256((ROOT / relative).read_bytes()).hexdigest():
            raise ValueError(f"Build recipe/lock identity mismatch: {relative}")
    if build.get("project_source_hashes") != source_manifest.source_hashes(ROOT):
        raise ValueError("Build copied-source manifest differs from reviewed checkout; rebuild required")
    return image


def validate_gate(result, expected_source):
    """Require a successful runtime receipt matching the already validated build.

    The build map is the common reference; a second independent host snapshot
    could otherwise authorize a different image if the checkout changed mid-check.
    """
    if result.get("project_source_hashes") != expected_source:
        raise ValueError("Candidate copied-source manifest differs from validated build; rebuild required")
    runtime.validate_versions(result["packages"])
    contract = ROOT / "infrastructure/7e_sft/environment/source_contract.json"
    lock = ROOT / "infrastructure/7a_verl/environment/requirements.lock"
    expected = {
        "source_commit": json.loads(contract.read_bytes())["commit"],
        "source_contract_sha256": hashlib.sha256(contract.read_bytes()).hexdigest(),
        "environment_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "native_entrypoint": "verl.trainer.sft_trainer",
        "cuda_runtime": "13.0",
    }
    if any(result.get(key) != value for key, value in expected.items()):
        raise ValueError("Runtime gate source/lock/entrypoint/CUDA identity mismatch")
    for key in ("model_loaded", "gpu_execution_verified", "training_state_recovery_verified"):
        if result.get(key) is not False:
            raise ValueError(f"Model-free runtime receipt must have {key}=false")


def verify_host_unchanged(expected_source):
    """Reject source drift before emitting success (not an atomic filesystem lock)."""
    if source_manifest.source_hashes(ROOT) != expected_source:
        raise ValueError("Host copied-source manifest changed during verification; retry from reviewed checkout")


def collect_local(build):
    """Run the already built linux/amd64 image by its exact ID, never a tag.

    Docker must be installed on an authorized host. Inspect first; no network,
    registry pull, host volumes or GPU devices are requested for the gate.
    A nonzero command or invalid gate receipt fails without success evidence.
    """
    image = validate_build(build)
    inspected = json.loads(subprocess.check_output(["docker", "image", "inspect", image]))
    if len(inspected) != 1 or any(inspected[0].get(k) != v for k, v in
                                  {"Id": image, "Os": "linux", "Architecture": "amd64"}.items()):
        raise ValueError("Local image identity/platform mismatch")
    raw = subprocess.check_output([
        "docker", "run", "--rm", "--pull=never", "--network=none", "--runtime=runc",
        "--entrypoint", "bash", image,
        "/opt/part7/infrastructure/7e_sft/part7E.sh", "runtime",
    ])
    result = json.loads(raw)
    validate_gate(result, build["project_source_hashes"])
    verify_host_unchanged(build["project_source_hashes"])
    return {"schema": 1, "local_configuration_id": image, "platform": "linux/amd64",
            "runtime_gate": result}


def verify_published(build, local, reference, manifest_bytes):
    """Check the exact single-platform manifest points to the locally gated image.

    Inputs: trusted build and local-gate receipts, immutable registry reference,
    exact raw manifest bytes retrieved for that reference. Reject indexes/lists:
    their child digest must be resolved explicitly before rendering the RayJob.
    A match establishes artifact consistency only, not publication or pod proof.
    """
    image = validate_build(build)
    if (type(local.get("schema")) is not int or local["schema"] != 1
            or local.get("platform") != "linux/amd64"
            or local.get("local_configuration_id") != image):
        raise ValueError("Local runtime receipt does not identify this build")
    validate_gate(local["runtime_gate"], build["project_source_hashes"])
    platform.pinned_image(reference)
    expected = reference.rsplit("@", 1)[1]
    actual = digest(manifest_bytes)
    if actual != expected:
        raise ValueError("Raw registry manifest bytes do not match the reference digest")
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict):
        raise ValueError("Require a single-platform image manifest object")
    media_type = manifest.get("mediaType")
    if (type(manifest.get("schemaVersion")) is not int or manifest["schemaVersion"] != 2
            or not isinstance(media_type, str) or media_type not in MANIFEST_TYPES
            or "manifests" in manifest):
        raise ValueError("Require a single-platform image manifest, not an index/list")
    config_digest = descriptor_digest(manifest.get("config"), {MANIFEST_TYPES[media_type]}, "Config")
    if config_digest != image:
        raise ValueError("Published manifest configuration differs from tested local image")
    if not isinstance(manifest.get("layers"), list) or not manifest["layers"]:
        raise ValueError("Expected image layer descriptors")
    for index, layer in enumerate(manifest["layers"]):
        descriptor_digest(layer, LAYER_TYPES[media_type], f"Layer {index}")
    verify_host_unchanged(build["project_source_hashes"])
    return {"schema": 1, "local_configuration_id": image, "registry_reference": reference,
            "manifest_digest": actual, "artifact_consistency_verified": True,
            "pod_identity_verified": False, "gpu_execution_verified": False,
            "training_state_recovery_verified": False}


def main(argv=None):
    """Collect/compare evidence; emit JSON on success only, never deploy."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    local = sub.add_parser("check-local", help="Run model-free gate in existing local image")
    local.add_argument("--build", type=Path, required=True)
    published = sub.add_parser("verify-published", help="Compare exact raw manifest and local receipt")
    published.add_argument("--build", type=Path, required=True)
    published.add_argument("--local-gate", type=Path, required=True)
    published.add_argument("--image", required=True)
    published.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        build = json.loads(args.build.read_bytes())
        if args.action == "check-local":
            output = collect_local(build)
        else:
            output = verify_published(build, json.loads(args.local_gate.read_bytes()),
                                      args.image, args.manifest.read_bytes())
    except (OSError, ValueError, TypeError, KeyError, AttributeError, subprocess.CalledProcessError) as exc:
        print(f"7E image identity check failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
