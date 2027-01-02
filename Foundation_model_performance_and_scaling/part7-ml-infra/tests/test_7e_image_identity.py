"""CPU evidence-contract tests; Docker/registry and GPU execution are mocked."""
from copy import deepcopy
from importlib import import_module
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

identity = import_module("infrastructure.7e_sft.image_identity")
IMAGE = "sha256:" + "a" * 64


def gate_fixture():
    """Construct a model-free gate fixture from the actual reviewed lock/contract."""
    root = identity.ROOT
    contract = root / "infrastructure/7e_sft/environment/source_contract.json"
    lock = root / "infrastructure/7a_verl/environment/requirements.lock"
    return dict(project_source_hashes=identity.source_manifest.source_hashes(root),
                packages=identity.runtime.CORE_VERSIONS.copy(),
                source_commit=json.loads(contract.read_text())["commit"],
                source_contract_sha256=hashlib.sha256(contract.read_bytes()).hexdigest(),
                environment_lock_sha256=hashlib.sha256(lock.read_bytes()).hexdigest(),
                native_entrypoint="verl.trainer.sft_trainer", cuda_runtime="13.0",
                model_loaded=False, gpu_execution_verified=False,
                training_state_recovery_verified=False)


class ImageIdentityTests(unittest.TestCase):
    def setUp(self):
        self.build = {"local_configuration_id": IMAGE,
                      "project_source_hashes": identity.source_manifest.source_hashes(identity.ROOT),
                      "source_hashes": {
            relative: hashlib.sha256((identity.ROOT / relative).read_bytes()).hexdigest()
            for relative in ("infrastructure/7c_kuberay/Dockerfile",
                             "infrastructure/7a_verl/environment/requirements.lock")}}
        self.gate = gate_fixture()
        self.local = {"schema": 1, "local_configuration_id": IMAGE,
                      "platform": "linux/amd64", "runtime_gate": self.gate}
        self.manifest = {"schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
                         "config": {"mediaType": "application/vnd.oci.image.config.v1+json",
                                    "digest": IMAGE, "size": 1024},
                         "layers": [{"mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                                     "digest": "sha256:" + "b" * 64, "size": 100}]}

    def verify(self, manifest=None):
        raw = json.dumps(self.manifest if manifest is None else manifest).encode()
        return identity.verify_published(self.build, self.local,
                                          "registry.example:5000/part7@" + identity.digest(raw), raw)

    def test_gate_uses_exact_id_no_pull_or_network(self):
        inspected = [{"Id": IMAGE, "Os": "linux", "Architecture": "amd64"}]
        with patch.object(identity.subprocess, "check_output",
                          side_effect=[json.dumps(inspected).encode(), json.dumps(self.gate).encode()]) as run:
            self.assertEqual(identity.collect_local(self.build), self.local)
        self.assertEqual(run.call_args_list[0].args[0], ["docker", "image", "inspect", IMAGE])
        self.assertEqual(run.call_args_list[1].args[0], [
            "docker", "run", "--rm", "--pull=never", "--network=none", "--runtime=runc",
            "--entrypoint", "bash", IMAGE, "/opt/part7/infrastructure/7e_sft/part7E.sh", "runtime"])

    def test_wrong_local_id_or_platform_prevents_run(self):
        for bad in ({"Id": "sha256:" + "e"*64, "Os": "linux", "Architecture": "amd64"},
                    {"Id": IMAGE, "Os": "linux", "Architecture": "arm64"}):
            with self.subTest(bad=bad), patch.object(identity.subprocess, "check_output",
                          return_value=json.dumps([bad]).encode()) as run:
                with self.assertRaises(ValueError):
                    identity.collect_local(self.build)
                self.assertEqual(run.call_count, 1)
        self.build["local_configuration_id"] = "stale:latest"
        with patch.object(identity.subprocess, "check_output") as run:
            with self.assertRaises(ValueError):
                identity.collect_local(self.build)
            run.assert_not_called()

    def test_stale_recipe_stops_before_docker(self):
        self.build["source_hashes"]["infrastructure/7c_kuberay/Dockerfile"] = "wrong"
        with patch.object(identity.subprocess, "check_output") as run:
            with self.assertRaises(ValueError):
                identity.collect_local(self.build)
            run.assert_not_called()
        with self.assertRaises(ValueError):
            self.verify()

    def test_stale_copied_source_rejected_before_docker_or_published_success(self):
        # Keep recipe and dependency lock unchanged, alter only a copied runner.
        runner = "infrastructure/7e_sft/run_7e.py"
        self.build["project_source_hashes"][runner] = "0" * 64
        with patch.object(identity.subprocess, "check_output") as run:
            with self.assertRaisesRegex(ValueError, "copied-source"):
                identity.collect_local(self.build)
            run.assert_not_called()
        with self.assertRaisesRegex(ValueError, "copied-source"):
            self.verify()

    def test_stale_candidate_or_legacy_receipt_rejected(self):
        for mutation in ("changed", "missing", "extra", "legacy"):
            with self.subTest(mutation=mutation):
                self.local["runtime_gate"] = deepcopy(self.gate)
                hashes = self.local["runtime_gate"]["project_source_hashes"]
                runner = "infrastructure/7e_sft/run_7e.py"
                if mutation == "changed":
                    hashes[runner] = "1" * 64
                elif mutation == "missing":
                    del hashes[runner]
                elif mutation == "extra":
                    hashes["workloads/stale.py"] = "2" * 64
                else:
                    del self.local["runtime_gate"]["project_source_hashes"]
                with self.assertRaisesRegex(ValueError, "copied-source"):
                    self.verify()
                with patch.object(identity.subprocess, "check_output", side_effect=[
                    json.dumps([{"Id": IMAGE, "Os": "linux", "Architecture": "amd64"}]).encode(),
                    json.dumps(self.local["runtime_gate"]).encode()]):
                    with self.assertRaisesRegex(ValueError, "copied-source"):
                        identity.collect_local(self.build)
        del self.build["project_source_hashes"]
        with self.assertRaisesRegex(ValueError, "copied-source"):
            identity.validate_build(self.build)

    def test_check_local_cli_rejects_concurrent_host_edit(self):
        """The old CLI passed when candidate matched the changed host, not build."""
        relative = "workloads/sft_workload.py"
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            host = directory / "host"
            host.mkdir()
            for name in identity.source_manifest.SOURCE_DIRS:
                shutil.copytree(identity.ROOT / name, host / name,
                                ignore=shutil.ignore_patterns("__pycache__"))
            original = (host / relative).read_bytes()
            changed = original + b"\n# concurrent edit\n"
            (directory / "changed.py").write_bytes(changed)
            (directory / "build.json").write_text(json.dumps(self.build))
            docker = directory / "docker"
            docker.write_text("""#!/usr/bin/env python3
import json, os, pathlib, sys
d = pathlib.Path(os.environ["PROBE_ROOT"])
if sys.argv[1:3] == ["image", "inspect"]:
    print(json.dumps([{"Id": "sha256:" + "a"*64, "Os": "linux", "Architecture": "amd64"}]))
elif sys.argv[1] == "run":
    if os.environ["EDIT_HOST"] == "1":
        (d / "host/workloads/sft_workload.py").write_bytes((d / "changed.py").read_bytes())
    print((d / "runtime.json").read_text())
else:
    sys.exit(2)
""")
            docker.chmod(0o755)
            command = [sys.executable, "-B", "-m", "infrastructure.7e_sft.image_identity",
                       "check-local", "--build", str(directory / "build.json")]
            for edit, candidate_changed in ((False, False), (True, True), (True, False)):
                with self.subTest(edit=edit, candidate_changed=candidate_changed):
                    (host / relative).write_bytes(original)
                    receipt = deepcopy(self.gate)
                    if candidate_changed:
                        receipt["project_source_hashes"][relative] = hashlib.sha256(changed).hexdigest()
                    (directory / "runtime.json").write_text(json.dumps(receipt))
                    result = subprocess.run(command, cwd=host, capture_output=True, text=True,
                        env=dict(os.environ, PATH=str(directory) + os.pathsep + os.environ["PATH"],
                                 PYTHONPATH=str(host), PROBE_ROOT=str(directory), EDIT_HOST=str(int(edit))))
                    if edit:
                        self.assertEqual(result.returncode, 1, result.stdout)
                        self.assertEqual(result.stdout, "")
                        self.assertIn("copied-source", result.stderr)
                    else:
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(json.loads(result.stdout)["runtime_gate"], receipt)

    def test_verify_published_rejects_different_build_and_runtime_snapshots(self):
        """Even if each receipt individually matches a distinct host snapshot."""
        old = self.build["project_source_hashes"]
        new = dict(old, **{"workloads/sft_workload.py": "b" * 64})
        self.local["runtime_gate"] = dict(self.gate, project_source_hashes=new)
        with patch.object(identity.source_manifest, "source_hashes", side_effect=[old, new]):
            with self.assertRaisesRegex(ValueError, "copied-source"):
                self.verify()

    def test_verify_published_rechecks_host_after_manifest_validation(self):
        """Host edits after receipt validation cannot emit a success receipt."""
        old = self.build["project_source_hashes"]
        new = dict(old, **{"workloads/sft_workload.py": "b" * 64})
        # Old code uses two snapshots before validating the registry descriptor.
        # Model a later edit when the last layer descriptor has been validated.
        state = {"source": old}
        original = identity.descriptor_digest
        def descriptor(*args, **kwargs):
            value = original(*args, **kwargs)
            if args[2].startswith("Layer"):
                state["source"] = new
            return value
        with patch.object(identity.source_manifest, "source_hashes",
                          side_effect=lambda root: state["source"]), patch.object(
                          identity, "descriptor_digest", side_effect=descriptor):
            with self.assertRaisesRegex(ValueError, "copied-source"):
                self.verify()

    def test_local_gate_failure_propagates(self):
        with patch.object(identity.subprocess, "check_output", side_effect=[
            json.dumps([{"Id": IMAGE, "Os": "linux", "Architecture": "amd64"}]).encode(),
            subprocess.CalledProcessError(1, "docker")]):
            with self.assertRaises(subprocess.CalledProcessError):
                identity.collect_local(self.build)

    def test_gate_rejects_wrong_lock_import_or_gpu_claim(self):
        for key, value in (("source_contract_sha256", "wrong"), ("source_commit", "wrong"),
                           ("environment_lock_sha256", "wrong"), ("gpu_execution_verified", True),
                           ("training_state_recovery_verified", 0), ("model_loaded", True)):
            with self.subTest(key=key):
                self.local["runtime_gate"] = dict(self.gate, **{key: value})
                with self.assertRaises(ValueError):
                    self.verify()
        self.local["runtime_gate"] = dict(self.gate, packages=dict(self.gate["packages"], torch="2.9.0+cpu"))
        with self.assertRaises(ValueError):
            self.verify()

    def test_manifest_config_id_distinct_from_manifest_digest(self):
        result = self.verify()
        self.assertNotEqual(result["local_configuration_id"], result["manifest_digest"])
        self.assertTrue(result["artifact_consistency_verified"])
        for field in ("pod_identity_verified", "gpu_execution_verified", "training_state_recovery_verified"):
            self.assertIs(result[field], False)

    def test_wrong_config_or_wrong_raw_digest_rejected(self):
        raw = json.dumps(self.manifest).encode()
        ref = "registry.example/part7@" + identity.digest(raw)
        with self.assertRaises(ValueError):
            identity.verify_published(self.build, self.local, ref, raw + b"\n")
        self.manifest["config"]["digest"] = "sha256:" + "b" * 64
        with self.assertRaises(ValueError):
            self.verify()

    def test_index_and_stale_local_receipt_rejected(self):
        with self.assertRaises(ValueError):
            self.verify({"schemaVersion": 2, "mediaType": "application/vnd.oci.image.index.v1+json",
                         "manifests": [{"digest": IMAGE}]})
        self.local["local_configuration_id"] = "sha256:" + "c" * 64
        with self.assertRaises(ValueError):
            self.verify()

    def test_docker_v2_manifest_supported(self):
        self.manifest.update(mediaType="application/vnd.docker.distribution.manifest.v2+json")
        self.manifest["config"]["mediaType"] = "application/vnd.docker.container.image.v1+json"
        self.manifest["layers"][0]["mediaType"] = "application/vnd.docker.image.rootfs.diff.tar.gzip"
        self.assertTrue(self.verify()["artifact_consistency_verified"])

    def test_oci_supported_image_layer_formats_and_int64_bounds(self):
        for media_type in ("application/vnd.oci.image.layer.v1.tar",
                           "application/vnd.oci.image.layer.v1.tar+gzip",
                           "application/vnd.oci.image.layer.v1.tar+zstd"):
            with self.subTest(media_type=media_type):
                manifest = deepcopy(self.manifest)
                manifest["config"]["size"] = 0
                manifest["layers"][0].update(mediaType=media_type, size=2**63 - 1)
                self.assertTrue(self.verify(manifest)["artifact_consistency_verified"])

    def test_every_config_and_layer_requires_valid_descriptor_fields(self):
        for field in ("config", "layers"):
            descriptor = self.manifest["config"] if field == "config" else self.manifest["layers"][0]
            bad = [None, {}, [], {"mediaType": descriptor["mediaType"], "digest": descriptor["digest"]}]
            for key, values in (("mediaType", [None, "", 1, "not-a-media-type",
                                                "application/vnd.oci.image.index.v1+json"]),
                                ("digest", [None, "not-a-digest", "sha256:" + "b"*63,
                                            "sha256:" + "B"*64, "sha512:" + "b"*128]),
                                ("size", [None, -1, True, 1.0, "100", 2**63])):
                bad.extend(dict(descriptor, **{key: value}) for value in values)
            for value in bad:
                with self.subTest(field=field, value=value):
                    manifest = deepcopy(self.manifest)
                    # Include a valid first layer to check all descriptors, not just one.
                    manifest[field] = value if field == "config" else [manifest["layers"][0], value]
                    with self.assertRaises(ValueError):
                        self.verify(manifest)

    def test_manifest_and_local_schema_require_integer_versions(self):
        for value in (2.0, "2", True):
            with self.subTest(manifest_version=value):
                with self.assertRaises(ValueError):
                    self.verify(dict(self.manifest, schemaVersion=value))
        for value in (1.0, "1", True):
            with self.subTest(local_version=value):
                self.local["schema"] = value
                with self.assertRaises(ValueError):
                    self.verify()

    def test_cli_rejects_all_independent_review_false_positives(self):
        cases = []
        for layers in ([None], [{}], [{"mediaType": self.manifest["layers"][0]["mediaType"],
                                      "digest": "not-a-digest", "size": -1}]):
            cases.append(dict(self.manifest, layers=layers))
        missing_size = deepcopy(self.manifest)
        del missing_size["config"]["size"]
        cases.append(missing_size)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "build.json").write_text(json.dumps(self.build))
            (folder / "local.json").write_text(json.dumps(self.local))
            for manifest in cases:
                with self.subTest(manifest=manifest):
                    raw = json.dumps(manifest).encode()
                    (folder / "manifest.json").write_bytes(raw)
                    command = [sys.executable, "-m", "infrastructure.7e_sft.image_identity", "verify-published",
                               "--build", str(folder / "build.json"), "--local-gate", str(folder / "local.json"),
                               "--manifest", str(folder / "manifest.json"), "--image",
                               "registry.example/part7@" + identity.digest(raw)]
                    result = subprocess.run(command, capture_output=True, text=True, cwd=identity.ROOT)
                    self.assertEqual(result.returncode, 1)
                    self.assertEqual(result.stdout, "")
                    self.assertIn("descriptor", result.stderr)

    def test_cli_success_and_failure_no_false_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder/"build.json").write_text(json.dumps(self.build))
            (folder/"local.json").write_text(json.dumps(self.local))
            raw = json.dumps(self.manifest).encode()
            (folder/"manifest.json").write_bytes(raw)
            command = [sys.executable, "-m", "infrastructure.7e_sft.image_identity", "verify-published",
                       "--build", str(folder/"build.json"), "--local-gate", str(folder/"local.json"),
                       "--manifest", str(folder/"manifest.json"), "--image",
                       "registry.example/part7@" + identity.digest(raw)]
            good = subprocess.run(command, capture_output=True, text=True, check=True, cwd=identity.ROOT)
            self.assertTrue(json.loads(good.stdout)["artifact_consistency_verified"])
            (folder/"manifest.json").write_bytes(raw + b"\n")
            bad = subprocess.run(command, capture_output=True, text=True, cwd=identity.ROOT)
            self.assertEqual(bad.returncode, 1)
            self.assertEqual(bad.stdout, "")
            self.assertIn("digest", bad.stderr)
