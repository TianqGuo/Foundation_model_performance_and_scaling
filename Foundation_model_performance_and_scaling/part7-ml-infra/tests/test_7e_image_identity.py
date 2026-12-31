"""CPU evidence-contract tests; Docker/registry and GPU execution are mocked."""
from importlib import import_module
import hashlib
import json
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
    return dict(packages=identity.runtime.CORE_VERSIONS.copy(),
                source_commit=json.loads(contract.read_text())["commit"],
                source_contract_sha256=hashlib.sha256(contract.read_bytes()).hexdigest(),
                environment_lock_sha256=hashlib.sha256(lock.read_bytes()).hexdigest(),
                native_entrypoint="verl.trainer.sft_trainer", cuda_runtime="13.0",
                model_loaded=False, gpu_execution_verified=False,
                training_state_recovery_verified=False)


class ImageIdentityTests(unittest.TestCase):
    def setUp(self):
        self.build = {"local_configuration_id": IMAGE, "source_hashes": {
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
        self.assertTrue(self.verify()["artifact_consistency_verified"])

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
