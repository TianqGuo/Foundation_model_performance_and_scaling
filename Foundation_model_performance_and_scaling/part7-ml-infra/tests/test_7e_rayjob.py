"""CPU-only rendered RayJob topology, native argv and immutable identity tests."""
from importlib import import_module
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

renderer = import_module("infrastructure.7e_sft.render")
runner = import_module("infrastructure.7e_sft.run_7e")
IMAGE = "registry.example/part7@sha256:" + "a" * 64
REV = "b" * 40
ROOT = Path(__file__).resolve().parents[1]


class RayJobTests(unittest.TestCase):
    def render(self, **overrides):
        """Construct one bounded baseline by default; override only test inputs."""
        args = dict(image=IMAGE, namespace="part7", name="native-baseline",
                    pvc="part7-workspace", secret="part7-huggingface",
                    node_name="gpu-node", bundle="/workspace/prepared/sft",
                    phase="baseline", model_revision=REV, step=2)
        args.update(overrides)
        return renderer.render_job(**args)

    def test_driver_worker_and_pod_image_identity(self):
        """Ray entrypoint owns both worker GPUs, not head or child actors."""
        job = self.render(pull_secret="registry-secret")
        spec = job["spec"]
        self.assertEqual(job["kind"], "RayJob")
        self.assertEqual(job["metadata"]["labels"]["part7-milestone"], "7e")
        self.assertEqual(job["metadata"]["annotations"]["part7/image"], IMAGE)
        self.assertEqual(spec["entrypointNumGpus"], 2)
        self.assertEqual(spec["entrypointNumCpus"], 2)
        self.assertTrue(spec["shutdownAfterJobFinishes"])
        self.assertEqual(spec["backoffLimit"], 0)
        self.assertEqual(spec["activeDeadlineSeconds"], 2700)
        cluster = spec["rayClusterSpec"]
        self.assertFalse(cluster["enableInTreeAutoscaling"])
        workers = cluster["workerGroupSpecs"]
        self.assertEqual(len(workers), 1)
        self.assertEqual((workers[0]["replicas"], workers[0]["minReplicas"], workers[0]["maxReplicas"]), (1, 1, 1))
        self.assertEqual(workers[0]["rayStartParams"]["num-gpus"], "2")
        head = cluster["headGroupSpec"]
        self.assertEqual(head["rayStartParams"]["num-gpus"], "0")
        for pod, gpu in ((head, 0), (workers[0], 2)):
            template = pod["template"]
            self.assertEqual(template["metadata"]["labels"]["part7-milestone"], "7e")
            podspec = template["spec"]
            self.assertEqual(podspec["nodeSelector"], {"kubernetes.io/hostname": "gpu-node"})
            self.assertFalse(podspec["automountServiceAccountToken"])
            self.assertEqual(podspec["imagePullSecrets"], [{"name": "registry-secret"}])
            c = podspec["containers"][0]
            self.assertEqual(c["image"], IMAGE)
            env = {x["name"]: x for x in c["env"]}
            self.assertEqual(env["PART7_IMAGE"]["value"], IMAGE)
            self.assertEqual(c["resources"]["requests"].get("nvidia.com/gpu", 0), gpu)
            self.assertEqual(c["resources"]["limits"].get("nvidia.com/gpu", 0), gpu)
            if not gpu:
                self.assertEqual(env["NVIDIA_VISIBLE_DEVICES"]["value"], "void")
            self.assertIn({"name": "workspace", "mountPath": "/workspace"}, c["volumeMounts"])
        argv = shlex.split(spec["entrypoint"])
        self.assertEqual(argv[:4], ["bash", "/opt/part7/infrastructure/7e_sft/part7E.sh", "train", "--cloud"])
        self.assertEqual(argv[argv.index("--expected-image") + 1], IMAGE)
        self.assertEqual(argv[argv.index("--output") + 1], "/workspace/runs/7e/native-baseline")
        self.assertEqual(argv[argv.index("--audit-next-batch") + 1], "2")
        self.assertNotIn("--stop-after-step", argv)

    def test_phases_are_native_and_distinct(self):
        """Producer and resumed job preserve independent native output paths."""
        prod = shlex.split(self.render(phase="interrupt", name="native-producer")["spec"]["entrypoint"])
        self.assertIn("--stop-after-step", prod)
        self.assertNotIn("--audit-next-batch", prod)
        resumed = shlex.split(self.render(phase="resume", name="native-resume", model_revision=None,
            step=None, checkpoint="/workspace/runs/7e/native-producer/checkpoints/global_step_2",
            baseline="/workspace/runs/7e/native-baseline")["spec"]["entrypoint"])
        self.assertEqual(resumed[resumed.index("--baseline-output") + 1], "/workspace/runs/7e/native-baseline")
        self.assertIn("--resume-from", resumed)
        self.assertNotIn("--model-revision", resumed)
        self.assertNotIn("--audit-next-batch", resumed)

    def test_reject_invalid_controls(self):
        """Reject tags, mutable revisions, ambiguous paths and conflicting phases."""
        for kw in (
            {"image": "registry.example/part7:latest"}, {"model_revision": "main"},
            {"model_revision": None}, {"name": "bad;name"}, {"step": True},
            {"step": 0}, {"step": 32}, {"bundle": "/workspace/../other"},
            {"bundle": "/workspace//bad"}, {"bundle": "/workspace/runs"},
            {"bundle": "/workspace/runs/7e/native-baseline/input"},
            {"phase": "interrupt", "baseline": "/workspace/runs/7e/other"},
            {"phase": "resume", "step": None},
            {"phase": "resume", "step": None, "checkpoint": "/workspace/producer/global_step_2",
             "baseline": "/workspace/baseline"},
            {"phase": "resume", "step": None,
             "checkpoint": "/workspace/producer/checkpoints/global_step_2",
             "baseline": "/workspace/producer"},
            {"phase": "resume", "step": None,
             "checkpoint": "/workspace/producer/checkpoints/global_step_2",
             "baseline": "/workspace/runs/7e/native-baseline"},
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.render(**kw)

    def test_cloud_launch_image_mismatch_fails_before_bundle(self):
        """Reject a stale/foreign image before staging or runtime/model imports."""
        with patch.dict(os.environ, {"POD_UID": "pod", "NODE_NAME": "node"}), \
             patch.object(runner, "require_cloud_context", return_value=IMAGE), \
             patch.object(runner, "read_bundle", side_effect=AssertionError("must not read bundle")):
            for expected in ("registry.example/part7@sha256:" + "c"*64, "latest"):
                with self.assertRaisesRegex(ValueError, "image differs"):
                    runner.launch("/missing", "/output", source="/source", expected_image=expected)

    def test_cloud_launch_matching_binding_and_pod_requirement(self):
        """Matching reference reaches bundle validation only with prepared pod identity."""
        with patch.object(runner, "require_cloud_context", return_value=IMAGE), \
             patch.object(runner, "read_bundle", side_effect=RuntimeError("bundle gate")):
            with patch.dict(os.environ, {"POD_UID": "", "NODE_NAME": ""}):
                with self.assertRaisesRegex(ValueError, "image differs"):
                    runner.launch("/missing", "/output", source="/source", expected_image=IMAGE)
            with patch.dict(os.environ, {"POD_UID": "pod", "NODE_NAME": "node"}):
                with self.assertRaisesRegex(RuntimeError, "bundle gate"):
                    runner.launch("/missing", "/output", source="/source", expected_image=IMAGE)

    @unittest.skipUnless(os.environ.get("KUBERAY_CRD"), "set KUBERAY_CRD for pinned offline schema check")
    def test_pinned_rayjob_schema(self):
        """Check all three phases against offline KubeRay v1.4.2 OpenAPI schema."""
        import jsonschema
        import yaml
        crd = yaml.safe_load(Path(os.environ["KUBERAY_CRD"]).read_text())
        schema = next(v for v in crd["spec"]["versions"] if v["name"] == "v1")["schema"]["openAPIV3Schema"]
        for job in (self.render(), self.render(phase="interrupt", name="producer"),
                    self.render(phase="resume", name="resumed", step=None, model_revision=None,
                                checkpoint="/workspace/producer/checkpoints/global_step_2",
                                baseline="/workspace/baseline")):
            errors = list(jsonschema.Draft7Validator(schema).iter_errors(job))
            self.assertFalse(errors, [(list(e.path), e.message) for e in errors])

    def test_real_shell_renderer_and_fresh_output(self):
        """Exercise the documented CLI and prevent a second manifest overwrite."""
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/"job.json"
            cmd = ["bash", str(ROOT/"infrastructure/7e_sft/part7E.sh"), "render",
                   "--image", IMAGE, "--node-name", "gpu-node", "--name", "native-baseline",
                   "--bundle", "/workspace/prepared/sft", "--phase", "baseline",
                   "--step", "2", "--model-revision", REV, "--output", str(output)]
            env = dict(os.environ, PART7_PYTHON=sys.executable)
            subprocess.run(cmd, check=True, env=env, capture_output=True)
            before = output.read_bytes()
            self.assertEqual(json.loads(before), self.render())
            failed = subprocess.run(cmd, env=env, capture_output=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertEqual(output.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
