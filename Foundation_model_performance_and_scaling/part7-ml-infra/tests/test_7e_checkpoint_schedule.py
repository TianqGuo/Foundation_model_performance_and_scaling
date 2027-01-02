"""CPU byte-verification regressions for explicit cross-epoch checkpoint schedules."""
from copy import deepcopy
from importlib import import_module
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from test_7e_resume_worker import payloads

checkpoint = import_module("infrastructure.7e_sft.checkpoint")
settings = import_module("infrastructure.7e_sft.config")


class CheckpointScheduleTests(unittest.TestCase):
    def identity(self, *, cross=True):
        """Construct actual identity with no model or GPU."""
        kwargs = dict(train_count=8, eval_count=4, epoch_batches=2) if cross else {}
        config = settings.SFTConfig(model_revision="a"*40, **kwargs)
        return checkpoint.identity(config, "b"*64, {"config.json": "c"*64},
                                   {"packages": {"torch": "2.9.0"}},
                                   image="cloud-host; image identity pending packaging")

    def geometry(self, *, cross=True):
        """Use a complete synthetic accepted-data geometry matching the workload."""
        return dict(schema=1, source_sha256="d"*64, native_tokens_sha256="e"*64,
                    accepted_rows=8 if cross else 16, dp_size=2, rank_batch_size=2,
                    epoch_batches=2 if cross else 4, sampler_seed=0, shuffle=True,
                    drop_last=True, num_workers=0)

    def verify_cli(self, root):
        """Run the same standalone verification entrypoint as the real transfer workflow."""
        return subprocess.run(["bash", str(checkpoint.ROOT/"infrastructure/7e_sft/part7E.sh"),
                               "checkpoint", "verify", "--checkpoint", str(root)],
                              env=dict(os.environ, PART7_PYTHON=sys.executable),
                              text=True, capture_output=True)

    def test_reject_missing_and_partial_workload_fields(self):
        """Omitting any recorded cross-epoch field must not silently default it."""
        with tempfile.TemporaryDirectory() as d:
            root = payloads(Path(d), 2)
            identity = self.identity()
            manifest = checkpoint.seal(root, identity, epoch_geometry=self.geometry())
            path = root/checkpoint.MANIFEST
            self.assertEqual(self.verify_cli(root).returncode, 0)
            for field in sorted(identity["workload"]):
                with self.subTest(field=field):
                    altered = deepcopy(manifest)
                    del altered["identity"]["workload"][field]
                    path.write_text(json.dumps(altered))
                    result = self.verify_cli(root)
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn("checkpoint workload fields", result.stderr)
            for patch in ({"epoch_batches": None}, {"unknown": 1}):
                altered = deepcopy(manifest)
                altered["identity"]["workload"].update(patch)
                path.write_text(json.dumps(altered))
                self.assertNotEqual(self.verify_cli(root).returncode, 0)

    def test_seal_and_verify_step_budget(self):
        """Both producer sealing and downloaded manifest verification reject out-of-range steps."""
        with tempfile.TemporaryDirectory() as d:
            parent = Path(d)
            identity, geometry = self.identity(), self.geometry()
            for step in (2, 4):
                root = payloads(parent/f"case{step}", step)
                manifest = checkpoint.seal(root, identity, epoch_geometry=geometry)
                self.assertEqual(checkpoint.verify(root), manifest)
                self.assertEqual(self.verify_cli(root).returncode, 0)
            invalid = payloads(parent/"too_late", 5)
            with self.assertRaisesRegex(ValueError, "exceeds declared total steps"):
                checkpoint.seal(invalid, identity, epoch_geometry=geometry)
            self.assertFalse((invalid/checkpoint.MANIFEST).exists())
            # Recreate the old false-positive manifest from a valid final payload.
            # Its recorded inventory and bytes are valid for global_step_5, only
            # the schedule is impossible. No tensor deserialization is involved.
            shutil.copytree(parent/"case4"/"global_step_4", parent/"import"/"global_step_5")
            imported = parent/"import"/"global_step_5"
            path = imported/checkpoint.MANIFEST
            edited = json.loads(path.read_text())
            edited["step"] = 5
            path.write_text(json.dumps(edited))
            result = self.verify_cli(imported)
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn("exceeds declared total steps", result.stderr)

    def test_legitimate_legacy_identity_and_bool_step(self):
        """Preserve real legacy shape and don't invent a legacy final-step cap."""
        with tempfile.TemporaryDirectory() as d:
            root = payloads(Path(d), 5)
            identity = self.identity(cross=False)
            manifest = checkpoint.seal(root, identity, epoch_geometry=self.geometry(cross=False))
            self.assertEqual(checkpoint.verify(root), manifest)
            self.assertEqual(self.verify_cli(root).returncode, 0)
            self.assertFalse(set(identity["workload"]) & checkpoint.SCHEDULE_FIELDS)
            # Field removal is still incomplete legacy evidence, not another mode.
            manifest["identity"]["workload"].pop("seed")
            (root/checkpoint.MANIFEST).write_text(json.dumps(manifest))
            self.assertNotEqual(self.verify_cli(root).returncode, 0)
            with self.assertRaisesRegex(ValueError, "Invalid native"):
                checkpoint.validate_saved_step(True, self.identity()["workload"])


if __name__ == "__main__":
    unittest.main()
