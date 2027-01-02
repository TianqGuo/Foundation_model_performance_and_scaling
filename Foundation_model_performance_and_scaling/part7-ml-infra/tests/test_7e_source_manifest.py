"""Test actual source-tree membership/bytes and the stdlib manifest CLI."""
from importlib import import_module
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

manifest = import_module("infrastructure.7e_sft.source_manifest")


class SourceManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for directory in manifest.SOURCE_DIRS:
            (self.root / directory).mkdir()
        (self.root / "infrastructure/runner.py").write_text("print(1)\n")
        (self.root / "workloads/adapter.py").write_text("x = 2\n")

    def test_deterministic_bytes_not_location_or_mtime(self):
        expected = manifest.source_hashes(self.root)
        other = self.root / "copy"
        for directory in manifest.SOURCE_DIRS:
            shutil.copytree(self.root / directory, other / directory)
        os.utime(other / "workloads/adapter.py", (1, 1))
        self.assertEqual(manifest.source_hashes(other), expected)
        cli = subprocess.run([sys.executable, str(Path(manifest.__file__)),
                              "--root", str(other)], capture_output=True, check=True)
        self.assertEqual(json.loads(cli.stdout), expected)

    def test_modified_added_removed_source_is_detected(self):
        expected = manifest.source_hashes(self.root)
        path = self.root / "infrastructure/runner.py"
        path.write_text("print(2)\n")
        self.assertNotEqual(manifest.source_hashes(self.root), expected)
        path.write_text("print(1)\n")
        extra = self.root / "workloads/extra.yaml"
        extra.write_text("x: true\n")
        self.assertNotEqual(manifest.source_hashes(self.root), expected)
        extra.unlink()
        path.unlink()
        with self.assertRaisesRegex(ValueError, "Empty"):
            manifest.source_hashes(self.root)

    def test_cache_exclusion_and_non_source_paths_fail_closed(self):
        expected = manifest.source_hashes(self.root)
        cache = self.root / "workloads/__pycache__"
        cache.mkdir()
        (cache / "adapter.cpython-312.pyc").write_bytes(b"cache")
        self.assertEqual(manifest.source_hashes(self.root), expected)
        for name in (".env", "private.pem", "private.key", "loose.pyc", "data"):
            with self.subTest(name=name):
                path = self.root / "workloads" / name
                path.write_text("dummy")
                with self.assertRaisesRegex(ValueError, "private/artifact"):
                    manifest.source_hashes(self.root)
                path.unlink()

    def test_links_and_special_files_rejected(self):
        link = self.root / "workloads/link.py"
        link.symlink_to(self.root / "infrastructure/runner.py")
        with self.assertRaisesRegex(ValueError, "Symlink"):
            manifest.source_hashes(self.root)
        link.unlink()
        os.mkfifo(link)
        with self.assertRaisesRegex(ValueError, "Non-regular"):
            manifest.source_hashes(self.root)
        link.unlink()
        shutil.rmtree(self.root / "workloads")
        (self.root / "workloads").symlink_to(self.root / "infrastructure", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "source directory"):
            manifest.source_hashes(self.root)

    def test_build_script_records_prebuild_manifest_and_rejects_change(self):
        # Run the real wrapper with an inert fake Docker binary. No build/network.
        for directory in manifest.SOURCE_DIRS:
            shutil.rmtree(self.root / directory)
            shutil.copytree(manifest.ROOT / directory, self.root / directory,
                            ignore=shutil.ignore_patterns("__pycache__"))
        fakebin = self.root / "bin"
        fakebin.mkdir()
        docker = fakebin / "docker"
        docker.write_text("""#!/usr/bin/env bash
set -eu
case "$1" in
  info|pull) exit 0 ;;
  image)
    case "$4" in
      *RepoDigests*) printf 'registry.example/base@sha256:%064d\\n' 1 ;;
      *) printf 'sha256:%064d\\n' 2 ;;
    esac ;;
  build)
    if [[ "${MUTATE_SOURCE:-}" == 1 ]]; then
      echo '# changed during build' >> "$MOCK_SOURCE/infrastructure/7e_sft/run_7e.py"
    fi ;;
  *) exit 2 ;;
esac
""")
        docker.chmod(0o755)
        env = dict(os.environ, PATH=str(fakebin) + os.pathsep + os.environ["PATH"],
                   MOCK_SOURCE=str(self.root), PYTHONDONTWRITEBYTECODE="1")
        # The 7C wrapper validates digest syntax via its existing helper.
        command = ["bash", str(self.root / "infrastructure/7c_kuberay/build_image.sh"),
                   "--cloud", "base:tag", "part7:test"]
        original = manifest.source_hashes(self.root)
        for mutate in (False, True):
            output = self.root / ("changed" if mutate else "original")
            result = subprocess.run(command, capture_output=True, text=True,
                                    env=dict(env, PART7_BUILD_OUTPUT=str(output),
                                             MUTATE_SOURCE=str(int(mutate))))
            receipt = output / "image_build.json"
            if mutate:
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("changed during build", result.stderr)
                self.assertFalse(receipt.exists())
            else:
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(receipt.read_text())["project_source_hashes"], original)
