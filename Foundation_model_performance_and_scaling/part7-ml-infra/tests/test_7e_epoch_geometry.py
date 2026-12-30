"""CPU checks for accepted-data geometry, sealed provenance and live loader."""
from copy import deepcopy
import hashlib
from importlib import import_module, util
import json
from pathlib import Path
import tempfile
import unittest

from test_7e_resume_worker import fixture, payloads

checkpoint = import_module("infrastructure.7e_sft.checkpoint")
geometry = import_module("infrastructure.7e_sft.epoch_geometry")
RawSFTDataset = import_module("workloads.sft_workload").RawSFTDataset


class Tokenizer:
    eos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        return [1] * (100 if text == "too long" else int(text))


class EpochGeometryTests(unittest.TestCase):
    def setup_data(self, root):
        cfg, _, _, _, provenance, legacy = fixture(root,legacy=True)
        file = root / "train.jsonl"
        rows = [dict(source_index=i, prompt="1",
                     response="too long" if i == 17 else str(i % 3 + 1)) for i in range(19)]
        file.write_text("".join(json.dumps(x)+"\n" for x in rows))
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        options = dict(pad_mode="no_padding", truncation="error", max_length=8,
                       train_batch_size=4, part7=dict(file_hashes={str(file):digest}))
        dataset = RawSFTDataset(str(file), Tokenizer(), options)
        self.assertEqual(len(dataset), 16)  # 19 raw, one excluded, two trimmed
        reports = root / "reports"; reports.mkdir()
        for rank in (0, 1):
            (reports/f"train_rank_{rank}.json").write_text(json.dumps(dataset.report))
        return provenance, legacy, digest, dataset, reports

    def test_seal_actual_accepted_geometry(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            provenance, legacy, digest, dataset, reports = self.setup_data(root)
            actual = geometry.producer_geometry(reports, workload=provenance["workload"], train_sha256=digest)
            self.assertEqual((actual["accepted_rows"], actual["epoch_batches"], actual["rank_batch_size"]), (16, 4, 2))
            self.assertEqual(actual["native_tokens_sha256"], dataset.report["native_tokens_sha256"])
            saved = payloads(root/"new", 2)
            checkpoint.seal(saved, provenance, epoch_geometry=actual)
            self.assertEqual(checkpoint.verify(saved)["epoch_geometry"], actual)
            self.assertNotIn("epoch_geometry", checkpoint.verify(legacy))
            manifest = saved / checkpoint.MANIFEST
            value = json.loads(manifest.read_text())
            value["epoch_geometry"]["epoch_batches"] = 9
            manifest.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "geometry disagree"):
                checkpoint.verify(saved)

    def test_report_mismatch_and_missing_rank(self):
        with tempfile.TemporaryDirectory() as d:
            provenance, _, digest, dataset, reports = self.setup_data(Path(d))
            path = reports/"train_rank_1.json"
            kwargs = dict(workload=provenance["workload"], train_sha256=digest)
            for change in ({"native_tokens_sha256":"0"*64}, {"kept_for_native_training":True},
                           {"source_sha256":"0"*64}, {"source_indices":[0]*16}):
                path.write_text(json.dumps(dict(dataset.report, **change)))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    geometry.producer_geometry(reports, **kwargs)
            path.unlink()
            with self.assertRaisesRegex(ValueError, "exactly two"):
                geometry.producer_geometry(reports, **kwargs)

    @unittest.skipUnless(util.find_spec("torch") and util.find_spec("torchdata"), "requires CPU loader")
    def test_live_loader_checks_without_iterator(self):
        from torch.utils.data import DistributedSampler
        from torchdata.stateful_dataloader import StatefulDataLoader
        with tempfile.TemporaryDirectory() as d:
            provenance, _, digest, dataset, reports = self.setup_data(Path(d))
            actual = geometry.producer_geometry(reports, workload=provenance["workload"], train_sha256=digest)
            kwargs = dict(geometry=actual, workload=provenance["workload"])
            def loader(rank, *, seed=0, workers=0, drop_last=True, data=dataset):
                sampler = DistributedSampler(data, num_replicas=2, rank=rank, shuffle=True,
                                             seed=seed, drop_last=drop_last)
                return StatefulDataLoader(data, sampler=sampler, batch_size=2,
                                          num_workers=workers, drop_last=drop_last)
            for rank in (0, 1):
                item = loader(rank)
                self.assertEqual(geometry.validate_current_loader(item, rank=rank, **kwargs), 4)
                self.assertIsNone(item._iterator)
                self.assertIsNone(item.next_iter_state)
                self.assertFalse(item._initial_iter_for_state_dict)
            for item in (loader(1), loader(0, seed=7), loader(0, workers=1), loader(0, drop_last=False),
                         loader(0, data=list(range(16)))):
                with self.assertRaises(ValueError):
                    geometry.validate_current_loader(item, rank=0, **kwargs)
                self.assertIsNone(item._iterator)
            modified = deepcopy(dataset)
            modified.examples[0]["input_ids"][0] = 99
            with self.assertRaisesRegex(ValueError, "tokens differ"):
                geometry.validate_current_loader(loader(0, data=modified), rank=0, **kwargs)


if __name__ == "__main__":
    unittest.main()
