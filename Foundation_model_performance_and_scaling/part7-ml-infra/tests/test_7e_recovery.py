"""CPU-only native SFT rank evidence tests; no models or distributed runtime."""
from copy import deepcopy
from importlib import import_module, util
import json
import unittest

audit = import_module("infrastructure.7e_sft.recovery_audit")
MANIFEST = "a" * 64


def state(rank=0):
    """Construct inert native model, optimizer, scheduler and per-rank RNG values."""
    return dict(model={"weight": [rank, 2]},
                optimizer={"state": {0: {"step": 2, "exp_avg": [1, rank], "exp_avg_sq": [3, 4]}},
                           "param_groups": [{"params": [0], "lr": 1e-5}]},
                scheduler={"last_epoch": 2, "_last_lr": [1e-5]},
                rng={"cpu": b"cpu", "numpy": ("MT19937", [1, 2]), "random": (3, (rank, 1), None),
                     "cuda": bytes([rank, 3])})


def receipt(rank=0, expected=None, actual=None, **changes):
    """Build a receipt for the saved step with independently supplied states."""
    args = dict(rank=rank, world_size=2, step=2, manifest_sha256=MANIFEST,
                expected=state(rank) if expected is None else expected,
                actual=state(rank) if actual is None else actual)
    return audit.compare_rank_restore(**(args | changes))


class NativeRecoveryTests(unittest.TestCase):
    def test_matching_two_ranks_are_rank_state_only(self):
        """Independent rank digests survive JSON serialization; no full recovery claim."""
        records = json.loads(json.dumps([receipt(1), receipt(0)]))
        result = audit.verify_rank_receipts(records, step=2, manifest_sha256=MANIFEST)
        self.assertEqual(result["ranks"], [0, 1])
        self.assertTrue(result["rank_state_match"])
        self.assertFalse(result["training_state_recovery_verified"])
        self.assertNotEqual(records[0]["components"]["rng"]["expected"],
                            records[1]["components"]["rng"]["expected"])

    def test_each_component_corruption_is_retained_and_rejected(self):
        """Each component's mismatch stays visible; the reviewer rejects it."""
        for component, change in (
                ("model", lambda value: value["weight"].__setitem__(1, 9)),
                ("optimizer", lambda value: value["state"][0]["exp_avg"].__setitem__(1, 9)),
                ("scheduler", lambda value: value.__setitem__("last_epoch", 1)),
                ("rng", lambda value: value.__setitem__("cuda", b"changed"))):
            with self.subTest(component=component):
                saved = state()
                actual = deepcopy(saved)
                change(actual[component])
                record = receipt(expected=saved, actual=actual)
                self.assertNotEqual(record["components"][component]["expected"],
                                    record["components"][component]["actual"])
                with self.assertRaisesRegex(RuntimeError, f"Rank 0:.*{component}"):
                    audit.verify_rank_receipts([record, receipt(1)], step=2, manifest_sha256=MANIFEST)
                self.assertEqual(saved, state())

    def test_optimizer_group_drift_is_detected(self):
        """Equal moments are insufficient if optimizer configuration changed."""
        actual = state()
        actual["optimizer"]["param_groups"][0]["lr"] = 2e-5
        record = receipt(actual=actual)
        with self.assertRaisesRegex(RuntimeError, "optimizer"):
            audit.verify_rank_receipts([record, receipt(1)], step=2, manifest_sha256=MANIFEST)

    def test_missing_state_cannot_pass_through_equal_empty_payloads(self):
        """Fail closed even if both sides have byte-identical incomplete state."""
        variants = [("model", {}), ("scheduler", {}), ("optimizer", {"state": {}, "param_groups": [{}]}),
                    ("optimizer", {"state": {0: {"step": 2}}, "param_groups": [{}]}),
                    ("optimizer", {"state": {0: {"step": 2, "exp_avg": [], "exp_avg_sq": []}}, "param_groups": []}),
                    ("rng", {"cpu": b"x", "numpy": (1,), "random": (2,)})]
        for component, incomplete in variants:
            with self.subTest(component=component, incomplete=incomplete):
                bad = state()
                bad[component] = incomplete
                with self.assertRaises(ValueError):
                    receipt(expected=bad, actual=bad)
        bad = state()
        del bad["rng"]
        with self.assertRaisesRegex(ValueError, "inventory"):
            receipt(expected=bad, actual=bad)

    def test_rank_step_and_manifest_validation(self):
        """Reject misplaced, stale or ambiguous rank metadata."""
        for changes in ({"rank": True}, {"rank": 2}, {"world_size": 1}, {"world_size": 2.0},
                        {"step": 0}, {"step": True}, {"manifest_sha256": "unverified"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                receipt(**changes)
        for records in ([receipt(0)], [receipt(0), receipt(0)],
                        [receipt(0), receipt(1, step=3)],
                        [receipt(0), receipt(1, manifest_sha256="b" * 64)]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                audit.verify_rank_receipts(records, step=2, manifest_sha256=MANIFEST)

    def test_tampered_receipt_shape_and_digest_rejected(self):
        """Require all named components and actual SHA-256 digests, not truthy flags."""
        for change in (
                lambda value: value["components"].pop("rng"),
                lambda value: value["components"]["model"].update(expected="x", actual="x"),
                lambda value: value.update(schema=True)):
            record = receipt()
            change(record)
            with self.assertRaises(ValueError):
                audit.verify_rank_receipts([record, receipt(1)], step=2, manifest_sha256=MANIFEST)

    @unittest.skipUnless(util.find_spec("torch"), "requires optional CPU Torch for real tensor encoding")
    def test_real_cpu_tensor_and_numpy_state(self):
        """Exercise shared encoder on tiny BF16 weights, scalar steps and NumPy RNG."""
        import numpy as np
        import torch

        expected = state()
        expected["model"]["weight"] = torch.tensor([[1., 2.]], dtype=torch.bfloat16)
        expected["optimizer"]["state"][0].update(
            step=torch.tensor(2.), exp_avg=torch.tensor([0.1, 0.2]), exp_avg_sq=torch.tensor([0.3, 0.4]))
        expected["rng"]["cpu"] = torch.tensor([1, 2], dtype=torch.uint8)
        expected["rng"]["numpy"] = ("MT19937", np.array([1, 2], dtype=np.uint32))
        expected["rng"]["cuda"] = torch.tensor([3, 4], dtype=torch.uint8)  # inert CPU fixture
        actual = deepcopy(expected)
        encoder = audit.shared.tensor_encoder
        good = receipt(expected=expected, actual=actual, encoder=encoder)
        self.assertTrue(audit.verify_rank_receipts([good, receipt(1)], step=2,
                                                  manifest_sha256=MANIFEST)["rank_state_match"])
        actual["model"]["weight"][0, 1] = 3
        bad = receipt(expected=expected, actual=actual, encoder=encoder)
        with self.assertRaisesRegex(RuntimeError, "model"):
            audit.verify_rank_receipts([bad, receipt(1)], step=2, manifest_sha256=MANIFEST)

    def test_encoder_propagates_actual_payload_metadata(self):
        """Reuse typed full-byte hashing; a dtype/last-byte change must be detected."""
        class Array:
            def __init__(self, dtype, payload):
                self.dtype, self.payload = dtype, payload

        def encoder(value):
            return ((value.dtype, len(value.payload)), value.payload) if isinstance(value, Array) else None

        expected = state()
        expected["model"]["weight"] = Array("fp32", b"abcdef")
        for actual_array in (Array("fp16", b"abcdef"), Array("fp32", b"abcdeX")):
            actual = state()
            actual["model"]["weight"] = actual_array
            record = receipt(expected=expected, actual=actual, encoder=encoder)
            self.assertNotEqual(record["components"]["model"]["expected"],
                                record["components"]["model"]["actual"])


if __name__ == "__main__":
    unittest.main()
