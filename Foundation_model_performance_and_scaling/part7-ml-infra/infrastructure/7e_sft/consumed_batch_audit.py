"""Passive evidence at the pinned native SFT train_batch call boundary.

This is an opt-in hook and receipt comparison contract.
It does not open/peek/rewind an iterator, replace fit(), or claim GPU recovery.
Only hashes of actual token, position and loss-mask data are retained.
"""
from functools import wraps
from importlib import import_module
import re

contract = import_module("infrastructure.7e_sft.recovery_audit")
REQUIRED_FIELDS = {"input_ids", "position_ids", "loss_mask"}
OPTIONAL_FIELDS = {"attention_mask"}


def _identity(rank, saved_step, workload_sha256, mode, manifest_sha256):
    """Validate the rank and caller-bound workload/checkpoint identities."""
    contract._validate_identity(rank, 2, saved_step, workload_sha256)
    if mode not in ("baseline", "resume"):
        raise ValueError("Expected baseline or resume batch audit")
    if mode == "resume":
        contract._validate_identity(rank, 2, saved_step, manifest_sha256)
    elif manifest_sha256 is not None:
        raise ValueError("Baseline cannot claim a resumed checkpoint manifest")


def batch_fingerprints(data):
    """Hash the actual SFT sequence tensors, preserving sample/offset order.

    Dense and contiguous jagged tensors use distinct representations. For
    jagged tensors, hash each logical sequence, not a symbolic ragged shape or
    unused storage. Do not hash wrapper identity, inspect raw samples, or
    change the input TensorDict. CPU copying may synchronize a GPU tensor.
    """
    import torch

    fields = REQUIRED_FIELDS | (OPTIONAL_FIELDS & set(data.keys()))
    if not REQUIRED_FIELDS <= set(data.keys()):
        raise ValueError("Missing native SFT batch tensor fields")
    result, lengths = {}, None
    for name in sorted(fields):
        value = data[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Expected tensor batch field: {name}")
        if value.is_nested:
            if value.layout != torch.jagged or not value.is_contiguous():
                raise ValueError("Expected contiguous jagged native SFT batch")
            rows = tuple(value.unbind())
            representation = "jagged"
        else:
            if value.ndim != 2:
                raise ValueError("Expected rank-two dense SFT batch")
            rows = tuple(value.unbind(0))
            representation = "dense"
        if not rows or any(row.ndim != 1 or row.numel() == 0 for row in rows):
            raise ValueError("Expected nonempty native token sequences")
        field_lengths = tuple(row.numel() for row in rows)
        if lengths is None:
            lengths = field_lengths
        elif field_lengths != lengths:
            raise ValueError("Native token, position and mask lengths differ")
        result[name] = contract.shared.fingerprint(
            (representation, field_lengths, rows), contract.shared.tensor_encoder
        )
    return result


def install_consumed_batch_hook(trainer_class, *, rank, saved_step, workload_sha256,
                                mode, manifest_sha256=None, persist, capture_rng=None):
    """Observe one successful native training call at saved_step + 1.

    Wrap the actual client's train_batch for the duration of native fit().
    The pinned fit increments global_step before each training call; the
    counter starts at trainer.resume_global_step. Capture hashes before the
    call can mutate data and persist only after that call returns. No loader, sampler, model or optimizer access. Optional RNG state capture
    must be read-only (no random draws). Restore
    the original method on every exit. Process supervision is required if a
    local capture/persistence failure interrupts distributed training.
    """
    _identity(rank, saved_step, workload_sha256, mode, manifest_sha256)
    target = saved_step + 1
    original_fit = trainer_class.fit
    if getattr(original_fit, "_part7e_consumed_batch_audit", False):
        raise ValueError("Native SFT batch audit already installed")

    @wraps(original_fit)
    def audited_fit(self):
        expected_start = saved_step if mode == "resume" else 0
        if (type(self.rank) is not int or self.rank != rank
                or type(self.resume_global_step) is not int
                or self.resume_global_step != expected_start
                or self.total_training_steps < target):
            raise ValueError("Native SFT batch audit starting identity differs")
        client = self.training_client
        original_batch = client.train_batch
        had_override = "train_batch" in vars(client)
        old_override = vars(client).get("train_batch")
        current_step, captured = expected_start, False

        @wraps(original_batch)
        def observed_batch(data):
            nonlocal current_step, captured
            current_step += 1
            if current_step != target:
                return original_batch(data=data)
            rng = capture_rng() if capture_rng is not None else None
            evidence = batch_fingerprints(data)
            output = original_batch(data=data)
            receipt = dict(schema=1, rank=rank, world_size=2,
                         saved_step=saved_step, training_step=target,
                         mode=mode, manifest_sha256=manifest_sha256,
                         workload_sha256=workload_sha256,
                         fields=evidence, outcome="consumed")
            if rng is not None:
                receipt["pre_batch_rng"] = rng
            persist(receipt)
            captured = True
            return output

        client.train_batch = observed_batch
        try:
            output = original_fit(self)
            if not captured:
                raise RuntimeError("Native fit did not reach the audited training batch")
            return output
        finally:
            if had_override:
                client.train_batch = old_override
            else:
                del client.train_batch

    audited_fit._part7e_consumed_batch_audit = True
    trainer_class.fit = audited_fit


def validate_receipts(receipts, *, mode, manifest, saved_step, workload_sha256):
    """Validate exact per-rank receipt identities and return field digests."""
    if len(receipts) != 2:
        raise ValueError("Require two distinct consumed-batch receipts")
    ranked = {}
    for receipt in receipts:
        rank = receipt.get("rank")
        _identity(rank, saved_step, workload_sha256, mode, manifest)
        if (type(receipt.get("schema")) is not int or receipt["schema"] != 1
                or type(receipt.get("world_size")) is not int or receipt["world_size"] != 2
                or type(receipt.get("saved_step")) is not int or receipt["saved_step"] != saved_step
                or type(receipt.get("training_step")) is not int or receipt["training_step"] != saved_step + 1
                or receipt.get("workload_sha256") != workload_sha256
                or receipt.get("manifest_sha256") != manifest
                or receipt.get("mode") != mode or receipt.get("outcome") != "consumed"
                or rank in ranked):
            raise ValueError("Invalid or duplicate native batch receipt identity")
        fields = receipt.get("fields")
        if (not isinstance(fields, dict) or not REQUIRED_FIELDS <= fields.keys()
                or not fields.keys() <= REQUIRED_FIELDS | OPTIONAL_FIELDS
                or any(not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v)
                       for v in fields.values())):
            raise ValueError("Invalid native batch field fingerprint inventory")
        ranked[rank] = fields
    return ranked


def compare_consumed_batches(baseline, resumed, *, saved_step, workload_sha256,
                             manifest_sha256):
    """Validate two ranks per run and compare actual batch field fingerprints.

    A caller must bind workload_sha256 to verified model/data/seed/batch and
    native configuration provenance, and bind resume to the sealed manifest.
    Missing, stale, swapped topology, or differing fields fail closed. A match
    establishes next-batch equivalence only, not model updates/full recovery.
    """
    before = validate_receipts(baseline, mode="baseline", manifest=None, saved_step=saved_step, workload_sha256=workload_sha256)
    after = validate_receipts(resumed, mode="resume", manifest=manifest_sha256, saved_step=saved_step, workload_sha256=workload_sha256)
    if before != after:
        raise RuntimeError("Actual native consumed batch differs from baseline")
    return dict(next_batch_match=True, training_step=saved_step + 1, ranks=[0, 1],
                training_state_recovery_verified=False)
