"""CPU-safe evidence contract for native 7E per-rank state restoration.

Reuse 7B's typed state fingerprints; do not deserialize checkpoint data, install
trainer hooks, load a model, or start distributed work here. The future cloud
caller must capture the saved and live states in the native sharded context
immediately after load, before training or evaluation advances RNG/state.
"""
from importlib import import_module
import re

shared = import_module("infrastructure.7b_ray.recovery_audit")
COMPONENTS = ("model", "optimizer", "scheduler", "rng")
RNG_KEYS = {"cpu", "numpy", "random", "cuda"}
ADAM_KEYS = {"step", "exp_avg", "exp_avg_sq"}


def _validate_identity(rank, world_size, step, manifest_sha256):
    """Check the bounded two-rank topology, positive saved step and manifest hash."""
    if type(world_size) is not int or world_size != 2 or type(rank) is not int or rank not in (0, 1):
        raise ValueError("Native SFT recovery requires rank 0 or 1 of two ranks")
    if type(step) is not int or step <= 0:
        raise ValueError("Expected a positive checkpoint step")
    if not isinstance(manifest_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", manifest_sha256):
        raise ValueError("Expected the verified checkpoint manifest SHA-256")


def validate_component(name, state):
    """Require the expected native component shape before a full typed hash.

    Does not prove numerical validity or sharding. This single-component API
    lets a load-boundary audit release each checkpoint shard before the next.
    """
    if name in ("model", "scheduler"):
        if not isinstance(state, dict) or not state:
            raise ValueError(f"Missing nonempty {name} state")
    elif name == "optimizer":
        if not isinstance(state, dict) or not isinstance(state.get("state"), dict) or not state["state"]:
            raise ValueError("Missing populated Adam state")
        if not isinstance(state.get("param_groups"), list) or not state["param_groups"]:
            raise ValueError("Missing Adam parameter groups")
        if any(not isinstance(entry, dict) or not ADAM_KEYS <= entry.keys()
               or any(entry[key] is None for key in ADAM_KEYS)
               for entry in state["state"].values()):
            raise ValueError("Missing Adam moments/steps")
    elif name == "rng":
        if not isinstance(state, dict) or not RNG_KEYS <= state.keys() or any(state[key] is None for key in RNG_KEYS):
            raise ValueError("Missing native CPU/NumPy/Python/CUDA RNG state")
    else:
        raise ValueError("Unknown native SFT recovery component")


def component_digest(name, state, encoder=None):
    """Validate and hash one entire component without copying the other shards."""
    validate_component(name, state)
    return shared.fingerprint(state, encoder)


def _validate_components(state):
    """Reject an incomplete inventory and each invalid component before hashing."""
    if not isinstance(state, dict) or set(state) != set(COMPONENTS):
        raise ValueError("Native SFT recovery component inventory differs")
    for name, component in state.items():
        validate_component(name, component)


def compare_rank_restore(*, rank, world_size, step, manifest_sha256,
                         expected, actual, encoder=None):
    """Return JSON-ready per-component fingerprints for one native SFT rank.

    Expected and actual are the saved and captured live state dicts, with exactly
    model/optimizer/scheduler/rng. The manifest digest binds the comparison to a
    particular verified checkpoint (not merely a step number). Supply the shared
    7B tensor_encoder for native Torch/NumPy/DTensor inputs; CPU tests may use
    inert state. Mismatches stay in the receipt for persistence before rejection.
    This function neither changes any state nor claims training recovery.
    """
    _validate_identity(rank, world_size, step, manifest_sha256)
    _validate_components(expected)
    _validate_components(actual)
    return dict(schema=1, rank=rank, world_size=world_size, step=step,
                manifest_sha256=manifest_sha256,
                components=shared.compare_states(
                    {name: expected[name] for name in COMPONENTS},
                    {name: actual[name] for name in COMPONENTS}, encoder))


def validate_rank_receipt(receipt, *, step, manifest_sha256):
    """Validate one receipt's schema, checkpoint identity and digest inventory."""
    if not isinstance(receipt, dict) or type(receipt.get("schema")) is not int or receipt["schema"] != 1:
        raise ValueError("Invalid rank restoration receipt schema")
    rank = receipt.get("rank")
    _validate_identity(rank, receipt.get("world_size"), receipt.get("step"), receipt.get("manifest_sha256"))
    if receipt["step"] != step or receipt["manifest_sha256"] != manifest_sha256:
        raise ValueError("Rank restoration receipt belongs to a different checkpoint")
    parts = receipt.get("components")
    if not isinstance(parts, dict) or set(parts) != set(COMPONENTS):
        raise ValueError("Rank restoration component inventory differs")
    for pair in parts.values():
        if not isinstance(pair, dict) or set(pair) != {"expected", "actual"} or any(
                not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in pair.values()):
            raise ValueError("Malformed rank restoration fingerprint")
    return rank, parts


def verify_rank_receipts(receipts, *, step, manifest_sha256):
    """Require exactly two same-checkpoint receipts with four matching digests.

    Inputs: two JSON-ready receipts returned by compare_rank_restore. Return an
    explicit rank-state-only result; malformed/missing/duplicate/stale evidence
    or mismatched state raises ValueError/RuntimeError. The caller must establish
    trustworthy capture, persist receipts, and separately audit trainer step,
    data-loader position, next batch, and continued updates on real GPU ranks.
    """
    _validate_identity(0, 2, step, manifest_sha256)
    if len(receipts) != 2:
        raise ValueError("Require exactly two rank restoration receipts")
    ranks = set()
    for receipt in receipts:
        rank, parts = validate_rank_receipt(receipt, step=step, manifest_sha256=manifest_sha256)
        if rank in ranks:
            raise ValueError("Duplicate rank restoration receipt")
        ranks.add(rank)
        try:
            shared.require_matches(parts)
        except RuntimeError as error:
            raise RuntimeError(f"Rank {rank}: {error}") from error
    return dict(step=step, manifest_sha256=manifest_sha256, ranks=sorted(ranks),
                rank_state_match=True, training_state_recovery_verified=False)
