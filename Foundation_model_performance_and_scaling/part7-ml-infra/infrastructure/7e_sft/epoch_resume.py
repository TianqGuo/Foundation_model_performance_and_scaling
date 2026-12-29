"""Bounded epoch-resume policy for the pinned, stateless 7E CPU loader.

Do not infer a completed epoch from the global step alone. The caller must
first verify the producer's workload, saved/current epoch lengths, per-rank
batch size and complete checkpoint manifest. The separate epoch handler wires the policy into native resume; this module
does not restore model state or attest GPU recovery.
"""
from collections.abc import Mapping


def recovery_position(state, *, saved_step, saved_epoch_batches, current_epoch_batches,
                      rank_batch_size):
    """Return 'restore-cursor' or 'fresh-next-epoch' for a verified rank state.

    Only the pinned torchdata 0.11 single-process (num_workers=0), stateless map-style
    DistributedSampler/BatchSampler format is supported. Reject incomplete or
    inconsistent progress rather than silently replaying or dropping samples.
    The epoch length and batch size must come from verified same-workload
    producer/current configuration, not guessed from a step or file name.
    """
    values = (saved_step, saved_epoch_batches, current_epoch_batches, rank_batch_size)
    if any(type(value) is not int or value <= 0 for value in values):
        raise ValueError("Positive integer resume step, epoch lengths and batch size required")
    if saved_epoch_batches != current_epoch_batches:
        raise ValueError("Changed epoch length: exact resume unsupported")
    keys = {"_index_sampler_state", "_sampler_iter_state", "_sampler_iter_yielded",
            "_num_yielded", "_IterableDataset_len_called", "_shared_seed",
            "fetcher_state", "dataset_state", "_iterator_finished"}
    if not isinstance(state, Mapping) or set(state) != keys:
        raise ValueError("Unsupported or missing single-process loader state")
    for key in ("_index_sampler_state", "_IterableDataset_len_called", "_shared_seed",
                "fetcher_state", "dataset_state"):
        if state[key] is not None:
            raise ValueError("Stateful dataset/sampler recovery is outside this policy")
    expected = saved_step % saved_epoch_batches or saved_epoch_batches
    sampler = state["_sampler_iter_state"]
    if (not isinstance(sampler, Mapping) or set(sampler) != {"samples_yielded"}
            or type(sampler["samples_yielded"]) is not int
            or sampler["samples_yielded"] != expected * rank_batch_size
            or any(type(state[key]) is not int or state[key] != expected
                   for key in ("_sampler_iter_yielded", "_num_yielded"))
            or type(state["_iterator_finished"]) is not bool
            or (state["_iterator_finished"] and expected != saved_epoch_batches)):
        raise ValueError("Saved loader progress disagrees with checkpoint step")
    return "fresh-next-epoch" if expected == saved_epoch_batches else "restore-cursor"


def plan_resume(states, **identity):
    """Require two consistent rank-local positions before choosing one policy.

    A missing rank file or mixed iterator offsets is not exact recovery.
    The caller provides only already byte/provenance-verified state.
    """
    if (not isinstance(states, Mapping) or set(states) != {0, 1}
            or any(type(rank) is not int for rank in states)):
        raise ValueError("Both verified rank loader states required")
    decisions = [recovery_position(states[rank], **identity) for rank in (0, 1)]
    if decisions[0] != decisions[1]:
        raise ValueError("Ranks disagree on epoch resume decision")
    return decisions[0]


def apply_verified_position(loader, state, *, decision, **identity):
    """Apply a previously checked rank decision to a pristine native loader.

    For an exhausted state, leave the loader fresh; native fit sets the next
    sampler epoch. Do not call state_dict/iter/next or mutate a queued state.
    Used by the native resume-only epoch handler; GPU behavior remains unverified.
    """
    if (loader._iterator is not None or loader.next_iter_state is not None
            or loader._initial_iter_for_state_dict):
        raise ValueError("Require pristine native loader before resume policy")
    if (loader.num_workers != 0 or len(loader) != identity["current_epoch_batches"]
            or loader.batch_size != identity["rank_batch_size"]):
        raise ValueError("Current loader configuration differs")
    if decision != recovery_position(state, **identity):
        raise ValueError("Rank does not match verified resume decision")
    if decision == "restore-cursor":
        loader.load_state_dict(state)
