"""Bind the bounded native SFT epoch geometry to post-tokenization evidence.

Producer reports describe accepted data, not observed iteration or GPU state.
The pinned native trainer constructs the two-rank shuffled, drop-last loader
with DistributedSampler's default seed 0. Validate actual loader objects before
a future resume policy uses this derived geometry; never infer it from step.
"""
import hashlib
import re
import json
from pathlib import Path


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def validate_geometry(geometry, workload):
    """Check a sealed geometry against the corresponding workload identity."""
    if not isinstance(geometry, dict) or set(geometry) != {
        "schema", "source_sha256", "native_tokens_sha256", "accepted_rows",
        "dp_size", "rank_batch_size", "epoch_batches", "sampler_seed",
        "shuffle", "drop_last", "num_workers"
    }:
        raise ValueError("Missing or unsupported SFT epoch geometry")
    for key, expected in (("schema", 1), ("dp_size", 2), ("sampler_seed", 0), ("num_workers", 0)):
        if type(geometry[key]) is not int or geometry[key] != expected:
            raise ValueError("Unsupported SFT epoch geometry: " + key)
    if (geometry["shuffle"] is not True or geometry["drop_last"] is not True
            or workload.get("world_size") != 2):
        raise ValueError("Unsupported SFT sampler topology")
    batch = workload["micro_batch_size"] * workload["gradient_accumulation_steps"]
    rows = geometry["accepted_rows"]
    if (type(rows) is not int or not 0 < rows <= workload["train_count"]
            or rows % (2 * batch) or type(geometry["rank_batch_size"]) is not int
            or geometry["rank_batch_size"] != batch
            or type(geometry["epoch_batches"]) is not int
            or geometry["epoch_batches"] != rows // (2 * batch)):
        raise ValueError("SFT accepted rows and epoch geometry disagree")
    if workload.get("epoch_batches") is not None:
        target = workload["epoch_batches"]
        if type(target) is not int or target != geometry["epoch_batches"] or rows != workload["train_count"]:
            raise ValueError("Cross-epoch accepted geometry differs from declared boundary")
    if not all(_digest(geometry[key]) for key in ("source_sha256", "native_tokens_sha256")):
        raise ValueError("SFT report requires source and token identity")
    return geometry


def producer_geometry(directory, *, workload, train_sha256):
    """Derive geometry only from both matching native accepted-row reports.

    The caller uses a fresh output and invokes this after joined success.
    Source identity comes from the verified prepared split, not the report alone.
    """
    directory = Path(directory)
    if directory.is_symlink():
        raise ValueError("Dataset report directory symlink rejected")
    files = sorted(directory.glob("train_rank_*.json"))
    if [p.name for p in files] != ["train_rank_0.json", "train_rank_1.json"]:
        raise ValueError("Require exactly two native training dataset reports")
    reports = []
    for path in files:
        if path.is_symlink():
            raise ValueError("Dataset report symlink rejected")
        report = json.loads(path.read_text())
        if report.get("source_sha256") != train_sha256:
            raise ValueError("Dataset report differs from verified train split")
        rows = report.get("kept_for_native_training")
        indices = report.get("source_indices")
        if (type(rows) is not int or not isinstance(indices, list) or len(indices) != rows
                or any(type(i) is not int or i < 0 for i in indices) or len(set(indices)) != rows):
            raise ValueError("Invalid accepted-row report")
        reports.append(report)
    if reports[0] != reports[1]:
        raise ValueError("Native ranks disagree on accepted data")
    report = reports[0]
    batch = workload["micro_batch_size"] * workload["gradient_accumulation_steps"]
    return validate_geometry(dict(schema=1, source_sha256=train_sha256,
        native_tokens_sha256=report.get("native_tokens_sha256"),
        accepted_rows=report["kept_for_native_training"], dp_size=2,
        rank_batch_size=batch, epoch_batches=report["kept_for_native_training"] // (2 * batch),
        sampler_seed=0, shuffle=True, drop_last=True, num_workers=0), workload)


def validate_current_loader(loader, *, rank, geometry, workload):
    """Check actual pristine native loader/dataset and sampler without iterating.

    A prepared row count or equal loader length alone is insufficient. Require
    exact supported classes and tokenized identity; no eager state_dict calls.
    """
    from torch.utils.data import DistributedSampler
    from torchdata.stateful_dataloader.sampler import BatchSampler
    from torchdata.stateful_dataloader import StatefulDataLoader
    from workloads.sft_workload import RawSFTDataset
    validate_geometry(geometry, workload)
    if (type(rank) is not int or rank not in (0, 1)
            or type(loader) is not StatefulDataLoader
            or type(loader.dataset) is not RawSFTDataset
            or loader._iterator is not None or loader.next_iter_state is not None
            or loader._initial_iter_for_state_dict):
        raise ValueError("Require pristine supported native loader")
    dataset, sampler, batch_sampler = loader.dataset, loader.sampler, loader.batch_sampler
    if (type(sampler) is not DistributedSampler or type(batch_sampler) is not BatchSampler
            or sampler.dataset is not dataset or batch_sampler.sampler is not sampler
            or sampler.rank != rank or sampler.num_replicas != 2 or sampler.seed != 0
            or sampler.shuffle is not True or sampler.drop_last is not True
            or sampler.epoch != 0 or batch_sampler.drop_last is not True
            or loader.drop_last is not True or loader.num_workers != 0
            or batch_sampler.batch_size != geometry["rank_batch_size"]
            or loader.batch_size != geometry["rank_batch_size"]
            or len(dataset) != geometry["accepted_rows"]
            or len(sampler) != geometry["accepted_rows"] // 2
            or len(loader) != geometry["epoch_batches"]):
        raise ValueError("Current native loader geometry differs")
    report = dataset.report
    actual_digest = hashlib.sha256(json.dumps(dataset.examples, sort_keys=True).encode()).hexdigest()
    if actual_digest != geometry["native_tokens_sha256"]:
        raise ValueError("Current native dataset tokens differ")
    if any(report.get(key) != geometry[field] for key, field in (
        ("source_sha256", "source_sha256"),
        ("native_tokens_sha256", "native_tokens_sha256"),
        ("kept_for_native_training", "accepted_rows")
    )):
        raise ValueError("Current native dataset identity differs")
    return geometry["epoch_batches"]
