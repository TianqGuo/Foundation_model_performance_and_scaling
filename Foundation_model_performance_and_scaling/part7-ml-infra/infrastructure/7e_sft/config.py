"""CPU-only settings for the bounded native verl/FSDP2 SFT experiment."""
from dataclasses import asdict, dataclass
from importlib import import_module
import math
import re


VERL_COMMIT = import_module("infrastructure.7a_verl.run_7a").VERL_COMMIT


@dataclass(frozen=True)
class SFTConfig:
    """Hold model, workload and topology inputs; no imports or model execution.

    Defaults propose a four-step two-rank experiment. A full model revision is
    mandatory for future cloud execution, but may remain unresolved in previews.
    """
    model_repo: str = "Qwen/Qwen2.5-Math-1.5B"
    model_revision: str | None = None
    train_count: int = 128
    eval_count: int = 16
    seed: int = 12345
    world_size: int = 2
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 2
    max_sequence_length: int = 2048
    total_steps: int = 4
    checkpoint_step: int = 2
    learning_rate: float = 1e-5
    # Opt-in: known exact accepted epoch length for a two-epoch boundary smoke.
    epoch_batches: int | None = None

    def validate(self, *, cloud=False):
        """Return self after strict bounds/identity checks; reject unsupported topology.

        cloud=True also rejects unresolved model revisions. This validates only
        configuration, never dependency compatibility, memory or GPU availability.
        """
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", self.model_repo):
            raise ValueError("Use a Hugging Face owner/repository")
        if self.model_revision is not None and not re.fullmatch(r"[0-9a-f]{40}", self.model_revision):
            raise ValueError("Model revision must be a full immutable commit")
        if cloud and self.model_revision is None:
            raise ValueError("Resolve and pin the model revision before cloud execution")
        for name, lower, upper in (("train_count", 1, 4096), ("eval_count", 1, 512),
                ("seed", 0, 2**32-1), ("micro_batch_size", 1, 8),
                ("gradient_accumulation_steps", 1, 16), ("max_sequence_length", 128, 8192),
                ("total_steps", 2, 32), ("checkpoint_step", 1, 31)):
            value = getattr(self, name)
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"{name} must be an integer in [{lower},{upper}]")
        if type(self.world_size) is not int or self.world_size != 2:
            raise ValueError("Initial acceptance requires exactly two training ranks")
        if self.checkpoint_step >= self.total_steps:
            raise ValueError("Checkpoint step must precede the final step")
        if isinstance(self.learning_rate, bool) or not isinstance(self.learning_rate, (int, float)) or not math.isfinite(self.learning_rate) or not 0 < self.learning_rate <= 1e-3:
            raise ValueError("Learning rate must be finite and in (0,1e-3]")
        if self.epoch_batches is None:
            if self.total_steps * self.global_batch_size() > self.train_count:
                raise ValueError("Bounded experiment must fit in the selected training prefix")
        else:
            if type(self.epoch_batches) is not int or not 1 <= self.epoch_batches < self.total_steps:
                raise ValueError("Cross-epoch smoke requires a positive epoch length below total steps")
            if self.train_count != self.epoch_batches * self.global_batch_size():
                raise ValueError("Cross-epoch selected prefix must equal exactly one declared epoch")
            if self.checkpoint_step != self.epoch_batches or self.total_steps > 2 * self.epoch_batches:
                raise ValueError("Cross-epoch checkpoint must be the epoch boundary; total steps must fit two epochs")
        return self

    def global_batch_size(self):
        """Return samples per optimizer update from ranks, microbatch and accumulation."""
        return self.world_size * self.micro_batch_size * self.gradient_accumulation_steps

    def native_epochs(self):
        """Return the native epoch cap for the validated one- or two-epoch smoke."""
        return 1 if self.epoch_batches is None else 2

    def min_train_examples(self):
        """Return the accepted-example floor; an exact one-epoch prefix is opt-in.

        In boundary mode the selected prefix equals the floor, so any tokenization
        exclusion or incomplete batch fails rather than moving the boundary.
        """
        steps = self.total_steps if self.epoch_batches is None else self.epoch_batches
        return steps * self.global_batch_size()

    def preview(self):
        """Return validated serializable settings and explicit unverified runtime state."""
        self.validate()
        return dict(settings=asdict(self), global_batch_size=self.global_batch_size(),
                    status="Native verl launcher/config prepared; cloud/sharding/recovery checks pending",
                    model_revision_resolved=self.model_revision is not None,
                    model_loaded=False, gpu_execution_verified=False)
