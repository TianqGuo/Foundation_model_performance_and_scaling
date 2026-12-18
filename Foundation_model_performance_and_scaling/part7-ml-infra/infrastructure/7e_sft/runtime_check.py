"""Model-free native verl SFT import gate for cloud; no TorchTrainer dependency."""
from importlib import metadata, import_module
import inspect
import hashlib
from pathlib import Path

CORE_VERSIONS = {"verl":"0.7.1", "torch":"2.9.0", "transformers":"4.57.6", "ray":"2.49.2"}


def validate_versions(versions):
    """Return accepted core identities after exact checks; retain CUDA build suffix."""
    for name, expected in CORE_VERSIONS.items():
        if versions.get(name, "").split("+",1)[0] != expected:
            raise ValueError(f"Unexpected candidate package: {name}")
    return versions


def check_runtime(source):
    """Verify pinned source/import APIs in the candidate cloud stack without models.

    Returns source/lock/version identities. Imports the native trainer/engine and
    checkpoint classes but constructs none of them; no CUDA tensors, tokenizer,
    model, distributed group or training loop is created. GPU verification remains
    pending until actual two-rank evidence is reviewed.
    """
    launcher = import_module("infrastructure.7e_sft.run_7e")
    contract = launcher.verify_verl_source(source)
    versions = validate_versions({name:metadata.version(name) for name in CORE_VERSIONS})
    import torch
    from verl.trainer.sft_trainer import SFTTrainer, create_sft_dataset, run_sft
    from verl.utils.checkpoint import CheckpointHandler
    from verl.utils.dataset.dataset_utils import SFTTensorCollator
    if not torch.version.cuda or torch.version.cuda.split(".")[0] != "13":
        raise ValueError("Expected the accepted CUDA 13 PyTorch build")
    if not Path(inspect.getfile(SFTTrainer)).resolve().is_relative_to(Path(source).resolve()):
        raise ValueError("Imported verl trainer is not from the verified source")
    inspect.signature(create_sft_dataset).bind([],{},object(),None,max_samples=-1)
    inspect.signature(CheckpointHandler).bind(object(),object(),default_local_dir="/unused",
                                             resume_mode="disable")
    if not callable(SFTTrainer.fit) or not callable(run_sft):
        raise ValueError("Native SFT training API missing")
    # Exercise the real native collator on tiny CPU IDs; no model/GPU tensors.
    batch = SFTTensorCollator("no_padding")([
        {"input_ids":torch.tensor([1,2,3]),"position_ids":torch.arange(3),"loss_mask":torch.tensor([0,1,1])},
        {"input_ids":torch.tensor([4,5]),"position_ids":torch.arange(2),"loss_mask":torch.tensor([0,1])}])
    if not batch["input_ids"].is_nested or batch["input_ids"].values().numel() != 5:
        raise ValueError("Native no-padding collator contract failed")
    root = Path(__file__).resolve().parents[2]
    return dict(packages=versions,source_commit=contract["commit"],cuda_runtime=torch.version.cuda,
        environment_lock_sha256=hashlib.sha256((root/"infrastructure/7a_verl/environment/requirements.lock").read_bytes()).hexdigest(),
        native_entrypoint="verl.trainer.sft_trainer",model_loaded=False,gpu_execution_verified=False,
        training_state_recovery_verified=False)
