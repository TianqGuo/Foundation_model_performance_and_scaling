"""Model-free native verl SFT import gate for cloud; no TorchTrainer dependency."""
from importlib import metadata, import_module, util
import argparse
import json
import sys
import inspect
import hashlib
from pathlib import Path

# Explicitly pin the native checkpoint/loader dependencies too, not only the
# top-level model stack. These versions come from the reviewed 7A lock.
CORE_VERSIONS = {
    "verl": "0.7.1", "torch": "2.9.0+cu130", "transformers": "4.57.6",
    "ray": "2.49.2", "torchdata": "0.11.0", "tensordict": "0.10.0",
    "numpy": "1.26.4", "hydra-core": "1.3.2", "omegaconf": "2.3.1",
}
ROOT = Path(__file__).resolve().parents[2]


def validate_versions(versions):
    """Return exact critical package identities, rejecting CPU/other CUDA builds."""
    for name, expected in CORE_VERSIONS.items():
        if versions.get(name) != expected:
            raise ValueError(f"Unexpected candidate package: {name}: expected {expected}, got {versions.get(name)!r}")
    return versions


def validate_source_origin(source):
    """Reject a shadowing installed verl package before importing its trainer.

    The exact reviewed checkout must supply the package, even if the distribution
    installed alongside it has the correct version. This check imports no verl.
    """
    expected = Path(source).resolve() / "verl" / "__init__.py"
    spec = util.find_spec("verl")
    if spec is None or not spec.origin or Path(spec.origin).resolve() != expected:
        raise ValueError(f"Native verl import must resolve to verified checkout: {expected}")


def check_runtime(source):
    """Verify pinned source/import APIs in the candidate cloud stack without models.

    Returns source/lock/version identities. Imports the native trainer/engine and
    checkpoint classes but constructs none of them; no CUDA tensors, tokenizer,
    model, distributed group or training loop is created. GPU verification remains
    pending until actual two-rank evidence is reviewed.
    """
    copied_source = import_module("infrastructure.7e_sft.source_manifest").source_hashes(ROOT)
    launcher = import_module("infrastructure.7e_sft.run_7e")
    contract = launcher.verify_verl_source(source)
    versions = validate_versions({name:metadata.version(name) for name in CORE_VERSIONS})
    validate_source_origin(source)
    import torch
    if torch.version.cuda != "13.0" or torch.__version__ != CORE_VERSIONS["torch"]:
        raise ValueError("Expected the accepted CUDA 13 PyTorch build")
    from verl.trainer.sft_trainer import SFTTrainer, create_sft_dataset, run_sft
    from verl.utils.checkpoint import CheckpointHandler
    from verl.utils.dataset.dataset_utils import SFTTensorCollator
    for symbol in (SFTTrainer, create_sft_dataset, run_sft, CheckpointHandler, SFTTensorCollator):
        if not Path(inspect.getfile(symbol)).resolve().is_relative_to(Path(source).resolve()):
            raise ValueError(f"Imported native symbol is not from verified source: {symbol.__name__}")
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
    return dict(project_source_hashes=copied_source,packages=versions,source_commit=contract["commit"],cuda_runtime=torch.version.cuda,
        source_contract_sha256=hashlib.sha256((Path(__file__).parent/"environment/source_contract.json").read_bytes()).hexdigest(),
        environment_lock_sha256=hashlib.sha256((ROOT/"infrastructure/7a_verl/environment/requirements.lock").read_bytes()).hexdigest(),
        native_entrypoint="verl.trainer.sft_trainer",model_loaded=False,gpu_execution_verified=False,
        training_state_recovery_verified=False)


def main(argv=None):
    """Run the model-free gate independently of training and emit JSON on success."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verl-source", type=Path, default=ROOT/".venv-7a/src/verl")
    args = parser.parse_args(argv)
    try:
        result = check_runtime(args.verl_source)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        print(f"7E runtime gate failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
