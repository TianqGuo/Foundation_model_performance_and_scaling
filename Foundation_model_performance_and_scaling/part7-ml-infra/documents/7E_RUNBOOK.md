# 7E runbook — native verl SFT

Updated: 2026-12-17. Native launcher/configuration and CPU checks are implemented;
cloud imports, training/sharding, guarded recovery, image/RayJob and E2E remain
pending. No new instance is needed yet. See [7E plan](7E_PLAN.md) for acceptance.

## Available CPU commands

From Part 7, prepare exact-text pairs without GPU/model libraries:

```bash
bash infrastructure/7e_sft/part7E.sh prepare --output results/7e/verl_prepared_sft
bash infrastructure/7e_sft/part7E.sh train --check --bundle results/7e/verl_prepared_sft
```

Preparation discovers the sibling Part 5 source, checks its pinned hash and writes
disjoint JSONL splits, source indices, `manifest.json` and workload settings in
`resolved_config.json`. Output must be fresh. If the adapter changes, prepare a
fresh bundle; do not edit manifest hashes. No real tokenizer/model is loaded.

To compose actual native YAML, use a CPU Python environment with Hydra/OmegaConf
and a checkout of the pinned verl source (default `.venv-7a/src/verl`):

```bash
bash infrastructure/7e_sft/part7E.sh train --check-config \
  --bundle results/7e/verl_prepared_sft \
  --verl-source .venv-7a/src/verl
```

`PART7_PYTHON=/path/to/python` selects that environment. The source must match
`environment/source_contract.json`; composition does not instantiate model targets.
This prints native YAML, distinct from the preparation JSON. It is a configuration
check, not training. The internal `train --cloud` helper is not an accepted E2E
procedure; image/platform and recovery integration must be completed first.

## Workflow and file ownership

```text
part7E.sh prepare
  -> exact Part 5 pairs, disjoint splits and provenance
part7E.sh train --check-config
  -> verified pinned verl YAML + 7E overlay -> resolved native configuration

Native cloud launcher                         [GPU verification pending]
  -> verify bundle/source; model-free native import gate
  -> resolve immutable model revision; stage and verify assets
  -> save configuration/identities; torchrun with two ranks
       -> verl.trainer.sft_trainer
       -> RawSFTDataset -> native collator/loss/FSDP2/checkpoint handler

Future cloud E2E                              [not implemented]
  -> platform checks / RayJob / native baseline and interruption
  -> full private Hub upload / pinned download / guarded restore and audit
  -> continuation / retained review evidence / owned cleanup
```

| Files | Responsibility |
| --- | --- |
| `prepare.py`, `config.py` | Pair selection, provenance and bounded workload settings. |
| `workloads/sft_workload.py` | Raw-pair adapter, explicit prompt masking/EOS and exclusion reports. |
| `config/sft_smoke.yaml` | Native FSDP2/data/optimizer/checkpoint overlay. |
| `run_7e.py` | Bundle/source checks, pinned model staging, Hydra composition and native torchrun delegation. |
| `runtime_check.py` | Model-free native imports/API and tiny CPU collator check, executed on cloud. |
| `environment/requirements.in` | Reuses the accepted 7A lock as an initial SFT candidate. |
| `environment/source_contract.json` | Reviewed upstream file hashes and exact verl commit. |

The superseded Ray Train worker and independent lock were removed. Native SFT uses
`torchrun`, not the RL Ray-actor launcher. No rollout/reward service is needed.
Native checkpoints have per-rank model/optimizer/extra and loader files directly in
`global_step_N/`; RL `actor/` assumptions cannot be reused unchanged. Guarded resume
and Hub transfer are pending; see the plan for required restoration evidence.

Twenty-one targeted CPU tests pass, including pinned native configuration and
factory checks with a fake encoder. Real tokenization, imports and GPU execution
remain unverified. Agree hardware/spending before cloud execution. Source delivery
can use authorized Git push/clone/pull or rsync for uncommitted source; future cloud
E2E should prepare data from the clone and retain checkpoints directly on private
Hub storage. Preserve lightweight evidence before resource release.
