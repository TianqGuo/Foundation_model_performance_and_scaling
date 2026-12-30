# 7E runbook — native verl SFT

Updated: 2026-12-27. Native launcher/configuration, checkpoint integrity and
audited resume-worker wiring have CPU checks. Cloud imports, real
training/sharding, complete recovery, image/RayJob and E2E remain pending. No new instance is needed yet. See [7E plan](7E_PLAN.md) for acceptance.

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
       -> baseline: verl.trainer.sft_trainer
       -> resume: resume_worker -> install audit hook -> verl.trainer.sft_trainer
       -> RawSFTDataset -> native collator/loss/FSDP2/checkpoint handler

Future cloud E2E                              [not implemented]
  -> platform checks / RayJob / native baseline and interruption
  -> connect existing private Hub / pinned download / guarded resume helpers
  -> audit actual optimizer/scheduler/RNG/data restoration and next batch
  -> continuation / retained review evidence / owned cleanup
```

| Files | Responsibility |
| --- | --- |
| `prepare.py`, `config.py` | Pair selection, provenance and bounded workload settings. |
| `workloads/sft_workload.py` | Raw-pair adapter, explicit prompt masking/EOS and exclusion reports. |
| `config/sft_smoke.yaml` | Native FSDP2/data/optimizer/checkpoint overlay. |
| `run_7e.py` | Bundle/source checks, pinned model staging, Hydra composition and native torchrun delegation. |
| `checkpoint.py` | Flat native checkpoint layout, manifests, byte integrity, resume guards and cloud-only private Hub transfers. |
| `resume_worker.py`, `native_load_audit.py` | Resume-only child bootstrap, manifest binding, native load hook and two-rank receipt verification. |
| `trainer_load_audit.py`, `epoch_handler.py`, `epoch_geometry.py`, `epoch_resume.py` | Verify rank cursor bytes and accepted-data geometry; choose and apply a guarded native deferred-cursor or fresh-epoch policy with separate receipts. |
| `runtime_check.py` | Model-free native imports/API and tiny CPU collator check, executed on cloud. |
| `environment/requirements.in` | Reuses the accepted 7A lock as an initial SFT candidate. |
| `environment/source_contract.json` | Reviewed upstream file hashes and exact verl commit. |

The superseded Ray Train worker and independent lock were removed. Native SFT uses
`torchrun`, not the RL Ray-actor launcher. No rollout/reward service is needed.
Native checkpoints have per-rank model/optimizer/extra and loader files directly in
`global_step_N/`; RL `actor/` assumptions cannot be reused unchanged. The launcher
seals completed checkpoints after both native processes exit successfully. Its
`--stop-after-step 2` and `--resume-from PATH` controls support a bounded recovery
experiment. The explicit resume path now requires both pairs of rank receipts: the launcher
records the manifest SHA-256 and saved step in `launch.json`, invokes the
resume bootstrap in each child, preserves `resume_audit/rank_0.json` and
`resume_audit/rank_1.json` plus `resume_audit/trainer/rank_0.json` and
`rank_1.json`. It verifies rank component fingerprints, the returned/stored
trainer step and epoch-position policy before sealing new checkpoints. The
manifest must contain producer epoch geometry: legacy manifests remain
byte-verifiable, but regenerate the checkpoint before an audited native resume.
Both rank payloads and the live pristine loader are checked before engine load;
mid-epoch resume queues the original cursor, while a proven boundary leaves the
loader fresh. The schema-2 trainer receipts preserve both saved cursor digests
and either the queued digest or explicit null. `loader_position_policy_verified=true`
means the pre-fit policy receipt passed; at a boundary `queued_loader_state_match=false`
is intentional, not a failed restore. It does not prove the first consumed batch.
Do not call loader.state_dict() before native fit creates the iterator;
pinned torchdata 0.11.0 would initialize it prematurely. Inspect `run_status.json` and `training.log` if
torchrun fails or receipts do not match. A zero exit or `rank_state_match=true`
alone is not proof of complete training-state recovery. Actual native GPU
restoration, actual applied loader position, next-batch verification and E2E orchestration
remain pending. The new passive batch comparator is CPU-tested but not yet
wired into the worker/launcher. In the pinned tiny CPU fixture it detects a
step-3 token mismatch after a checkpoint saved at the last batch of an epoch,
before StopIteration. Do not interpret a matching queued-loader receipt as a
matching actual batch; the launch integration must fail closed on absent or
different baseline/resume batch receipts. Reproduce the contract with pinned
Torch 2.9.0+cpu, torchdata 0.11.0, TensorDict 0.10.0 and the pinned verl checkout:

```bash
VERL_SFT_SOURCE=/path/to/pinned/verl python -m unittest discover -s tests -p 'test_7e_consumed_batch_audit.py' -v
```

The original negative boundary case remains a regression control. The new
policy matches remaining batches in the pinned native-handler CPU fixture;
run `test_7e_epoch_handler.py` with the same pinned source. Full GPU and native
fit receipt acceptance remain pending. A controlled boundary stop does not
simulate an arbitrary crash.

Verify a sealed native checkpoint without loading tensors:

```bash
bash infrastructure/7e_sft/part7E.sh checkpoint verify \
  --checkpoint /path/to/global_step_2
```

Internal cloud transfer interfaces, for the future assembled experiment:

```bash
bash infrastructure/7e_sft/part7E.sh checkpoint upload --cloud \
  --checkpoint /path/to/global_step_2 --repo sclion/part7-7e-UNIQUE-RUN
bash infrastructure/7e_sft/part7E.sh checkpoint restore --cloud \
  --repo sclion/part7-7e-UNIQUE-RUN --revision FULL_40_HEX_UPLOAD_COMMIT \
  --checkpoint /fresh/path/global_step_2
```

Use a new dedicated private dataset repository per upload. The receipt gives the
immutable commit; the manifest travels with the full checkpoint. VM authentication
uses the usual Hub credentials; pods use the mounted Secret. No token is printed.
These helper commands are not yet a cloud-validated E2E procedure.

Targeted CPU checks cover pinned native configuration, factory checks with a
fake encoder, manifest/receipt failures, and resume-only launch delegation. See
[7E plan](7E_PLAN.md) for scope and current verification. Real tokenization, imports and GPU execution
remain unverified. Agree hardware/spending before cloud execution. Source delivery
can use authorized Git push/clone/pull or rsync for uncommitted source; future cloud
E2E should prepare data from the clone and retain checkpoints directly on private
Hub storage. Preserve lightweight evidence before resource release.
