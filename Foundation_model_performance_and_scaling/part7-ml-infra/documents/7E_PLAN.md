# 7E — verl SFT and FSDP2

Updated: 2026-12-25. Optional SFT selected; native recovery evidence contract started.

## Decision and current status

Use **verl's dedicated SFT trainer** for a small Qwen2.5-Math-1.5B workload with
two actual GPU ranks, FSDP2 sharding and training-state recovery. Reuse the existing
Kubernetes/KubeRay/PVC/Hub conventions and framework helpers where compatible.
This reduces custom trainer code and keeps RL/SFT in the same framework family.
SFT uses labeled responses and supervised loss; it requires no RL rollout/reward
cycle. Ray Train is not needed for this integration.

Implemented: deterministic pair preparation/provenance, a thin native SFT launcher,
resolved Hydra configuration, a raw-text dataset adapter, model staging/integrity,
a model-free native import gate, native checkpoint manifests, guarded resume and
private pinned Hub transfer helpers. The custom Ray Train worker and its independent
109-package lock were removed. **Cloud imports, actual SFT sharding/training,
restoration audits, image/RayJob integration and E2E remain pending.** Do not provision
a VM yet.

The November 8 Ray Train implementation was unverified prior work. The December 17
switch keeps useful data/integrity helpers and delegates the training loop to verl.
Thirty-three targeted CPU tests now pass, including real pinned YAML composition and
its dataset factory/import helper with a fake encoder. These tests load no model or
real tokenizer and provide no GPU or training-state recovery evidence.

## Workload and semantic decisions

- Input: existing Part 5 `data/math/sft_filtered_repo.jsonl`, 3,496 rows. Pin SHA256
  `55bf19e43fba511b5e90fc256c5e415f68049de25caf1204cae25475a93f241f`.
  Reuse exact prompt/response text. This is an existing filtered dataset, not a
  newly graded corpus; its filename does not establish teacher correctness.
- Choose the first response per exact prompt, order prompt groups by a seeded
  SHA256 key, then select 128 training and 16 held-out pairs. Store source indices,
  file/adapter hashes and resolved settings. No prompt group appears in both splits.
  This held-out set measures SFT loss, not the 32-prompt RL/serving evaluation or
  MATH answer accuracy. Exact grouping does not establish semantic deduplication.
- The thin `RawSFTDataset` preserves raw prompt/response text without a chat template
  or added BOS. Prompt tokens have loss mask 0; response and final EOS have mask 1.
  It supplies unpadded tensors to verl's native jagged collator. Native verl applies
  the causal loss-mask shift once and handles distributed token normalization.
- Reject overlength examples and record exclusions; trim the remaining tail to full
  global batches rather than silently dropping samples. Require at least 16 usable
  training and 4 evaluation examples. Actual tokenizer fit remains cloud-unverified.
- Configured smoke: sequence cap 2048, per-rank microbatch 1, global batch 4 across
  two ranks, learning rate 1e-5, four updates, save/evaluate every two updates.
  FSDP2 uses BF16 compute, FP32 storage and the existing FlashAttention2 path.
  Saved/restored sample order and RNG still require an audit; no quality claim.
- Base model repo is configurable; immutable revision must be resolved before model
  execution. Preview explicitly leaves it unresolved rather than treating main as
  an accepted identity. Pin tokenizer identity alongside model/data/source hashes.

## Native framework and checkpoint contract

Reuse verl commit `bec9ef74768dd201881cd4e54cd0385e87caae27` and the accepted
7A dependency lock as the initial compatibility candidate. A checked source-hash
contract covers the reviewed native trainer/configuration/dataset/checkpoint files.
The launcher composes `sft_trainer_engine` with the 7E overlay, then invokes:

```text
torchrun (standalone, one node, two processes)
  -> verl.trainer.sft_trainer
  -> native SFTTrainer / FSDP2 engine / native checkpoint handler
```

No Ray Train or copied optimizer loop is involved. A future RayJob can run this
command in its GPU pod. Reusing dependencies does not start RL rollout servers or
prove SFT runtime compatibility; the separate native import gate is cloud-pending.

Native checkpoints live directly under `global_step_N/`, unlike RL's `actor/`
subdirectory. They contain per-rank model, optimizer and extra state (scheduler/RNG),
plus `data_0.pt` and `data_1.pt` for data-loader state. The native loader can warn and
continue when a data file is missing: the guard now requires the complete
files and matching identities/topology before selecting native `resume_path`.
After joined producer success, the launcher writes `sft_checkpoint_manifest.json`
with payload hashes, data/model/source/config/lock/runtime/image identities.
`--stop-after-step 2` creates a clean checkpoint-boundary producer, not an arbitrary
crash simulation. Resume uses a fresh output directory and a final limit greater
than the saved step. Cloud-only helpers upload to a new private dataset repository
and restore an immutable commit into a fresh path with byte verification. Actual
optimizer/scheduler/RNG/data and next-batch restoration audits are still pending;
manifest/listing checks alone never set training-state recovery verified.

The first restoration-audit increment adds `infrastructure/7e_sft/recovery_audit.py`:
reuse the tested 7B typed, full-byte fingerprint function rather than copy the
trainer or hash checkpoint filenames. Compare saved versus live model, Adam
(including parameter groups), scheduler and native CPU/NumPy/Python/CUDA RNG
state per rank. Require populated Adam moments, both ranks of the same positive
step and verified checkpoint-manifest SHA-256, and all four matching component
digests. Return rank-state-only evidence; a valid receipt does not itself show
that native load ran. CPU fixtures exercise missing, altered, duplicate and stale
state/receipts; a tiny real CPU BF16 tensor, scalar optimizer step and NumPy
array exercise the shared encoder. On 2026-12-25, 29 7E tests (8 new), 24 7B
checkpoint/recovery tests and 7 7C transfer tests passed on Python 3.12.16 /
Torch 2.9.0+cpu / pinned verl source; prepare, check and check-config also passed.
Next: capture actual native sharded states before any subsequent
training/evaluation, preserve RNG, persist failures, coordinate rank failure, and
separately compare loader/step and next batch. No new cloud or GPU evidence.

## Acceptance and remaining work

- **Native SFT integration:** bounded configuration, prepared data, model/tokenizer
  identities, framework-native training loop, validated isolated environment and
  image/native import gates. Do not implement another custom SFT update loop.
- **Actual sharding:** two distinct rank/GPU identities and local/global shapes of
  sharded parameters, gradients and Adam moments; finite losses and nonzero updates.
- **Complete recovery:** native model/Adam/scheduler state, saved per-rank RNG,
  trainer step and next-data position. Record configuration/data/tokenizer/image
  identities, audit saved/restored fingerprints and prove the next batch matches.
  A weight-only reload or successful checkpoint listing is insufficient.
- **One-command E2E:** platform/data/model preparation, uninterrupted baseline,
  controlled update-2 interruption, full private Hub retention, pinned download
  into a fresh path/runtime, continuation through update 4, review and owned cleanup.
- **Evidence and limits:** retain resolved configuration, identities, placement,
  token exclusions, metrics, logs, transfer/recovery timings and limitations before
  releasing resources. Held-out SFT loss is not MATH answer accuracy. Same-node
  checkpoint-boundary recovery is not arbitrary crash, replacement-node or bitwise proof.

Native SFT restoration requires its own evidence even where components are shared
with RL. Choose hardware/spending cap before cloud execution. Optional Kueue,
larger models and training TP/PP remain separate decisions in [PLAN.md](../PLAN.md).
