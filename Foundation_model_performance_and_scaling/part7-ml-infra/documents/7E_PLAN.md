# 7E — verl SFT and FSDP2

Updated: 2026-12-17. Optional SFT selected; implementation direction revised.

## Decision and current status

Use **verl's dedicated SFT trainer** for a small Qwen2.5-Math-1.5B workload with
two actual GPU ranks, FSDP2 sharding and training-state recovery. Reuse the existing
Kubernetes/KubeRay/PVC/Hub conventions and framework helpers where compatible.
This reduces custom trainer code and keeps RL/SFT in the same framework family.
SFT uses labeled responses and supervised loss; it requires no RL rollout/reward
cycle. Ray Train is not needed for this integration.

Implemented reusable preparation: exact-text SFT pair selection, disjoint splits,
source/configuration hashes and CPU token/label boundary helpers. The **verl SFT
launcher, native configuration/environment, checkpoint mapping and E2E are not yet
implemented or cloud-verified**. Do not provision a VM yet.

## What changed and what remains reusable

The initial November 8 increment implemented Ray Train V2 worker/launcher source,
model staging/integrity, a 109-package candidate lock and import/API checks.
Nineteen CPU tests passed, and actual source preparation produced 128 training /
16 held-out pairs from 3,496 unique prompts. No 7E model training, native cloud
imports, image build or recovery was executed.

The December 17 decision supersedes the Ray Train design. That code remains in
the tree as unverified prior work; documentation updates do not migrate or remove
it. `run_7e.py`, `worker.py`, `runtime_check.py` and the current environment lock
must not be used as the selected verl implementation or expanded further.

Retain deterministic data selection, provenance and useful integrity/token tests.
Assess staging/transfer/checkpoint helpers from 7A–7C rather than copying whole
modules. Their current manifests and restoration audits have RL-specific layouts;
reuse requires matching the native SFT contract. Earlier CPU tests remain historical
preparation evidence, not proof that a verl SFT configuration or restore works.
No Part 6 8B retraining, model-quality target, multi-node or shared-pool work is added.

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
- Preserve exact prompt/response text and response-only supervision. Inspect the
  selected verl SFT dataset/tokenizer contract before choosing native configuration
  or a thin adapter: prompt masking, BOS/EOS, chat templates, padding, causal shift
  and token normalization must be explicit. Earlier token-ID helpers are a useful
  CPU reference, not proof that native verl tokenization matches.
- Reject overlength examples before training, record exclusions and resulting
  bundle/token identities. Tokenization of these sources has not been performed;
  sequence-fit counts and nonempty final train/eval sets must be verified on cloud.
- Proposed smoke: sequence cap 2048, per-rank microbatch 1, two accumulated
  microbatches, global batch 4, learning rate 1e-5, total four updates and checkpoint
  after update 2. These are proposed settings to map to the native SFT batch/sampler contract,
  not a validated verl configuration. Record sample order and dropout/RNG behavior
  for the restoration audit. No claim of quality improvement.
- Base model repo is configurable; immutable revision must be resolved before model
  execution. Preview explicitly leaves it unresolved rather than treating main as
  an accepted identity. Pin tokenizer identity alongside model/data/source hashes.

## Framework/environment review — next implementation task

1. Inspect the existing pinned verl release first: identify its native SFT entrypoint,
   FSDP2 support, launch method, data schema and checkpoint/resume behavior. If a
   different version is necessary, pin and validate an isolated 7E environment;
   preserve the accepted 7A–7D images/environments.
2. Map existing exact-text pairs to the native dataset interface. Use native
   prompt/response configuration and loss masking where adequate; add a thin
   workload adapter only for a concrete semantic gap. Test BOS/EOS, truncation,
   special tokens, padding, batch/token weighting and sampler order explicitly.
3. Reuse Kubernetes RayJob, placement, PVC/model staging, authentication, Hub
   retention and evidence/cleanup helpers where compatible. A RayJob can launch
   the selected native SFT command; it does not require TorchTrainer. The native
   SFT launch method may differ from verl's RL Ray-actor workflow.
4. Replace/simplify superseded 7E training code and dependency inputs as part of
   that implementation. Do not treat the Ray Train lock as a validated verl stack.

Upstream [trainer entrypoints](https://github.com/verl-project/verl/blob/main/verl/trainer/README.md)
confirm separate SFT/RL trainers. Latest-main documentation is a discovery aid,
not verification of our pinned release; inspect the exact chosen version.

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
