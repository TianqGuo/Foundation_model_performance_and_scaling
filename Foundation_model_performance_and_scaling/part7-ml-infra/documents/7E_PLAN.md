# 7E — verl SFT and FSDP2

Updated: 2026-12-31. Optional SFT selected; native load receipt gate and passive
consumed-batch contract and guarded epoch-resume candidate CPU-tested; launcher/GPU recovery validation pending.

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
restoration audits, actual image/RayJob execution and E2E remain pending.** Do not provision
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

No Ray Train or copied optimizer loop is involved. The static 7E RayJob renderer places this command on the single two-GPU
worker by reserving both GPUs for the Ray Jobs entrypoint; native torchrun owns
the processes. Actual placement and GPU execution remain unverified. Reusing dependencies does not start RL rollout servers or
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
The second increment introduces `infrastructure/7e_sft/native_load_audit.py`,
an opt-in wrapper for the pinned native `FSDPCheckpointManager.load_checkpoint`.
It delegates native load exactly once, then captures model and Adam state in the
native sharded context, separately hashes each saved rank payload against its
live state, and compares scheduler and the immediately captured CPU/NumPy/Python/
CUDA RNG. The parent must first verify the trusted checkpoint manifest and
provenance; the adapter binds each local rank payload to that same manifest and
checks bytes before any deserialization. One shard is compared at a time; the
full tensor payload is not retained in the receipt. RNG is restored in `finally`.
The wrapper persists a rank receipt or failure before reducing the post-load
failure flag across surviving ranks; if any rank fails, neither returns to the
trainer successfully. Native loader failures do not enter a new post-load
collective; process-group/torchrun supervision is still required for crashes,
timeouts or failed collectives. Local checkpoints must be retained while audited.

Verified on 2026-12-26: 40 tests under `test_7e*.py` (11 new: manifest/rank bytes,
actual tiny CPU torch serialization, load ordering, RNG restoration, failure
persistence, peer failure, and the exact pinned native loader signature); 24 7B
checkpoint/recovery and 7 7C transfer tests passed. `part7E.sh prepare`, `train
--check` and `train --check-config` ran on the pinned upstream commit. The
collective tests use injected CPU seams, not a real two-rank CUDA process group.
The third increment wires the audit into the explicit `--resume-from` path.
The parent binds the verified checkpoint manifest SHA-256 and saved step to the
resolved native config. Ordinary baseline and interrupted-producer runs still
invoke the native trainer directly. On resume, each torchrun child first verifies
the manifest/config identity, installs the existing FSDP manager load hook, then
calls verl's unchanged Hydra main. This is necessary because patching a class in
the parent process cannot patch a fresh torchrun interpreter. Both ranks retain
separate JSON receipts under `resume_audit/`. After joined success, the parent
must validate both matching receipts for the exact saved manifest before sealing
new checkpoints. Missing, stale, duplicate or failed rank receipts reject the run
even if torchrun exits zero. `rank_state_match` does not set
`training_state_recovery_verified`.

On 2026-12-27, 48 7E tests (8 new), 24 7B and 7 checkpoint-transfer
regression tests passed with the pinned upstream source. CPU contract tests cover
manifest binding, two workers, failed/missing/stale rank
receipts, actual launcher sealing order with inert subprocess/model seams, and
real local two-process torchrun with an inert native trainer and hook (static
loopback rendezvous; standalone rendezvous timed out in the CPU container).
The production standalone command remains unchanged and is covered by argv
checks; this does not verify CUDA/NCCL, DTensor/Adam sharding, real native
restoration or trainer step/data-loader position at that increment.

The fourth increment adds an opt-in `CheckpointHandler.load_checkpoint` hook.
In the pinned verl implementation the handler loads the engine, then calls the
native loader's `load_state_dict` and returns the resumed step. With pinned
torchdata 0.11.0 this queues the state in `next_iter_state` rather than applying
it until the native iterator is constructed. Calling `state_dict()` immediately
would itself create the iterator before `fit()` sets the sampler epoch. Compare
the manifest-bound per-DP loader payload to the queued state without creating
an iterator, and verify both returned and handler steps. Two separate
`resume_audit/trainer/rank_N.json` receipts are required in addition to the two
FSDP state receipts before sealing. `trainer_step_match` and
`queued_loader_state_match` remain distinct from `next_batch_match` and
`training_state_recovery_verified`.

Verified on 2026-12-27: 52 7E tests (4 new), 24 7B and 7 transfer tests passed
with Python 3.12.16, Torch 2.9.0+cpu, torchdata 0.11.0, pinned verl and CPU Hydra
config composition. A real tiny StatefulDataLoader reproduces premature
iterator creation by state_dict; executing just the pinned handler methods
with inert engine and real rank-partitioned loaders shows audit-on/off next
batch and RNG equality at mid-epoch and exhaustion. Missing/mismatched data,
wrong steps and missing receipts reject the run. These checks do not exercise
the native GPU trainer or prove actual baseline/resumed batch equality.
The fifth increment adds a passive consumed-batch audit contract in
`infrastructure/7e_sft/consumed_batch_audit.py`. Wrap the existing native
`SFTTrainer.fit` only to intercept its training-client `train_batch(data=data)`
call at saved step + 1. Capture the actual input IDs, positions and loss mask
(and attention mask if present) before the client can mutate them; persist
the receipt only once that native call returns. Hash each logical jagged
sequence including its representation, lengths, dtype and order; no raw
tokens, sampler peeking, extra iteration or training-loop replacement.
Require two baseline and two resumed rank receipts for the same workload
identity/step and sealed resume manifest. A match alone never sets full
recovery verified. Launcher wiring and workload-identity binding remain
separate follow-up work; this increment does not change GPU launches.

A CPU fixture executes pinned verl's actual fit method and TensorDict helpers,
with a real tiny rank-partitioned StatefulDataLoader and inert training client.
Mid-epoch step-2→3 batch fingerprints match both ranks. At an exact
two-batches-per-epoch boundary, rank 1's resumed step-3 input IDs differ from
the uninterrupted baseline. Audit-on/off inputs and RNG agree within each run,
so this is not a side effect of the new hook. The saved loader state shows
`_iterator_finished=False` and a fully consumed sampler cursor: saving occurs
before the loop observes StopIteration. Native fit starts at
`global_step // steps_per_epoch` and resets the sampler epoch, while torchdata
can fast-forward the restored cursor; skipping a newly selected epoch is a
plausible cause, not yet verified for the cloud configuration. The comparator
rejects the observed boundary mismatch. This is CPU fixture evidence, not a
real GPU bug report, and the negative test does not fix native behavior.
The sixth increment adds a narrow candidate in
`infrastructure/7e_sft/epoch_resume.py`. This is a known upstream SFT issue
([#7401](https://github.com/verl-project/verl/issues/7401)); PPO's boundary fix
[#5725](https://github.com/verl-project/verl/pull/5725) is merged, while
SFT proposals [#7402](https://github.com/verl-project/verl/pull/7402)
(head `0669286379e6a7b2a3d56d3d8493a03dceaf8c3f`) and
[#7974](https://github.com/verl-project/verl/pull/7974)
(head `93f1763a219b5efa819c60e20bbf5bdb41f36d10`) were open on Dec 28.
The former checks saved epoch length and actual yielded progress; the latter
uses the current epoch length and checkpoint-step modulo. Do not treat either
proposal as a merged SFT fix or claim an independent upstream contribution.
For the deliberately narrower guarded 7E workload, require verified producer
and current epoch lengths and batch size, both rank states, expected yielded
batches and sampler samples, and stateless single-process loader format.
Keep the deferred cursor for mid-epoch recovery; for a proven exhausted epoch,
leave the fresh loader untouched and let native fit set the next sampler epoch.
Reject a missing rank, mixed offsets (including model-only recovery), changed
length or unsupported/stateful format, not a best-effort recovery. A clean
fixture restores all remaining batches on both ranks; the pinned native
fit/TensorDict fixture matches every remaining batch through two updates at
mid-epoch and at the boundary. The original unmodified native boundary mismatch
remains a negative control. `load_state_dict({})` does not reliably clear a
previously queued position in the pinned torchdata implementation, so the
candidate requires a pristine loader and never initializes an iterator.
The producer
now seals epoch geometry derived from two matching post-tokenization reports
(source and native token digests, accepted rows, per-rank batch and epoch length).
This differs from the raw prepared row count because length exclusions and
complete-batch trimming can remove samples. The pinned trainer uses default
DistributedSampler seed 0 (not the workload seed), and torchdata's own stateful
BatchSampler, not vanilla PyTorch BatchSampler. A CPU-tested validator checks the
actual pristine loader, exact dataset/sampler classes, rank, seed, drop-last,
workers, length and token identity without creating an iterator. Legacy
manifests remain readable but lack the evidence required by the new policy.
Producer geometry derives from the pinned loader construction, not observed
GPU iteration. The ordinary smoke config
requires enough accepted rows for the full bounded step budget. An explicit
opt-in boundary smoke instead selects exactly one epoch's rows, requires all
to survive tokenization, saves at that epoch boundary, and permits at most two
native epochs within the existing 32-update cap. The prepared bundle and
checkpoint identity bind the planned schedule and actual accepted geometry.
CPU configuration and pinned fit fixtures exercise the transition; actual
cross-epoch GPU recovery remains pending.
The native resume worker now installs the epoch handler: validate both file
bytes and both rank cursors plus the actual pristine loader before engine load;
reduce preflight errors across ranks, and replace only the native loader-state
call after engine load. Mid-epoch queue the verified state; at a proven boundary
do not queue the exhausted cursor. Preserve both original cursor digests in
each receipt; record queued digest or explicit null, never claim that a fresh
loader matches an exhausted queue. Parent verifies both manifest-bound
receipts and policy decision. Legacy manifests remain byte-verifiable but
require regeneration for native audited resume. A CPU fixture executes the
pinned handler with inert engine, actual dataset/loader and both ranks; all
remaining batches match at steps 2,4,6,8; preflight rejects missing/tampered
peer state before engine loading, and a policy-time failure reaches the
post-load failure gate. Two torchrun CPU children sharing the same sealed
checkpoint also exercise cross-process failure agreement via FileStore. Gloo
initialization was denied by the CPU environment (Operation not permitted);
FileStore is a test seam for reduction, not validation of Gloo or NCCL. The
actual cloud handler/GPU path has not run.
The optional batch worker now wires actual pre-train batch and RNG-state
receipts into baseline/resume launches; each phase requires two exact ranks.
Comparison binds workload, fixed final-step/save/test/epoch schedule and
accepted geometry, plus the resume manifest. Baseline completion now seals a
canonical checksum of the unique-run receipts, provenance, accepted geometry
and final manifest after checkpoint sealing. The parent rejects changed or
mixed retained evidence before launching resumed workers; old unaudited
baseline completion flags are not sufficient. Missing or differing evidence
fails before sealing; next-batch and pre-call RNG flags remain separate.
CPU tests exercise the actual launch parent with inert native processes,
including missing receipt, changed token and RNG mismatch, and observation
before a simulated native draw. Regression cases edit an already-successful
baseline, mix run IDs, remove its manifest, change launch/geometry, copy its
directory, or corrupt completion status; rejected before the resumed worker. No RNG is drawn by the audit itself. Real
GPU imports, FSDP2 sharding, native batch/RNG equality and subsequent update
equivalence remain pending, as do actual image/RayJob execution and
cross-epoch GPU acceptance. See the runbook for the three fresh-run commands.

### Candidate image/runtime integration

The native runtime gate is now independently callable via `part7E.sh runtime`,
prior to model download or RayJob launch. Reuse the 7C training image recipe
and reviewed 7A lock as the candidate; verify the checkout import origin before
importing native verl, and pin the exact CUDA wheel and critical loader/
checkpoint/config dependencies. This avoids passing a same-version but wrong
checkout or incompatible torchdata build. CPU checks exercise the CLI failure,
package drift and a real shadow-package resolution without importing it. The
standalone model-free gate in the actual candidate image, image build/publish,
actual GPU recovery, and live RayJob submission are still unverified. The
CPU-only RayJob renderer now reuses 7C topology and binds the same immutable
registry reference into the pod specs, environment and native launch argv
for baseline, producer and resumed phases. The image-identity helper now binds the existing build receipt to a model-free
Docker gate by configuration ID and compares the exact registry manifest digest
and its config descriptor to that tested ID. CPU fixtures exercise stale recipes,
altered manifests, wrong config IDs, indexes and failed gate commands. The
candidate gate additionally validates the config and every layer descriptor's
object shape, supported image media type, SHA-256 address and nonnegative int64
size. Regression tests reject malformed metadata even with a matching raw hash
and configuration ID. The build receipt now captures content hashes of the
copied infrastructure/workload trees before and after build; the candidate
runtime reports its independently computed manifest. Host, build and runtime
must match exact membership and bytes, so changed launcher/adapter code with
the same dependency lock cannot pass. CPU tests verify stale and legacy
receipts fail and the real build wrapper refuses changed source (mock Docker).
Actual image build/publish, referenced blobs, imported
runtime, pod image identity and GPU placement remain unverified; the helper is
evidence consistency, not attestation. See the runbook for commands.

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
