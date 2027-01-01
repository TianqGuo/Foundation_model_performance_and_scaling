# 7B — Ray operations and training-state recovery

Started: 2026-10-09. User authorized continuing to 7B. This first increment defines
implementation and acceptance. Checkpoint integrity/transfer helpers, cloud-only native-load audits and the
single-command baseline/interruption/Hub-restore/resume experiment are prepared
and CPU-checked. The user-run same-host recovery experiment and retained-evidence
review now pass; 7B is complete at the bounded scope described below. See [the runbook](7B_RUNBOOK.md).

## Initial topology

Reuse the verified Qwen2.5-Math-1.5B/MATH workload, pinned 7A environment and
single cloud node with two training ranks. Record Ray nodes, actor/placement-group
placement, logical resources, physical GPU identities and actual sharding.
Use built-in Ray metrics and worker logs first. No Kubernetes, Kueue, JobSet,
TP/PP or training-backend change is introduced. The shell runner and
implementation live under `infrastructure/7b_ray/`; do not copy the training loop.

## Checkpoint contract

The pinned [FSDP checkpoint manager](https://github.com/verl-project/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/utils/checkpoint/fsdp_checkpoint_manager.py)
saves/loads per-rank model/optimizer files and extra scheduler/RNG state. The
pinned [trainer](https://github.com/verl-project/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/trainer/ppo/ray_trainer.py)
saves `data.pt`, identifies the global step and supports `resume_mode=resume_path`
with `resume_from_path`. Missing data state falls back to a fresh loader; 7B must
reject that incomplete checkpoint. Native trainer HDFS resume is not implemented.
Reconfirm behavior against the exact installed checkout before adding hooks.

| State | Required evidence |
| --- | --- |
| Model/Adam | Complete two-rank shards; runtime restore audit before updates; nonempty optimizer moments and step continuity. |
| Scheduler | Restored state and LR; constant LR alone is insufficient proof. |
| Global progress | Saved/restored step and next executed step; total-step cap exceeds saved step. |
| Data | Required `data.pt`, restored loader progress and next source indices matching a continuation reference. |
| RNG | Saved trainer Python/NumPy/Torch/device state audited before subsequent consumption. |
| Rollout runtime | Disclose vLLM/server RNG, cached requests and in-flight generations not proven restorable. |

7A's BF16 export is weights only. Its full checkpoints were intentionally discarded;
7B needs a newly generated full checkpoint, not the exported model as resume state.

## Durable retention and experiment

Use a private Hugging Face artifact repository and direct cloud transfers. Manifest
both ranks, extra state, data progress, topology, versions and file hashes. Record
the Hub commit. Logs/receipts may be copied locally; full state need not pass through
a laptop. Keep one bounded recovery checkpoint within available private storage.

1. Run a bounded baseline; save a checkpoint before its final step and retain a
   continuation reference with state audits and next source indices.
2. Run a controlled-interruption trial. Interrupt the driver/job after a complete
   checkpoint is available, using framework completion evidence rather than an
   arbitrary sleep. Distinguish planned interruption from unexpected failure.
3. Upload the complete checkpoint directly to the Hub. The 7A uploader requires
   job success; interrupted-run retention needs an explicit checkpoint-completeness
   path rather than blindly reusing that success-only helper.
4. Start a fresh Ray runtime on the same node. Download the pinned artifact into
   a fresh directory, verify hashes and two-rank compatibility, and resume from
   that restored copy rather than the original checkpoint on disk.
5. Invoke verl's native full-state resume, audit restoration before new updates,
   then complete another rollout/update/evaluation/checkpoint cycle.

This establishes fresh-runtime recovery on the same host, not replacement-node
recovery. The latter requires a separate cloud allocation. An uninterrupted
continuation is a state/data reference, not a promise of identical sampled outputs.

Measure checkpoint/upload, download/integrity, startup, state-load completion and
first resumed update separately. State timing boundaries and cache conditions.
Durable artifacts must remain readable after producer exit.

## Prepared implementation

`part7B.sh` reuses the 7A stack and delegates phases to `run_7b.py` through verl's
TaskRunner extension point. Thin hooks compare all rank-local model/Adam bytes,
scheduler and saved worker RNG after native load, then trainer step/data state
before generation. A planned stop requires native checkpoint completion; the
experiment restores from a fresh, hash-verified pinned Hub download. Review also
requires actual sharded updates and matching next source indices. Ray nodes,
resources, actors/placement groups, logs and separate timing scopes are recorded.
Checkpoint and lightweight evidence are retained directly in a private Hub repo.

CPU validation covers integrity, hook delegation/error handling, RNG preservation,
evidence gates and real composition against the exact pinned upstream YAML.
Validation: 31 targeted CPU tests and five Hub helper tests passed; shell/CLI,
syntax/docstrings and whitespace checks passed.
Tensor deserialization, GPU hook behavior, actual Ray actor inspection, Hub
transfers and recovery passed the reviewed two-A100-80GB cloud experiment. Driver-process
RNG and vLLM server state are explicitly outside the supported restoration claim.
The initial runner requires 100 GiB free disk and retains its intermediate copies.

## Implementation sequence

1. **Design/source review:** complete at planning scope in this increment.
2. **CPU preparation:** thin runner/configuration, manifest/restore validation and
   minimum cloud-only state-audit hooks around native save/load (prepared). Check synthetic
   missing shards/data, hash changes, topology mismatch and resume configuration.
   Never load model checkpoint tensors locally; preserve the 7A runner.
3. **Cloud verification:** one shell entry point for environment reuse/setup,
   authentication, baseline/interruption, retention, restore and evidence capture.
   Agree the live hardware offer and spending cap before renting; an old proposed
   cap does not authorize provisioning. No new instance is needed for CPU work.
4. **Review/reassess:** verify each restoration claim and placement from evidence,
   document unsupported state, update README/PLAN and reassess before 7C.

Acceptance requires cloud recovery audits. A resume flag, load message
or file listing alone is insufficient. Capture image/model/data/artifact identity,
exceptions and limitations. This document does not authorize paid resources;
follow the current Git workflow in [AGENTS.md](../AGENTS.md).

## Reviewed outcome

The retained `recovery_execution_20261011T022932Z_Ponp8Z` has successful baseline,
planned step-2 interruption and fresh-runtime step-3 continuation. Two rank-local
model/Adam/scheduler/saved worker RNG audits and trainer step/data fingerprints
match exactly. The next source batch matches the baseline. Actual sharding,
resumed optimizer calls, final evaluation/checkpoint and private Hub receipts are
retained; identities and timing follow below.
Local evidence excludes full tensor payloads, which remain on the Hub. This
completes the bounded same-host experiment; driver/vLLM RNG and replacement-node
recovery remain outside its supported claims.

### Retained identities and timing

Private dataset: `sclion/part7-7b-recovery-execution-20261011T022932Z-Ponp8Z`.
Checkpoint commit: `f270b988649abdd9d461baad8e654ecd2eb44dfd`.
Evidence commit: `e1df90574ae7acf70cfef67ee0b282b1a92878e9`.
The 1,290 lightweight local files (~5.8 MiB) exclude checkpoint tensors.
Each rank recorded 338 sharded parameter tensors and 6/4/2 optimizer calls
for baseline/interruption/resume. Restored step 3 consumed source indices
`[78, 536, 279, 461]`, matching baseline, from `restored/global_step_2`.
The interrupted step-2 rollout dump is intentionally absent after the complete
checkpoint; final resumed rollout/evaluation/checkpoint succeeded.

Upload: 82.0 s; download plus integrity: 35.4 s. Native load: 7.55–7.59 s/rank;
audit overhead: 20.58–20.60 s; audit to first optimizer update: 22.87–22.88 s.
These reflect the tested host/cache/network, not production or cold-start timing.
Distinct Ray node IDs/worker PIDs prove fresh runtimes on the same physical host.
The foreground-authentication fix was not exercised by this run, which used a
saved-login workaround; later workflow authentication is documented in runbooks.
