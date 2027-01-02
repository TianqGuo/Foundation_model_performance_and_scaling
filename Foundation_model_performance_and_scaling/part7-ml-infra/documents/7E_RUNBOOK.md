# 7E runbook — native verl SFT

Updated: 2026-12-31. Native launcher/configuration, checkpoint integrity and
audited resume-worker wiring have CPU checks. Cloud imports, real
training/sharding, complete recovery, actual image/RayJob execution and E2E remain pending. No new instance is needed yet. See [7E plan](7E_PLAN.md) for acceptance.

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

## Candidate image runtime gate (no model, no GPU)

Reuse the existing 7C CUDA 13 training image recipe and 7A lock for the first
native SFT image candidate rather than maintaining a second dependency stack.
Build only on a separately authorized host, from the reviewed Part 7 tree,
using the digest-resolving `infrastructure/7c_kuberay/build_image.sh` procedure.
Do not run a stale previously built tag: record the new build receipt, exact
source/tree and image configuration ID. Before publishing/submitting a RayJob,
run the **same local image ID** in the candidate container without exposing GPUs:

```bash
# After an authorized build, use its original image_build.json receipt.
python -m infrastructure.7e_sft.image_identity check-local \
  --build "$BUILD_RECEIPT" > local_gate.json
```

The build wrapper snapshots relative paths and SHA-256 for all regular files
in the two copied source trees (`infrastructure/` and `workloads/`) before
building, then rejects changes before issuing its receipt. Generated
`__pycache__` directories are excluded, matching the Docker ignore rules;
unexpected private/artifact paths and links are rejected. Build from a clean
reviewed checkout without datasets, credentials or loose bytecode in those trees.
The native runtime gate independently hashes the files actually in the candidate
container. Both the build and runtime manifests must match each other directly
and the current host checkout exactly, including file membership. The checker
uses the validated build map as its common reference and rechecks the host
after the local runtime or published-manifest checks, before emitting success.
Otherwise a host edit during the potentially slow runtime gate could allow two
different maps to pass against different host snapshots. Run from a stable
reviewed checkout: the before/after comparison is not an atomic filesystem
lock and cannot prove that bytes did not change and revert between snapshots. A stale runner with unchanged
Dockerfile and dependency lock therefore cannot pass. Older receipts without
copied-source hashes require a fresh build/gate. This verifies consistency of
trusted source bytes, not signed Git provenance or a hostile container.

The wrapper checks the build recipe/lock and the local linux/amd64 configuration
ID via Docker inspect, then runs that exact ID with pull disabled, no network,
runc (no NVIDIA runtime or GPU device requests), no host volumes, and the existing
model-free runtime gate. It emits an envelope only after the gate succeeds.
Docker must already be accessible on the authorized host. Retain the original
build receipt, source_manifest.json, local_gate.json, stderr and exit code with the reviewed Git tree.
A correct tag or even a matching package version does not prove the tested
image is the one being deployed.

After **separately authorized publication**, resolve the single-platform
linux/amd64 *image manifest* (not an OCI index or Docker manifest list) and
save its exact raw response body from a registry client as manifest.json.
For an index, resolve the linux/amd64 child and use that child's digest in the
RayJob. Do not pretty-print, normalize or append a newline to the raw bytes.
Compare before rendering:

```bash
python -m infrastructure.7e_sft.image_identity verify-published \
  --build "$BUILD_RECEIPT" --local-gate local_gate.json \
  --image "$REGISTRY_DIGEST" --manifest manifest.json > image_identity.json
```

The raw manifest SHA-256 must equal the digest in REGISTRY_DIGEST; its config
descriptor must equal the local configuration ID that passed the runtime gate.
They are different content addresses. Both comparisons are necessary: hashing
the manifest alone would also accept a different image under a valid digest.
The config and **every** layer descriptor must also be objects with the supported
media type, a full lowercase SHA-256 digest and a nonnegative int64 byte size
(no floats, booleans or missing values). For this candidate, accepted layer
encodings are OCI regular tar/gzip/zstd and Docker schema-2 regular gzip;
foreign/non-distributable layers and arbitrary artifact types are outside this
gate. A valid raw hash is not proof of valid manifest structure. A receipt from
a stale build, failed gate or malformed descriptor is not accepted. This offline
comparison assumes trusted collection of inputs. It does not contact a registry,
fetch/verify referenced blobs, prove publication, authenticate the host or
inspect running pods.
Retain the original manifest and gate files, not just the output JSON.

The JSON explicitly leaves GPU execution and recovery unverified. The build
and real image runtime gate have not yet run; CPU contract tests are not proof
that the full image imports. No paid compute or image publication is authorized
by this command. RayJob rendering is available below; actual submission remains separate work.

## Render the native SFT RayJobs (CPU only)

The 7E renderer reuses 7C's pinned-image, CPU-head and single two-GPU worker
pod topology, shared PVC, existing Hub Secret and optional image pull Secret.
Unlike the 7C RL driver, the native SFT driver itself starts the two local
torchrun processes. Reserving both GPUs through RayJob's
`entrypointNumGpus: 2` places the driver on the GPU worker rather than the
CPU head; Kubernetes requests/limits separately reserve the physical devices.
RayTrain and additional GPU actors are not used. The native launcher still
requires exactly two visible CUDA devices and the reviewed runtime before
downloading a model. See the [Ray Jobs resource documentation](https://docs.ray.io/en/releases-2.49.2/cluster/running-applications/job-submission/sdk.html#specifying-cpu-and-gpu-resources).

Render only after identifying the actual registry manifest digest, prepared
bundle on the PVC, model commit, and selected node. Substitute verified values
for the variables below; these are render commands, not deployment requests.

```bash
P=infrastructure/7e_sft/part7E.sh
# Local JSON manifests: each job has a distinct /workspace/runs/7e/<name>.
bash "$P" render --image "$REGISTRY_DIGEST" --node-name "$NODE" \
  --name sft-baseline --bundle "$PVC_BUNDLE" --model-revision "$MODEL_REVISION" \
  --phase baseline --step 2 --output baseline.json
bash "$P" render --image "$REGISTRY_DIGEST" --node-name "$NODE" \
  --name sft-producer --bundle "$PVC_BUNDLE" --model-revision "$MODEL_REVISION" \
  --phase interrupt --step 2 --output producer.json
bash "$P" render --image "$REGISTRY_DIGEST" --node-name "$NODE" \
  --name sft-resumed --bundle "$PVC_BUNDLE" --phase resume \
  --checkpoint /workspace/runs/7e/sft-producer/checkpoints/global_step_2 \
  --baseline /workspace/runs/7e/sft-baseline --output resumed.json
```

The resume launch reads the already sealed model revision from the producer.
The renderer rejects mutable tags, invalid paths, conflicting phases, and
input/output overlap; existing manifest files cannot be overwritten. The
same immutable image reference is in both pod specs, `PART7_IMAGE`, job
annotation and driver `--expected-image`; a mismatch stops before bundle
read or model/runtime work. This is a consistency check, not attestation that
the registry manifest exists, contains the locally tested image, or was pulled.
The local image configuration ID and the registry manifest digest are distinct;
use the offline identity check above, retain its inputs, and inspect
the running pod image ID before accepting GPU measurements.

CPU tests inspect the rendered topology, phase-specific argv, invalid
controls, actual shell CLI and early mismatch rejection. Set `KUBERAY_CRD`
to the pinned v1.4.2 RayJob CRD for the offline schema test. Live KubeRay API
acceptance, actual worker placement/device visibility, image build/import,
PVC data staging, native GPU execution and retained same-node recovery
are **unverified**. Do not apply these manifests or provision GPU resources
without the separate bounded experiment authorization.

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

Future cloud E2E                              [manifest renderer only]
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
| `render.py` | CPU-only immutable RayJob manifest; two-GPU entrypoint and native phase controls. |
| `image_identity.py` | Local immutable-ID gate and offline raw manifest/config digest comparison (no publication or GPU proof). |
| `runtime_check.py` | Standalone candidate image CLI, copied source, exact critical dependency and checkout origin checks, native APIs and tiny CPU collator. |
| `source_manifest.py` | Deterministic copied-tree content manifest; rejects links and unexpected artifact paths. |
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
remain pending on real GPUs. The optional batch worker now uses the native
trainer in both phases. It records only token/position/mask hashes and Python,
NumPy, Torch CPU and current CUDA RNG-state digests immediately before the
actual `train_batch` call, then writes a receipt only after that call returns.
No peek, random draw, or reseeding is performed by the audit. Do not equate
a matched restored RNG at checkpoint load with a matched RNG at actual use.

After image/runtime and a bounded GPU budget are approved, use the same pinned
source, bundle, model revision and runtime for three **fresh** outputs. Default
four-step workload, checkpoint at step 2; this is a mid-epoch test, not a
cross-epoch GPU test.

For an explicit boundary test, prepare a **separate** bundle. The following
CPU preview uses 8 selected training rows, global batch size 4, exactly 2
accepted batches per epoch, checkpoint at step 2, and 4 total updates over
2 native epochs:

```bash
P=infrastructure/7e_sft/part7E.sh
bash "$P" prepare --output results/7e/verl_boundary_sft \
  --train-count 8 --eval-count 16 --epoch-batches 2 --checkpoint-step 2 --total-steps 4
bash "$P" train --check-config --bundle results/7e/verl_boundary_sft --verl-source "$VERL"
```

Use that same bundle for the three internal cloud commands below (fresh output
directories); compare the first consumed batch at step 3, the first batch of
epoch 2. All 8 rows must survive tokenization and complete-batch trimming.
An overlength exclusion fails the dataset adapter rather than shifting the
checkpoint boundary; inspect the exclusion report and prepare a fresh valid
bundle before retrying. The declared epoch length is checked against the two
actual accepted-row reports and bound to the checkpoint identity with the
planned total-step and checkpoint schedule. Standalone checkpoint verification
requires all recorded workload fields in either the genuine legacy form (no
schedule fields) or the complete cross-epoch form (all three schedule fields).
It rejects partial schedules rather than applying dataclass defaults, and
rejects a cross-epoch saved step beyond the declared total updates during
both sealing and verification. This is a metadata consistency check, not
cryptographic attestation. The producer's temporary stop
limit is not a change to the prepared schedule. The ordinary one-epoch smoke
keeps its original accepted-row floor. CPU config and loader tests do not
establish GPU recovery or cost.

```bash
# Internal cloud command; no paid provisioning is implied.
P=infrastructure/7e_sft/part7E.sh
bash "$P" train --cloud --bundle "$BUNDLE" --verl-source "$VERL" \
  --model-revision "$MODEL_REVISION" --output "$BASELINE" --audit-next-batch 2
bash "$P" train --cloud --bundle "$BUNDLE" --verl-source "$VERL" \
  --model-revision "$MODEL_REVISION" --output "$PRODUCER" --stop-after-step 2
bash "$P" train --cloud --bundle "$BUNDLE" --verl-source "$VERL" \
  --output "$RESUMED" --resume-from "$PRODUCER/checkpoints/global_step_2" \
  --baseline-output "$BASELINE"
```

The parent compares two exact rank receipts from each phase, same workload
and final-step/save/test/epoch schedule, same accepted geometry; resume is
bound to the producer manifest. Baseline must have finished with verified
checkpoints and both receipts. Each launch has a unique run ID shared by its
rank receipts. Only after final checkpoint sealing, the baseline publishes an
atomic successful `run_status.json` with a canonical completion checksum over
the receipts, spec, accepted geometry, exact launch/resolved-config bytes,
output identity and final checkpoint manifest. Retain `batch_audit.json`,
`batch_audit/rank_*.json`, `dataset_reports/`, `launch.json`,
`resolved_config.yaml`, `run_status.json` and the final sealed manifest in the
original baseline directory until comparison. The resumed parent verifies
that checksum before launching workers; legacy audited baselines without it
must be rerun. It verifies the baseline manifest identity, not baseline tensor
bytes (resume loads only the separate producer checkpoint). This detects
accidental corruption or mixed artifacts, not coordinated rewriting of the
completion record and evidence. A missing/malformed receipt, changed batch,
or pre-call RNG discrepancy prevents sealing the resumed run. Inspect `pre_batch_rng_mismatch` by rank/component (a matched
batch may still have different RNG). A state match is not proof of matching
subsequent gradients/weights or actual update quality. An RNG mismatch may
reflect iterator initialization consuming extra random state and requires
diagnosis rather than reseeding to force a passing result. The default
unaudited baseline and rank-only resume modes remain available.

Reproduce the contract with pinned
Torch 2.9.0+cpu, torchdata 0.11.0, TensorDict 0.10.0 and the pinned verl checkout:

```bash
VERL_SFT_SOURCE=/path/to/pinned/verl python -m unittest discover -s tests -p 'test_7e_consumed_batch_audit.py' -v
```

The original negative boundary case remains a regression control. The new
policy matches remaining batches in the pinned native-handler CPU fixture;
run `test_7e_epoch_handler.py` with the same pinned source. Full GPU fit receipt acceptance remains pending. A controlled boundary stop does not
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
