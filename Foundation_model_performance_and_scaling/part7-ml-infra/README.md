# Part 7 — ML Infrastructure

Distributed post-training and model serving on a shared Ray platform, carrying
forward Qwen2.5-Math-1.5B and MATH from Part 5.

**Status:** core 7A–7D is complete at the measured scope: two-rank sharded
post-training, same-host checkpoint recovery, Kubernetes training and single-GPU
serving with same-node worker recovery. Optional 7E has a native verl SFT launcher,
data adapter and CPU-tested resume audits for rank state, trainer step and
queued loader state. A passive native train-batch receipt contract matches
mid-epoch resume and detects an epoch-boundary divergence in a pinned CPU
fixture. A bounded epoch-resume candidate matches the remaining CPU batches
on both ranks. New checkpoints bind accepted-data epoch geometry from both
rank reports; a pristine-loader validator is CPU-tested. The decision is
now wired into native resume workers and CPU-tested through the pinned handler.
Opt-in actual-batch and pre-call RNG receipts are wired for both phases;
CPU tests exercise strict parent comparison. The native candidate runtime gate is
now separately callable and checks exact critical package/checkout identity;
copied infrastructure/workload source and offline manifest/config identity comparisons are CPU-tested; actual candidate
image build, publication, imports and pod identity are unverified. Actual cloud training and complete recovery
remain pending. Broader
scaling/shared-pool work
remains optional. See [PLAN.md](PLAN.md) for implementation details.

## Roadmap

| Milestone | Capability | Completion evidence |
| --- | --- | --- |
| 7A | verl + FSDP2 + vLLM post-training | Cloud generation, updates, evaluation and checkpointing with verified sharding across at least two training ranks. |
| 7B | Ray placement, observability and recovery | Recorded worker/GPU topology, durable artifacts and tested checkpoint resumption with explicit state-restoration limits. |
| 7C | Kubernetes training through KubeRay RayJob | Reproducible GPU deployment, retained operational evidence and validated recovery. |
| 7D | Ray Serve LLM + vLLM through RayService | Serve an exported 7A checkpoint; measure throughput, TTFT, latency and errors, and demonstrate service recovery. |
| 7E — selected optional work | verl SFT + FSDP2 | Native launcher and rank/step/queued-loader audits CPU-tested; passive batch comparison detects a CPU epoch-boundary mismatch; guarded candidate matches CPU batch streams; producer geometry and native handler cursor policy CPU-tested; optional batch/RNG comparison, baseline completion integrity and bounded two-epoch smoke configuration CPU-tested; digest-pinned native RayJob rendering CPU-tested; actual image/placement, cloud sharding/training and complete recovery pending. |

The shared platform is **Kubernetes → KubeRay → Ray**. Training runs as batch
RayJobs; serving runs as a long-lived RayService. verl manages the RL workload;
7E will reuse verl's dedicated SFT trainer. Training and serving may use separate
pinned environments and run sequentially on a small GPU allocation. These arrows
describe platform management: verl uses Ray as its distributed runtime, while
FSDP2/PyTorch Distributed handles training collectives through NCCL.

## Measured 7A smoke

Qwen2.5-Math-1.5B / MATH: three rollout steps, six optimizer calls per rank,
338 sharded parameter tensors per rank, and 32 fixed evaluation prompts.
The upload run scored 5/32 before and 8/32 afterward; the weights-reload run
scored 9/32 before and 6/32 afterward. These capped, small smoke measurements
verify infrastructure and do not demonstrate reliable model-quality improvement.
Model weights are retained on Hugging Face; full optimizer state was not uploaded.

## Measured 7B recovery

Two A100 80 GB GPUs: controlled interruption after step 2, direct private Hub
retention and pinned download, then step-3 continuation in a fresh Ray runtime.
Both ranks exactly match restored model/Adam/scheduler/saved worker RNG state;
trainer step/data state and the next batch also match. Each rank records 338
sharded parameter tensors and two resumed optimizer calls. Native load took about
7.6 s per rank, with about 20.6 s of audit overhead. Driver/vLLM RNG and
replacement-node recovery are outside this bounded verification.

## Measured 7C Kubernetes recovery

One Lambda VM with two H100 80 GB GPUs: fresh K3s/KubeRay installation, automatic
data staging, GPU preflight, native two-rank training, private Hub checkpoint
retention and pinned restore in distinct RayJob pods/runtimes all passed.
Step-2 state restored and resumed at step 3; optimizer calls per rank were 6/4/2
for baseline/interruption/resume. All four job cleanup checks passed, and small
local evidence was retained. Same-node recovery only; no driver/vLLM RNG,
replacement-node or bitwise-equivalence claim. See [7C results](documents/7C_PLAN.md).

## Measured 7D serving and recovery

Qwen2.5-Math-1.5B, pinned 7A BF16 export; one GPU, one replica, TP=1,
context limit 4096, maximum 16 sequences and GPU memory fraction 0.5.
Ray 2.59.0 / vLLM 0.27.0 / Torch 2.13.0+cu130 served raw MATH prompts.
The initial streaming test used 16 requests, concurrency 4, two warmup requests
and at most 128 output tokens: 16/16 succeeded, 354.8 generated tokens/s,
60.3 ms median client TTFT and 1.34/1.36 s p50/p95 request latency.
After intentional worker deletion, a new worker on the same node restored
inference in 225.6 s; all four post-recovery requests succeeded. Owned cleanup
passed and lightweight evidence was retained before VM release.

These are small client measurements through a VM-local port-forward; they do not
establish model quality, engine inter-token latency or multi-node performance.
The successful final run reused Kubernetes; a single fresh-install-to-finish run
with the final image remains unverified. See [7D results](documents/7D_PLAN.md).

## Reference and validation

The initial reference is Part 5's corrected GRPO-Clip implementation. Framework
integration will explicitly map reward, prompt, estimator, batching and evaluation
semantics. Completion requires retained execution and sharding evidence; matching
Part 5 accuracy or bitwise outputs is not an acceptance criterion.

All model loading, inference, serving and training run on **cloud GPUs**. Local
verification uses static checks and lightweight CPU tests without checkpoints.
Results will report tested configurations and measurement limits; multi-node
scalability and production reliability remain unclaimed.

Parts 1–6 remain preserved. Part 5 modernization is complete, and deferred GSPO
tuning does not block this roadmap. Implementation favors thin adapters and
framework configuration over additional training code.
