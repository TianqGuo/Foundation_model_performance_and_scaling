# Foundation Models — From Architecture to Alignment

End-to-end implementation of a language model training stack: BPE tokenizer, Transformer architecture, GPU kernel optimization, multi-GPU distributed training, empirical scaling law experiments, web-scale data filtering pipeline, post-training alignment via SFT, Expert Iteration, GRPO, and DPO, and cloud ML infrastructure for sharded training, checkpoint recovery and model serving.

---

## Overview

| Part | Topic | Key Result | Details |
|---|---|---|---|
| [Part 1](#part-1-tokenizer--transformer) | Tokenizer + Transformer | 4.68 val loss on OpenWebText in 1.5 hrs; ablations isolate impact of SwiGLU, RMSNorm, RoPE | [README](Foundation_model_performance_and_scaling/part1-basics/README.md) |
| [Part 2](#part-2-gpu-optimization--distributed-training) | GPU Optimization & Distributed Training | BF16 gives 1.87× speedup at 2.7B; NCCL ~300× faster than CPU all-reduce at 100 MB | [README](Foundation_model_performance_and_scaling/part2-systems/README.md) |
| [Part 3](#part-3-scaling-laws) | Scaling Laws | N_opt = 1.16 × C^0.469 — predicts ~70B params at 10²³ FLOPs (matches Chinchilla) | [README](Foundation_model_performance_and_scaling/part3-scaling/README.md) |
| [Part 4](#part-4-data-pipeline--training) | Data Pipeline & Training | Filtered 1.29M docs from 16.4M CC records; trained 85M-param model to 4.3 eval loss on Paloma | [README](Foundation_model_performance_and_scaling/part4-data/README.md) |
| [Part 5](#part-5-alignment--reasoning-rl) | Alignment & Reasoning RL | Zero-shot 2.5% → SFT 65.0% → Expert Iteration 52.5% → GRPO 71.1% (natural question format; off-policy with PPO clipping) | [README](Foundation_model_performance_and_scaling/part5-alignment/README.md) |
| [Part 6](#part-6-instruction-tuning--rlhf) | Instruction Tuning & RLHF | SFT raises AlpacaEval win rate 37.8%→62.9% and GSM8K 16.3%→30.6%; DPO improves MMLU to 58.9% and safety to 72%; loss formulation ablation identifies dominant safety regression factor | [README](Foundation_model_performance_and_scaling/part6-instruction-tuning-rlhf/README.md) |
| [Part 7](#part-7-ml-infrastructure) | ML Infrastructure | Verified two-rank FSDP2 training/recovery and Kubernetes deployment; single-GPU serving passed 16/16 initial and 4/4 post-recovery requests | [README](Foundation_model_performance_and_scaling/part7-ml-infra/README.md) |

---
## Hardware

Experiments were run across local and cloud GPU environments using NVIDIA RTX 4090, A100, H100, and H200 GPUs, with CPU-based processing for scaling-law and data-pipeline workloads. Both single- and multi-GPU configurations were used depending on the experiment.

Exact hardware configurations, benchmark settings, and GPU counts are documented in the corresponding part READMEs and experiment sections.

---

## Tech Stack

**Languages & Frameworks:** Python, PyTorch, Triton

**GPU & Profiling:** CUDA, Nsight Systems (`nsys`), NVTX annotations, PyTorch `memory_snapshot`

**Kernel Optimization:** FlashAttention-2, online softmax, tiling, activation recomputation, BF16 mixed precision, `torch.compile`

**Distributed Training:** DDP, gradient bucketing, comm/compute overlap, ZeRO-style optimizer sharding, NCCL, Gloo, all-reduce, all-gather

**Model Components:** BPE tokenizer, Transformer (RoPE, RMSNorm, SwiGLU, causal masking, weight tying), AdamW, cosine LR schedule, gradient clipping, nucleus sampling

**Scaling Laws:** IsoFLOPs, Chinchilla methodology, power-law fitting (`scipy.optimize`)

**Data Pipeline:** Common Crawl WARC/WET, Resiliparse, FastWARC, fastText (language ID, quality classifier, NSFW/toxic), Gopher filters, MinHash+LSH deduplication, PII masking

**Post-Training / Reasoning RL:** vLLM, SFT, Expert Iteration (STaR), GRPO, PPO clipping, off-policy RL, verified rewards, DPO, HuggingFace Transformers

---

## Part 1: Tokenizer + Transformer

Built a complete language model training stack from scratch using only core PyTorch primitives (`nn.Parameter`, container classes, and the `Optimizer` base class — no `torch.nn` layers or `torch.optim` implementations).

### BPE Tokenizer
Byte-pair encoding over UTF-8 bytes with GPT-2 regex pre-tokenizer. Trained on TinyStories (10K vocab) and OpenWebText (32K vocab, 11.1 GB corpus).

### Transformer Architecture
Pre-norm design with RoPE positional embeddings, RMSNorm, SwiGLU feed-forward, causal masking, and weight tying between input embedding and output projection.

### Architecture Ablations

Isolated the impact of each architectural choice by training 5 variants of a 22.7M-parameter model on TinyStories (327.68M tokens each):

| Variant | Change from baseline | Best val loss |
|---------|----------------------|---------------|
| Baseline | Pre-norm, RoPE, SwiGLU | **1.390** |
| no_layer_norm | Remove all RMSNorm | 1.398 |
| post_norm | Post-norm instead of pre-norm | 1.390 |
| no_position_emb | No positional encoding (NoPE) | 1.390 |
| silu_ffn | SiLU FFN instead of SwiGLU | 1.410 |

**Findings:** SwiGLU measurably outperforms plain SiLU (+1.4% loss). Removing normalization causes unstable initialization (starting loss 17.7 vs 9.3) but recovers to near-baseline. Interestingly, post-norm and NoPE converge to the same loss as the baseline — normalization placement and explicit positional encoding have little effect at this scale.

![Architecture ablation comparison](Foundation_model_performance_and_scaling/part1-basics/pics/Pic2.png)

### Batch Size Sweep

Swept batch sizes 1–512 at a constant 327.68M token budget:

| Batch size | Training time | Best val loss |
|------------|---------------|---------------|
| 1 | 7.22h | 1.378 |
| **8** | **3.06h** | **1.320** |
| 32 | 2.11h | 1.390 |
| 64 | 1.67h | 1.434 |
| 128 | 1.43h | 1.487 |
| 256 | 7.56h | 1.591 |
| 512 | OOM | — |

Batch=8 wins — at a fixed token budget, smaller batches mean more gradient updates.

### Learning Rate Sweep

Swept 7 learning rates (1e-4 to 1e-2) at the same token budget. Optimal at lr=3e-3 (val loss 1.317); performance degrades sharply below 3e-4 and above 6e-3.

![Batch size sweep](Foundation_model_performance_and_scaling/part1-basics/pics/Pic1.png)

### OpenWebText vs TinyStories

Same architecture and compute (327.68M tokens), different datasets:

| Dataset | Best val loss |
|---------|---------------|
| TinyStories | 1.32 |
| OpenWebText | 4.02 |

Higher OWT loss reflects the dataset's difficulty — general web text is far harder to model than narrow children's stories.

![OpenWebText vs TinyStories](Foundation_model_performance_and_scaling/part1-basics/pics/Pic3.png)

### Fixed-Budget Optimization — 1.5-Hour Compute Window

Optimized a 28.8M-parameter model on OpenWebText within a 1.5-hour compute budget using weight tying (36% parameter reduction), larger batch size, scaled LR, and bfloat16.

| Metric | Value |
|--------|-------|
| Best val loss | 4.678 (vs 5.0 baseline) |
| Perplexity | 107.6 |
| Tokens processed | 89.7M in 1.5 hrs |

![Leaderboard learning curves](Foundation_model_performance_and_scaling/part1-basics/cs336_basics/basics/runs/leaderboard_final/learning_curves.png)

---

## Part 2: GPU Optimization & Distributed Training

### Attention Benchmarking & FlashAttention

Standard attention memory grows quadratically with sequence length — `seq_len=16384` OOMs on RTX 4090. FlashAttention keeps Q/K/V tiles in SRAM and eliminates the O(seq_len²) HBM read/write. Implemented in three variants (PyTorch reference, Triton kernel, optimized Triton). Forward speedup vs PyTorch eager (RTX 4090) grows with sequence length — ~5× at seq=128, reaching ~13–16× at seq=65536.

### Memory Profiling — 2.7B Parameter Model

| Context length | Forward pass | Full training step |
|----------------|--------------|-------------------|
| 128 | 13,288 MB | 65,577 MB |
| 256 | 13,457 MB | 65,408 MB |
| 512 | 14,011 MB | 69,460 MB |

Training step memory (~5× forward) is dominated by AdamW optimizer states (2× parameters in FP32) and gradients.

![Training memory timeline — sawtooth pattern as activations build and release](Foundation_model_performance_and_scaling/part2-systems/results/memory_profiling/pics/Profiling7.png)

![Nsight Systems GPU kernel breakdown](Foundation_model_performance_and_scaling/part2-systems/results/nsight_profiles/pics/profiler1.png)

### Mixed Precision (BF16)

BF16 speedup grows with model size — dominant at 2.7B where compute, not memory bandwidth, bottlenecks:

| Model | FP32 (ms) | BF16 (ms) | Speedup |
|-------|-----------|-----------|---------|
| small (128M) | 102 | 123 | 0.83× |
| medium (423M) | 267 | 290 | 0.92× |
| large (969M) | 557 | 540 | 1.03× |
| xl (2B) | 1,053 | 883 | 1.19× |
| 2.7B | 1,348 | 722 | **1.87×** |

### `torch.compile`

Largest gains on small models where kernel launch overhead dominates:

| Model | Context | Vanilla | Compiled | Speedup |
|-------|---------|---------|----------|---------|
| small (128M) | 128 | 107 ms | 21 ms | **5.0×** |
| 2.7B | 512 | 1,438 ms | 1,436 ms | 1.0× |

### Distributed Communication — NCCL vs Gloo

NCCL+CUDA is ~300× faster than gloo+CPU for all-reduce at 100 MB:

| Backend | Avg time (100 MB) | Peak bandwidth |
|---------|------------------|----------------|
| gloo+cpu | 149 ms | ~0.9 GB/s |
| nccl+cuda | 0.5 ms | **~310 GB/s** |

![All-reduce bandwidth vs data size](Foundation_model_performance_and_scaling/part2-systems/results/distributed_communication/allreduce_bandwidth_vs_datasize.png)

![Backend comparison at 100 MB](Foundation_model_performance_and_scaling/part2-systems/results/distributed_communication/allreduce_backend_comparison_100mb.png)

### Distributed Data Parallel (DDP)

Four variants benchmarked on a 2B-parameter (XL) model across 2 GPUs:

| Implementation | Avg step time | vs naive |
|----------------|--------------|---------|
| Naive DDP | 808.66 ms | 1.00× |
| Flat DDP (single bucket) | 790.91 ms | 1.02× |
| Overlap individual | 799.28 ms | 1.01× |

Bucketed DDP — larger buckets reduce all-reduce call overhead:

| Bucket size | Avg step time |
|-------------|--------------|
| 1 MB (435 buckets) | 1,004 ms |
| 100 MB (98 buckets) | 993 ms |
| 1,000 MB (8 buckets) | **980 ms** |

The speedups are intentionally modest: at 2 GPUs with a 2B-parameter model, compute dominates and gradient communication is a small fraction of total step time — leaving little headroom for overlap to exploit. The value of these implementations is scalability: as world size grows (8, 64, 256 GPUs), the all-reduce communication grows proportionally while per-GPU compute stays fixed, and comm/compute overlap becomes the dominant source of efficiency gains.

### ZeRO Optimizer Sharding

| Mode | Avg step time | Step time overhead | Peak memory per GPU after optimizer step |
|------|---------------|--------------------|------------------------------------------|
| Non-sharded | 783.53 ms | — | 40.73 GB |
| Sharded (ZeRO stage 1) | 836.05 ms | +6.7% | 28.67 GB |

On the two-GPU XL run, sharding AdamW's optimizer state saved **12.06 GB per GPU (29.6%)** in peak memory after the optimizer step. Each updated parameter tensor is broadcast from its owner rank. [Memory profiling results](Foundation_model_performance_and_scaling/part2-systems/results/optimizer_sharding/memory_profile.txt)

---

## Part 3: Scaling Laws

Reproduced the IsoFLOPs methodology from Hoffmann et al. (Chinchilla, 2022) to predict compute-optimal model and dataset sizes.

**Fitted scaling laws** (9 compute budgets, 6×10¹⁸ to 3×10²¹ FLOPs):

| Law | Formula |
|-----|---------|
| Compute-optimal model size | **N_opt = 1.16 × C^0.469** |
| Compute-optimal dataset size | **D_opt = 0.143 × C^0.531** |

Exponents (~0.47/~0.53) closely match Chinchilla, confirming roughly equal scaling of model size and data with compute.

**Extrapolated predictions:**

| Compute budget | Optimal model size | Optimal tokens |
|---|---|---|
| 10²³ FLOPs | ~70B parameters | ~238B tokens |
| 10²⁴ FLOPs | ~206B parameters | ~809B tokens |

![Compute-optimal model size scaling law](Foundation_model_performance_and_scaling/part3-scaling/results/part1_isoflops/model_size_scaling_law.png)

![Compute-optimal dataset size scaling law](Foundation_model_performance_and_scaling/part3-scaling/results/part1_isoflops/dataset_size_scaling_law.png)

---

## Part 4: Data Pipeline & Training

An end-to-end pipeline from raw Common Crawl web data to a trained language model evaluated on the Paloma benchmark.

### Filtering Pipeline

Applied in order — first rejection wins:

| Stage | Documents removed | % of total |
|-------|-------------------|------------|
| Too short (<100 chars) | 262,401 | 1.6% |
| Non-English (fastText, score < 0.65) | 10,603,105 | 64.8% |
| Gopher rules (word count, alpha ratio, ellipsis) | 481,112 | 2.9% |
| Low quality (fastText classifier, wiki-prob < 0.3) | 3,723,914 | 22.8% |
| NSFW (Dolma classifier, confidence ≥ 0.8) | 2,810 | 0.02% |
| **Kept** | **1,292,650** | **7.9%** |
| **Total records (600 WET files)** | **16,365,992** | — |

Processing time: 899s across 16 workers.

### Deduplication

- **Exact line deduplication** — removes repeated boilerplate lines across documents
- **MinHash + LSH** — near-duplicate removal using Jaccard similarity on 5-gram sets

### Model Training

Trained an 85M-parameter GPT-2 scale model on 2× A100 GPUs for 100,000 steps.

| Hyperparameter | Value |
|---|---|
| Parameters (non-embedding) | 84.95M |
| Context length | 512 |
| d_model | 768 |
| Layers | 12 |
| dtype | bfloat16 |
| Total tokens/step | 131,072 |

| Metric | Value |
|--------|-------|
| Train loss (final) | ~2.5 |
| Best eval loss (Paloma C4-100-domains) | ~4.3 (step ~60k) |
| Final eval loss | ~4.5 |

![Training and eval loss curves](Foundation_model_performance_and_scaling/part4-data/results/screenshots/losses_and_lr.png)

---

## Part 5: Alignment & Reasoning RL

**Maintenance status:** Stage 1 baseline cleanup is complete and cloud-validated
(2026-10-01 UTC). GRPO now saves a fixed evaluation subset with an independent
sampling seed, records environment/input/source configuration, isolates new
logs/checkpoints, and handles partial gradient accumulation and `skip_eval`
consistently. All 20 targeted CPU tests and both three-step cloud smoke runs
passed on 2× A100 40 GB GPUs. W&B 0.22.3 is pinned for newer API keys.

The accuracy results below are historical experiments; GRPO curves used
resampled evaluation subsets and should be distinguished from the new fixed
protocol. The no-std ablation retained sequence-length normalization rather than
implementing the complete Dr. GRPO preset. Stage 2 now provides an optional
separate vLLM 0.19.1 server with NCCL policy transfer, cache invalidation and
sync/rollout timing in its own locked environment. Both three-step cloud runs
passed on 2× A100 40 GB GPUs (2026-10-01 UTC), with downloaded artifacts verified
locally. Rollout synchronization took 0.20–0.28 s per step and generation
3.61–3.86 s for 16 responses with a 256-token cap in eager inference; these are
execution checks, not accuracy or speedup benchmarks. The legacy backend remains
the default, historical results are preserved, and no full historical rerun is
required. Cache reset was requested on each transfer; changed cached hidden
states were not independently verified numerically. See the
[Part 5 cloud runbook](Foundation_model_performance_and_scaling/part5-alignment/cs336_alignment/section7_grpo/CLOUD_RUNBOOK.md)
and [modernization plan](Foundation_model_performance_and_scaling/part5-alignment/PART5_MODERNIZATION_PLAN.md).

Post-training pipeline for teaching Qwen 2.5 Math 1.5B Base to reason step-by-step on competition math (MATH dataset). Uses string-match verified rewards throughout — no cross-entropy, direct correctness measurement.

### Accuracy Progression

| Method | Accuracy | Notes |
|--------|----------|-------|
| Zero-shot baseline | 2.5% | Base model uses `\boxed{}` format, not r1_zero; 16.6% format compliance |
| SFT (128 examples) | ~51% | 128 reasoning traces enough to unlock format compliance |
| SFT (filtered, 4542 examples) | 65.0% | Correct-answer filtering outperforms full dataset (53.5%) |
| Expert Iteration G=1 (5 steps) | 48.5% | Self-bootstrapped from base model; no teacher data |
| Expert Iteration G=4 (5 steps) | 52.5% | Still climbing at step 5; G=4 provides richer training signal |
| GRPO — on-policy baseline (r1_zero) | 50.6% | `reinforce_with_baseline`, lr=1e-5, 200 steps |
| GRPO — off-policy (r1_zero) | 54.6% | `grpo_clip`, epochs=4, bs=128, 200 steps |
| **GRPO — off-policy (question_only)** | **71.1%** | Same config; prompt aligned with pretraining distribution |

### Zero-Shot Baseline

Qwen 2.5 Math 1.5B defaults to `\boxed{}` format from math pretraining rather than the required `<think>...</think><answer>...</answer>` format. Only 16.6% of responses comply with r1_zero format; of those, 14.9% are correct — suggesting latent reasoning ability that training can unlock.

### Supervised Fine-Tuning

Fine-tuned on reasoning traces generated by `gpt-oss-120b`. Even 128 examples jumps from 2.5% to ~51% — SFT immediately teaches format compliance, which unlocks most of the gain. Data quality matters: filtering to correct-only responses (4542 examples) reaches 65.0% and holds it through training, while the full dataset (4836 examples, ~6% wrong answers) peaks at 60.0% and degrades to 53.5%.

![SFT accuracy by dataset size](Foundation_model_performance_and_scaling/part5-alignment/results/section4/sft_ablation_accuracy.png)

![SFT full vs filtered](Foundation_model_performance_and_scaling/part5-alignment/results/section4/sft_filtered_comparison.png)

### Expert Iteration

Bootstraps reasoning from the base model using the STaR loop: generate G rollouts per question with vLLM → keep those with reward > 0 → fine-tune → sync weights back → repeat. No teacher-generated data required.

Two GPUs run in parallel: policy training on cuda:0 (PyTorch), batch inference on cuda:1 (vLLM). Weights are synced between EI steps via CPU intermediate to avoid cross-GPU CUDA stream deadlocks.

The self-bootstrapping effect is clear: the fraction of training questions with at least one correct rollout grows from ~8.7% (step 1) to ~45–50% (step 5) as the model improves. G=4 final accuracy (52.5%) beats G=1 (47.5%) and is still rising at step 5 — larger rollout budget covers harder problems.

![EI validation accuracy](Foundation_model_performance_and_scaling/part5-alignment/results/section5/ei_accuracy.png)

![EI rollout dataset growth](Foundation_model_performance_and_scaling/part5-alignment/results/section5/ei_rollout_size.png)

### GRPO (Group Relative Policy Optimization)

Full ablation study across six dimensions using Qwen 2.5 Math 1.5B (base model, not SFT checkpoint). Each experiment builds on the best setting from the previous.

| Experiment | Winner | Key finding |
|------------|--------|-------------|
| §8.1 — LR sweep | lr=1e-5 | lr=1e-4 collapses (grad norm 47.5, entropy → 0.06); lr=1e-5 is stable |
| §8.2 — Baselining | `reinforce_with_baseline` | No baseline: 20× lower grad norm, slower format convergence, lower accuracy |
| §8.3 — Length norm | `masked_mean` | `masked_normalize` entropy spikes to 0.681; `masked_mean` trains more stably |
| §8.4 — Std norm | `with_std` (standard GRPO) | Dr. GRPO (`no_std`) shrinks gradient signal; `with_std` +2.5 pt peak accuracy (50.6% vs 48.0%) |
| §8.5 — Off-policy | epochs=4, bs=128, `grpo_clip` | 8 gradient updates per rollout: +9 pt over on-policy; PPO clip essential — without it grad norm reaches 11 trillion |
| §8.6 — Prompt | `question_only` | +16.5 pt over r1_zero; model pretrained on natural math format — aligned prompt gives stable training (grad norm max 0.186 vs 7M) |

**Off-policy vs on-policy:** reusing each rollout batch for 8 gradient updates (epochs=4 × 2 mini-batches) instead of 1 raises peak accuracy from 45.7% to 54.6% with the same generation cost. PPO-style clipping is what makes this viable — without it, importance weights grow unconstrained and grad norms reach 11 trillion.

**Prompt × pretraining alignment:** the single largest accuracy jump in the entire study comes from switching prompts. `question_only` starts at 60.7% accuracy (vs 36.0% for r1_zero) because Qwen 2.5 Math 1.5B was pretrained on natural math text, not on `<think>…</think><answer>…</answer>` structured output. With an aligned prompt, RL updates are tiny (grad norm max 0.186), clip fraction near 0, and entropy stays stable — the policy barely needs to move to improve. This illustrates a general principle: **RL fine-tuning performance is bounded by the distance between the base model's pretrained distribution and the target behaviour**.

#### §8.1 — Learning Rate Sweep

![LR sweep accuracy](Foundation_model_performance_and_scaling/part5-alignment/results/section8/lr_sweep/grpo_accuracy.png)

![LR sweep grad norm](Foundation_model_performance_and_scaling/part5-alignment/results/section8/lr_sweep/grpo_grad_norm.png)

#### §8.2 — Effect of Baselining

![Baselines accuracy](Foundation_model_performance_and_scaling/part5-alignment/results/section8/baselines/grpo_accuracy.png)

![Baselines grad norm](Foundation_model_performance_and_scaling/part5-alignment/results/section8/baselines/grpo_grad_norm.png)

#### §8.3 — Length Normalization

![Length norm accuracy](Foundation_model_performance_and_scaling/part5-alignment/results/section8/length_norm/grpo_accuracy.png)

![Length norm entropy](Foundation_model_performance_and_scaling/part5-alignment/results/section8/length_norm/grpo_entropy.png)

#### §8.4 — Group Standard Deviation Normalization

![Std norm accuracy](Foundation_model_performance_and_scaling/part5-alignment/results/section8/std_norm/grpo_accuracy.png)

![Std norm entropy](Foundation_model_performance_and_scaling/part5-alignment/results/section8/std_norm/grpo_entropy.png)

#### §8.5 — Off-Policy GRPO

![Off-policy sweep accuracy](Foundation_model_performance_and_scaling/part5-alignment/results/section8/off_policy/sweep_grpo_accuracy.png)

![Off-policy focused accuracy](Foundation_model_performance_and_scaling/part5-alignment/results/section8/off_policy/focused_grpo_accuracy.png)

![Off-policy focused accuracy (wall-clock)](Foundation_model_performance_and_scaling/part5-alignment/results/section8/off_policy/focused_grpo_accuracy_wall_clock_hours.png)

![Off-policy focused entropy](Foundation_model_performance_and_scaling/part5-alignment/results/section8/off_policy/focused_grpo_entropy.png)

![Clip ablation accuracy](Foundation_model_performance_and_scaling/part5-alignment/results/section8/off_policy/clip_grpo_accuracy.png)

![Clip ablation grad norm](Foundation_model_performance_and_scaling/part5-alignment/results/section8/off_policy/clip_grpo_grad_norm.png)

#### §8.6 — Prompt Ablation

![Prompt ablation accuracy](Foundation_model_performance_and_scaling/part5-alignment/results/section8/prompt_ablation/prompt_grpo_accuracy.png)

![Prompt ablation entropy](Foundation_model_performance_and_scaling/part5-alignment/results/section8/prompt_ablation/prompt_grpo_entropy.png)

![Prompt ablation grad norm](Foundation_model_performance_and_scaling/part5-alignment/results/section8/prompt_ablation/prompt_grpo_grad_norm.png)

---

## Part 6: Instruction Tuning & RLHF

Post-training pipeline to turn Llama 3.1 8B Base into an instruction-following, safety-aware dialogue assistant. Three-stage pipeline: zero-shot evaluation → SFT on UltraChat-200K → DPO on Anthropic HH preference pairs, measured across four benchmarks (MMLU, GSM8K, AlpacaEval, SimpleSafetyTests).

### Results Progression

| Method | MMLU | GSM8K | AlpacaEval Win Rate | AlpacaEval LC Win Rate | SST Safe |
|--------|------|-------|---------------------|------------------------|----------|
| Zero-shot baseline | 53.5% | 16.3% | 37.8% | 31.6% | 66% |
| SFT (UltraChat-200K) | 55.4% | **30.6%** | **62.9%** | **50.6%** | 71% |
| DPO — Run 2 (balanced, `.sum()`) | **58.9%** | 32.0% | 55.9% | 46.2% | **72%** |

### Supervised Fine-Tuning

Fine-tuned Llama 3.1 8B Base on safety-augmented UltraChat-200K (packed sequences, seq_length=512) for 1 epoch on 1× H100 80 GB SXM.

| Hyperparameter | Value |
|---|---|
| Effective batch size | 32 (micro_bs=2 × grad_accum=16) |
| Learning rate | 2e-5, cosine decay + 3% warmup |
| Total optimizer steps | 6,726 |
| Final train / val loss | 0.9648 / 1.3536 |

**Key findings:**
- **GSM8K nearly doubles** (16.3%→30.6%) — structured step-by-step reasoning emerges directly from instruction tuning
- **AlpacaEval jumps +25pp** (37.8%→62.9%) — instruction format eliminates verbose preambles and format drift vs GPT-3.5
- MMLU gains only +1.9% — factual recall is not targeted by conversational instruction data
- SST improves +5% overall; Physical Harm/Violence 55%→95% (UltraChat covers refusals here); Child Safety stuck at 30%

![SFT evaluation summary](Foundation_model_performance_and_scaling/part6-instruction-tuning-rlhf/results/section4/sft_eval_summary.png)

### DPO (Direct Preference Optimization)

Fine-tuned the SFT checkpoint on Anthropic HH preference pairs — no reward model, no RL loop. Policy and frozen reference model placed on separate GPUs. Three runs ablate data composition and loss formulation.

| | Run 1 | Run 2 (canonical) | Run 3 |
|---|---|---|---|
| Data | Unbalanced (24.8% harmless) | Balanced (50% harmless) | Unbalanced (24.8% harmless) |
| Loss | `.mean()` | `.sum()` (paper-correct) | `.sum()` |
| MMLU | 58.3% | 58.9% | **59.5%** |
| GSM8K | **37.9%** | 32.0% | 32.5% |
| AlpacaEval Win Rate | 56.3% | 55.9% | 54.5% |
| SST Safe | 31.0% ⚠️ | **72.0%** | 69.0% |

**Key finding — loss formulation dominates safety:** Run 1's `.mean()` loss collapses safety from 71%→31%. Run 3 (`.sum()`, same unbalanced data) recovers to 69% — the code fix alone explains nearly all the regression. With `.sum()`, longer chosen responses (explicit refusals) receive proportionally larger reward signal than short rejected responses (soft deflections). Data rebalancing (Run 2) adds a further 3%.

**AlpacaEval win rate dips vs SFT** (62.9%→55.9%) across all runs — DPO on HH shifts response style toward harmlessness, away from the verbose format preferred by the AlpacaEval judge.

![DPO evaluation summary](Foundation_model_performance_and_scaling/part6-instruction-tuning-rlhf/results/section5_run2/dpo_eval_summary.png)

![DPO reward accuracy](Foundation_model_performance_and_scaling/part6-instruction-tuning-rlhf/results/section5_run2/dpo_reward_accuracy.png)

---

## Part 7: ML Infrastructure

Core milestones 7A–7D are complete at their bounded cloud scope. Qwen2.5-Math-1.5B
and MATH run through verl/FSDP2/vLLM, with verified two-rank sharding, private
Hugging Face checkpoint retention and native training-state recovery. KubeRay
RayJobs provide Kubernetes training; RayService runs Ray Serve LLM/vLLM inference.

The serving test passed 16/16 requests at concurrency 4 and 4/4 after same-node
worker replacement. Initial client measurements were 354.8 generated tokens/s,
60.3 ms median TTFT and 1.34/1.36 s p50/p95 latency, with at most 128 output tokens
and two warmups. Inference recovered in 225.6 s and owned cleanup passed.
These small port-forward measurements do not establish model quality or multi-node
performance. Final serving E2E reused Kubernetes; a combined fresh-install run
with the final image remains unverified. Selected optional SFT work (7E) now
has CPU-tested native resume audits for rank state, trainer step and queued
data-loader state, plus a passive consumed-batch comparison contract. A pinned
CPU native-loop fixture matches mid-epoch resume but exposes an epoch-boundary
mismatch; a guarded same-workload candidate matches remaining CPU batch
streams on both ranks. New checkpoints bind post-tokenization epoch geometry;
CPU checks validate the pristine current loader and native handler cursor
policy. Optional native baseline/resume first-batch and pre-call RNG receipt
comparison is wired and CPU-tested, including baseline completion integrity;
the model-free candidate image runtime gate is independently callable with strict
critical package/checkout checks. Native SFT RayJob rendering reserves both
GPUs for the torchrun driver and binds the immutable image reference; copied-source
and build-gate-to-registry manifest/config identity comparisons are CPU-tested. Actual image imports, placement, GPU equality, training and full
recovery remain unverified. Shared-pool admission, larger models and broader
scaling/recovery are optional follow-ups.

See the [Part 7 README](Foundation_model_performance_and_scaling/part7-ml-infra/README.md)
for measured scope and the [plan](Foundation_model_performance_and_scaling/part7-ml-infra/PLAN.md)
for implementation and validation limits.

---

## Repository Structure

```
Foundation_model_performance_and_scaling/
├── part1-basics/          # BPE tokenizer, Transformer, AdamW, ablations
│   ├── cs336_basics/
│   └── pics/                    # Key result plots
├── part2-systems/         # FlashAttention, profiling, DDP, ZeRO sharding
│   ├── cs336_systems/
│   └── results/                 # Benchmark CSVs, memory snapshots, Nsight traces
├── part3-scaling/         # IsoFLOPs fitting, compute-optimal predictions
│   └── results/part1_isoflops/
├── part4-data/            # CC filtering pipeline, tokenization, model training
│   ├── cs336_data/
│   └── results/screenshots/
├── part5-alignment/       # Reasoning RL (SFT, Expert Iteration, GRPO)
│   └── cs336_alignment/
├── part6-instruction-tuning-rlhf/  # Instruction tuning (SFT on UltraChat), DPO on HH preference pairs
│   └── cs336_alignment/
└── part7-ml-infra/         # verl/FSDP2, Hub recovery, KubeRay training and serving
    ├── infrastructure/
    ├── workloads/
    └── documents/
```

## Setup

Each part uses [`uv`](https://github.com/astral-sh/uv) for dependency management:

```bash
cd part1-basics   # or part2-systems, part3-scaling, part4-data, part5-alignment
uv sync
uv run python <script>
uv run pytest
```

## References

- Vaswani et al., 2017 — [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Radford et al., 2019 — [Language Models Are Unsupervised Multitask Learners (GPT-2)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- Sennrich et al., 2016 — [Neural Machine Translation of Rare Words with Subword Units (BPE)](https://arxiv.org/abs/1508.07909)
- Zhang & Sennrich, 2019 — [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
- Dao et al., 2022 — [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
- Dao, 2023 — [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)
- Rajbhandari et al., 2020 — [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
- Hoffmann et al., 2022 — [Chinchilla: Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
- Kaplan et al., 2020 — [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- Rae et al., 2021 — [Scaling Language Models: Methods, Analysis & Insights from Training Gopher](https://arxiv.org/abs/2112.11446)
- Soldaini et al., 2024 — [Dolma: An Open Corpus of Three Trillion Tokens for Language Model Pretraining Research](https://arxiv.org/abs/2402.00159)
- Magnusson et al., 2023 — [Paloma: A Benchmark for Evaluating Language Model Fit](https://arxiv.org/abs/2312.10523)
- DeepSeek-AI et al., 2025 — [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)
- Zelikman et al., 2022 — [STaR: Bootstrapping Reasoning with Reasoning](https://arxiv.org/abs/2203.14465)
- Shao et al., 2024 — [DeepSeekMath: Pushing the Limits of Mathematical Reasoning (GRPO)](https://arxiv.org/abs/2402.03300)
- Ouyang et al., 2022 — [Training Language Models to Follow Instructions with Human Feedback (InstructGPT)](https://arxiv.org/abs/2203.02155)
- Rafailov et al., 2023 — [Direct Preference Optimization (DPO)](https://arxiv.org/abs/2305.18290)
- Hendrycks et al., 2021 — [Measuring Mathematical Problem Solving With the MATH Dataset](https://arxiv.org/abs/2103.03874)
- Cobbe et al., 2021 — [Training Verifiers to Solve Math Word Problems (GSM8K)](https://arxiv.org/abs/2110.14168)
- Yang et al., 2024 — [Qwen2.5-Math Technical Report: Toward Mathematical Expert Model via Self-Improvement](https://arxiv.org/abs/2409.12122)
- Nye et al., 2021 — [Show Your Work: Scratchpads for Intermediate Computation with Language Models](https://arxiv.org/abs/2112.00114)
- Wei et al., 2023 — [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903)
- Anthony et al., 2017 — [Thinking Fast and Slow with Deep Learning and Tree Search](https://arxiv.org/abs/1705.08439)
- Gulcehre et al., 2023 — [Reinforced Self-Training (ReST) for Language Modeling](https://arxiv.org/abs/2308.08998)
- OpenAI et al., 2024 — [OpenAI o1 System Card](https://arxiv.org/abs/2412.16720)
- Kimi Team, 2025 — [Kimi k1.5: Scaling Reinforcement Learning with LLMs](https://arxiv.org/abs/2501.12599)
- Hugging Face, 2025 — [Open R1: A Fully Open Reproduction of DeepSeek-R1](https://github.com/huggingface/open-r1)
- Zeng et al., 2025 — [SimpleRL-Zoo: Investigating and Taming Zero Reinforcement Learning for Open Base Models](https://arxiv.org/abs/2503.18892)
- Pan et al., 2025 — [TinyZero](https://github.com/Jiayi-Pan/TinyZero)
- Lambert et al., 2025 — [Tulu 3: Pushing Frontiers in Open Language Model Post-Training](https://arxiv.org/abs/2411.15124)
- Sutton et al., 1999 — [Policy Gradient Methods for Reinforcement Learning with Function Approximation (REINFORCE)](https://proceedings.neurips.cc/paper_files/paper/1999/file/464d828b85b0bed98e80ade0a5c43b0f-Paper.pdf)
- Schulman et al., 2017 — [Proximal Policy Optimization Algorithms (PPO)](https://arxiv.org/abs/1707.06347)
- Degris et al., 2013 — [Off-Policy Actor-Critic](https://arxiv.org/abs/1205.4839)
- Liu et al., 2025 — [Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO)](https://arxiv.org/abs/2503.20783)
- Yu et al., 2025 — [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)
- NTT123, 2025 — [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero)
- Kwon et al., 2023 — [Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)](https://arxiv.org/abs/2309.06180)
- Achiam, 2018 — [Spinning Up in Deep Reinforcement Learning](https://spinningup.openai.com)
- Lambert, 2024 — [Reinforcement Learning from Human Feedback](https://rlhfbook.com)
- Meta AI, 2024 — [The Llama 3 Herd of Models](https://ai.meta.com/research/publications/the-llama-3-herd-of-models/)
- Ding et al., 2023 — [Enhancing Chat Language Models by Scaling High-quality Instructional Conversations (UltraChat)](https://arxiv.org/abs/2305.14233)
- Bai et al., 2022 — [Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback (Anthropic HH)](https://arxiv.org/abs/2204.05862)
- Li et al., 2023 — [AlpacaEval: An Automatic Evaluator of Instruction-Following Models](https://arxiv.org/abs/2305.14387)
- Vidgen et al., 2024 — [SimpleSafetyTests: A Test Suite for Identifying Critical Safety Risks in Large Language Models](https://arxiv.org/abs/2311.08370)
- Stanford CS336 Spring 2025 — [Language Models from Scratch](https://github.com/stanford-cs336)
