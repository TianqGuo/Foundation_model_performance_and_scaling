# Part 7 — ML Infrastructure

## Scope and authorization

- Read `PLAN.md` before work. The accepted roadmap comes from Stage 4 of
  `../part5-alignment/PART5_MODERNIZATION_PLAN.md`; Part 5 working conventions
  are in `../part5-alignment/AGENTS.md`.
- Core scope is 7A–7D; 7E is optional. Part 5 modernization is complete;
  GSPO tuning is deferred and does not block Part 7.
- Preserve Parts 1–6, their environments, local edits and historical artifacts.
  Use them as references; do not adapt Part 5 training to the new framework.
- 7A steps 1–3 were authorized on 2026-10-04. Consult
  `documents/7A_ENVIRONMENT.md`, `documents/7A_GRPO_MAPPING.md` and
  `documents/7A_RUNBOOK.md`. User-run bounded 7A smoke/export/weights-reload evidence is reviewed. Agree hardware and
  a spending cap before paid provisioning.
- Bounded 7B and 7C recovery are complete with reviewed retained evidence.
  7C accepted run: `results/7c/part7-e2e-20261018-031219`; see
  `documents/7C_PLAN.md`. Fresh setup and same-node two-rank recovery passed;
  replacement-node/bitwise recovery remains unverified. Bounded 7D serving and
  same-node worker recovery are complete: reviewed run
  `results/7d/part7-7d-20261025-044105`; see `documents/7D_PLAN.md`.
  Final 7D E2E reused Kubernetes; combined fresh setup with the final image
  remains unverified. Core 7A–7D is complete. User selected optional 7E on 2026-11-08;
  on 2026-12-17 the user selected verl SFT over the earlier Ray Train approach
  to minimize custom code. See `documents/7E_PLAN.md` and `documents/7E_RUNBOOK.md`.
  Reuse data/platform helpers; the custom Ray Train worker/lock were removed. Native verl SFT launcher,
  configuration and data adapter have CPU checks; cloud imports/training/sharding,
  restoration audits and image/RayJob/E2E remain pending. Checkpoint byte-integrity,
  guarded resume and private Hub transfer helpers are implemented but cloud-unverified. Other extensions
  still require a separate decision.
- For Part 7 work within the selected roadmap, use an isolated feature branch and
  make commits, push that branch, and open or update a pull request as needed
  without per-change approval. Keep `master` untouched until the user reviews
  and merges; never force-push or overwrite the user's local edits. This Part 7
  workflow supersedes older Git approval conventions referenced from other parts.

## Execution and code

- Start with Qwen2.5-Math-1.5B and MATH, while keeping model identity/path,
  tokenizer/prompt handling and resource settings configurable. Larger models
  are a future practice goal; keep workload-specific adapters separate from
  infrastructure and validate compatibility/memory before each model switch.
- All model loading, inference, serving, GPU smoke runs and training execute on
  cloud GPUs. Local checks are static or lightweight CPU checks without loading
  model checkpoints. Detect hardware and dependencies; do not assume availability.
- Prefer verl's native RL/SFT trainers and coordination. Do not wrap verl in
  Ray Train or maintain a separate SFT loop without a concrete requirement.
  Pin a compatible isolated stack; training and serving may use different images.
- Preserve the MATH adapter's explicit exclusions and provenance. Use the bundled
  reference grader on cloud; do not silently swap reward or chat-template semantics.
- Prefer thin adapters, framework configuration and existing helpers over copied
  training loops. Add cohesive modules only when their responsibility is needed.
- Keep milestone runners/configuration/environments under `infrastructure/`;
  7A lives in `infrastructure/7a_verl/`. Keep reusable dataset/reward/generation
  adapters in `workloads/`; add future milestone directories when needed.
- Document each new or modified function with its purpose, how it works, inputs
  and outputs. Use concise docstrings; include side effects and failure conditions
  where relevant, and comments for non-obvious implementation choices.
- Use descriptive names, `argparse` for custom CLIs, project-root-derived paths,
  LF endings and runners beside their implementation with usage in headers.
  Discover usual model/data locations; path overrides should be optional.
- Keep datasets, caches, checkpoints and credentials out of source commits.
  Store run evidence in descriptive `results/` subdirectories and preserve cloud
  artifacts before resource cleanup. Never store or print API keys.

## Verification and documentation

- Work in roughly one-hour, reviewable increments; reassess after 7A and 7B.
- Run relevant CPU checks before cloud execution. Supply runnable cloud commands
  and explain how uncommitted code reaches the instance without requiring a push.
- Prefer Git push/clone/pull for source delivery and the milestone shell runner
  for cloud execution. Rsync is an alternative for uncommitted source or ignored
  data/artifacts. Follow the feature-branch and pull-request workflow above.
- Record resolved configuration, dependency/model/data identities, placement,
  metrics, logs and limitations. Mark GPU verification pending until reviewed.
- Prove two actual training ranks and sharded state; flags alone are insufficient.
  Distinguish weights-only restart from verified training-state recovery.
- Keep READMEs concise: capabilities, measured results, settings and interpretation
  caveats. Put setup, commands and troubleshooting in a runbook; track progress
  and validation limits in `PLAN.md`. Do not claim unmeasured scalability or speedups.
- Current user instructions take precedence over historical guidance.

## Documentation maintenance

- Use the document ownership map in `PLAN.md`. Keep current facts in their owning
  document and link from summaries instead of copying long instructions/results.
- Update existing milestone plans/runbooks; avoid appending routine progress logs
  or creating a new document for each fix. Consolidate resolved failures into the
  runbook and preserve useful decisions, evidence identities and limitations.
- Keep enough milestone history to explain what changed, why it changed, what
  passed/failed and what remains optional or unverified; brevity must not remove
  the rationale needed to review or reproduce the work.
- Keep conceptual Q&A diagrams; merge related questions and link operational detail.
