# 7E runbook — verl SFT preparation

Updated: 2026-12-17. The selected implementation is verl's native SFT trainer.
The previous Ray Train path is superseded. No verl SFT training/image/recovery/E2E
command is ready yet, and no cloud instance is needed for the next source review.
See [7E plan](7E_PLAN.md) for the decision, retained work and acceptance criteria.

## Available reusable preparation

From Part 7, locally or on a cloud checkout, without GPU/model libraries:

```bash
bash infrastructure/7e_sft/part7E.sh prepare --output results/7e/verl_prepared_sft
```

This existing generic preparation command discovers the sibling Part 5 SFT file,
checks its recorded hash and writes disjoint exact-text train/evaluation JSONL,
`manifest.json` and proposed `resolved_config.json`. It performs no download,
model/tokenizer load, Ray startup or training. Output must be fresh and remains
ignored data under `results/`. Source overrides require the corresponding explicit
expected hash. See `prepare --help` for supported arguments.

The generated configuration contains the previous proposal's settings; it is not
native verl YAML. Data conversion, loss/tokenization semantics and configuration
mapping still need validation before the bundle can enter native SFT training.
If the adapter hash changes, prepare a fresh bundle rather than editing manifests.

## Selected workflow and implementation boundary

```text
part7E.sh prepare                            [reusable CPU preparation exists]
  -> verify/select exact Part 5 SFT prompt/response pairs
  -> record disjoint splits, indices and source/configuration hashes

Future one-command cloud E2E                 [not implemented]
  -> reuse/check Kubernetes, KubeRay, PVC, credentials and model staging
  -> prepare native verl SFT data/configuration [mapping pending]
  -> submit RayJob with selected native SFT entrypoint
       -> verl SFT trainer owns loss/update/evaluation/checkpoint workflow
       -> FSDP2/PyTorch/NCCL handles distributed training
  -> baseline / checkpoint-boundary interruption
  -> private Hub upload / pinned restore / continuation with state audits
  -> retain review evidence and verify owned cleanup
```

The exact native SFT launch command must be determined from the pinned release;
RayJob is a batch lifecycle wrapper and does not imply Ray Train or the same
Ray-actor launcher used for RL. No separate rollout-generation service is needed.

## Existing code: keep, review or supersede

| Existing files | Current treatment |
| --- | --- |
| `prepare.py`, `config.py`, `workloads/sft_workload.py` | Reuse pair selection/provenance and useful boundary checks. Map proposal settings and token semantics to native verl; do not assume the current JSON is native configuration. |
| `run_7e.py`, `worker.py` | Superseded Ray Train launcher/custom SFT loop. Retained unchanged for now; not the selected execution path. Review only framework-neutral staging/integrity code for reuse. |
| `runtime_check.py`, `environment/requirements.in`, `environment/requirements.lock` | Superseded Ray Train API gate and 109-package candidate stack. Rework against the selected verl release before building an image. |
| Existing `part7E.sh check`, `train --check`, `train --cloud` | Still point at the earlier proposal/Ray Train implementation. Do not use them as a verl preview or cloud procedure. Runner adaptation is pending. |
| 7A–7C platform/artifact helpers | Reuse where native SFT data, checkpoint, version and ownership contracts fit. RL-specific manifest layouts cannot be assumed to match SFT. |

The earlier 19 passing CPU tests cover prior preparation and Ray Train source
boundaries. They are not native verl SFT/import/GPU/recovery evidence. No code was
changed or removed by this documentation decision.

## Next implementation and verification

First inspect/pin verl's SFT entrypoint, dataset/tokenizer, FSDP2 and full-state
checkpoint interfaces. Then simplify/adapt the 7E runner and environment, add
semantic/integrity CPU checks, complete image/RayJob/E2E integration and verify
native imports before cloud GPU execution. Hardware and spending cap remain to
be agreed. Preserve Parts 1–6 and accepted 7A–7D environments/artifacts.

Git push/clone/pull remains the preferred source delivery method when authorized;
rsync is an alternative for uncommitted source. The future runner should prepare
source data on the VM from the clone, not require laptop data transfers. Checkpoints
should upload directly to private Hub storage; retain lightweight evidence locally
before release. Concrete cloud commands will be documented once implemented.
