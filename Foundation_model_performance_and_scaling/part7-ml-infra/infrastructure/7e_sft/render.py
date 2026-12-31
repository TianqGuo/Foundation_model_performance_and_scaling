"""Render a bounded, digest-pinned RayJob for native single-node verl SFT.

This is a CPU-only manifest generator, not a submitter or an image attestation.
The Ray Jobs driver reserves both GPUs on the single worker pod; torchrun,
rather than Ray Train or Ray child tasks, launches the two native ranks.
"""
import argparse
from importlib import import_module
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
platform = import_module("infrastructure.7c_kuberay.render")


def workspace_path(value):
    """Return a canonical absolute PVC path; reject traversal and ambiguous aliases."""
    if not isinstance(value, str) or not re.fullmatch(r"/workspace/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", value):
        raise ValueError("Use a canonical absolute path under /workspace")
    path = PurePosixPath(value)
    if "." in value.split("/") or ".." in value.split("/") or str(path) != value:
        raise ValueError("Workspace paths cannot contain traversal or aliases")
    return path


def render_job(image, namespace, name, pvc, secret, node_name, bundle, *,
               phase, model_revision=None, step=None, checkpoint=None,
               baseline=None, pull_secret=None):
    """Build a native training RayJob, reusing 7C's fixed single-node pod contract.

    Inputs are immutable image/model identities, existing PVC/Secret/node names,
    prepared bundle and phase-specific checkpoint/audit controls. The output
    path is unique per job name. No API calls, file access, or training occur.
    """
    job = platform.render_job(image, namespace, name, pvc, secret, node_name,
                              pull_secret=pull_secret)
    output = PurePosixPath(f"/workspace/runs/7e/{name}")
    bundle_path = workspace_path(bundle)
    if phase not in {"baseline", "interrupt", "resume"}:
        raise ValueError("Unknown native SFT phase")
    if model_revision is not None and (not isinstance(model_revision, str) or
                                      not re.fullmatch(r"[0-9a-f]{40}", model_revision)):
        raise ValueError("Use a full immutable model revision")
    if phase != "resume" and model_revision is None:
        raise ValueError("Baseline and producer require an immutable model revision")
    if phase == "resume":
        if step is not None or checkpoint is None or baseline is None:
            raise ValueError("Resume requires checkpoint and completed baseline, not an explicit audit step")
        ckpt = workspace_path(checkpoint)
        base = workspace_path(baseline)
        if not re.fullmatch(r"global_step_[1-9][0-9]*", ckpt.name) or ckpt.parent.name != "checkpoints":
            raise ValueError("Resume requires a sealed native checkpoints/global_step_N directory")
        producer = ckpt.parent.parent
        inputs = (bundle_path, ckpt, base, producer)
        if base == producer or base in producer.parents or producer in base.parents:
            raise ValueError("Baseline and producer must be distinct run directories")
    else:
        if checkpoint is not None or baseline is not None:
            raise ValueError("Only resume accepts checkpoint/baseline paths")
        if type(step) is not int or not 1 <= step <= 31:
            raise ValueError("Specify the bounded checkpoint/audit step (1..31)")
        inputs = (bundle_path,)
    for path in inputs:
        if path == output or path in output.parents or output in path.parents:
            raise ValueError("Output must not overlap an input directory")

    command = ["bash", "/opt/part7/infrastructure/7e_sft/part7E.sh",
               "train", "--cloud", "--expected-image", image,
               "--bundle", str(bundle_path), "--output", str(output)]
    if model_revision:
        command += ["--model-revision", model_revision]
    if phase == "baseline":
        command += ["--audit-next-batch", str(step)]
    elif phase == "interrupt":
        command += ["--stop-after-step", str(step)]
    else:
        command += ["--resume-from", str(ckpt), "--baseline-output", str(base)]

    job["metadata"]["labels"]["part7-milestone"] = "7e"
    job["metadata"]["annotations"].update({"part7/scope": "native-sft-" + phase,
                                          "part7/image": image})
    spec = job["spec"]
    spec.update(entrypoint=shlex.join(command), entrypointNumCpus=2,
                entrypointNumGpus=2, activeDeadlineSeconds=2700)
    cluster = spec["rayClusterSpec"]
    templates = [cluster["headGroupSpec"]["template"],
                 cluster["workerGroupSpecs"][0]["template"]]
    for template in templates:
        template["metadata"]["labels"]["part7-milestone"] = "7e"
    return job


def main():
    """Parse CLI and emit one fresh manifest; never contact Kubernetes or Ray."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--namespace", default="part7")
    parser.add_argument("--name", required=True)
    parser.add_argument("--pvc", default="part7-workspace")
    parser.add_argument("--secret", default="part7-huggingface")
    parser.add_argument("--node-name", required=True)
    parser.add_argument("--pull-secret")
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--phase", required=True, choices=["baseline", "interrupt", "resume"])
    parser.add_argument("--model-revision")
    parser.add_argument("--step", type=int)
    parser.add_argument("--checkpoint")
    parser.add_argument("--baseline")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    job = render_job(args.image, args.namespace, args.name, args.pvc, args.secret,
                     args.node_name, args.bundle, phase=args.phase,
                     model_revision=args.model_revision, step=args.step,
                     checkpoint=args.checkpoint, baseline=args.baseline,
                     pull_secret=args.pull_secret)
    content = json.dumps(job, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            stream.write(content)
    else:
        print(content, end="")


if __name__ == "__main__":
    main()
