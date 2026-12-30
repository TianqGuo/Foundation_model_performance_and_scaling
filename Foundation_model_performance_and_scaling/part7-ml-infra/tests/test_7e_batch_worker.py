"""Native launcher batch/RNG evidence contracts; no model or GPU execution."""
from copy import deepcopy
from importlib import import_module
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

worker = import_module("infrastructure.7e_sft.batch_worker")
runner = import_module("infrastructure.7e_sft.run_7e")


def spec(mode="baseline"):
    """Exact test audit identity for the same workload and cutoff."""
    return dict(mode=mode, saved_step=2, workload_sha256="a"*64,
                manifest_sha256=None if mode == "baseline" else "b"*64)


def records(mode="baseline"):
    """Two different rank-local, valid synthetic data and RNG fingerprints."""
    return [dict(spec(mode), schema=1, rank=rank, world_size=2, training_step=3,
                 outcome="consumed", fields={k:str(rank+1)*64 for k in worker.audit.REQUIRED_FIELDS},
                 pre_batch_rng={k:str(rank+3)*64 for k in ("python","numpy","torch_cpu","torch_cuda")})
            for rank in (0,1)]


class BatchWorkerTests(unittest.TestCase):
    def test_phase_receipts_and_rng_mismatch(self):
        """Strict filenames/identity and separate RNG difference reporting."""
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)/"batch_audit"
            for r in records("resume"):
                worker.native_audit.write_rank_event(directory,r)
            actual = worker.read_receipts(directory,spec("resume"))
            self.assertTrue(worker.compare(records(),actual,spec("resume"))["pre_batch_rng_match"])
            actual[1]["pre_batch_rng"]["torch_cpu"]="f"*64
            result=worker.compare(records(),actual,spec("resume"))
            self.assertTrue(result["next_batch_match"])
            self.assertFalse(result["pre_batch_rng_match"])
            self.assertEqual(result["pre_batch_rng_mismatch"],{"1":["torch_cpu"]})
            self.assertFalse(result["training_state_recovery_verified"])
            for invalid in ("rank","mode","pre_batch_rng","fields"):
                p=directory/"rank_1.json"
                altered=deepcopy(records("resume")[1]); altered[invalid]=None
                p.write_text(json.dumps(altered))
                with self.assertRaises((ValueError,TypeError)):
                    worker.read_receipts(directory,spec("resume"))
            (directory/"rank_1.json").unlink()
            with self.assertRaises(ValueError):
                worker.read_receipts(directory,spec("resume"))

    def test_baseline_completion_and_schedule_binding(self):
        """No reuse of a partial or differently scheduled baseline."""
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/worker.SPEC).write_text(json.dumps(spec()))
            for r in records():
                worker.native_audit.write_rank_event(root/"batch_audit",r)
            status=dict(native_exit_code=0,checkpoint_integrity_verified=True,
                        batch_audit_receipts_verified=True,resume_requested=False)
            path=root/"run_status.json";path.write_text(json.dumps(status))
            self.assertEqual(worker.baseline_receipts(root,spec("resume")),records())
            for field in status:
                bad=dict(status);bad[field]=None;path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    worker.baseline_receipts(root,spec("resume"))
            path.write_text(json.dumps(status))
            with self.assertRaises(ValueError):
                worker.baseline_receipts(root,dict(spec("resume"),saved_step=3))
        cfg=dict(total_training_steps=4,total_epochs=1,save_freq=2,test_freq=2)
        digest=worker.workload_digest({"test":1},cfg)
        for key in cfg:
            self.assertNotEqual(digest,worker.workload_digest({"test":1},dict(cfg,**{key:7})))

    def test_worker_routes_both_phases_and_checks_identity(self):
        """Native module is invoked once and resume still uses its load bootstrap."""
        from omegaconf import OmegaConf
        for mode in ("baseline","resume"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                trainer=dict(total_training_steps=4,total_epochs=1,save_freq=2,test_freq=2,
                             resume_mode="disable" if mode=="baseline" else "resume_path")
                identity={"test":1}
                s=dict(spec(mode),workload_sha256=worker.workload_digest(identity,trainer))
                resume=None if mode=="baseline" else dict(root="/checkpoint/global_step_2",step=2,
                                      manifest_sha256=s["manifest_sha256"],directory=str(root/"resume_audit"))
                launch=dict(batch_audit=s,checkpoint_identity=identity,resume_audit=resume)
                (root/worker.SPEC).write_text(json.dumps(s))
                (root/"launch.json").write_text(json.dumps(launch))
                OmegaConf.save(OmegaConf.create({"trainer":trainer}),root/"resolved_config.yaml")
                native=SimpleNamespace(SFTTrainer=object,main=Mock())
                with patch.dict(sys.modules,{"verl.trainer.sft_trainer":native}), \
                     patch.dict(os.environ,{"WORLD_SIZE":"2","RANK":"1","LOCAL_RANK":"1"}), \
                     patch.object(worker.audit,"install_consumed_batch_hook") as hook, \
                     patch.object(worker.resume_worker,"run_worker") as delegate:
                    worker.run_worker(root)
                    self.assertEqual(hook.call_args.kwargs["rank"],1)
                    self.assertEqual(hook.call_args.kwargs["mode"],mode)
                    self.assertEqual(native.main.call_count,int(mode=="baseline"))
                    self.assertEqual(delegate.call_count,int(mode=="resume"))
                    (root/worker.SPEC).write_text(json.dumps(dict(s,saved_step=3)))
                    with self.assertRaises(ValueError):
                        worker.run_worker(root)
                    self.assertEqual(hook.call_count,1)

    def test_rng_capture_reads_state_without_draws(self):
        """Real Python/NumPy/Torch CPU state; CUDA is an inert stand-in."""
        import random
        import numpy as np
        import torch
        random.seed(11);np.random.seed(12);torch.manual_seed(13)
        with patch.object(torch.cuda,"is_initialized",return_value=True), \
             patch.object(torch.cuda,"get_rng_state",return_value=torch.tensor([1,2],dtype=torch.uint8)):
            first=worker.rng_fingerprints()
            self.assertEqual(first,worker.rng_fingerprints())
            random.random();np.random.random();torch.rand(1)
            next=worker.rng_fingerprints()
            self.assertEqual(first["torch_cuda"],next["torch_cuda"])
            self.assertTrue(all(first[k]!=next[k] for k in ("python","numpy","torch_cpu")))
        with patch.object(torch.cuda,"is_initialized",return_value=False):
            with self.assertRaises(RuntimeError):
                worker.rng_fingerprints()
