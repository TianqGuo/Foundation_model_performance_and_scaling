"""Checkpoint handler and pinned real StatefulDataLoader, tiny CPU tensors only."""
import ast
from importlib import import_module, util
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

audit = import_module("infrastructure.7e_sft.trainer_load_audit")
rank_audit = import_module("infrastructure.7e_sft.native_load_audit")
source = os.environ.get("VERL_SFT_SOURCE")


def make_manifest(root, rank):
    """Seal just the relevant data fixture in the exact native manifest shape."""
    name = f"data_{rank}.pt"
    path = root/name
    data = dict(schema=1, trainer="verl_sft_engine", step=2, world_size=2,
                fsdp_version=2, files={name:dict(bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())})
    raw = json.dumps(data).encode()
    (root/audit.checkpoint.MANIFEST).write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def fake_handler(loader, rank, root, variant="matched"):
    """A lightweight stand-in with the pinned native load ordering."""
    class Handler:
        def load_checkpoint(self):
            self.calls += 1
            self.resume_global_step = 2
            if variant != "missing":
                self.train_dataloader.load_state_dict({"position": 3 if variant == "mismatch" else 2})
            return 1 if variant == "step" else 2

    handler = Handler()
    handler.rank = handler.dp_rank = rank
    handler.resume_mode = "resume_path"
    handler.resume_from_path = str(root)
    handler.train_dataloader = loader
    handler.calls = 0
    return Handler, handler


class TrainerAuditTests(unittest.TestCase):
    def test_rank_receipt_and_failure_paths(self):
        """Wrong step, skipped loader and altered queued state must fail closed."""
        for variant in ("matched", "missing", "mismatch", "step", "peer-fails", "tamper", "wrong-dp"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as work:
                root = Path(work)/"global_step_2"; root.mkdir()
                (root/"data_0.pt").write_bytes(b"trusted fixture")
                digest = make_manifest(root,0)
                loader = SimpleNamespace(_iterator=None, next_iter_state=None,
                                         _initial_iter_for_state_dict=False)
                loader.load_state_dict = lambda state: setattr(loader,"next_iter_state",state)
                loader.state_dict = Mock(side_effect=AssertionError("eager iteration"))
                cls, handler = fake_handler(loader,0,root,variant)
                events, collective = [], []
                if variant == "tamper":
                    (root/"data_0.pt").write_bytes(b"changed")
                if variant == "wrong-dp":
                    handler.dp_rank = 1
                audit.install_handler_hook(cls,root=root,step=2,manifest_sha256=digest,
                    load_payload=lambda _:{"position":2},encoder=None,persist=events.append,
                    any_rank_failed=lambda failed: collective.append(failed) or failed or variant=="peer-fails")
                if variant == "matched":
                    self.assertEqual(handler.load_checkpoint(),2)
                    self.assertEqual(events[0]["outcome"],"matched")
                    self.assertEqual(collective,[False])
                else:
                    with self.assertRaises((ValueError,RuntimeError)):
                        handler.load_checkpoint()
                    self.assertEqual(events[0]["outcome"]=="matched",variant=="peer-fails")
                self.assertEqual(handler.calls,0 if variant in ("tamper","wrong-dp") else 1)
                loader.state_dict.assert_not_called()
                self.assertIsNone(loader._iterator)

    def test_receipt_gate_identity_and_fingerprints(self):
        """Both DP ranks, same manifest/step and matching queued-state hashes."""
        for variant in ("matched","missing","stale","wrong-rank","wrong-step","mismatch","failed"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as d:
                directory = Path(d)
                for rank in (0,1):
                    record = dict(schema=1, rank=rank, world_size=2, step=2, manifest_sha256="a"*64,
                                  dp_rank=rank, returned_step=2, handler_step=2,
                                  loader=dict(expected="b"*64, actual="b"*64), outcome="matched")
                    if rank == 1:
                        if variant == "missing": continue
                        if variant == "stale": record["manifest_sha256"]="c"*64
                        if variant == "wrong-rank": record["dp_rank"]=0
                        if variant == "wrong-step": record["handler_step"]=1
                        if variant == "mismatch": record["loader"]["actual"]="c"*64
                        if variant == "failed": record["outcome"]="capture-error"
                    rank_audit.write_rank_event(directory,record)
                if variant == "matched":
                    result=audit.verify_trainer_receipts(directory,step=2,manifest_sha256="a"*64)
                    self.assertTrue(result["trainer_step_match"])
                    self.assertTrue(result["queued_loader_state_match"])
                    self.assertFalse(result["next_batch_match"])
                else:
                    with self.assertRaises(ValueError):
                        audit.verify_trainer_receipts(directory,step=2,manifest_sha256="a"*64)

    @unittest.skipUnless(util.find_spec("torch") and util.find_spec("torchdata"),
                         "requires CPU torchdata")
    def test_eager_state_dict_materializes_iterator(self):
        """Reproduce the audit's design trap with the pinned torchdata loader."""
        from torchdata.stateful_dataloader import StatefulDataLoader
        producer=StatefulDataLoader(list(range(8)),batch_size=2,num_workers=0)
        next(iter(producer))
        resumed=StatefulDataLoader(list(range(8)),batch_size=2,num_workers=0)
        resumed.load_state_dict(producer.state_dict())
        self.assertIsNone(resumed._iterator)
        self.assertIsNotNone(resumed.next_iter_state)
        resumed.state_dict()
        self.assertIsNotNone(resumed._iterator)
        self.assertTrue(resumed._initial_iter_for_state_dict)

    @unittest.skipUnless(source and util.find_spec("torch") and util.find_spec("torchdata"),
                         "requires pinned verl source and CPU torchdata")
    def test_pinned_native_handler_real_loader_no_eager_iteration(self):
        """Execute pinned handler methods with an inert engine and real loader.

        Compare audit-on/off with identical sampler epochs and RNG, mid-epoch
        and at exhaustion. This is not a real native GPU trainer integration.
        """
        import logging
        import re
        import torch
        from torch.utils.data import DistributedSampler
        from torchdata.stateful_dataloader import StatefulDataLoader
        from importlib.metadata import version
        self.assertEqual(version("torchdata"),"0.11.0")
        file = Path(source)/"verl/utils/checkpoint/checkpoint_handler.py"
        module = ast.parse(file.read_text())
        native = next(node for node in module.body if isinstance(node,ast.ClassDef)
                      and node.name=="CheckpointHandler")
        methods = [node for node in native.body if isinstance(node,ast.FunctionDef)
                   and node.name in ("load_checkpoint","_load_dataloader_state")]
        extract = next(node for node in module.body if isinstance(node,ast.FunctionDef)
                       and node.name=="extract_step")
        scope = dict(os=os,re=re,torch=torch,logger=logging.getLogger("cpu-fixture"),log_with_rank=lambda *a,**k:None)
        exec(compile(ast.Module(body=[extract,*methods],type_ignores=[]),str(file),"exec"),scope)
        for rank in (0,1):
            for exhausted in (False,True):
                with self.subTest(rank=rank,exhausted=exhausted), tempfile.TemporaryDirectory() as d:
                    root=Path(d)/"global_step_2";root.mkdir()
                    def fresh():
                        dataset=list(range(8))
                        sampler=DistributedSampler(dataset,num_replicas=2,rank=rank,shuffle=True,seed=21)
                        return StatefulDataLoader(dataset,batch_size=2,sampler=sampler,num_workers=0),sampler
                    torch.manual_seed(101)
                    producer,sampler=fresh();sampler.set_epoch(3)
                    it=iter(producer);next(it)
                    if exhausted:
                        next(it)
                        with self.assertRaises(StopIteration):next(it)
                    torch.save(producer.state_dict(),root/f"data_{rank}.pt")
                    digest=make_manifest(root,rank)
                    next_epoch=4 if exhausted else 3
                    results=[]
                    for enabled in (False,True):
                        torch.manual_seed(123)
                        loader,sampler=fresh()
                        Handler=type("Handler",(),{name:scope[name] for name in ("load_checkpoint","_load_dataloader_state")})
                        handler=Handler();handler.rank=handler.dp_rank=rank
                        handler.train_dataloader=loader;handler.resume_mode="resume_path"
                        handler.resume_from_path=str(root)
                        handler._determine_resume_path=lambda:str(root)
                        handler.engine=SimpleNamespace(load_checkpoint=Mock())
                        events=[]
                        if enabled:
                            audit.install_handler_hook(Handler,root=root,step=2,manifest_sha256=digest,
                                load_payload=lambda p:torch.load(p,map_location="cpu",weights_only=False),
                                encoder=audit.contract.shared.tensor_encoder,persist=events.append,
                                any_rank_failed=lambda failed:failed)
                        before=torch.get_rng_state().clone()
                        self.assertEqual(handler.load_checkpoint(),2)
                        self.assertTrue(torch.equal(before,torch.get_rng_state()))
                        handler.engine.load_checkpoint.assert_called_once_with(str(root))
                        self.assertIsNone(loader._iterator)
                        self.assertIsNotNone(loader.next_iter_state)
                        if enabled:self.assertEqual(events[0]["outcome"],"matched")
                        sampler.set_epoch(next_epoch)
                        batch=next(iter(loader))
                        results.append((batch.tolist(),torch.get_rng_state().tolist()))
                    self.assertEqual(results[0],results[1])


if __name__=="__main__":
    unittest.main()
