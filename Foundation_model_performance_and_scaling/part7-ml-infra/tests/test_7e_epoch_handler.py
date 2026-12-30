"""Exercise exact pinned native handler with the guarded epoch policy on CPU."""
import ast
import hashlib
from importlib import import_module, util
import json
import logging
import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace as NS
import unittest
import subprocess
import socket
import sys
from unittest.mock import Mock

from test_7e_resume_worker import fixture, payloads
class Tokenizer:
    eos_token_id = 2

    def encode(self,text,add_special_tokens=False):
        return [int(text)+3]

handler = import_module("infrastructure.7e_sft.epoch_handler")
worker = import_module("infrastructure.7e_sft.resume_worker")
SOURCE = os.environ.get("VERL_SFT_SOURCE")


@unittest.skipUnless(SOURCE and util.find_spec("torch") and util.find_spec("torchdata"),
                     "requires pinned verl source and CPU torchdata")
class EpochHandlerTests(unittest.TestCase):
    def case(self, directory, step):
        """Prepare real accepted data, both rank cursor payloads and verified manifest."""
        import torch
        from torch.utils.data import DistributedSampler
        from torchdata.stateful_dataloader import StatefulDataLoader
        from workloads.sft_workload import RawSFTDataset
        root=Path(directory)
        _,_,_,_,provenance,_=fixture(root)
        file=root/"train.jsonl"
        file.write_text("".join(json.dumps(dict(source_index=i,prompt="1",response=str(i+1)))+"\n"
                                for i in range(16)))
        source=hashlib.sha256(file.read_bytes()).hexdigest()
        opts=dict(pad_mode="no_padding",truncation="error",max_length=8,train_batch_size=4,
                  part7=dict(file_hashes={str(file):source}))
        dataset=RawSFTDataset(str(file),Tokenizer(),opts)
        reportdir=root/"reports";reportdir.mkdir()
        for rank in (0,1):
            (reportdir/f"train_rank_{rank}.json").write_text(json.dumps(dataset.report))
        geometry=handler.geometry.producer_geometry(reportdir,workload=provenance["workload"],train_sha256=source)
        def fresh(rank):
            sampler=DistributedSampler(dataset,num_replicas=2,rank=rank,shuffle=True,drop_last=True)
            loader=StatefulDataLoader(dataset,batch_size=2,sampler=sampler,num_workers=0,drop_last=True,
                                      collate_fn=lambda rows:[row["input_ids"].tolist() for row in rows])
            return loader,sampler
        path=payloads(root/"checkpoint",step)
        for rank in (0,1):
            loader,sampler=fresh(rank)
            sampler.set_epoch((step-1)//4)
            it=iter(loader)
            for _ in range((step-1)%4+1):next(it)
            torch.save(loader.state_dict(),path/f"data_{rank}.pt")
        worker.checkpoint.seal(path,provenance,epoch_geometry=geometry)
        md=hashlib.sha256((path/worker.checkpoint.MANIFEST).read_bytes()).hexdigest()
        return path,md,fresh,geometry

    def native(self, loader, rank, root, *, engine=None):
        """Compile only the pinned handler methods with an inert engine."""
        import torch
        file=Path(SOURCE)/"verl/utils/checkpoint/checkpoint_handler.py"
        module=ast.parse(file.read_text())
        native=next(node for node in module.body if isinstance(node,ast.ClassDef) and node.name=="CheckpointHandler")
        methods=[node for node in native.body if isinstance(node,ast.FunctionDef)
                 and node.name in ("load_checkpoint","_load_dataloader_state")]
        extract=next(node for node in module.body if isinstance(node,ast.FunctionDef) and node.name=="extract_step")
        scope=dict(os=os,re=re,torch=torch,logger=logging.getLogger("epoch-handler-fixture"),log_with_rank=lambda *a,**k:None)
        exec(compile(ast.Module(body=[extract,*methods],type_ignores=[]),str(file),"exec"),scope)
        cls=type("Handler",(),{name:scope[name] for name in ("load_checkpoint","_load_dataloader_state")})
        instance=cls();instance.rank=instance.dp_rank=rank;instance.train_dataloader=loader
        instance.resume_mode="resume_path";instance.resume_from_path=str(root)
        instance._determine_resume_path=lambda:str(root)
        instance.engine=NS(load_checkpoint=engine or Mock())
        return cls,instance

    def install(self,cls,root,step,digest,events,flags,*,peer_preflight=False):
        import torch
        def collective(fail):
            flags.append(fail)
            return fail or (peer_preflight and len(flags)==1)
        handler.install_epoch_hook(cls,root=root,step=step,manifest_sha256=digest,
            load_payload=lambda p:torch.load(p,map_location="cpu",weights_only=False),
            encoder=handler.audit.contract.shared.tensor_encoder,persist=events.append,any_rank_failed=collective)

    def test_native_handler_both_policies(self):
        """Midpoint/boundary through pinned handler, compare actual remaining batches."""
        import torch
        for step in (2,4,6,8):
            with self.subTest(step=step),tempfile.TemporaryDirectory() as d:
                root,digest,fresh,_=self.case(d,step)
                receipt_dir=Path(d)/"receipts";receipt_dir.mkdir()
                for rank in (0,1):
                    base,sampler=fresh(rank);expected=[]
                    for epoch in range(3):
                        sampler.set_epoch(epoch);expected.extend(list(base))
                    loader,sampler=fresh(rank);cls,instance=self.native(loader,rank,root)
                    events=[];flags=[]
                    self.install(cls,root,step,digest,events,flags)
                    before=torch.get_rng_state().clone()
                    self.assertEqual(instance.load_checkpoint(),step)
                    self.assertTrue(torch.equal(before,torch.get_rng_state()))
                    self.assertEqual(flags,[False,False])
                    instance.engine.load_checkpoint.assert_called_once_with(str(root))
                    self.assertNotIn("_load_dataloader_state",vars(instance))
                    self.assertIsNone(loader._iterator)
                    decision="fresh-next-epoch" if step%4==0 else "restore-cursor"
                    self.assertEqual(events[0]["decision"],decision)
                    self.assertEqual(loader.next_iter_state is None,decision=="fresh-next-epoch")
                    self.assertEqual(events[0]["loader"]["actual"] is None,decision=="fresh-next-epoch")
                    actual=[]
                    for epoch in range(step//4,3):
                        sampler.set_epoch(epoch);actual.extend(list(loader))
                    self.assertEqual(actual,expected[step:])
                    (receipt_dir/f"rank_{rank}.json").write_text(json.dumps(events[0]))
                accepted=handler.verify_epoch_receipts(receipt_dir,root=root,step=step,manifest_sha256=digest)
                self.assertTrue(accepted["loader_position_policy_verified"])
                self.assertEqual(accepted["queued_loader_state_match"],step%4!=0)
                self.assertFalse(accepted["next_batch_match"])
                # Same geometry, but a rank lies about the other saved hash.
                receipt=receipt_dir/"rank_1.json";bad=json.loads(receipt.read_text())
                bad["saved_rank_digests"][0]="0"*64
                receipt.write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError,"Ranks disagree"):
                    handler.verify_epoch_receipts(receipt_dir,root=root,step=step,manifest_sha256=digest)

    def test_preflight_rejects_before_engine(self):
        """Missing/changed peer cursor, mismatched current loader and peer failure."""
        for variant in ("peer-tamper","peer-missing","current","peer-failure","mixed-valid-bytes"):
            with self.subTest(variant=variant),tempfile.TemporaryDirectory() as d:
                root,digest,fresh,_=self.case(d,4)
                loader,sampler=fresh(0);cls,instance=self.native(loader,0,root)
                if variant=="peer-tamper":(root/"data_1.pt").write_bytes(b"changed")
                if variant=="peer-missing":(root/"data_1.pt").unlink()
                if variant=="mixed-valid-bytes":
                    import torch
                    manifest=json.loads((root/worker.checkpoint.MANIFEST).read_text())
                    peer,_=fresh(1);next(iter(peer))
                    torch.save(peer.state_dict(),root/"data_1.pt")
                    (root/worker.checkpoint.MANIFEST).unlink()
                    worker.checkpoint.seal(root,manifest["identity"],epoch_geometry=manifest["epoch_geometry"])
                    digest=hashlib.sha256((root/worker.checkpoint.MANIFEST).read_bytes()).hexdigest()
                if variant=="current":sampler.seed=3
                events=[];flags=[]
                self.install(cls,root,4,digest,events,flags,peer_preflight=variant=="peer-failure")
                with self.assertRaisesRegex(RuntimeError,"preflight failed"):instance.load_checkpoint()
                instance.engine.load_checkpoint.assert_not_called()
                self.assertIsNone(loader.next_iter_state)
                self.assertEqual(len(flags),1)
                self.assertEqual(events[0]["outcome"],"preflight-error")

    def test_policy_error_after_engine_reaches_collective(self):
        """A changed peer cursor during engine load fails the shared post-load gate."""
        with tempfile.TemporaryDirectory() as d:
            root,digest,fresh,_=self.case(d,4);loader,_=fresh(0)
            engine=Mock(side_effect=lambda _: (root/"data_1.pt").write_bytes(b"changed"))
            cls,instance=self.native(loader,0,root,engine=engine);events=[];flags=[]
            self.install(cls,root,4,digest,events,flags)
            with self.assertRaisesRegex(RuntimeError,"receipt failed"):instance.load_checkpoint()
            self.assertEqual(flags,[False,True])
            self.assertIsNone(loader.next_iter_state)
            self.assertNotIn("_load_dataloader_state",vars(instance))
            self.assertEqual(events[0]["outcome"],"capture-error")

    def test_two_torchrun_workers_share_failure_gate(self):
        """Two torchrun children share a CPU FileStore failure-reduction seam.

        Gloo/NCCL collectives are not exercised by this fixture.
        """
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            common=root/"shared";common.mkdir()
            shared,digest,_,_=self.case(common,4)
            script=root/"probe_epoch.py"
            script.write_text(
                "import json, os, sys, torch, datetime\n"
                "from pathlib import Path\n"
                "from test_7e_epoch_handler import EpochHandlerTests, handler\n"
                "from unittest.mock import Mock\n"
                "rank=int(os.environ['RANK']); out=Path(sys.argv[1])\n"
                "shared=Path(sys.argv[2]); digest=sys.argv[3]\n"
                "store=torch.distributed.FileStore(str(out/'collective.store'),2); store.set_timeout(datetime.timedelta(seconds=15))\n"
                "try:\n"
                "    for variant in ('matched','pre','post'):\n"
                "        local=out/(variant+'_'+str(rank)); local.mkdir()\n"
                "        case=EpochHandlerTests(); _,_,fresh,_=case.case(local,4); saved=shared\n"
                "        loader,sampler=fresh(rank)\n"
                "        if variant=='pre' and rank==1: sampler.seed=9\n"
                "        engine=Mock(side_effect=lambda path: setattr(sampler,'seed',9) if variant=='post' and rank==1 else None)\n"
                "        cls,instance=case.native(loader,rank,saved,engine=engine); events=[]; flags=[]\n"
                "        def reduce(fail):\n"
                "            flags.append(fail); key=variant+'_'+str(len(flags)); store.set(key+'_'+str(rank),str(int(fail))); return any([int(store.get(key+'_'+str(r))) for r in (0,1)])\n"
                "        handler.install_epoch_hook(cls,root=saved,step=4,manifest_sha256=digest,load_payload=lambda p:torch.load(p,weights_only=False,map_location='cpu'),encoder=handler.audit.contract.shared.tensor_encoder,persist=events.append,any_rank_failed=reduce)\n"
                "        try: instance.load_checkpoint(); passed=True\n"
                "        except RuntimeError: passed=False\n"
                "        assert passed==(variant=='matched'), (rank,variant,events)\n"
                "        assert engine.call_count==(0 if variant=='pre' else 1)\n"
                "        assert len(flags)==(1 if variant=='pre' else 2)\n"
                "        (local/'result.json').write_text(json.dumps(dict(passed=passed,flags=flags,outcome=events[0]['outcome'])))\n"
                "finally: pass\n"
            )
            # Both workers bind to the exact same sealed checkpoint. Local fixture
            # datasets are identical; FileStore coordinates only failure flags.
            with socket.socket() as listener:
                listener.bind(("127.0.0.1",0));port=listener.getsockname()[1]
            command=[sys.executable,"-m","torch.distributed.run","--rdzv_backend=static",
                "--master_addr=127.0.0.1",f"--master_port={port}","--nnodes=1","--nproc_per_node=2",str(script),str(root),str(shared),digest]
            env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1])]),
                     CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1")
            process=subprocess.run(command,env=env,text=True,capture_output=True,timeout=45)
            self.assertEqual(process.returncode,0,process.stdout+process.stderr)
            for rank in (0,1):
                for variant in ("matched","pre","post"):
                    result=json.loads((root/f"{variant}_{rank}"/"result.json").read_text())
                    self.assertEqual(result["passed"],variant=="matched")

    def test_legacy_manifest_readable_but_not_resumable(self):
        """Legacy archive byte checks remain supported, audited native resume rejects it."""
        with tempfile.TemporaryDirectory() as d:
            *_,provenance,legacy=fixture(Path(d),legacy=True)
            self.assertNotIn("epoch_geometry",worker.checkpoint.verify(legacy))
            with self.assertRaisesRegex(ValueError,"epoch geometry"):
                worker.bind_resume(legacy,provenance,4,Path(d)/"resume_audit")


if __name__=="__main__":
    unittest.main()
