"""CPU tests for native SFT rank capture and post-load audit ordering."""
from contextlib import contextmanager
from copy import deepcopy
from importlib import import_module, util
import hashlib
import json
import ast
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

native = import_module("infrastructure.7e_sft.native_load_audit")
audit = native.contract


def state(rank=0):
    """Inert local shard, Adam moments, scheduler and CUDA-shaped RNG fixture."""
    return dict(model={"w": [rank, 1]},
                optimizer={"state": {0: {"step": 2, "exp_avg": [rank], "exp_avg_sq": [1]}},
                           "param_groups": [{"lr": 1e-5, "params": [0]}]},
                scheduler={"last_epoch": 2}, rng={"cpu": [1], "numpy": [2], "random": [3], "cuda": [rank]})


class CaptureTests(unittest.TestCase):
    def make_fixture(self, directory):
        """Write real manifest/payload bytes, no pickle/model; simulate native state reads."""
        root = Path(directory)/"global_step_2"
        root.mkdir()
        expected = state()
        manifest = dict(schema=1, trainer="verl_sft_engine", step=2, world_size=2, fsdp_version=2, files={})
        payloads = dict(model=expected["model"], optim=expected["optimizer"],
                        extra_state=dict(lr_scheduler=expected["scheduler"], rng=expected["rng"]))
        for kind, payload in payloads.items():
            name = f"{kind}_world_size_2_rank_0.pt"
            raw = json.dumps(payload).encode()
            (root/name).write_bytes(raw)
            manifest["files"][name] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        # JSON object keys roundtrip as strings; fixture and native capture match.
        expected["optimizer"]["state"] = {"0": expected["optimizer"]["state"][0]}
        raw = json.dumps(manifest).encode()
        (root/native.checkpoint.MANIFEST).write_bytes(raw)
        capture_context = []
        manager = Mock(rank=0, world_size=2)
        manager.model.state_dict.side_effect = lambda: (capture_context.append("model"), expected["model"])[1]
        manager.optimizer.state_dict.side_effect = lambda: (capture_context.append("optimizer"), expected["optimizer"])[1]
        manager.lr_scheduler.state_dict.return_value = expected["scheduler"]
        manager.get_rng_state.return_value = deepcopy(expected["rng"])
        @contextmanager
        def context(m):
            self.assertIs(m, manager)
            capture_context.append("enter")
            try:
                yield
            finally:
                capture_context.append("exit")
        return root, hashlib.sha256(raw).hexdigest(), expected, manager, context, capture_context

    def test_capture_reads_local_shards_and_preserves_boundary_rng(self):
        """Use actual rank-local bytes and the live state context, not file hashes alone."""
        with tempfile.TemporaryDirectory() as d:
            root, digest, expected, manager, context, order = self.make_fixture(d)
            def load(path):
                order.append(path.name.split("_world_size")[0])
                return json.loads(path.read_text())
            record = native.capture_rank(manager, root, step=2, manifest_sha256=digest,
                                         load_payload=load, state_context=context, encoder=None)
            self.assertEqual(order,["enter", "model", "model", "optim", "optimizer", "exit", "extra_state"])
            self.assertEqual(record, audit.compare_rank_restore(rank=0, world_size=2,step=2,
                              manifest_sha256=digest,expected=expected,actual=expected))
            manager.get_rng_state.assert_called_once()
            manager.load_rng_state.assert_called_once_with(expected["rng"])

    def test_mutated_payload_rejected_before_deserialization_rng_restored(self):
        """The manifest binds the read payload; restoring RNG must run on failure."""
        with tempfile.TemporaryDirectory() as d:
            root, digest, expected, manager, context, _ = self.make_fixture(d)
            (root/"model_world_size_2_rank_0.pt").write_bytes(b"invalid")
            load = Mock()
            with self.assertRaisesRegex(ValueError,"payload changed"):
                native.capture_rank(manager,root,step=2,manifest_sha256=digest,load_payload=load,state_context=context,encoder=None)
            load.assert_not_called()
            manager.load_rng_state.assert_called_once_with(expected["rng"])

    def test_stale_manifest_rejected(self):
        """An altered manifest cannot redefine the expected checkpoint."""
        with tempfile.TemporaryDirectory() as d:
            root, digest, expected, manager, context, _ = self.make_fixture(d)
            (root/native.checkpoint.MANIFEST).write_text("{}")
            with self.assertRaisesRegex(ValueError,"manifest changed"):
                native.capture_rank(manager,root,step=2,manifest_sha256=digest,load_payload=Mock(),state_context=context,encoder=None)
            manager.load_rng_state.assert_called_once_with(expected["rng"])


    @unittest.skipUnless(util.find_spec("torch"), "requires optional CPU Torch for tiny tensor fixtures")
    def test_torch_payload_capture_matches_typed_states(self):
        """Exercise the real torch loader and typed hashing with tiny CPU states only."""
        import numpy as np
        import torch
        from contextlib import nullcontext
        expected = state()
        expected["model"]["w"] = torch.tensor([1.,2.],dtype=torch.bfloat16)
        expected["optimizer"]["state"][0].update(step=torch.tensor(2.),exp_avg=torch.tensor([.1,.2]),exp_avg_sq=torch.tensor([.3,.4]))
        expected["rng"].update(cpu=torch.get_rng_state(),numpy=np.random.get_state(),cuda=torch.tensor([1,2],dtype=torch.uint8))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/"global_step_2";root.mkdir()
            manifest=dict(schema=1,trainer="verl_sft_engine",step=2,world_size=2,fsdp_version=2,files={})
            for kind,payload in (("model",expected["model"]),("optim",expected["optimizer"]),
                                 ("extra_state",dict(lr_scheduler=expected["scheduler"],rng=expected["rng"]))):
                name=f"{kind}_world_size_2_rank_0.pt";path=root/name
                torch.save(payload,path)
                manifest["files"][name]=dict(bytes=path.stat().st_size,sha256=native.checkpoint.common.digest(path))
            raw=json.dumps(manifest).encode();(root/native.checkpoint.MANIFEST).write_bytes(raw)
            digest=hashlib.sha256(raw).hexdigest()
            manager=Mock(rank=0,world_size=2)
            manager.model.state_dict.return_value=deepcopy(expected["model"])
            manager.optimizer.state_dict.return_value=deepcopy(expected["optimizer"])
            manager.lr_scheduler.state_dict.return_value=expected["scheduler"]
            manager.get_rng_state.return_value=expected["rng"]
            actual=native.capture_rank(manager,root,step=2,manifest_sha256=digest,
                                       load_payload=lambda p:torch.load(p,weights_only=False,map_location="cpu"),
                                       state_context=lambda _:nullcontext(),encoder=audit.shared.tensor_encoder)
            self.assertEqual(actual,audit.compare_rank_restore(rank=0,world_size=2,step=2,manifest_sha256=digest,
                              expected=expected,actual=expected,encoder=audit.shared.tensor_encoder))
            manager.load_rng_state.assert_called_once()

    @unittest.skipUnless(os.environ.get("VERL_SFT_SOURCE"), "set exact pinned source for native signature test")
    def test_verified_native_manager_signature(self):
        """Keep the thin wrapper aligned with the real pinned source without importing verl."""
        runner=import_module("infrastructure.7e_sft.run_7e")
        source=Path(os.environ["VERL_SFT_SOURCE"])
        runner.verify_verl_source(source)
        tree=ast.parse((source/"verl/utils/checkpoint/fsdp_checkpoint_manager.py").read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name == "FSDPCheckpointManager")
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name == "load_checkpoint")
        self.assertEqual([arg.arg for arg in method.args.args],["self","local_path","hdfs_path","del_local_after_load"])


class HookTests(unittest.TestCase):
    def hook(self, *, expected=None, actual=None, rank_failure=False, capture_error=False,
             persist_error=False, native_error=False):
        """Instantiate a fake pinned manager and explicit rank coordination seams."""
        events = []
        baseline = state()
        expected = baseline if expected is None else expected
        actual = baseline if actual is None else actual
        class Manager:
            rank = 0
            world_size = 2
            def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
                events.append(("native", local_path, hdfs_path, del_local_after_load))
                if native_error:
                    raise OSError("loader error")
                return "native-result"
        def capture(manager, root, **identity):
            events.append("capture")
            if capture_error:
                raise ValueError("bad local state")
            return audit.compare_rank_restore(rank=manager.rank,world_size=2,expected=expected,actual=actual,**identity)
        def persist(record):
            events.append(("persist", record))
            if persist_error:
                raise OSError("disk error")
        def coordinate(failed):
            events.append(("collective", failed))
            return failed or rank_failure
        native.install_load_hook(Manager,root="/tmp/global_step_2",step=2,manifest_sha256="a"*64,
                                 capture=capture,persist=persist,any_rank_failed=coordinate)
        return Manager, events

    def test_capture_occurs_after_native_once_and_before_return(self):
        """Native return value, protected payloads, receipt persistence and rank agreement."""
        manager, events = self.hook()
        self.assertEqual(manager().load_checkpoint("/tmp/global_step_2",del_local_after_load=True),"native-result")
        self.assertEqual(events[0],("native","/tmp/global_step_2",None,False))
        self.assertEqual(events[1],"capture")
        self.assertEqual(events[2][1]["outcome"],"matched")
        self.assertEqual(events[3],("collective",False))
        with self.assertRaisesRegex(ValueError,"already installed"):
            native.install_load_hook(manager,root="/tmp/global_step_2",step=2,manifest_sha256="a"*64,
                                     capture=Mock(),persist=Mock(),any_rank_failed=Mock())

    def test_drift_persists_receipt_before_coordinated_failure(self):
        """An altered optimizer moment cannot silently allow training on one rank."""
        actual = state(); actual["optimizer"]["state"][0]["exp_avg"] = [99]
        manager, events = self.hook(actual=actual)
        with self.assertRaisesRegex(RuntimeError,"At least one rank"):
            manager().load_checkpoint("/tmp/global_step_2")
        receipt = events[2][1]
        self.assertEqual(receipt["outcome"],"mismatch")
        self.assertNotEqual(receipt["components"]["optimizer"]["expected"],receipt["components"]["optimizer"]["actual"])
        self.assertEqual(events[3],("collective",True))

    def test_capture_persistence_and_peer_errors_do_not_return_success(self):
        """Every surviving rank reaches the agreement even on local audit errors."""
        for opts, flag in [({"capture_error":True},True),({"persist_error":True},True),({"rank_failure":True},False)]:
            with self.subTest(opts=opts):
                manager, events = self.hook(**opts)
                with self.assertRaises(RuntimeError): manager().load_checkpoint("/tmp/global_step_2")
                self.assertEqual(events[-1],("collective",flag))
                if opts.get("capture_error"):
                    self.assertEqual(events[2][1]["outcome"],"capture-error")

    def test_native_failure_never_enters_post_load_collective(self):
        """Avoid launching a second collective after native loader failure."""
        manager, events = self.hook(native_error=True)
        with self.assertRaises(OSError): manager().load_checkpoint("/tmp/global_step_2")
        self.assertEqual([event[0] for event in events],["native","persist"])
        self.assertEqual(events[1][1]["outcome"],"native-load-error")

    def test_wrong_checkpoint_never_delegates_or_deserializes(self):
        """Reject a stale path before touching the native loader."""
        manager, events = self.hook()
        with self.assertRaises(ValueError): manager().load_checkpoint("/tmp/global_step_3")
        self.assertEqual(events,[])

    def test_rank_event_refuses_overwrite(self):
        """Never erase a prior successful or failed rank record."""
        with tempfile.TemporaryDirectory() as d:
            native.write_rank_event(d, {"rank":0,"outcome":"capture-error"})
            with self.assertRaises(FileExistsError): native.write_rank_event(d,{"rank":0,"outcome":"matched"})
            self.assertEqual(json.loads((Path(d)/"rank_0.json").read_text())["outcome"],"capture-error")

if __name__ == "__main__":
    unittest.main()
