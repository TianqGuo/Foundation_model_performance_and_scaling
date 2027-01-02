"""Tiny CPU tests of the passive native train-batch boundary and receipts."""
import ast
from copy import deepcopy
from importlib import import_module, util
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

audit = import_module("infrastructure.7e_sft.consumed_batch_audit")
epoch_resume = import_module("infrastructure.7e_sft.epoch_resume")
WORKLOAD = "a" * 64
MANIFEST = "b" * 64
source = os.environ.get("VERL_SFT_SOURCE")
cpu_deps = all(util.find_spec(name) for name in ("torch", "torchdata", "tensordict"))


def batch(samples, *, jagged=True):
    """Build the actual project's three token fields as tiny CPU tensors."""
    import torch
    from tensordict import TensorDict

    fields = dict(input_ids=[torch.tensor(s) for s in samples],
                  position_ids=[torch.arange(len(s)) for s in samples],
                  loss_mask=[torch.ones(len(s), dtype=torch.long) for s in samples])
    make = (lambda rows: torch.nested.as_nested_tensor(rows, layout=torch.jagged)) if jagged else torch.stack
    return TensorDict({k: make(v) for k, v in fields.items()}, batch_size=[len(samples)])


def receipt(rank, mode, fields):
    """Build a contract receipt with the exact test workload identity."""
    return dict(schema=1, rank=rank, world_size=2, saved_step=2, training_step=3,
                mode=mode, outcome="consumed", workload_sha256=WORKLOAD,
                manifest_sha256=MANIFEST if mode == "resume" else None, fields=fields)


@unittest.skipUnless(cpu_deps, "requires CPU Torch, torchdata and TensorDict")
class BatchAuditTests(unittest.TestCase):
    def test_jagged_content_order_and_mask(self):
        """Different token, row order, mask or position fingerprints differ."""
        import torch
        first = batch([[1, 2], [3, 4, 5]])
        same = batch([[1, 2], [3, 4, 5]])
        original = audit.batch_fingerprints(first)
        self.assertEqual(original, audit.batch_fingerprints(same))
        for different in (batch([[1, 2], [3, 4, 6]]),
                          batch([[3, 4, 5], [1, 2]]),
                          batch([[1], [2, 3, 4, 5]])):
            self.assertNotEqual(original, audit.batch_fingerprints(different))
        changed = batch([[1, 2], [3, 4, 5]])
        changed["loss_mask"].values()[0] = 0
        self.assertNotEqual(original["loss_mask"], audit.batch_fingerprints(changed)["loss_mask"])
        changed["position_ids"].values()[0] = 4
        self.assertNotEqual(original["position_ids"], audit.batch_fingerprints(changed)["position_ids"])
        self.assertNotEqual(audit.batch_fingerprints(batch([[1, 2], [3, 4]])),
                            audit.batch_fingerprints(batch([[1, 2], [3, 4]], jagged=False)))
        with self.assertRaises(ValueError):
            audit.batch_fingerprints({"input_ids": torch.ones(2, 2)})
        wrong = dict(input_ids=torch.ones(2, 3), position_ids=torch.ones(2, 2),
                     loss_mask=torch.ones(2, 3))
        with self.assertRaises(ValueError):
            audit.batch_fingerprints(wrong)

    def test_compare_rejects_missing_stale_and_changed(self):
        """No matching claim without two exact per-rank receipts per phase."""
        fields = [audit.batch_fingerprints(batch([[rank, 2], [rank, 3, 4]])) for rank in (0, 1)]
        baseline = [receipt(r, "baseline", fields[r]) for r in (0, 1)]
        resumed = [receipt(r, "resume", fields[r]) for r in (0, 1)]
        def verify(b, r):
            return audit.compare_consumed_batches(b, r, saved_step=2, workload_sha256=WORKLOAD,
                                                  manifest_sha256=MANIFEST)
        self.assertEqual(verify(baseline, resumed),
                         dict(next_batch_match=True, training_step=3, ranks=[0, 1],
                              training_state_recovery_verified=False))
        for k, v in (("rank", 0), ("world_size", 1), ("training_step", 4),
                     ("saved_step", True), ("manifest_sha256", "c"*64),
                     ("workload_sha256", "d"*64), ("mode", "baseline"),
                     ("outcome", "capture-error"), ("fields", {"input_ids":"f"*64})):
            with self.subTest(k=k):
                altered = deepcopy(resumed)
                altered[1][k] = v
                with self.assertRaises(ValueError):
                    verify(baseline, altered)
        with self.assertRaises(ValueError):
            verify(baseline, resumed[:1])
        with self.assertRaises(RuntimeError):
            verify(baseline, [receipt(0,"resume",fields[1]), receipt(1,"resume",fields[0])])

    def test_actual_delegate_and_restore_on_failure(self):
        """Capture pre-call bytes; do not replace or consume the incoming object."""
        import torch
        for fail in ("none", "native", "persist", "short"):
            with self.subTest(fail=fail):
                events, consumed = [], []
                incoming = batch([[1,2], [3,4,5]])
                digest = audit.batch_fingerprints(incoming)
                class Client:
                    def train_batch(self, data):
                        consumed.append(data)
                        if fail == "native":
                            raise RuntimeError("native failure")
                        data["input_ids"].values()[0] = 99
                        return "native return"
                class Trainer:
                    rank, resume_global_step, total_training_steps = 0, 2, 4
                    training_client = Client()
                    def fit(self):
                        if fail != "short":
                            return self.training_client.train_batch(data=incoming)
                def persist(value):
                    if fail == "persist":
                        raise OSError("receipt failure")
                    events.append(value)
                audit.install_consumed_batch_hook(Trainer, rank=0, saved_step=2, workload_sha256=WORKLOAD,
                    mode="resume", manifest_sha256=MANIFEST, persist=persist)
                state = torch.get_rng_state().clone()
                if fail == "none":
                    self.assertEqual(Trainer().fit(),"native return")
                    self.assertEqual(events[0]["fields"],digest)
                else:
                    with self.assertRaises((RuntimeError,OSError)):
                        Trainer().fit()
                    self.assertEqual(events,[])
                self.assertEqual(len(consumed), 0 if fail == "short" else 1)
                if consumed:
                    self.assertIs(consumed[0], incoming)
                self.assertTrue(torch.equal(state, torch.get_rng_state()))
                self.assertNotIn("train_batch", vars(Trainer.training_client))

    def test_rng_capture_precedes_first_native_draw(self):
        """The receipt captures the state at the real call, not after the update."""
        import torch
        incoming=batch([[1,2],[3,4,5]])
        events=[]
        observations=[]
        def capture():
            return {"cpu":audit.contract.shared.fingerprint(torch.get_rng_state(),
                       audit.contract.shared.tensor_encoder)}
        class Client:
            def train_batch(self,data):
                observations.append(capture())
                torch.rand(1)
        class Trainer:
            rank, resume_global_step, total_training_steps=0,2,3
            training_client=Client()
            def fit(self):
                self.training_client.train_batch(incoming)
        audit.install_consumed_batch_hook(Trainer,rank=0,saved_step=2,workload_sha256=WORKLOAD,
            mode="resume",manifest_sha256=MANIFEST,persist=events.append,capture_rng=capture)
        Trainer().fit()
        self.assertEqual(events[0]["pre_batch_rng"],observations[0])
        self.assertNotEqual(events[0]["pre_batch_rng"],capture())


@unittest.skipUnless(source and cpu_deps, "requires pinned verl source and CPU dependencies")
class NativeFitTests(unittest.TestCase):
    def test_pinned_fit_baseline_and_resume_consumed_batches(self):
        """Execute pinned fit() against real rank-partitioned StatefulDataLoader.

        Native model/engine/profile/validation are inert; no GPU evidence.
        Preserve the upstream loop, sampler setup and real train_batch call.
        """
        import logging
        import torch
        from tensordict import TensorDict
        from tensordict.tensorclass import NonTensorData, NonTensorStack
        from torch.utils.data import DistributedSampler
        from torchdata.stateful_dataloader import StatefulDataLoader
        from importlib.metadata import version

        self.assertEqual(version("torchdata"),"0.11.0")
        self.assertEqual(version("tensordict"),"0.10.0")
        root = Path(source)
        def function(path, names, scope, cls=None):
            file = root / path
            module = ast.parse(file.read_text())
            nodes = module.body if cls is None else next(n.body for n in module.body
                            if isinstance(n, ast.ClassDef) and n.name == cls)
            methods = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name in names]
            self.assertEqual({m.name for m in methods},set(names))
            exec(compile(ast.Module(body=methods,type_ignores=[]),str(file),"exec"),scope)
            return scope
        td = function("verl/utils/tensordict_utils.py",
                      {"get_tensordict","assign_non_tensor","assign_non_tensor_data","assign_non_tensor_stack"},
                      dict(torch=torch,TensorDict=TensorDict,NonTensorData=NonTensorData,NonTensorStack=NonTensorStack))
        native = function("verl/trainer/sft_trainer.py",{"fit"},
                          dict(logger=logging.getLogger("test"),log_with_rank=lambda *args,**kw:None,
                               aggressive_empty_cache=lambda **kw:None,log_gpu_memory_usage=lambda *args,**kw:None,
                               tqdm=lambda iterable,**kw:iterable,tu=SimpleNamespace(**td),
                               NonTensorData=NonTensorData),cls="SFTTrainer")["fit"]
        baseline, resumed = {False: [], True: []}, {False: [], True: []}
        for rank in (0,1):
            for exhausted in (False,True):
                with self.subTest(rank=rank, exhausted=exhausted):
                    # Two batches per epoch (checkpoint at epoch boundary), or four
                    # batches per epoch (mid-epoch checkpoint).
                    settings = import_module("infrastructure.7e_sft.config")
                    cfg = settings.SFTConfig(train_count=8 if exhausted else 16,
                                             epoch_batches=2 if exhausted else None).validate()
                    samples = [[i+1]*(2+i%3) for i in range(cfg.train_count)]
                    def fresh():
                        sampler = DistributedSampler(samples,num_replicas=2,rank=rank,
                                                     shuffle=True,seed=9)
                        def collate(rows):
                            td = batch(rows)
                            return {key:td[key] for key in audit.REQUIRED_FIELDS}
                        return StatefulDataLoader(samples,batch_size=2,sampler=sampler,
                                                  num_workers=0,collate_fn=collate), sampler
                    def run(mode, enabled, saved=None, candidate=False):
                        torch.manual_seed(42)
                        loader,sampler = fresh()
                        if saved is not None:
                            if candidate:
                                identity = dict(saved_step=2, saved_epoch_batches=len(loader),
                                                current_epoch_batches=len(loader), rank_batch_size=2)
                                decision = epoch_resume.recovery_position(saved, **identity)
                                epoch_resume.apply_verified_position(loader, deepcopy(saved),
                                                                     decision=decision, **identity)
                            else:
                                loader.load_state_dict(deepcopy(saved))
                        consumed, events, checkpoints = [], [], {}
                        class Client:
                            def train_batch(self,data):
                                consumed.append(audit.batch_fingerprints(data))
                                return None
                        class Trainer:
                            fit = native
                            def _get_batch_seqlens(self,data):
                                return [row.numel() for row in data["input_ids"].unbind()]
                        instance = Trainer()
                        instance.rank = rank
                        instance.engine = SimpleNamespace(is_mp_src_rank_with_outputs=lambda:False)
                        instance.resume_global_step = 2 if saved is not None else 0
                        instance.train_sampler, instance.train_dataloader = sampler,loader
                        instance.training_client = Client()
                        instance.total_training_steps, instance.steps_per_epoch = cfg.total_steps, len(loader)
                        instance.global_batch_size = 4
                        instance.device_name = "cpu"
                        instance.start_profile_step = instance.end_profile_step = -1
                        instance.val_dataloader = None
                        instance.test_freq, instance.save_freq = -1, 2
                        instance.ckpt_handler = SimpleNamespace(save_checkpoint=lambda step:
                                                              checkpoints.update({step:deepcopy(loader.state_dict())}))
                        instance.model_config = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0))
                        instance.config = SimpleNamespace(
                            model=SimpleNamespace(use_remove_padding=True),
                            data=SimpleNamespace(use_dynamic_bsz=True,max_token_len_per_gpu=128,
                                                 micro_batch_size_per_gpu=1,pad_mode="no_padding"),
                            # Retain the intentionally longer negative control to
                            # expose the unmodified cursor divergence; normal and
                            # corrected paths execute the bounded actual cap.
                            trainer=SimpleNamespace(total_epochs=3 if exhausted and saved is not None
                                                    and not candidate else cfg.native_epochs()))
                        self.assertIsNone(loader._iterator)
                        if enabled:
                            audit.install_consumed_batch_hook(Trainer,rank=rank,saved_step=2,
                                workload_sha256=WORKLOAD,mode=mode,
                                manifest_sha256=MANIFEST if mode=="resume" else None,persist=events.append)
                        instance.fit()
                        return consumed,events,checkpoints,torch.get_rng_state().clone()
                    plain = run("baseline",False)
                    observed = run("baseline",True)
                    self.assertEqual(plain[0],observed[0])
                    self.assertTrue(torch.equal(plain[3],observed[3]))
                    restored_plain = run("resume",False,observed[2][2])
                    restored = run("resume",True,observed[2][2])
                    self.assertEqual(restored_plain[0],restored[0])
                    self.assertTrue(torch.equal(restored_plain[3],restored[3]))
                    self.assertEqual(len(observed[1]),1)
                    self.assertEqual(len(restored[1]),1)
                    self.assertEqual(observed[0][2],observed[1][0]["fields"])
                    self.assertEqual(restored[0][0],restored[1][0]["fields"])
                    # At the exact epoch boundary native save occurs before
                    # StopIteration, so restored loader may apply the old
                    # consumed cursor to the next epoch. This pinned CPU
                    # fixture exposes a real divergence without blaming the
                    # passive audit. Keep the mismatch as a negative test.
                    if exhausted:
                        self.assertFalse(observed[2][2]["_iterator_finished"])
                        self.assertEqual(observed[2][2]["_sampler_iter_yielded"], 2)
                    # Candidate uses the same native fit, count and real batch
                    # fingerprints, rather than merely checking loader length.
                    corrected = run("resume", True, observed[2][2], candidate=True)
                    self.assertEqual(len(corrected[0]), 2)
                    self.assertEqual(observed[0][2:], corrected[0])
                    self.assertEqual(observed[1][0]["fields"], corrected[1][0]["fields"])
                    baseline[exhausted].extend(observed[1])
                    resumed[exhausted].extend(restored[1])
        def compare(exhausted):
            return audit.compare_consumed_batches(baseline[exhausted],resumed[exhausted],
                saved_step=2,workload_sha256=WORKLOAD,manifest_sha256=MANIFEST)
        self.assertTrue(compare(False)["next_batch_match"])
        self.assertNotEqual(baseline[True][1]["fields"],resumed[True][1]["fields"])
        with self.assertRaisesRegex(RuntimeError,"consumed batch differs"):
            compare(True)


if __name__ == "__main__":
    unittest.main()
