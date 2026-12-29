"""CPU tests for the guarded local epoch-resume candidate."""
from copy import deepcopy
from importlib import import_module, util
import unittest

policy = import_module("infrastructure.7e_sft.epoch_resume")


@unittest.skipUnless(util.find_spec("torch") and util.find_spec("torchdata"),
                     "requires CPU Torch and torchdata")
class EpochResumeTests(unittest.TestCase):
    def loader(self, rank):
        """Use the same stateless two-rank sampler format as the pinned SFT."""
        from torch.utils.data import DistributedSampler
        from torchdata.stateful_dataloader import StatefulDataLoader
        data = list(range(16))
        sampler = DistributedSampler(data, num_replicas=2, rank=rank, shuffle=True,
                                     seed=7, drop_last=True)
        loader = StatefulDataLoader(data, sampler=sampler, batch_size=2,
                                    drop_last=True, num_workers=0)
        return loader, sampler

    def saved(self, rank, count):
        """Capture actual loader state before the native loop sees StopIteration."""
        loader, _ = self.loader(rank)
        it = iter(loader)
        for _ in range(count):
            next(it)
        return deepcopy(loader.state_dict())

    def identity(self, step):
        """Known same-workload size and batch size for this synthetic fixture."""
        return dict(saved_step=step, saved_epoch_batches=4,
                    current_epoch_batches=4, rank_batch_size=2)

    def test_same_workload_all_rank_streams(self):
        """Both normal controls reproduce every remaining batch in two epochs."""
        for step in (2, 4):
            states = {rank:self.saved(rank, step) for rank in (0, 1)}
            identity = self.identity(step)
            decision = policy.plan_resume(states, **identity)
            self.assertEqual(decision, "restore-cursor" if step == 2 else "fresh-next-epoch")
            for rank in (0, 1):
                with self.subTest(step=step, rank=rank):
                    base, sampler = self.loader(rank)
                    expected = []
                    for epoch in (0, 1):
                        sampler.set_epoch(epoch)
                        expected.extend(batch.tolist() for batch in base)
                    loader, sampler = self.loader(rank)
                    policy.apply_verified_position(loader, states[rank], decision=decision, **identity)
                    self.assertIsNone(loader._iterator)
                    actual = []
                    for epoch in range(step // 4, 2):
                        sampler.set_epoch(epoch)
                        actual.extend(batch.tolist() for batch in loader)
                    self.assertEqual(actual, expected[step:])

    def test_incomplete_and_mixed_rank_checkpoint(self):
        """Nominal boundary is insufficient if a rank restarted from scratch."""
        states = {0:self.saved(0, 4), 1:self.saved(1, 1)}
        with self.assertRaisesRegex(ValueError, "progress"):
            policy.plan_resume(states, **self.identity(4))
        with self.assertRaisesRegex(ValueError, "Both"):
            policy.plan_resume({0:states[0]}, **self.identity(4))

    def test_unsupported_or_changed_state(self):
        """Fail closed for ambiguous epoch length, dataset state, or bad counters."""
        state = self.saved(0, 4)
        identity = self.identity(4)
        for change in ({"dataset_state":{"offset":42}}, {"_num_yielded":True},
                       {"_sampler_iter_state":{"samples_yielded":6}},
                       {"_iterator_finished":1}, {"unexpected":0}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                policy.recovery_position(dict(state,**change), **identity)
        with self.assertRaisesRegex(ValueError, "Changed epoch length"):
            policy.recovery_position(state, **dict(identity,current_epoch_batches=2))
        for key,value in (("saved_step",0),("saved_step",True),("rank_batch_size",False)):
            with self.assertRaises(ValueError):
                policy.recovery_position(state, **dict(identity,**{key:value}))

    def test_no_eager_or_already_queued_loader(self):
        """Do not try to clear a loader already initialized or loaded."""
        state = self.saved(0,4)
        loader,_ = self.loader(0)
        loader.load_state_dict(state)
        with self.assertRaisesRegex(ValueError,"pristine"):
            policy.apply_verified_position(loader,state,decision="fresh-next-epoch",**self.identity(4))
        self.assertIsNone(loader._iterator)
        loader,_ = self.loader(0)
        with self.assertRaisesRegex(ValueError,"does not match"):
            policy.apply_verified_position(loader,state,decision="restore-cursor",**self.identity(4))
        self.assertIsNone(loader._iterator)


if __name__ == "__main__":
    unittest.main()
