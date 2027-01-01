"""CPU contracts for pinned native verl SFT; no Torch/model/tokenizer loading."""
import ast
from importlib import import_module, util
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

runner = import_module("infrastructure.7e_sft.run_7e")
prepare = import_module("infrastructure.7e_sft.prepare")
config = import_module("infrastructure.7e_sft.config")
workload = import_module("workloads.sft_workload")
gate = import_module("infrastructure.7e_sft.runtime_check")
SOURCE = os.environ.get("VERL_SFT_SOURCE")


class FakeTokenizer:
    """Encode inert test text deterministically without any real tokenizer library."""
    eos_token_id = 0

    def encode(self, text, *, add_special_tokens):
        """Return word lengths and fail if the adapter requests implicit special tokens."""
        if add_special_tokens:
            raise AssertionError("No implicit BOS/chat markers")
        return [len(word) for word in text.split()]


class NativeSFTTests(unittest.TestCase):
    def make_bundle(self, root):
        """Write a fresh synthetic prepared split with exact source-byte provenance."""
        path = root/"source.jsonl"
        raw = "".join(json.dumps(dict(prompt=f"p{i}",response=f"r{i}"))+"\n" for i in range(20)).encode()
        path.write_bytes(raw)
        output = root/"bundle"
        prepare.prepare(path,output,config.SFTConfig(train_count=16,eval_count=4),
                        expected_sha256=hashlib.sha256(raw).hexdigest())
        return output

    def dataset(self, root, *, minimum=2, report=False):
        """Create valid/overlength rows and native adapter options without native imports."""
        path = root/"evaluation.jsonl"
        rows = [dict(source_index=i,prompt="raw prompt",response="answer") for i in range(3)]
        rows.append(dict(source_index=3,prompt="word "*20,response="answer"))
        raw = "".join(json.dumps(row)+"\n" for row in rows).encode()
        path.write_bytes(raw)
        options = dict(pad_mode="no_padding",truncation="error",max_length=8,train_batch_size=2,
            part7=dict(file_hashes={str(path.resolve()):hashlib.sha256(raw).hexdigest()},
                       min_examples_per_file={path.name:minimum},report_dir=str(root/"reports") if report else None))
        return path, options

    def test_mask_matches_native_next_token_convention(self):
        """Keep the prompt untrained and response/EOS trained; native verl shifts once."""
        with tempfile.TemporaryDirectory() as folder:
            path, options = self.dataset(Path(folder))
            data = workload.RawSFTDataset([path],FakeTokenizer(),options)
            fake_torch = SimpleNamespace(long="int64",tensor=lambda value,**kw:list(value),
                                         arange=lambda count,**kw:list(range(count)))
            with patch.dict(sys.modules,{"torch":fake_torch}):
                row = data[0]
            self.assertEqual(set(row),{"input_ids","position_ids","loss_mask"})
            self.assertEqual(row["input_ids"],[3,6,6,0])
            self.assertEqual(row["loss_mask"],[0,0,1,1])
            self.assertEqual(row["position_ids"],[0,1,2,3])
            # Native sft_loss rolls this mask left, supervising first response and EOS.
            self.assertEqual(row["loss_mask"][1:]+row["loss_mask"][:1],[0,1,1,0])

    def test_exclusions_and_batch_tail_are_recorded(self):
        """Avoid hidden eval drop_last omissions and keep the reason/source indices."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path, options = self.dataset(root,report=True)
            data = workload.RawSFTDataset([path],FakeTokenizer(),options)
            self.assertEqual(len(data),2)
            self.assertEqual(data.report["excluded"],[dict(source_index=3,tokens=22)])
            self.assertEqual(data.report["batch_tail_source_indices"],[2])
            receipt = json.loads(next((root/"reports").glob("*.json")).read_text())
            self.assertEqual(receipt["source_indices"],[0,1])

    def test_insufficient_pairs_fail_with_exclusion_evidence(self):
        """Do not proceed with a dataset unable to complete the requested updates."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path, options = self.dataset(root,minimum=4,report=True)
            with self.assertRaises(ValueError):workload.RawSFTDataset(path,FakeTokenizer(),options)
            self.assertTrue(list((root/"reports").glob("*.json")))

    def test_dataset_rejects_changed_bytes_and_template_modes(self):
        """Fail before native model construction on changed inputs or masking contracts."""
        with tempfile.TemporaryDirectory() as folder:
            path, options = self.dataset(Path(folder))
            changed = dict(options,pad_mode="right")
            with self.assertRaises(ValueError):workload.RawSFTDataset(path,FakeTokenizer(),changed)
            with self.assertRaises(ValueError):workload.RawSFTDataset(path,FakeTokenizer(),options,processor=object())
            path.write_text("{}\n")
            with self.assertRaises(ValueError):workload.RawSFTDataset(path,FakeTokenizer(),options)

    def test_read_bundle_verifies_adapter_bytes_and_order(self):
        """Transferred bundle hashes and source-order provenance are enforced."""
        with tempfile.TemporaryDirectory() as folder:
            bundle = self.make_bundle(Path(folder))
            data, _, identity = runner.read_bundle(bundle)
            self.assertEqual(len(data["train"]),16)
            self.assertEqual(len(identity),64)
            path = bundle/"manifest.json"
            manifest = json.loads(path.read_text())
            manifest["adapter_sha256"] = "0"*64
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):runner.read_bundle(bundle)

    def test_manifest_cannot_hide_split_overlap(self):
        """Self-consistent file hashes still must not permit train/evaluation overlap."""
        with tempfile.TemporaryDirectory() as folder:
            bundle = self.make_bundle(Path(folder))
            first = json.loads((bundle/"train.jsonl").read_text().splitlines()[0])
            path = bundle/"evaluation.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[0]["prompt"] = first["prompt"]
            raw = "".join(json.dumps(row)+"\n" for row in rows).encode()
            path.write_bytes(raw)
            manifest = json.loads((bundle/"manifest.json").read_text())
            manifest["files"][path.name]["sha256"] = hashlib.sha256(raw).hexdigest()
            (bundle/"manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):runner.read_bundle(bundle)

    def test_snapshot_staging_and_integrity_without_tensors(self):
        """Preserve immutable download args/reuse and reject changed inert fixture assets."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)/"model"
            settings = config.SFTConfig(model_revision="a"*40)
            calls = []
            def download(**kwargs):
                """Create inert fixture bytes, never a real checkpoint or tokenizer."""
                calls.append(kwargs)
                partial = Path(kwargs["local_dir"])
                for name in ("config.json","tokenizer_config.json","tokenizer.json"):
                    (partial/name).write_text("{}")
                (partial/"model.safetensors").write_bytes(b"inert fixture; not model weights")
            api = SimpleNamespace(token="synthetic-unused-token",model_info=lambda *a,**k:SimpleNamespace(sha="a"*40))
            with patch.dict(sys.modules,{"huggingface_hub":SimpleNamespace(snapshot_download=download)}):
                receipt = runner.stage_model(root,settings,api)
                self.assertEqual(runner.verify_snapshot(root,settings),receipt)
                self.assertEqual(runner.stage_model(root,settings,api),receipt)
            self.assertEqual(len(calls),1)
            self.assertEqual(calls[0]["revision"],"a"*40)
            (root/"config.json").write_text('{"changed":true}')
            with self.assertRaises(ValueError):runner.verify_snapshot(root,settings)

    def test_escaping_shard_reference_is_rejected(self):
        """Model index references must stay inside the verified inventory."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("config.json","tokenizer_config.json","tokenizer.json"):
                (root/name).write_text("{}")
            (root/"model-1.safetensors").write_bytes(b"inert")
            (root/"model.safetensors.index.json").write_text(json.dumps(dict(weight_map={"x":"../elsewhere.safetensors"})))
            with self.assertRaises(ValueError):runner.snapshot_inventory(root)

    def test_delegation_is_native_two_rank_torchrun(self):
        """The launch target is the framework's SFT entrypoint with exactly two ranks."""
        command = runner.native_command(Path("/tmp/config with spaces"),python="/isolated/python")
        self.assertEqual(command[:3],["/isolated/python","-m","torch.distributed.run"])
        self.assertIn("--nproc_per_node=2",command)
        self.assertIn("verl.trainer.sft_trainer",command)
        self.assertIn("/tmp/config with spaces",command)

    def test_check_imports_no_training_stack(self):
        """Configuration/adapter import never starts Ray or imports model/GPU libraries."""
        script = "import importlib,sys; importlib.import_module('infrastructure.7e_sft.run_7e'); importlib.import_module('workloads.sft_workload'); assert not any(x in sys.modules for x in ['torch','ray','transformers','huggingface_hub'])"
        subprocess.run([sys.executable,"-c",script],cwd=runner.ROOT,check=True)

    def test_candidate_versions_reject_the_superseded_stack(self):
        """Use the accepted verl core identities, not the removed Ray Train candidate."""
        versions = dict(gate.CORE_VERSIONS,torch="2.9.0+cu130")
        self.assertEqual(gate.validate_versions(versions)["torch"],"2.9.0+cu130")
        versions["ray"] = "2.59.0"
        with self.assertRaises(ValueError):gate.validate_versions(versions)

    def test_runtime_gate_pins_resume_dependencies_and_cuda_wheel(self):
        """Reject changed loader/sampler and CPU wheel before native imports."""
        for name, bad in (("torch", "2.9.0+cpu"), ("torch", "2.9.0+cu128"),
                          ("torchdata", "0.10.0"), ("tensordict", "0.11.0"),
                          ("numpy", "2.3.5"), ("hydra-core", "1.3.1")):
            with self.subTest(name=name, bad=bad):
                with self.assertRaisesRegex(ValueError, name):
                    gate.validate_versions(dict(gate.CORE_VERSIONS, **{name: bad}))
        with self.assertRaisesRegex(ValueError, "torchdata"):
            gate.validate_versions({k:v for k,v in gate.CORE_VERSIONS.items() if k != "torchdata"})

    def test_runtime_gate_uses_verified_checkout_not_shadow_package(self):
        """Check real module resolution without executing a candidate package."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("reviewed", "shadow"):
                package = root/name/"verl"
                package.mkdir(parents=True)
                (package/"__init__.py").write_text("raise AssertionError('must not import')\n")
            script = ("import sys, importlib; "
                      "gate=importlib.import_module('infrastructure.7e_sft.runtime_check'); "
                      "gate.validate_source_origin(sys.argv[1]); assert 'verl' not in sys.modules")
            env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root/"reviewed"), str(runner.ROOT)]))
            subprocess.run([sys.executable, "-c", script, str(root/"reviewed")], env=env, check=True)
            env["PYTHONPATH"] = os.pathsep.join([str(root/"shadow"), str(runner.ROOT)])
            failure = subprocess.run([sys.executable, "-c", script, str(root/"reviewed")],
                                     env=env, capture_output=True, text=True)
            self.assertNotEqual(failure.returncode, 0)
            self.assertIn("must resolve to verified checkout", failure.stderr)
            self.assertNotIn("AssertionError", failure.stderr)

    def test_runtime_cli_reports_failure_not_success(self):
        """The actual shell entrypoint cannot emit success for a missing source."""
        env = dict(os.environ, PART7_PYTHON=sys.executable)
        shell = runner.ROOT/"infrastructure/7e_sft/part7E.sh"
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run(["bash", str(shell), "runtime", "--verl-source", folder],
                                    env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("runtime gate failed", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_runtime_cli_json_does_not_claim_gpu_acceptance(self):
        """A model-free successful gate preserves the explicit unverified flags."""
        from io import StringIO
        from contextlib import redirect_stdout
        expected = dict(model_loaded=False, gpu_execution_verified=False,
                        training_state_recovery_verified=False)
        with patch.object(gate, "check_runtime", return_value=expected) as check, redirect_stdout(StringIO()) as out:
            self.assertEqual(gate.main(["--verl-source", "/candidate"]), 0)
        check.assert_called_once_with(Path("/candidate"))
        self.assertEqual(json.loads(out.getvalue()), expected)

    @unittest.skipUnless(SOURCE,"Set VERL_SFT_SOURCE to the exact pinned source for CPU contract checks")
    def test_actual_source_config_and_checkpoint_contract(self):
        """Compose actual upstream defaults without importing/instantiating verl models."""
        from omegaconf import OmegaConf
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            bundle = self.make_bundle(root)
            native = runner.compose_config(Path(SOURCE),bundle,root/"model",root/"run",
                                           config.SFTConfig(train_count=16,eval_count=4))
            resolved = OmegaConf.to_container(native,resolve=True)
            self.assertEqual(resolved["engine"]["strategy"],"fsdp2")
            self.assertEqual(resolved["trainer"]["n_gpus_per_node"],2)
            self.assertEqual(resolved["trainer"]["resume_mode"],"disable")
            self.assertEqual(resolved["checkpoint"]["save_contents"],["model","optimizer","extra"])
            self.assertEqual(resolved["checkpoint"]["load_contents"],["model","optimizer","extra"])
            self.assertEqual(resolved["data"]["train_batch_size"],4)
            self.assertEqual(resolved["data"]["micro_batch_size_per_gpu"],1)
            self.assertEqual(resolved["data"]["pad_mode"],"no_padding")
            self.assertEqual(resolved["model"]["override_config"]["attn_implementation"],"flash_attention_2")
            self.assertEqual(resolved["trainer"]["total_training_steps"],4)

    @unittest.skipUnless(SOURCE,"Set VERL_SFT_SOURCE for exact native config")
    def test_cross_epoch_cli_and_actual_accepted_rows(self):
        """Prepare a real bounded bundle and compose pinned Hydra; reject changed geometry."""
        from dataclasses import replace
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root/"source.jsonl"
            raw = "".join(json.dumps(dict(prompt=f"p{i}", response=f"r{i}"))+"\n" for i in range(12)).encode()
            path.write_bytes(raw)
            bundle = root/"bundle"
            shell = runner.ROOT/"infrastructure/7e_sft/part7E.sh"
            env = dict(os.environ, PART7_PYTHON=sys.executable)
            command = ["bash",str(shell),"prepare","--source",str(path),"--expected-sha256",
                       hashlib.sha256(raw).hexdigest(),"--output",str(bundle),"--train-count","8",
                       "--eval-count","4","--epoch-batches","2","--total-steps","4","--checkpoint-step","2"]
            subprocess.run(command,env=env,check=True,capture_output=True,text=True)
            result = subprocess.run(["bash",str(shell),"train","--check-config","--bundle",str(bundle),
                                     "--verl-source",SOURCE],env=env,check=True,capture_output=True,text=True)
            self.assertIn("total_epochs: 2",result.stdout)
            _, prepared, _ = runner.read_bundle(bundle)
            native = runner.compose_config(Path(SOURCE),bundle,root/"model",root/"run",prepared)
            self.assertEqual((native.trainer.total_epochs,native.trainer.total_training_steps,
                              native.trainer.save_freq,native.data.part7.min_examples_per_file["train.jsonl"]),(2,4,2,8))
            dataset = workload.RawSFTDataset(str(bundle/"train.jsonl"),FakeTokenizer(),native.data)
            self.assertEqual(len(dataset),8)
            class ExcludingTokenizer(FakeTokenizer):
                def encode(self,text,*,add_special_tokens):
                    return [1]*3000 if text==runner.read_bundle(bundle)[0]["train"][0]["prompt"] else super().encode(text,add_special_tokens=add_special_tokens)
            with self.assertRaisesRegex(ValueError,"Too few usable"):
                workload.RawSFTDataset(str(bundle/"train.jsonl"),ExcludingTokenizer(),native.data)
            with self.assertRaisesRegex(ValueError,"differs from prepared bundle"):
                runner.compose_config(Path(SOURCE),bundle,root/"model",root/"run",replace(prepared,total_steps=3))
            checkpoint = import_module("infrastructure.7e_sft.checkpoint")
            geometry = import_module("infrastructure.7e_sft.epoch_geometry")
            identity = checkpoint.identity(replace(prepared,model_revision="a"*40),"b"*64,
                {"config.json":"c"*64},{"packages":{"torch":"2.9.0"}} ,
                image="cloud-host; image identity pending packaging")
            self.assertEqual(identity["workload"]["epoch_batches"],2)
            self.assertEqual(identity["workload"]["total_steps"],4)
            from test_7e_resume_worker import payloads
            expected = dict(schema=1,source_sha256="d"*64,native_tokens_sha256="e"*64,accepted_rows=8,
                            dp_size=2,rank_batch_size=2,epoch_batches=2,sampler_seed=0,shuffle=True,drop_last=True,num_workers=0)
            saved = payloads(root/"producer",2)
            with self.assertRaisesRegex(ValueError,"requires accepted geometry"):
                checkpoint.seal(saved,identity)
            checkpoint.seal(saved,identity,epoch_geometry=expected)
            self.assertEqual(checkpoint.resume_settings(saved,identity,4)["total_training_steps"],4)
            with self.assertRaisesRegex(ValueError,"final schedule"):
                checkpoint.resume_settings(saved,identity,3)
            with patch.object(runner,"require_cloud_context",return_value="cloud-host"):
                for controls in (dict(audit_next_batch=1),dict(stop_after_step=1),dict(resume_from=saved,stop_after_step=2)):
                    with self.subTest(controls=controls), self.assertRaisesRegex(ValueError,"declared boundary"):
                        runner.launch(bundle,root/"run",source=Path(SOURCE),**controls)
                wrong = payloads(root/"wrong",1)
                checkpoint.seal(wrong,identity,epoch_geometry=expected)
                with self.assertRaisesRegex(ValueError,"boundary checkpoint"):
                    runner.launch(bundle,root/"run",source=Path(SOURCE),resume_from=wrong)
            # Two matching reports still must have the intended epoch geometry.
            self.assertEqual(geometry.validate_geometry(expected,identity["workload"]),expected)
            with self.assertRaisesRegex(ValueError,"declared boundary"):
                geometry.validate_geometry(dict(expected,accepted_rows=4,epoch_batches=1),identity["workload"])

    @unittest.skipUnless(SOURCE,"Set VERL_SFT_SOURCE for native custom-dataset API checks")
    def test_real_native_dataset_factory_and_loader(self):
        """Execute the pinned factory/stdlib loader on fake token IDs, not a model."""
        import builtins
        source = Path(SOURCE)
        runner.verify_verl_source(source)
        spec = util.spec_from_file_location("reviewed_verl_import_utils",source/"verl/utils/import_utils.py")
        helpers = util.module_from_spec(spec)
        spec.loader.exec_module(helpers)
        tree = ast.parse((source/"verl/trainer/sft_trainer.py").read_text())
        factory = next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=="create_sft_dataset")
        original_import = builtins.__import__
        def imports(name,*args,**kwargs):
            """Redirect only the native factory's stdlib import helper, never import verl."""
            if name == "verl.utils.import_utils":
                return helpers
            return original_import(name,*args,**kwargs)
        namespace = {"__builtins__":dict(vars(builtins),__import__=imports)}
        exec(compile(ast.Module(body=[factory],type_ignores=[]),"<pinned native factory>","exec"),namespace)
        with tempfile.TemporaryDirectory() as folder:
            path, options = self.dataset(Path(folder))
            from omegaconf import OmegaConf
            options["custom_cls"] = dict(path="pkg://workloads.sft_workload",name="RawSFTDataset")
            dataset = namespace["create_sft_dataset"]([str(path)],OmegaConf.create(options),FakeTokenizer(),None)
            self.assertIsInstance(dataset,workload.RawSFTDataset)
            self.assertEqual(len(dataset),2)

    @unittest.skipUnless(SOURCE,"Set VERL_SFT_SOURCE for source-drift checks")
    def test_reviewed_source_changes_fail_before_training(self):
        """Detect edited native checkpoint logic even if a checkout claims the right pin."""
        source = Path(SOURCE)
        contract = runner.verify_verl_source(source)
        with tempfile.TemporaryDirectory() as folder:
            copied = Path(folder)
            for name in contract["files"]:
                path = copied/name
                path.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(source/name,path)
            runner.verify_verl_source(copied)
            changed = copied/"verl/utils/checkpoint/checkpoint_handler.py"
            changed.write_text(changed.read_text()+"\n# changed checkpoint behavior\n")
            with self.assertRaises(ValueError):runner.verify_verl_source(copied)


if __name__ == "__main__":
    unittest.main()
