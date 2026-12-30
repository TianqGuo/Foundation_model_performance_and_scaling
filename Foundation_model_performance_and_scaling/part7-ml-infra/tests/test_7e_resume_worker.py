"""CPU contracts for audited native SFT worker wiring, no GPU/model loading."""
from contextlib import ExitStack
import hashlib
from importlib import import_module, util
import json
import os
from pathlib import Path
import sys
import subprocess
import socket
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

runner = import_module("infrastructure.7e_sft.run_7e")
worker = import_module("infrastructure.7e_sft.resume_worker")
hook = import_module("infrastructure.7e_sft.native_load_audit")
config = import_module("infrastructure.7e_sft.config")
checkpoint = worker.checkpoint
SOURCE = os.environ.get("VERL_SFT_SOURCE")


def payloads(root, step):
    """Create inert complete native payload layout, without pickle or real weights."""
    path = root / f"global_step_{step}"
    path.mkdir(parents=True)
    (root / "latest_checkpointed_iteration.txt").write_text(str(step))
    (path / "huggingface").mkdir()
    (path / "fsdp_config.json").write_text(json.dumps({"FSDP_version":2,"world_size":2}))
    for name in ("config.json","tokenizer.json","tokenizer_config.json"):
        (path / "huggingface" / name).write_text("{}")
    for rank in (0,1):
        (path / f"data_{rank}.pt").write_bytes(b"cpu fixture")
        for kind in ("model","optim","extra_state"):
            (path / f"{kind}_world_size_2_rank_{rank}.pt").write_bytes(b"cpu fixture")
    return path


def fixture(root, *, legacy=False):
    """Use actual seal/identity code with synthetic data/model/package identities."""
    cfg = config.SFTConfig(model_revision="a"*40)
    runtime = dict(packages={"verl":"0.7.1","torch":"2.9.0+cu130"})
    model = {"config.json":"b"*64}
    image = "cloud-host; image identity pending packaging"
    provenance = checkpoint.identity(cfg,"c"*64,model,runtime,image=image)
    saved = payloads(root / "producer",2)
    geometry=dict(schema=1,source_sha256="d"*64,native_tokens_sha256="e"*64,accepted_rows=64,
        dp_size=2,rank_batch_size=2,epoch_batches=16,sampler_seed=0,shuffle=True,drop_last=True,num_workers=0)
    checkpoint.seal(saved,provenance,epoch_geometry=None if legacy else geometry)
    return cfg,runtime,model,image,provenance,saved


def write_receipts(directory, digest, *, root, variant="matched"):
    """Persist exact rank filenames with synthetic typed fingerprint evidence."""
    for rank in (0,1):
        if variant == "missing" and rank == 1:
            continue
        record = dict(schema=1,rank=rank,world_size=2,step=2,manifest_sha256=digest,
                      components={key:dict(expected="a"*64,actual="a"*64) for key in worker.audit.COMPONENTS},
                      outcome="matched")
        if rank == 1:
            if variant == "stale":
                record["manifest_sha256"] = "0"*64
            if variant == "duplicate":
                record["rank"] = 0
            if variant == "mismatch":
                record["components"]["rng"]["actual"] = "b"*64
            if variant == "failed":
                record["outcome"] = "capture-error"
        directory.mkdir(parents=True,exist_ok=True)
        (directory / f"rank_{rank}.json").write_text(json.dumps(record))
        geometry=json.loads((Path(root)/checkpoint.MANIFEST).read_text())["epoch_geometry"]
        trainer = dict(schema=2, rank=rank, world_size=2, step=2, manifest_sha256=digest,
                       dp_rank=rank, returned_step=2, handler_step=2,
                       loader=dict(expected="c"*64, actual="c"*64), outcome="matched",
                       decision="restore-cursor",geometry=geometry,saved_rank_digests=["c"*64,"c"*64])
        (directory/"trainer").mkdir(exist_ok=True)
        if not (rank == 1 and variant == "missing-trainer"):
            (directory/"trainer"/f"rank_{rank}.json").write_text(json.dumps(trainer))


class ResumeWorkerTests(unittest.TestCase):
    def test_resume_command_and_full_parent_binding(self):
        """Regular launch stays unchanged; explicit verified resume adds rank bootstrap."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _, _, _, _, provenance, saved = fixture(root)
            out = root / "new run"
            controls, identity = worker.bind_resume(saved,provenance,4,out/"resume_audit")
            self.assertEqual(controls,dict(resume_mode="resume_path",resume_from_path=str(saved),total_training_steps=4))
            digest = hashlib.sha256((saved/checkpoint.MANIFEST).read_bytes()).hexdigest()
            self.assertEqual(identity["manifest_sha256"],digest)
            command = runner.native_command(out,python="/isolated/python",resume_audit=identity)
            self.assertEqual(command[:7],["/isolated/python","-m","torch.distributed.run","--standalone","--nnodes=1","--nproc_per_node=2","-m"])
            self.assertIn("infrastructure.7e_sft.resume_worker",command)
            self.assertIn(str(out/"resume_audit"),command)
            self.assertIn(str(saved),command)
            self.assertIn(digest,command)
            self.assertNotIn("verl.trainer.sft_trainer",command)
            self.assertIn("verl.trainer.sft_trainer",runner.native_command(out))
            self.assertNotIn("--resume-root",runner.native_command(out))

    def test_tampered_checkpoint_or_changed_identity_never_bound(self):
        """Byte and provenance checks must finish before a worker can be commanded."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _, _, _, _, provenance, saved = fixture(root)
            for changed in ({**provenance,"bundle_sha256":"0"*64},provenance):
                if changed is provenance:
                    (saved/"data_1.pt").write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    worker.bind_resume(saved,changed,4,root/"resume_audit")

    def test_manifest_change_during_binding_rejected(self):
        """Digest is bound to the same manifest the parent verified."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _, _, _, _, provenance, saved = fixture(root)
            original = checkpoint.resume_settings
            def mutate(*args):
                value = original(*args)
                manifest = saved/checkpoint.MANIFEST
                manifest.write_bytes(manifest.read_bytes()+b" ")
                return value
            with patch.object(checkpoint,"resume_settings",side_effect=mutate):
                with self.assertRaisesRegex(ValueError,"changed during verification"):
                    worker.bind_resume(saved,provenance,4,root/"resume_audit")

    @unittest.skipUnless(util.find_spec("omegaconf"),"requires CPU OmegaConf")
    def test_each_worker_installs_hook_before_native_hydra_main(self):
        """Both simulated torchrun children bind matching config and delegate once."""
        from omegaconf import OmegaConf
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _, _, _, _, provenance, saved = fixture(root)
            output = root/"new run"; output.mkdir()
            controls, identity = worker.bind_resume(saved,provenance,4,output/"resume_audit")
            OmegaConf.save(OmegaConf.create(dict(trainer=controls)),output/"resolved_config.yaml")
            for rank in ("0","1"):
                events = []
                previous_argv = sys.argv
                native = SimpleNamespace(main=lambda:events.append(("native",list(sys.argv))))
                with patch.object(hook,"install_cloud_hook",side_effect=lambda **kw:events.append(("hook",kw))), \
                        patch.dict(sys.modules,{"verl.trainer.sft_trainer":native}):
                    worker.run_worker(**identity,config_directory=output,
                                      environ=dict(WORLD_SIZE="2",RANK=rank,LOCAL_RANK=rank))
                self.assertEqual(events[0],("hook",identity))
                self.assertEqual(events[1][0],"native")
                self.assertEqual(events[1][1][1:],["--config-path",str(output),"--config-name","resolved_config"])
                self.assertIs(sys.argv,previous_argv)

    @unittest.skipUnless(util.find_spec("omegaconf"),"requires CPU OmegaConf")
    def test_invalid_topology_or_config_does_not_install_hook(self):
        """A wrong native path/step, stale digest or non-torchrun process fails closed."""
        from omegaconf import OmegaConf
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _, _, _, _, provenance, saved = fixture(root)
            output = root/"new"; output.mkdir()
            controls, identity = worker.bind_resume(saved,provenance,4,output/"resume_audit")
            valid = dict(WORLD_SIZE="2",RANK="0",LOCAL_RANK="0")
            with patch.object(hook,"install_cloud_hook") as install:
                for settings, env, spec in [
                    (controls,{},identity),
                    (controls,valid,{**identity,"manifest_sha256":"0"*64}),
                    ({**controls,"resume_mode":"auto"},valid,identity),
                    ({**controls,"resume_from_path":str(root/"global_step_3")},valid,identity),
                    ({**controls,"total_training_steps":2},valid,identity),
                    (controls,valid,{**identity,"directory":str(root/"other")}),
                ]:
                    OmegaConf.save(OmegaConf.create(dict(trainer=settings)),output/"resolved_config.yaml")
                    with self.assertRaises((ValueError,RuntimeError)):
                        worker.run_worker(**spec,config_directory=output,environ=env)
                install.assert_not_called()

    def test_receipt_gate_rejects_partial_stale_duplicate_failed_and_mismatched(self):
        """Zero exit is insufficient: only exactly two current matched ranks count."""
        for variant in ("matched","missing","stale","duplicate","mismatch","failed","missing-trainer"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as d:
                directory=Path(d)/"resume_audit"
                *_,saved=fixture(Path(d))
                digest=hashlib.sha256((saved/checkpoint.MANIFEST).read_bytes()).hexdigest()
                write_receipts(directory,digest,root=saved,variant=variant)
                if variant == "matched":
                    result=worker.verify_receipts(directory=directory,root=saved,step=2,manifest_sha256=digest)
                    self.assertTrue(result["rank_state_match"])
                    self.assertTrue(result["queued_loader_state_match"])
                    self.assertTrue(result["trainer_step_match"])
                    self.assertFalse(result["next_batch_match"])
                    self.assertFalse(result["training_state_recovery_verified"])
                else:
                    with self.assertRaises((ValueError,RuntimeError)):
                        worker.verify_receipts(directory=directory,root=saved,step=2,manifest_sha256=digest)

    @unittest.skipUnless(util.find_spec("torch") and util.find_spec("omegaconf"),
                         "requires CPU Torch and OmegaConf")
    def test_real_two_process_torchrun_bootstrap_with_inert_native_trainer(self):
        """Run real torchrun children through bootstrap CLI; native GPU work is stubbed."""
        from omegaconf import OmegaConf
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); out=root/"new"; out.mkdir()
            _,_,_,_,provenance,saved=fixture(root)
            controls,identity=worker.bind_resume(saved,provenance,4,out/"resume_audit")
            OmegaConf.save(OmegaConf.create(dict(trainer=controls)),out/"resolved_config.yaml")
            # Inject only the GPU hook and native trainer seams in each actual child.
            (root/"probe_worker.py").write_text(
                "import os, sys, json\n"
                "from pathlib import Path\n"
                "from importlib import import_module\n"
                "from types import SimpleNamespace\n"
                "worker=import_module('infrastructure.7e_sft.resume_worker')\n"
                "hook=import_module('infrastructure.7e_sft.native_load_audit')\n"
                "events=[]\n"
                "hook.install_cloud_hook=lambda **kw:events.append(('hook',str(kw['root'])))\n"
                "def main():\n"
                "    events.append(('native',sys.argv[1:]))\n"
                "    output=Path(sys.argv[2])\n"
                "    (output/('probe_'+os.environ['RANK']+'.json')).write_text(json.dumps(events))\n"
                "sys.modules['verl.trainer.sft_trainer']=SimpleNamespace(main=main)\n"
                "worker.main()\n")
            command=runner.native_command(out,resume_audit=identity)
            command[7]="probe_worker"
            # Local static rendezvous avoids container hostname lookup; the
            # production standalone command remains covered by the argv test.
            with socket.socket() as listener:
                listener.bind(("127.0.0.1",0))
                port=listener.getsockname()[1]
            command[3:4]=["--rdzv_backend=static","--master_addr=127.0.0.1",f"--master_port={port}"]
            env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(root),str(runner.ROOT)]),
                     CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1")
            try:
                process=subprocess.run(command,env=env,text=True,capture_output=True,timeout=45)
            except subprocess.TimeoutExpired as exc:
                self.fail(f"CPU torchrun rendezvous timed out: {exc.stderr!r}")
            self.assertEqual(process.returncode,0,process.stdout+process.stderr)
            for rank in (0,1):
                events=json.loads((out/f"probe_{rank}.json").read_text())
                self.assertEqual(events,[["hook",str(saved)],["native",["--config-path",str(out),
                                  "--config-name","resolved_config"]]])

    @unittest.skipUnless(util.find_spec("omegaconf"),"requires CPU OmegaConf")
    def test_parent_launch_gates_checkpoint_sealing_on_rank_receipts(self):
        """Exercise the real launcher with inert subprocess/runtime and real manifests."""
        from omegaconf import OmegaConf
        gate = import_module("infrastructure.7e_sft.runtime_check")
        integrity_cases = ("changed-baseline", "mixed-baseline", "missing-final-manifest",
                           "changed-launch", "false-exit-code", "missing-checksum",
                           "changed-geometry", "copied-baseline", "changed-manifest",
                           "changed-config", "changed-during-baseline")
        for variant,code in (("matched",0),("missing",0),("missing-trainer",0),("matched",1),("fresh",0),("missing-data-report",0),("batch-match",0),("batch-mismatch",0),("rng-mismatch",0),("missing-batch",0),*((v,0) for v in integrity_cases)):
            with self.subTest(variant=variant,code=code), tempfile.TemporaryDirectory() as d:
                root = Path(d); out = root/"new"
                cfg,runtime,model,image,_,saved = fixture(root)
                resume = None if variant in ("fresh", "missing-data-report") else saved
                events=[]
                batch_worker=import_module("infrastructure.7e_sft.batch_worker")
                from test_7e_batch_worker import records
                # The test uses the real parent launcher for an uninterrupted phase,
                # then a separate resumed phase with its original sealed manifest.
                baseline_dir=root/"baseline"
                batch_case=variant in ("batch-match","batch-mismatch","rng-mismatch","missing-batch",*integrity_cases)
                phase_output=baseline_dir if batch_case else out
                def fake_process(command,**kwargs):
                    events.append(command)
                    launch=json.loads((phase_output/"launch.json").read_text())
                    audit_spec=launch["resume_audit"]
                    if audit_spec:
                        write_receipts(Path(audit_spec["directory"]),audit_spec["manifest_sha256"],root=saved,variant=variant)
                    if launch.get("batch_audit"):
                        batch_spec=launch["batch_audit"]
                        for record in records(batch_spec["mode"]):
                            record.update(batch_spec)
                            if batch_spec["mode"]=="resume" and record["rank"]==1:
                                if variant=="missing-batch":
                                    continue
                                if variant in ("batch-mismatch", "changed-baseline"):
                                    record["fields"]["input_ids"]="f"*64
                                if variant=="rng-mismatch":
                                    record["pre_batch_rng"]["torch_cpu"]="f"*64
                            batch_worker.native_audit.write_rank_event(phase_output/"batch_audit",record)
                    payloads(phase_output/"checkpoints",4)
                    report_dir=phase_output/"dataset_reports"; report_dir.mkdir()
                    for rank in (0, 1):
                        if variant == "missing-data-report" and rank == 1:
                            continue
                        report=dict(source_sha256="d"*64,native_tokens_sha256="e"*64,
                                    kept_for_native_training=64,source_indices=list(range(64)))
                        (report_dir/f"train_rank_{rank}.json").write_text(json.dumps(report))
                    if variant=="changed-during-baseline" and launch.get("batch_audit"):
                        path=phase_output/"launch.json";changed=json.loads(path.read_text())
                        changed["command"]=["other"];path.write_text(json.dumps(changed))
                    proc=Mock()
                    proc.__enter__=Mock(return_value=proc)
                    proc.__exit__=Mock(return_value=False)
                    proc.stdout=["CPU fixture process\n"]
                    proc.wait.return_value=code
                    return proc
                with ExitStack() as stack:
                    stack.enter_context(patch.object(runner,"require_cloud_context",return_value=image))
                    stack.enter_context(patch.object(runner,"read_bundle",return_value=({},cfg,"c"*64)))
                    stack.enter_context(patch.object(runner,"verify_verl_source",return_value={"commit":config.VERL_COMMIT}))
                    stack.enter_context(patch.object(gate,"check_runtime",return_value=runtime))
                    stack.enter_context(patch.object(runner,"stage_model",return_value={"files":model}))
                    stack.enter_context(patch.object(runner,"compose_config",return_value=OmegaConf.create({"trainer":{"total_epochs":1,"save_freq":2,"test_freq":2,"resume_mode":"disable"}, "data":{"part7":{"file_hashes":{str(root/"bundle/train.jsonl"):"d"*64}}}})))
                    stack.enter_context(patch.dict(os.environ,{"POD_UID":""}))
                    stack.enter_context(patch.dict(sys.modules,{"torch":SimpleNamespace(cuda=SimpleNamespace(
                        is_available=lambda:True,device_count=lambda:2)),
                        "huggingface_hub":SimpleNamespace(HfApi=lambda:SimpleNamespace(
                            model_info=lambda *args,**kw:SimpleNamespace(sha=cfg.model_revision)))}))
                    stack.enter_context(patch("subprocess.Popen",side_effect=fake_process))
                    extra={}
                    if variant=="changed-during-baseline":
                        with self.assertRaisesRegex(ValueError,"changed during training"):
                            runner.launch(root/"bundle",baseline_dir,source=root/"verl",audit_next_batch=2)
                        status=json.loads((baseline_dir/"run_status.json").read_text())
                        self.assertIs(status["checkpoint_integrity_verified"],False)
                        self.assertNotIn("baseline_completion_sha256",status)
                        self.assertEqual(len(events),1)
                        continue
                    if batch_case:
                        base=runner.launch(root/"bundle",baseline_dir,source=root/"verl",audit_next_batch=2)
                        self.assertTrue(base["batch_audit_receipts_verified"])
                        self.assertFalse(base["next_batch_match"])
                        self.assertIn("infrastructure.7e_sft.batch_worker",events[0])
                        phase_output=out
                        extra={"baseline_output":baseline_dir}
                        self.assertRegex(base["baseline_completion_sha256"],r"^[0-9a-f]{64}$")
                        if variant in integrity_cases:
                            # A successful retained baseline is changed AFTER completion.
                            status_path=baseline_dir/"run_status.json"
                            before=status_path.read_bytes()
                            receipt=baseline_dir/"batch_audit/rank_1.json"
                            if variant=="changed-baseline":
                                r=json.loads(receipt.read_text());r["fields"]["input_ids"]="f"*64
                                receipt.write_text(json.dumps(r))
                            elif variant=="mixed-baseline":
                                other=root/"other_baseline";phase_output=other
                                runner.launch(root/"bundle",other,source=root/"verl",audit_next_batch=2)
                                phase_output=out
                                other_receipt=other/"batch_audit/rank_1.json"
                                self.assertNotEqual(json.loads(receipt.read_text())["run_id"],
                                                    json.loads(other_receipt.read_text())["run_id"])
                                receipt.write_bytes(other_receipt.read_bytes())
                            elif variant=="missing-final-manifest":
                                (baseline_dir/"checkpoints/global_step_4"/checkpoint.MANIFEST).unlink()
                            elif variant=="changed-manifest":
                                path=baseline_dir/"checkpoints/global_step_4"/checkpoint.MANIFEST
                                r=json.loads(path.read_text());r["files"]["data_0.pt"]["sha256"]="f"*64
                                path.write_text(json.dumps(r))
                            elif variant=="changed-config":
                                path=baseline_dir/"resolved_config.yaml"
                                path.write_text(path.read_text()+"# changed after completion\n")
                            elif variant=="changed-launch":
                                path=baseline_dir/"launch.json";r=json.loads(path.read_text())
                                r["command"]=["other"];path.write_text(json.dumps(r))
                            elif variant=="false-exit-code":
                                r=json.loads(before);r["native_exit_code"]=False
                                status_path.write_text(json.dumps(r))
                            elif variant=="missing-checksum":
                                r=json.loads(before);del r["baseline_completion_sha256"]
                                status_path.write_text(json.dumps(r))
                            elif variant=="changed-geometry":
                                for rank in (0,1):
                                    path=baseline_dir/f"dataset_reports/train_rank_{rank}.json"
                                    r=json.loads(path.read_text());r["native_tokens_sha256"]="f"*64
                                    path.write_text(json.dumps(r))
                            elif variant=="copied-baseline":
                                import shutil
                                copy=root/"copied";shutil.copytree(baseline_dir,copy)
                                extra={"baseline_output":copy}
                            if variant not in ("false-exit-code","missing-checksum"):
                                self.assertEqual(before,status_path.read_bytes())
                            with self.assertRaises(ValueError):
                                runner.launch(root/"bundle",out,source=root/"verl",resume_from=resume,**extra)
                            self.assertEqual(len(events),2 if variant=="mixed-baseline" else 1,
                                             "must not launch resumed subprocess")
                            self.assertFalse((out/"checkpoints/global_step_4"/checkpoint.MANIFEST).exists())
                            continue
                    if variant in ("missing","missing-trainer","missing-batch","batch-mismatch","rng-mismatch") or code:
                        with self.assertRaises(RuntimeError):
                            runner.launch(root/"bundle",out,source=root/"verl",resume_from=resume,**extra)
                    elif variant == "missing-data-report":
                        with self.assertRaisesRegex(ValueError, "exactly two"):
                            runner.launch(root/"bundle",out,source=root/"verl",resume_from=resume,**extra)
                    else:
                        result=runner.launch(root/"bundle",out,source=root/"verl",resume_from=resume,**extra)
                        self.assertTrue(result["checkpoint_integrity_verified"])
                        sealed=checkpoint.verify(out/"checkpoints/global_step_4")
                        self.assertEqual(sealed["epoch_geometry"]["accepted_rows"],64)
                        self.assertEqual(sealed["epoch_geometry"]["epoch_batches"],16)
                    status=json.loads((out/"run_status.json").read_text())
                    self.assertEqual(status["rank_state_match"],variant in ("matched","batch-match","batch-mismatch","rng-mismatch","missing-batch") and code==0)
                    self.assertFalse(status["training_state_recovery_verified"])
                    self.assertEqual((out/"checkpoints/global_step_4"/checkpoint.MANIFEST).exists(),
                                     variant not in ("missing","missing-trainer","missing-data-report","missing-batch","batch-mismatch","rng-mismatch") and code==0)
                    self.assertEqual(len(events),2 if batch_case else 1)
                    if batch_case:
                        self.assertEqual(status["next_batch_match"],variant in ("batch-match","rng-mismatch"))
                        self.assertEqual(status["pre_batch_rng_match"],variant=="batch-match")
                        self.assertIn("infrastructure.7e_sft.batch_worker",events[-1])
                        self.assertNotEqual(json.loads((baseline_dir/"batch_audit.json").read_text())["run_id"],
                                            json.loads((out/"batch_audit.json").read_text())["run_id"])


if __name__ == "__main__":
    unittest.main()
