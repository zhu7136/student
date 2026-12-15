"""CPU-only config/parent/collector regressions. No simulator/model training."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));sys.path.insert(0,'/workspace/hud04_native_parity/core')
from standing_execution import proposal,validate_plan,validate_request,build_config,collect_outputs
from standing_worker import Deadline,validate_result,execute_approved

def folder():
    root=HERE/'cpu-fixtures';root.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(prefix='check-',dir=root))  # Retained; no deletion.

def request(root=None):
    root=folder() if root is None else root;runtime=root/'runtime'
    return {'schema':'hud04-standing-worker-request-v1','plan':proposal({'thread_id':'CPU-fixture','turn_id':'CPU-fixture'}),
        'approval':{'confirmed_by_user':False},'task_id':None,'runtime_root':str(runtime),
        'patch_root':str(runtime/'patch'),'data_root':str(runtime/'data'),'bundle':str(runtime/'bundle'),
        'teacher_root':str(runtime/'teachers'),'checkpoint':str(runtime/'source.pt'),
        'output':str(root/'output'),'vendor_python':sys.executable,'runtime_manifest_sha256':'a'*64}

def approved_request():
    r=request();r['plan']['execution_approved']=True;r['task_id']='TASK_CPU_FIXTURE'
    r['approval']={'confirmed_by_user':True,'trial_count':1,'gpu_count':1,'worker_seconds_max':5400,
        'additional_updates':1000,'num_envs':20,'automatic_retries':0}
    return r

class ContractTests(unittest.TestCase):
    def test_proposal_not_approved(self):self.assertFalse(validate_plan(request()['plan'])['execution_approved'])
    def test_approval_required(self):
        with self.assertRaises(PermissionError):validate_request(request(),True)
    def test_exact_approval(self):self.assertEqual(validate_request(approved_request(),True)['plan']['additional_updates'],1000)
    def test_update_budget_change_rejected(self):
        r=approved_request();r['plan']['additional_updates']=2000
        with self.assertRaises(ValueError):validate_request(r,True)
    def test_walltime_extension_rejected(self):
        r=approved_request();r['plan']['worker_seconds_max']=5401
        with self.assertRaises(ValueError):validate_request(r,True)
    def test_bool_is_not_integer_budget(self):
        r=approved_request();r['plan']['trial_count']=True
        with self.assertRaises(ValueError):validate_request(r,True)
    def test_mismatched_approval_rejected(self):
        r=approved_request();r['approval']['num_envs']=10
        with self.assertRaises(PermissionError):validate_request(r,True)
    def test_unexpected_request_data_rejected(self):
        r=request();r['extra_data']='never forwarded'
        with self.assertRaises(ValueError):validate_request(r)
    def test_no_task_identity_rejected(self):
        r=approved_request();r['task_id']=None
        with self.assertRaises(ValueError):validate_request(r,True)
    def test_escape_path_rejected(self):
        r=request();r['checkpoint']=str(Path(r['runtime_root']).parent/'other.pt')
        with self.assertRaises(ValueError):validate_request(r)
    def test_output_inside_inputs_rejected(self):
        r=request();r['output']=r['runtime_root']+'/output'
        with self.assertRaises(ValueError):validate_request(r)
    def test_missing_provenance_rejected(self):
        r=request();r['plan']['_wb_agent']={}
        with self.assertRaises(ValueError):validate_request(r)
    def test_cannot_execute_unapproved(self):
        with self.assertRaises(PermissionError):execute_approved(request(),worker_started=time.monotonic(),publisher=lambda *args:None)
    def test_cannot_execute_without_publisher(self):
        with self.assertRaises(ValueError):execute_approved(approved_request(),worker_started=time.monotonic(),publisher=None)

class ConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with zipfile.ZipFile('/workspace/hud04_native_parity/core.zip') as archive:
            cls.template=json.loads(archive.read('formal_data/locomotion-teacher-config.json'))
    def config(self):
        r=request();return r,build_config(r,self.template,[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],[[0,1,2]])
    def test_new_native_algorithm_target(self):
        _,c=self.config();self.assertEqual(c['algo']['_target_'],'standing_native.TargetedStandingDistillation')
    def test_all_command_hooks_changed(self):
        _,c=self.config()
        for group in ['setup_terms','reset_terms','step_terms']:self.assertEqual(c['command'][group]['motion_command']['func'],'standing_native:TargetedStandingCommand')
    def test_original_student_interface(self):
        _,c=self.config();self.assertEqual(c['robot']['actions_dim'],29)
        self.assertEqual(len(c['robot']['dof_names']),31)
        self.assertEqual(set(c['observation']['groups']['actor_obs']['terms']),
            {'actions','base_ang_vel','dof_pos','dof_vel','robot_anchor_projected_gravity','velocity_command'})
    def test_no_group_id_or_privileged_student_inputs(self):
        _,c=self.config();terms=c['observation']['groups']['actor_obs']['terms']
        for name in ['standing_group','which_motion','teacher_obs','root_pos']:self.assertNotIn(name,terms)
    def test_actual_continuation_checkpoint_set(self):
        r,c=self.config();self.assertEqual(c['training']['checkpoint'],r['checkpoint'])
    def test_20_envs_1000_updates(self):
        _,c=self.config();self.assertEqual(c['training']['num_envs'],20)
        self.assertEqual(c['algo']['config']['num_learning_iterations'],1000)
    def test_native_periodic_saves_disabled_no_teacher_warmup(self):
        _,c=self.config();self.assertEqual(c['algo']['config']['save_interval'],1000000)
        self.assertEqual(c['algo']['config']['distillation_warmup_steps'],0)
    def test_data_points_to_augmented_training_only(self):
        r,c=self.config();motion=c['command']['setup_terms']['motion_command']['params']['motion_config']
        self.assertEqual(motion['motion_file'],r['data_root']+'/standing-train-motion.npz')
    def test_original_noise_and_control_unchanged(self):
        _,c=self.config()
        self.assertEqual(c['action'],self.template['action'])
        a=c['command']['setup_terms']['motion_command']['params']['motion_config']
        b=self.template['command']['setup_terms']['motion_command']['params']['motion_config']
        self.assertEqual(a['noise_to_initial_pose'],b['noise_to_initial_pose'])
    def test_teacher_count_and_parent_only_transport(self):
        _,c=self.config();self.assertEqual(len(c['training']['teacher_checkpoint'].split(',')),5)
        self.assertEqual(c['logger']['type'],'disabled')
    def test_template_not_mutated(self):
        before=copy.deepcopy(self.template);self.config();self.assertEqual(self.template,before)

class CollectorTests(unittest.TestCase):
    def test_sealed_archive_roundtrip(self):
        root=folder();out=root/'out';out.mkdir();(out/'progress.json').write_text('{"steps":1}')
        receipt=collect_outputs(out,root/'result.tar.gz')
        self.assertEqual(receipt['archive_sha256'],hashlib.sha256((root/'result.tar.gz').read_bytes()).hexdigest())
        with tarfile.open(root/'result.tar.gz') as archive:
            self.assertEqual(set(archive.getnames()),{'progress.json','result-manifest.json'})
            manifest=json.load(archive.extractfile('result-manifest.json'))
            self.assertEqual(manifest['files']['progress.json']['sha256'],hashlib.sha256(b'{"steps":1}').hexdigest())
    def test_symlink_output_rejected(self):
        root=folder();out=root/'out';out.mkdir();(root/'external.json').write_text('{}');(out/'link.json').symlink_to(root/'external.json')
        with self.assertRaises(ValueError):collect_outputs(out,root/'result.tar.gz')
    def test_unexpected_file_rejected(self):
        root=folder();out=root/'out';out.mkdir();(out/'unrelated.bin').write_bytes(b'x')
        with self.assertRaises(ValueError):collect_outputs(out,root/'result.tar.gz')
    def test_result_size_cap(self):
        root=folder();out=root/'out';out.mkdir();(out/'result.json').write_bytes(b'12345')
        with self.assertRaises(ValueError):collect_outputs(out,root/'result.tar.gz',max_bytes=4)
    def test_archive_cannot_be_inside_output(self):
        out=folder()
        with self.assertRaises(ValueError):collect_outputs(out,out/'result.tar.gz')
    def test_sealed_outputs_not_overwritten(self):
        root=folder();out=root/'out';out.mkdir();(out/'result.json').write_text('{}');collect_outputs(out,root/'first.tar.gz')
        with self.assertRaises(FileExistsError):collect_outputs(out,root/'second.tar.gz')

class DeadlineTests(unittest.TestCase):
    def test_expired_original_clock_rejected(self):
        with self.assertRaises(ValueError):Deadline(time.monotonic()-5401,5400)
    def test_future_clock_rejected(self):
        with self.assertRaises(ValueError):Deadline(time.monotonic()+100,5400)
    def test_old_clock_consumes_budget(self):
        budget=Deadline(time.monotonic()-2,10);self.assertLessEqual(budget.remaining(),8.)
    def test_child_timeout_is_failure(self):
        root=folder();budget=Deadline(time.monotonic(),3.)
        receipt=budget.run('test',[sys.executable,'-c','import time;time.sleep(5)'],root/'timeout.log',{},root,2.8)
        self.assertTrue(receipt['timed_out']);self.assertNotEqual(receipt['returncode'],0)
    def test_no_stage_retry(self):
        root=folder();budget=Deadline(time.monotonic(),5.)
        budget.run('test',[sys.executable,'-c','pass'],root/'ok.log',{},root,0)
        with self.assertRaises(RuntimeError):budget.run('test',[sys.executable,'-c','pass'],root/'again.log',{},root,0)
    def test_saved_artifacts_do_not_mask_segfault(self):
        with self.assertRaisesRegex(ValueError,'exit failed'):validate_result(folder(),proposal({'thread_id':'x','turn_id':'y'}),{'returncode':-11,'timed_out':False})

class ResultTests(unittest.TestCase):
    def fixture(self):
        out=folder();plan=proposal({'thread_id':'x','turn_id':'y'})
        lifecycle={k:True for k in ['train_returned','close_returned','child_returned','fast_shutdown_disabled_verified']}
        lifecycle['_wb_agent']=plan['_wb_agent']
        result={'completed_additional_updates':1,'source_updates':3686,'completed_updates':3687,'_wb_agent':plan['_wb_agent'],
            'source_checkpoint_sha256':plan['source_checkpoint_sha256'],'teachers_unchanged':True,'student_changed':True,
            'depth_backbone_changed':True,'teacher_preflight_passed':True,'skills_evaluated':False,'stop_reason':'soft_deadline',
            'actual_optimizer_minibatches':4,'cumulative_valid_by_expert':[1]*5,'checkpoint':'candidate.pt'}
        preflight={'passed':True,'completed_steps':250,'_wb_agent':plan['_wb_agent'],'anchor_indices':list(range(16))+list(range(4)),
            'per_environment_passed':[True]*20,'max_drift_m':[.05]*20,'terminal_mean_root_state_xy_speed_m_s':[.07]*20,
            'min_root_height_m':[.9]*20,'max_tilt_degrees':[5.]*20}
        rows=[{'completed_additional_updates':1,'actual_optimizer_minibatches':4,'seen_by_group':[240,120,120],
            'seen_by_expert':[96]*5,'valid_by_group':[240,120,120]}]
        for name,value in [('formal-lifecycle.json',lifecycle),('standing_training_result.json',result),('standing_teacher_preflight.json',preflight)]:
            (out/name).write_text(json.dumps(value))
        (out/'standing_progress.jsonl').write_text('\n'.join(json.dumps(v) for v in rows))
        (out/'candidate.pt').write_bytes(b'CPU parent-validation fixture; NOT real weights')
        return out,plan,{'returncode':0,'timed_out':False}
    def mutate(self,out,name,key,value):
        path=out/name;data=json.loads(path.read_text());data[key]=value;path.write_text(json.dumps(data))
    def test_parent_result_fixture_passes(self):
        out,plan,receipt=self.fixture();self.assertTrue(validate_result(out,plan,receipt)['process_passed'])
    def test_teacher_boolean_does_not_override_bad_drift(self):
        out,plan,receipt=self.fixture();self.mutate(out,'standing_teacher_preflight.json','max_drift_m',[1.]*20)
        with self.assertRaises(ValueError):validate_result(out,plan,receipt)
    def test_nonfinite_teacher_metric_rejected(self):
        out,plan,receipt=self.fixture();self.mutate(out,'standing_teacher_preflight.json','max_drift_m',[float('nan')]*20)
        with self.assertRaises(ValueError):validate_result(out,plan,receipt)
    def test_missing_anchor_rejected(self):
        out,plan,receipt=self.fixture();self.mutate(out,'standing_teacher_preflight.json','anchor_indices',[0]*20)
        with self.assertRaises(ValueError):validate_result(out,plan,receipt)
    def test_unmeasured_expert_rejected(self):
        out,plan,receipt=self.fixture();self.mutate(out,'standing_training_result.json','cumulative_valid_by_expert',[1,1,1,1,0])
        with self.assertRaises(ValueError):validate_result(out,plan,receipt)
    def test_partial_minibatches_rejected(self):
        out,plan,receipt=self.fixture();self.mutate(out,'standing_training_result.json','actual_optimizer_minibatches',3)
        with self.assertRaises(ValueError):validate_result(out,plan,receipt)
    def test_checkpoint_escape_rejected(self):
        out,plan,receipt=self.fixture();self.mutate(out,'standing_training_result.json','checkpoint','../candidate.pt')
        with self.assertRaises(ValueError):validate_result(out,plan,receipt)
    def test_close_failure_rejected(self):
        out,plan,receipt=self.fixture();self.mutate(out,'formal-lifecycle.json','close_returned',False)
        with self.assertRaises(ValueError):validate_result(out,plan,receipt)
    def test_missing_update_log_rejected(self):
        out,plan,receipt=self.fixture();(out/'standing_progress.jsonl').write_text('')
        with self.assertRaises(ValueError):validate_result(out,plan,receipt)

class NativeInterfaceRegression(unittest.TestCase):
    def native_namespace(self):
        # Execute ONLY class definitions from our own inspected adapter against
        # a fake base. No imports of simulator, no CUDA or optimizer steps.
        class FakeBase:
            def learn(self,num_learning_iterations=None):
                self.received_count=num_learning_iterations
                raise LookupError('FAKE_BASE_REACHED')
        from student_adapter.formal_core import require_tree_equal
        namespace={'torch':torch,'Distillation':FakeBase,'HuD04BalancedMotionCommand':object,
            'read_plan':lambda:proposal({'thread_id':'x','turn_id':'y'}),'time':time,'os':os,'Path':Path,'json':json,
            'cpu_state':lambda m:{k:v.detach().cpu().clone() for k,v in m.state_dict().items()},'require_equal':require_tree_equal}
        tree=ast.parse((HERE/'standing_native.py').read_text())
        classes=[node for node in tree.body if isinstance(node,ast.ClassDef)]
        exec(compile(ast.Module(body=classes,type_ignores=[]),str(HERE/'standing_native.py'),'exec'),namespace)
        return namespace
    def test_real_trainer_noarg_learn_is_accepted(self):
        ns=self.native_namespace();cls=ns['TargetedStandingDistillation'];obj=object.__new__(cls)
        policy=torch.nn.Module();policy.student=torch.nn.Linear(2,2);policy.depth_backbone=torch.nn.Linear(2,2)
        policy.teachers=torch.nn.ModuleList([torch.nn.Linear(2,2)]);policy.teachers.requires_grad_(False)
        obj.policy=policy;obj.source_loaded=True;obj.env=SimpleNamespace(num_envs=20);obj.is_multi_gpu=False
        obj.config=SimpleNamespace(num_learning_iterations=1000)
        obj.optimizer=SimpleNamespace(param_groups=[{'params':list(policy.student.parameters())+list(policy.depth_backbone.parameters())}])
        obj._teacher_standing_preflight=lambda plan:None
        with patch.dict(os.environ,{'HUD04_STANDING_TRAIN_DEADLINE':str(time.monotonic()+30)}):
            with self.assertRaisesRegex(LookupError,'FAKE_BASE_REACHED'):obj.learn()
        self.assertEqual(obj.received_count,1000)
    def test_modified_source_files_parse(self):
        for filename in ['standing_native.py','standing_child.py','standing_worker.py','standing_execution.py']:
            ast.parse((HERE/filename).read_text())

if __name__=='__main__':unittest.main(verbosity=2)