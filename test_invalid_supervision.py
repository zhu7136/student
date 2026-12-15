"""CPU tests of pinned source functions with synthetic states; NOT native physics."""
import ast,copy,hashlib,json,math,os,sys,tempfile,time,types,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch

ROOT=Path(__file__).resolve().parent
ASSETS=Path(os.environ['HUD04_CPU_ASSET_ROOT'])/'runtime'
HOL=ASSETS/'bundle/runtime/holosoma/src/holosoma/holosoma'
MOTION=ASSETS/'bundle/runtime/php/wbt_training/config_values/motion_command.py'
OLD=ROOT/'delivery/BASE_STANDING_NATIVE.py'
NEW=ROOT/'standing_patch/standing_native.py'
sys.path.insert(0,str(ASSETS))
from student_adapter.masked_training import routing_validity

def extract(path,name,cls=None):
    nodes=ast.parse(path.read_text()).body
    if cls:nodes=next(n for n in nodes if isinstance(n,ast.ClassDef) and n.name==cls).body
    node=copy.deepcopy(next(n for n in nodes if isinstance(n,ast.FunctionDef) and n.name==name))
    node.decorator_list=[]
    return node

def compile_node(node,scope):
    exec(compile(ast.Module(body=[node],type_ignores=[]),'pinned_source_function','exec'),scope)
    return scope[node.name]

# Exact quaternion/routing function bodies from the immutable runtime, without
# importing simulator modules. Only gravity/env/physics I/O are fixture-provided.
quat=compile_node(extract(HOL/'utils/rotations.py','quat_rotate_inverse'),{'Tensor':torch.Tensor,'torch':torch})
def gravity(env):return torch.tensor([0.,0.,-1.]).expand(env.num_envs,-1)
which=compile_node(extract(MOTION,'which_motion'),{'Any':object,'torch':torch,'gravity_vector':gravity,'_quat_rotate_inverse':quat})
module=types.ModuleType('wbt_training.config_values.motion_command')
module.which_motion=which;module.gravity_vector=gravity;module._quat_rotate_inverse=quat
class SoftTrainingStop(Exception):pass
scope={'torch':torch,'time':time,'json':json,'Path':Path,'routing_validity':routing_validity,'SoftTrainingStop':SoftTrainingStop}
rollout=compile_node(extract(NEW,'_rollout_step','TargetedStandingDistillation'),scope)
old_rollout=compile_node(extract(OLD,'_rollout_step','TargetedStandingDistillation'),dict(scope))
record=compile_node(extract(NEW,'_record_standing_supervision_failure','TargetedStandingDistillation'),scope)
home=ROOT/'cpu-fixtures';home.mkdir(exist_ok=True)
BODIES=['left_ankle_roll_link','right_ankle_roll_link','left_wrist_roll_link','right_wrist_roll_link']

class Fixture:
    def __init__(self):
        self.device='cpu';self.deadline=time.monotonic()+600
        self.completed_added=24;self.actual_optimizer_minibatches=96
        self.cumulative_valid_by_expert=[0]*5
        self.log_dir=tempfile.mkdtemp(prefix='case-',dir=home)
        self.calls={'act':0,'label':0,'step':0,'storage':0,'reset':0}
        self.params={'bad_ref_pos_threshold':.5,'bad_ref_ori_threshold':.8,
                     'bad_motion_body_pos_threshold':.5,'bad_motion_body_pos_body_names':BODIES}
        q=torch.tensor([0.,0.,0.,1.]).repeat(20,1)
        self.command=NS(ref_pos_w=torch.zeros(20,3),robot_ref_pos_w=torch.zeros(20,3),
            ref_quat_w=q.clone(),robot_ref_quat_w=q.clone(),
            body_pos_relative_w=torch.zeros(20,4,3),robot_body_pos_w=torch.zeros(20,4,3),
            motion_cfg=NS(body_names_to_track=BODIES),standing_groups=torch.tensor([0,0,1,2]*5),
            motion=NS(motion_idxs=torch.zeros(1200,dtype=torch.long)),
            time_steps=torch.full((20,),100,dtype=torch.long),motion_ids=torch.zeros(20,dtype=torch.long),
            motion_end_reset=torch.zeros(20,dtype=torch.bool))
        raw=torch.zeros(20,13);raw[:,6]=1
        self.env=NS(num_envs=20,device='cpu',command_manager=NS(get_state=lambda _:self.command),
            episode_length_buf=torch.full((20,),100),simulator=NS(robot_root_states=raw),
            observation_manager=NS(cfg=NS(groups={'teacher_obs':NS(terms={'which_motion':NS(params=self.params)})})),
            step=self.step)
        self.config=NS(num_steps_per_env=1)
        self.policy=NS(routing_column=449,act=lambda _:self.action('act'),
            teacher_act=lambda _:self.action('label'),reset=lambda _:None)
        self.storage=NS(add=lambda **_:self.inc('storage'))
        self.logging_helper=NS(update_episode_stats=lambda *_:None)
        self._record_standing_supervision_failure=lambda teacher,command:record(self,teacher,command)
    def inc(self,key):self.calls[key]+=1
    def action(self,key):self.inc(key);return torch.zeros(20,29)
    def step(self,_):
        self.inc('step');self.command.time_steps+=1
        return {},torch.zeros(20),torch.zeros(20,dtype=torch.bool),{}
    def _extract_groups(self,_):
        t=torch.zeros(20,450);t[:,449]=which(self.env,**self.params).flatten()
        return torch.zeros(20,96),t,torch.zeros(20,58,87)
    def fault(self,kind):
        if kind=='position':self.command.robot_ref_pos_w[2,0]=.51
        elif kind=='orientation':self.command.robot_ref_quat_w[2]=torch.tensor([math.sqrt(.5),0,0,math.sqrt(.5)])
        elif kind=='body':self.command.robot_body_pos_w[2,3,0]=.51
        else:raise AssertionError(kind)
    def run(self,old=False):
        with patch.dict(sys.modules,{'wbt_training.config_values.motion_command':module}):
            return (old_rollout if old else rollout)(self,{})
    def read(self):return json.loads((Path(self.log_dir)/'standing_invalid_supervision.json').read_text())

class SourceRouteTests(unittest.TestCase):
    def test_unmodified_raw_route_is_zero(self):
        f=Fixture();self.assertEqual(which(f.env,**f.params).unique().tolist(),[0.])
    def test_position_alone_generates_minus_one_without_reset(self):self.check('position')
    def test_orientation_alone_generates_minus_one_without_reset(self):self.check('orientation')
    def test_body_alone_generates_minus_one_without_reset(self):self.check('body')
    def check(self,kind):
        f=Fixture();f.fault(kind)
        self.assertEqual(int(f.command.motion.motion_idxs[f.command.time_steps][2]),0)
        self.assertEqual(float(which(f.env,**f.params)[2]),-1.)
        self.assertFalse(bool(f.command.motion_end_reset.any()));self.assertEqual(f.calls['reset'],0)
    def test_position_threshold_is_strict_greater_than(self):
        f=Fixture();f.command.robot_ref_pos_w[2,0]=.5
        self.assertEqual(float(which(f.env,**f.params)[2]),0.)
    def test_body_threshold_is_strict_greater_than(self):
        f=Fixture();f.command.robot_body_pos_w[2,0,0]=.5
        self.assertEqual(float(which(f.env,**f.params)[2]),0.)
    def test_original_abort_reproduced(self):
        f=Fixture();f.fault('body')
        with self.assertRaisesRegex(RuntimeError,'Standing teacher lost valid supervision'):f.run(old=True)
        self.assertFalse((Path(f.log_dir)/'standing_invalid_supervision.json').exists())

class DiagnosticGuardTests(unittest.TestCase):
    def test_valid_rollout_unchanged_no_diagnostic(self):
        f=Fixture();f.run()
        self.assertEqual(f.calls,{'act':1,'label':1,'step':1,'storage':1,'reset':0})
        self.assertFalse((Path(f.log_dir)/'standing_invalid_supervision.json').exists())
    def check_fault(self,kind,flag):
        f=Fixture();f.fault(kind)
        with self.assertRaisesRegex(RuntimeError,'Standing teacher lost valid supervision'):f.run()
        self.assertEqual(set(f.calls.values()),{0})
        r=f.read();self.assertEqual(r['env_ids'],[2]);self.assertTrue(r[flag][2])
        self.assertEqual(r['raw_motion_route'][2],0);self.assertEqual(r['observed_teacher_route'][2],-1.)
        self.assertEqual(r['observed_teacher_route'],r['recomputed_teacher_route'])
        self.assertEqual(r['completed_additional_updates'],24);self.assertEqual(r['actual_optimizer_minibatches'],96)
        self.assertFalse(r['fallback_action_used']);self.assertFalse(r['recovery_attempted'])
        return f,r
    def test_position_failure_evidence(self):self.check_fault('position','bad_ref_pos')
    def test_orientation_failure_evidence(self):self.check_fault('orientation','bad_ref_ori')
    def test_body_failure_evidence(self):self.check_fault('body','bad_motion_body_pos')
    def test_thresholds_not_mutated(self):
        f=Fixture();before=copy.deepcopy(f.params);f.fault('body')
        with self.assertRaises(RuntimeError):f.run()
        self.assertEqual(f.params,before)
    def test_diagnostic_write_error_still_aborts_before_actions(self):
        f=Fixture();f.fault('body');f.log_dir=NEW
        with self.assertRaisesRegex(RuntimeError,'Standing teacher lost valid supervision'):f.run()
        self.assertEqual(set(f.calls.values()),{0})
    def test_previous_transition_is_detached_snapshot(self):
        f=Fixture();f.run();before=f._standing_previous_transition['after_time_steps'].clone()
        f.command.time_steps+=5
        self.assertTrue(torch.equal(f._standing_previous_transition['after_time_steps'],before))
        f.fault('body')
        with self.assertRaises(RuntimeError):f.run()
        r=f.read();self.assertEqual(r['previous_transition']['before_time_steps'][2],100)
        self.assertEqual(r['previous_transition']['after_time_steps'][2],101)
        self.assertEqual(r['time_steps'][2],106)
    def test_reset_transition_flags_retained_without_causing_reset(self):
        f=Fixture();f.run()
        f._standing_previous_transition['dones']=f._standing_previous_transition['dones'].clone()
        f._standing_previous_transition['dones'][2]=True
        f.command.motion_end_reset[2]=True;f.fault('body')
        with self.assertRaises(RuntimeError):f.run()
        r=f.read();self.assertTrue(r['previous_transition']['dones'][2]);self.assertTrue(r['motion_end_reset'][2])
        self.assertEqual(f.calls['reset'],0)
    def test_invalid_student_controlled_route_is_still_masked_not_relabelled(self):
        f=Fixture();f.command.robot_body_pos_w[3,0,0]=.51;f.run()
        self.assertEqual(f.rollout_counts['valid_by_group'][2],4)
        self.assertFalse((Path(f.log_dir)/'standing_invalid_supervision.json').exists())
    def test_nonfinite_metric_is_explicit_null_not_fake_zero(self):
        f=Fixture();f.fault('body');f.command.robot_ref_pos_w[2,0]=float('nan')
        with self.assertRaises(RuntimeError):f.run()
        r=f.read();self.assertIsNone(r['ref_position_error_m'][2]);self.assertFalse(r['geometry_metrics_all_finite'])
    def test_existing_diagnostic_not_overwritten(self):
        f,_=self.check_fault('body','bad_motion_body_pos');p=Path(f.log_dir)/'standing_invalid_supervision.json';before=p.read_bytes()
        with self.assertRaises(RuntimeError):f.run()
        self.assertEqual(p.read_bytes(),before)
    def test_optimizer_save_and_preflight_bodies_identical(self):
        names=['_training_step','save','learn','_teacher_standing_preflight','load','_post_epoch_logging']
        for name in names:
            old=extract(OLD,name,'TargetedStandingDistillation');new=extract(NEW,name,'TargetedStandingDistillation')
            self.assertEqual(ast.dump(old),ast.dump(new),name)
    def test_no_new_external_or_execution_calls(self):
        method=extract(NEW,'_record_standing_supervision_failure','TargetedStandingDistillation')
        text=ast.unparse(method)
        for token in ['.step(','.reset(','.act(','.teacher_act(','requests','subprocess','wandb','os.environ']:
            self.assertNotIn(token,text)

if __name__=='__main__':unittest.main(verbosity=2)