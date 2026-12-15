"""CPU regression of the actual repaired preflight method, with a mock scene."""
import ast,copy,json,math,os,runpy,sys,tempfile,time,unittest
from pathlib import Path
from types import SimpleNamespace as NS
import torch

ROOT=Path(__file__).resolve().parent
ASSETS=Path(os.environ['HUD04_CPU_ASSET_ROOT']).resolve()
PATCH=ROOT/'standing_patch'
CORE=ASSETS/'runtime/bundle/runtime/holosoma/src/holosoma/holosoma/simulator/isaacsim'
sys.path[:0]=[str(PATCH),str(ASSETS/'runtime')]
from standing_execution import proposal
from student_adapter.masked_training import routing_validity

ns=runpy.run_path(str(CORE/'state_utils.py'))
proxy_class=next(n for n in ast.parse((CORE/'proxy_utils.py').read_text()).body if isinstance(n,ast.ClassDef) and n.name=='RootStatesProxy')
exec(compile(ast.Module(body=[proxy_class],type_ignores=[]),'pinned_proxy','exec'),ns)
Proxy=ns['RootStatesProxy']
tree=ast.parse((PATCH/'standing_native.py').read_text())
native=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='TargetedStandingDistillation')
method=next(n for n in native.body if isinstance(n,ast.FunctionDef) and n.name=='_teacher_standing_preflight')
class SoftTrainingStop(Exception):pass
scope={'torch':torch,'time':time,'Path':Path,'json':json,'routing_validity':routing_validity,'SoftTrainingStop':SoftTrainingStop}
exec(compile(ast.Module(body=[method],type_ignores=[]),'actual_repaired_preflight','exec'),scope)
fixture_root=ROOT/'proxy_preflight_cpu_fixtures';fixture_root.mkdir(exist_ok=True)

class Fixture:
    def __init__(self,use_proxy=True,**fault):
        self.device='cpu';self.deadline=time.monotonic()+600
        self.log_dir=tempfile.mkdtemp(dir=fixture_root,prefix='case-')
        self.fault=fault;self.use_proxy=use_proxy;self.calls=0
        self.command=NS(standing_sampler=NS(starts=torch.arange(16)*501))
        self.sim=NS();self.set_state()
        self.env=NS(num_envs=20,command_manager=NS(get_state=lambda _:self.command),
                    simulator=self.sim,reset_all=self.reset,step=self.step)
        self.policy=NS(routing_column=449,eval=lambda:None,teacher_act=lambda t:torch.zeros(20,29))
        self.plan=proposal({'thread_id':'cpu-only','turn_id':'cpu-only'})
    def set_state(self):
        raw=torch.zeros(20,13);raw[:,3]=1;raw[:,2]=1
        if self.calls:
            if self.fault.get('nan'):raw[0,0]=float('nan')
            if self.fault.get('drift'):raw[:,0]=.21
            if self.fault.get('height'):raw[:,2]=.79
            if self.fault.get('speed'):raw[:,7]=.11
            if 'roll' in self.fault:
                a=math.radians(self.fault['roll'])/2;raw[:,3]=math.cos(a);raw[:,4]=math.sin(a)
        self.sim.robot_root_states=Proxy(raw) if self.use_proxy else ns['fullstate_wxyz_to_xyzw'](raw)
    def reset(self):self.calls=0;self.set_state();return {}
    def step(self,action):
        self.calls+=1;self.set_state()
        return {},None,torch.full((20,),bool(self.fault.get('done'))),{}
    def _extract_groups(self,obs):
        teacher=torch.zeros(20,450)
        if self.fault.get('route'):teacher[:,449]=1
        return None,teacher,None
    def run(self):return scope['_teacher_standing_preflight'](self,self.plan)
    def report(self):return json.loads((Path(self.log_dir)/'standing_teacher_preflight.json').read_text())

class ProxyPreflightTests(unittest.TestCase):
    def assert_failed(self,expected,**fault):
        f=Fixture(**fault)
        with self.assertRaises(expected):f.run()
        self.assertFalse(f.report()['passed']);self.assertEqual(f.report()['optimizer_minibatches'],0)
        self.assertIsNone(f.command._teacher_preflight_starts)
        return f
    def test_original_failure_reproduced(self):
        p=Proxy(torch.zeros(20,13))
        with self.assertRaises(TypeError):torch.isfinite(p)
    def test_actual_method_completes_250_proxy_steps(self):
        f=Fixture();f.run();r=f.report()
        self.assertTrue(r['passed']);self.assertEqual(r['completed_steps'],250)
        self.assertEqual(set(r['anchor_indices']),set(range(16)))
        self.assertFalse(r['heldout_evaluation']);self.assertEqual(r['optimizer_minibatches'],0)
        self.assertIsNone(f.command._teacher_preflight_starts)
    def test_tensor_backend_compatible(self):
        f=Fixture(use_proxy=False);f.run();self.assertTrue(f.report()['passed'])
    def test_nan_guard_preserved(self):self.assert_failed(FloatingPointError,nan=True)
    def test_drift_threshold_preserved(self):self.assert_failed(RuntimeError,drift=True)
    def test_height_threshold_preserved(self):self.assert_failed(RuntimeError,height=True)
    def test_terminal_speed_threshold_preserved(self):self.assert_failed(RuntimeError,speed=True)
    def test_tilt_threshold_preserved(self):self.assert_failed(RuntimeError,roll=21)
    def test_xyzw_19_degree_roll_still_passes(self):
        f=Fixture(roll=19);f.run();self.assertTrue(f.report()['passed'])
    def test_early_reset_rejected(self):self.assert_failed(RuntimeError,done=True)
    def test_route_gate_preserved(self):self.assert_failed(RuntimeError,route=True)
    def test_deadline_preserved(self):
        f=Fixture();f.deadline=time.monotonic()
        with self.assertRaises(SoftTrainingStop):f.run()
        self.assertFalse(f.report()['passed']);self.assertIsNone(f.command._teacher_preflight_starts)
    def test_all_16_anchors_still_required(self):
        f=Fixture();f.command.standing_sampler.starts=torch.arange(15)
        with self.assertRaises(ValueError):f.run()
    def test_native_method_slices_before_isfinite(self):
        body=ast.get_source_segment((PATCH/'standing_native.py').read_text(),method)
        before='state=self.env.simulator.robot_root_states[:]'
        after='torch.isfinite(state)'
        self.assertEqual(body.count(before),1)
        self.assertLess(body.index(before),body.index(after))

if __name__=='__main__':unittest.main(verbosity=2)