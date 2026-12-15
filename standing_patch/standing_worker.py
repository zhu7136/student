"""Bounded local worker for a future approved Flux bootstrap.

No scheduler/network/credential lookup. CLI is validation-only. The enclosing
bootstrap must pass its ORIGINAL monotonic start and a private archive publisher
with independent readback; neither a finished child nor an upload return alone
means success. This module does not submit or retry any task.
"""
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
from standing_data import digest
from standing_execution import validate_request,verify_inputs,collect_outputs

class Deadline:
    def __init__(self,started,seconds):
        if isinstance(started,bool) or not isinstance(started,(float,int)) or not math.isfinite(started):raise ValueError('Original worker clock required')
        now=time.monotonic()
        if not now-seconds<started<=now:raise ValueError('Expired/future start clock')
        self.end=started+seconds;self.child=None;self.used=set();self.lock=threading.Lock();self.cancel=threading.Event();self.guard=None
    def remaining(self,reserve=0):return max(0.,self.end-reserve-time.monotonic())
    def start_guard(self):
        if self.guard is not None:raise RuntimeError('Deadline cannot restart')
        def guard():
            if not self.cancel.wait(self.remaining()):
                with self.lock:
                    if self.child is not None and self.child.poll() is None:
                        try:os.killpg(self.child.pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                os._exit(124)  # Emergency FAILURE only, never forged success.
        self.guard=threading.Thread(target=guard,daemon=True);self.guard.start()
    def close(self):self.cancel.set()
    def run(self,name,command,log,env,cwd,reserve,max_seconds=None):
        if name in self.used:raise RuntimeError('No automatic stage retries')
        self.used.add(name)
        if self.remaining(reserve)<=0:raise TimeoutError('Stage budget exhausted')
        expired=False
        with Path(log).open('xb') as stream:
            with self.lock:
                if self.child is not None:raise RuntimeError('Concurrent child forbidden')
                child=subprocess.Popen(command,env=env,cwd=cwd,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                self.child=child
            try:
                try:code=child.wait(timeout=min(self.remaining(reserve),max_seconds) if max_seconds is not None else self.remaining(reserve))
                except subprocess.TimeoutExpired:
                    expired=True
                    try:os.killpg(child.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    code=child.wait(timeout=max(.01,min(2.,self.remaining())))
            finally:
                with self.lock:self.child=None
        return {'stage':name,'returncode':code,'timed_out':expired}

def single_file(output,name):
    paths=list(Path(output).rglob(name))
    if len(paths)!=1:raise ValueError('Expected exactly one '+name)
    return paths[0]

def validate_result(output,plan,exit_receipt):
    """Saved data and process outcome are intentionally independent gates."""
    if exit_receipt['returncode']!=0 or exit_receipt['timed_out']:raise ValueError('Actual native process exit failed')
    out=Path(output);lifecycle=json.loads((out/'formal-lifecycle.json').read_text())
    if not all(lifecycle.get(k) is True for k in ['train_returned','close_returned','child_returned','fast_shutdown_disabled_verified']):
        raise ValueError('Normal cleanup evidence missing')
    if lifecycle.get('_wb_agent')!=plan['_wb_agent']:raise ValueError('Lifecycle provenance mismatch')
    result_path=single_file(out,'standing_training_result.json');result=json.loads(result_path.read_text())
    count=result['completed_additional_updates']
    if type(count) is not int or not 1<=count<=plan['additional_updates']:raise ValueError('Bad update count')
    if result['source_updates']!=3686 or result['completed_updates']!=3686+count or result['_wb_agent']!=plan['_wb_agent']:
        raise ValueError('Training count/provenance mismatch')
    if result['source_checkpoint_sha256']!=plan['source_checkpoint_sha256']:raise ValueError('Wrong source weights')
    if not all(result.get(k) is True for k in ['teachers_unchanged','student_changed','depth_backbone_changed','teacher_preflight_passed']):
        raise ValueError('Missing training/freeze evidence')
    if result.get('skills_evaluated') is not False:raise ValueError('No skill evaluation was authorized here')
    if result['stop_reason']=='max_updates' and count!=plan['additional_updates']:raise ValueError('Short final loop')
    if result['stop_reason'] not in ['max_updates','soft_deadline']:raise ValueError('Unexpected stop reason')
    preflight=json.loads(single_file(out,'standing_teacher_preflight.json').read_text())
    if not preflight['passed'] or preflight['completed_steps']!=250 or preflight.get('_wb_agent')!=plan['_wb_agent']:
        raise ValueError('Teacher standing qualification did not complete')
    if sorted(set(preflight['anchor_indices']))!=list(range(16)) or not all(preflight['per_environment_passed']):
        raise ValueError('Incomplete teacher anchor coverage')
    gate=plan['teacher_preflight']
    for key,bound,minimum in [('max_drift_m',gate['max_xy_displacement_m'],False),
        ('terminal_mean_root_state_xy_speed_m_s',gate['max_terminal_mean_xy_speed_m_s'],False),
        ('min_root_height_m',gate['min_root_height_m'],True),('max_tilt_degrees',gate['max_root_tilt_degrees'],False)]:
        values=preflight[key]
        if len(values)!=plan['num_envs'] or any(not isinstance(v,(float,int)) or not math.isfinite(v) for v in values):
            raise ValueError('Missing/nonfinite teacher qualification metrics')
        if any((v<bound if minimum else v>bound) for v in values):raise ValueError('Teacher qualification metrics exceed gate')
    rows=[json.loads(line) for line in single_file(out,'standing_progress.jsonl').read_text().splitlines() if line.strip()]
    if [r['completed_additional_updates'] for r in rows]!=list(range(1,count+1)):raise ValueError('Duplicate/missing update rows')
    if result['actual_optimizer_minibatches']!=4*count:raise ValueError('Expected four optimizer minibatches per complete update')
    if any(r['actual_optimizer_minibatches']!=4*(i+1) for i,r in enumerate(rows)):raise ValueError('Partial optimizer update claimed complete')
    if len(result.get('cumulative_valid_by_expert',[]))!=5 or not all(result['cumulative_valid_by_expert']):
        raise ValueError('Five-skill valid-label exposure missing')
    for row in rows:
        if row['seen_by_group']!=[240,120,120] or sum(row['seen_by_expert'])!=480:raise ValueError('Collection cohort count mismatch')
        if any(not 0<=valid<=seen for valid,seen in zip(row['valid_by_group'],row['seen_by_group'])):
            raise ValueError('Invalid group supervision counts')
    name=result['checkpoint'];checkpoint=result_path.parent/name
    if Path(name).name!=name or checkpoint.is_symlink() or not checkpoint.is_file():raise ValueError('Bad checkpoint path')
    # Checkpoint content counters, weight/optimizer readback are checked in
    # native process; parent additionally seals exact file identity/bytes.
    result.update(checkpoint_relative_path=str(checkpoint.relative_to(out)),checkpoint_sha256=digest(checkpoint),
        actual_native_returncode=exit_receipt['returncode'],process_passed=True)
    return result

def execute_approved(request,*,worker_started,publisher,allow_deferred_readback=False,absolute_deadline=None):
    """Outer bootstrap owns delivery and must keep SAME absolute5400s clock.

    Publisher(archive,sha256,remaining_seconds) may only send to the approved
    private project's result destination and must return readback_verified=True.
    """
    validate_request(request,require_approval=True)
    if not callable(publisher):raise ValueError('Verified private result publisher required before running')
    budget=Deadline(worker_started,request['plan']['worker_seconds_max'])
    if absolute_deadline is not None:
        if isinstance(absolute_deadline,bool) or not isinstance(absolute_deadline,(float,int)) or not math.isfinite(absolute_deadline) or not time.monotonic()<absolute_deadline<=budget.end:
            raise ValueError('Absolute deadline may only shorten the worker budget')
        budget.end=absolute_deadline
    out=Path(request['output']);out.mkdir(parents=True,exist_ok=False)
    budget.start_guard()
    state={'task_id':request['task_id'],'pipeline_passed':False,'native_attempted':False,'skills_evaluated':False,
        'automatic_retries':0,'_wb_agent':request['plan']['_wb_agent'],'stage':'input_verification'}
    try:
        try:
            verify_inputs(request)
            if budget.remaining(900)<=0:raise TimeoutError('Input preparation consumed training budget')
            root=Path(request['runtime_root']);patch=Path(request['patch_root'])
            from student_adapter.runtime_imports import runtime_pythonpath
            from student_adapter.worker_budget import isolated_child_env
            env=isolated_child_env(os.environ,pythonpath=os.pathsep.join(map(str,[patch,*runtime_pythonpath(root)])),
                output=out,asset_root=Path(request['bundle'])/'asset',train_deadline=budget.end-450,task_id=request['task_id'])
            for key in ['ISAAC_PATH','ISAACSIM_PATH','ISAACLAB_PATH','EXP_PATH','CARB_APP_PATH','OMNI_KIT_ALLOW_ROOT']:
                if key in os.environ:env[key]=os.environ[key]
            plan_path=out/'standing-plan.json';plan_path.write_text(json.dumps(request['plan'],indent=2))
            env.update(HUD04_STANDING_PLAN=str(plan_path),HUD04_STANDING_DATA_JSON=str(Path(request['data_root'])/'standing-data.json'),
                HUD04_STANDING_TRAIN_DEADLINE=str(budget.end-450))
            child_path=out/'standing-child-request.json';child_path.write_text(json.dumps(request,indent=2))
            state['stage']='gpu_runtime_preflight'
            code="import torch,numpy;assert torch.__version__=='2.7.0+cu128' and numpy.__version__=='1.26.4';assert torch.cuda.device_count()==1;p=torch.cuda.get_device_properties(0);assert '4090' in p.name and (p.major,p.minor)==(8,9);print('PINNED_GPU_PREFLIGHT_OK',flush=True)"
            preflight=budget.run('gpu_preflight',[request['vendor_python'],'-c',code],out/'preflight.log',env,root,900,max_seconds=90)
            (out/'gpu-preflight-exit.json').write_text(json.dumps(preflight))
            if preflight['timed_out'] or preflight['returncode']!=0:raise RuntimeError('Pinned GPU/runtime preflight failed')
            state.update(stage='native_training',native_attempted=True)
            receipt=budget.run('native',[request['vendor_python'],'-m','standing_child','--request',str(child_path),
                '--request-sha256',digest(child_path)],out/'native.log',env,root,300)
            (out/'native-exit.json').write_text(json.dumps(receipt))
            state['stage']='native_result_validation';result=validate_result(out,request['plan'],receipt)
            (out/'validated-training-result.json').write_text(json.dumps(result,indent=2))
            state.update(native_validation_passed=True,completed_additional_updates=result['completed_additional_updates'])
        except Exception as error:
            state.update(failure_type=type(error).__name__)
        state['elapsed_seconds']=time.monotonic()-worker_started
        (out/'worker-result.json').write_text(json.dumps(state,indent=2))
        state['stage']='result_sealing'
        if budget.remaining(180)<=0:raise TimeoutError('Insufficient result packaging time')
        archive=out.parent/(out.name+'.tar.gz');sealed=collect_outputs(out,archive)
        if budget.remaining(30)<=0:raise TimeoutError('No private result transport budget')
        state['stage']='private_publication'
        publication=publisher(archive,sealed['archive_sha256'],budget.remaining(15))
        if publication.get('archive_sha256')!=sealed['archive_sha256']:
            raise ValueError('Result upload readback not verified')
        if publication.get('readback_verified') is True:
            state.update(stage='complete',publication_verified=True,pipeline_passed=state.get('native_validation_passed') is True)
        elif allow_deferred_readback is True and publication.get('transport')=='flux_sdk_pt_scan' and publication.get('local_container_verified') is True:
            # A local readback is NOT remote publication. The external observer
            # must download this exact container through task.model.list.
            state.update(stage='awaiting_external_flux_readback',publication_verified=False,
                pipeline_passed=False,external_readback_pending=True,container=publication['container'],
                container_sha256=publication['container_sha256'])
        else:raise ValueError('Result upload readback not verified')
        state.update(archive_sha256=sealed['archive_sha256'],archive_bytes=sealed['archive_bytes'])
    except Exception as error:
        state.update(delivery_failure_type=type(error).__name__,pipeline_passed=False)
    finally:
        try:
            with (out.parent/(out.name+'.receipt.json')).open('x') as stream:json.dump(state,stream,indent=2)
        finally:budget.close()
    return state

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Validate a standing worker request; NEVER executes training.')
    parser.add_argument('--request',required=True,type=Path);args=parser.parse_args()
    validate_request(json.loads(args.request.read_text()))
    print(json.dumps({'request_validated_only':True,'task_created':False,'gpu_started':False}),flush=True)