"""Single authorized HuD04 continuation. No account secrets or task retries.

gm-run flux_bootstrap.py --task-id TASK_... --submitted-at UNIX_SECONDS
  --revision GIT_SHA --thread-id THREAD --turn-id TURN

The absolute UTC cutoff includes platform delay before this entrypoint. Resource
release is a platform operation, independently observed by the submitter. The
Flux SDK scans the repository's outputs/*.pt. The external observer MUST retrieve
the exact result container and validate it; staging is never called publication.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def deadline_for(submitted_at,*,now_utc,now_mono):
    if not isinstance(submitted_at,(float,int)) or isinstance(submitted_at,bool) or not math.isfinite(submitted_at):raise ValueError('Submission timestamp required')
    elapsed=now_utc-submitted_at
    if not 0<=elapsed<3600:raise ValueError('Task too old or future dated; no late startup')
    # Stop the entrypoint at minute 80, leaving ten minutes for platform upload,
    # stop and release. Independent observer calls task.stop at minute 82 if live.
    return now_mono+4800-elapsed

def verify_repository(root,revision):
    if len(revision)!=40 or any(x not in '0123456789abcdef' for x in revision):raise ValueError('Bad revision')
    actual=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True,timeout=10).strip()
    if actual!=revision:raise ValueError('Flux checkout differs from pinned revision')
    manifest=json.loads((root/'delivery/PUBLIC_FILE_MANIFEST.json').read_text())
    for name,row in manifest['files'].items():
        p=root/name
        if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()) or not p.is_file() or p.stat().st_size!=row['bytes'] or digest(p)!=row['sha256']:raise ValueError('Published file mismatch')

def stage_container(archive,sha,remaining,*,destination,task_id,revision,provenance):
    import torch
    archive=Path(archive);destination=Path(destination)
    if remaining<30 or archive.stat().st_size>500*1024**2 or digest(archive)!=sha:raise ValueError('Result archive bounds/hash')
    raw=archive.read_bytes()
    payload={'schema':'hud04-flux-result-container-v1','task_id':task_id,'code_commit':revision,
        '_wb_agent':provenance,'archive_sha256':sha,'archive_bytes':len(raw),
        'not_a_policy_checkpoint':True,'external_readback_required':True,
        'archive':torch.frombuffer(bytearray(raw),dtype=torch.uint8).clone()}
    partial=destination.with_suffix('.partial')
    with partial.open('xb') as f:torch.save(payload,f)
    readback=torch.load(partial,map_location='cpu',weights_only=True)
    array=readback.pop('archive')
    if array.dtype!=torch.uint8 or array.ndim!=1 or array.numel()!=len(raw):raise ValueError('Container tensor shape')
    if hashlib.sha256(array.numpy().tobytes()).hexdigest()!=sha:raise ValueError('Container local readback failed')
    # Rename only a fully closed and locally verified file to .pt so the SDK
    # never sees a partial result. No secret URLs or credentials are in it.
    partial.rename(destination)
    result={'transport':'flux_sdk_pt_scan','archive_sha256':sha,'container':destination.name,
        'container_sha256':digest(destination),'container_bytes':destination.stat().st_size,
        'local_container_verified':True,'readback_verified':False}
    print(json.dumps({'event':'flux_result_container_staged',**result}),flush=True)
    return result

def main():
    started=time.monotonic();p=argparse.ArgumentParser()
    p.add_argument('--task-id',required=True);p.add_argument('--submitted-at',required=True,type=float)
    p.add_argument('--revision',required=True);p.add_argument('--thread-id',required=True);p.add_argument('--turn-id',required=True)
    a=p.parse_args();root=Path(__file__).resolve().parent
    if not a.task_id.startswith('TASK_') or not a.thread_id or not a.turn_id:raise ValueError('Task binding required')
    end=deadline_for(a.submitted_at,now_utc=time.time(),now_mono=started)
    active=[None];lock=threading.Lock();cancel=threading.Event()
    def expire():
        if not cancel.wait(max(0,end-time.monotonic())):
            with lock:
                if active[0] is not None and active[0].poll() is None:
                    try:os.killpg(active[0].pid,signal.SIGKILL)
                    except ProcessLookupError:pass
            os._exit(124)
    threading.Thread(target=expire,daemon=True).start()
    result_root=root/'outputs';result_root.mkdir(exist_ok=False)
    work=root.parent/('hud04-standing-'+a.task_id);out=result_root/('native-'+a.task_id)
    provenance={'thread_id':a.thread_id,'turn_id':a.turn_id}
    bootstrap={'task_id':a.task_id,'code_commit':a.revision,'_wb_agent':provenance,
        'automatic_retries':0,'submitted_at':a.submitted_at,'entry_delay_seconds':time.time()-a.submitted_at,
        'native_validation_passed':False,'external_readback_required':True,'stage':'repository_verification'}
    def emit(stage):
        bootstrap['stage']=stage
        print(json.dumps({'event':'standing_bootstrap_stage','task_id':a.task_id,'stage':stage,
            'seconds_since_submission':round(time.time()-a.submitted_at,2),'seconds_to_entry_cutoff':round(end-time.monotonic(),2)}),flush=True)
    try:
        verify_repository(root,a.revision)
        emit('input_preparation')
        from prepare_runtime import prepare
        prepared=prepare(root,work,absolute_deadline=min(end-1500,time.monotonic()+600))
        runtime=Path(prepared['runtime_root']);patch=runtime/'standing_patch';sys.path[:0]=[str(patch),str(runtime)]
        from student_adapter.runtime_imports import runtime_pythonpath
        from student_adapter.worker_budget import isolated_child_env
        from standing_worker import Deadline,execute_approved
        from standing_execution import proposal,validate_request
        bundle=runtime/'bundle';vendor='/isaac-sim/python.sh'
        if not Path(vendor).is_file():raise FileNotFoundError('Approved IsaacSim Python launcher absent')
        env=isolated_child_env(os.environ,pythonpath=os.pathsep.join(map(str,[patch,*runtime_pythonpath(runtime)])),
            output=out,asset_root=bundle/'asset',train_deadline=end-450,task_id=a.task_id)
        for k in ['ISAAC_PATH','ISAACSIM_PATH','ISAACLAB_PATH','EXP_PATH','CARB_APP_PATH','OMNI_KIT_ALLOW_ROOT']:
            if k in os.environ:env[k]=os.environ[k]
        emit('offline_dependency_install')
        budget=Deadline(started,5400);budget.end=end
        command=[vendor,'-m','pip','install','--isolated','--disable-pip-version-check','--no-index','--no-cache-dir',
            '--no-deps','--only-binary=:all:','--require-hashes','--find-links',str(runtime/'deps/wheels'),
            '--target',str(runtime/'dependency-site'),'-r',str(runtime/'deps/overlay.lock')]
        # The outer guard covers input generation/hash work; the stage guard
        # additionally knows and kills its own install subprocess group.
        install=budget.run('install',command,result_root/'install.log',env,runtime,1200,max_seconds=240)
        (result_root/'install-exit.json').write_text(json.dumps(install))
        if install['returncode'] or install['timed_out']:raise RuntimeError('Pinned offline install failed')
        emit('runtime_manifest')
        hashes={}
        for path in sorted(runtime.rglob('*')):
            if time.monotonic()>end-1200:raise TimeoutError('No native startup budget')
            if path.is_symlink():raise ValueError('Runtime symlink')
            if path.is_file() and '__pycache__' not in path.parts and path.suffix!='.pyc':hashes[str(path.relative_to(runtime))]=digest(path)
        manifest=runtime/'standing-runtime-manifest.json';manifest.write_text(json.dumps({'files':hashes},sort_keys=True))
        plan=proposal(provenance);plan['execution_approved']=True
        request={'schema':'hud04-standing-worker-request-v1','plan':plan,
            'approval':{'confirmed_by_user':True,'trial_count':1,'gpu_count':1,'worker_seconds_max':5400,
                'additional_updates':1000,'num_envs':20,'automatic_retries':0},
            'task_id':a.task_id,'runtime_root':str(runtime),'patch_root':str(patch),'data_root':str(runtime/'formal_data'),
            'bundle':str(bundle),'teacher_root':str(runtime/'teachers'),'checkpoint':str(runtime/'source_student_3686.pt'),
            'output':str(out),'vendor_python':vendor,'runtime_manifest_sha256':digest(manifest)}
        validate_request(request,require_approval=True)
        emit('native_preflight_and_continuation')
        def progress_mirror():
            seen=0
            while not cancel.wait(15):
                try:
                    paths=list(out.rglob('standing_progress.jsonl'))
                    if len(paths)!=1:continue
                    lines=paths[0].read_text().splitlines()
                    if not lines:continue
                    row=json.loads(lines[-1]);count=row['completed_additional_updates']
                    if count>seen:
                        seen=count
                        print(json.dumps({'event':'standing_progress_observed','task_id':a.task_id,
                            'completed_additional_updates':count,'losses':row['losses'],
                            'actual_optimizer_minibatches':row['actual_optimizer_minibatches']}),flush=True)
                except (OSError,ValueError,KeyError):pass  # Incomplete writer line; not a training retry.
        threading.Thread(target=progress_mirror,daemon=True).start()
        container=result_root/('standing_result_bundle_'+a.task_id+'.pt')
        def publisher(archive,sha,remaining):
            return stage_container(archive,sha,remaining,destination=container,task_id=a.task_id,revision=a.revision,provenance=provenance)
        # The original start clock is retained; the submission-based cutoff
        # shortens it further, never grants a fresh 90 minutes after startup.
        state=execute_approved(request,worker_started=started,publisher=publisher,
            allow_deferred_readback=True,absolute_deadline=end-120)
        bootstrap.update(worker_result=state,native_validation_passed=state.get('native_validation_passed') is True,
            container_staged=state.get('external_readback_pending') is True)
        emit('sdk_upload_grace')
        # External Flux observer verifies server listing/download. Waiting here
        # gives the independent SDK file watcher time to detect a closed file.
        time.sleep(min(90,max(0,end-time.monotonic()-15)))
    except Exception as error:
        import traceback
        tb=traceback.extract_tb(error.__traceback__)
        bootstrap.update(error_type=type(error).__name__,error_location=[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in tb[-5:]])
        print(json.dumps({'event':'standing_bootstrap_failed','stage':bootstrap['stage'],'error_type':type(error).__name__,'location':bootstrap['error_location']}),flush=True)
    finally:
        bootstrap['seconds_since_submission']=time.time()-a.submitted_at
        (result_root/'bootstrap-receipt.json').write_text(json.dumps(bootstrap,indent=2))
        if not list(result_root.glob('standing_result_bundle_*.pt')) and end-time.monotonic()>60:
            # Preserve actionable install/initialization failures through the
            # same SDK channel, but never label them candidate checkpoints.
            try:
                import tarfile
                failed=work.parent/('standing-failure-'+a.task_id+'.tar.gz')
                files=[f for f in result_root.rglob('*') if f.is_file() and not f.is_symlink() and f.suffix in {'.json','.jsonl','.log','.txt','.yaml','.yml','.pt'}]
                if sum(f.stat().st_size for f in files)>500*1024**2:raise ValueError('Failure result too large')
                with tarfile.open(failed,'x:gz',compresslevel=1) as tf:
                    for f in files:tf.add(f,arcname=str(f.relative_to(result_root)),recursive=False)
                stage_container(failed,digest(failed),end-time.monotonic(),
                    destination=result_root/('standing_result_bundle_'+a.task_id+'.pt'),
                    task_id=a.task_id,revision=a.revision,provenance=provenance)
                time.sleep(min(45,max(0,end-time.monotonic()-10)))
            except Exception as delivery_error:
                print(json.dumps({'event':'failure_delivery_not_confirmed','error_type':type(delivery_error).__name__}),flush=True)
        cancel.set()
    print(json.dumps({'event':'standing_entrypoint_return','task_id':a.task_id,'native_validation_passed':bootstrap['native_validation_passed'],
        'container_staged':bootstrap.get('container_staged',False),'external_readback_required':True,
        'seconds_since_submission':bootstrap['seconds_since_submission']}),flush=True)
    return 0 if bootstrap['native_validation_passed'] and bootstrap.get('container_staged') else 1

if __name__=='__main__':raise SystemExit(main())