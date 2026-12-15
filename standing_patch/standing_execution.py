"""Pure preparation/approval contracts; no task submission or network calls."""
import copy
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from standing_data import digest,SOURCE_TRAIN_SHA,SOURCE_EVAL_SHA,SPLIT_SHA

SOURCE_CHECKPOINT_SHA='e4e92fd80abacc3023339dd379d48e3f7eee64eb63ff84928cf0c6e5a795d3af'
AUGMENTED_SHA='27c61b835955eee562d686d4610969dfff80009b2cbe3c3103dae5eb07816b02'
ENTITY='zhul136-university-of-science-and-technology-of-china'
PROJECT='HuD04_WBT'

def proposal(provenance):
    return {'schema':'hud04-standing-continuation-v1','entity':ENTITY,'project':PROJECT,
        'execution_approved':False,'_wb_agent':dict(provenance),'trial_count':1,'automatic_retries':0,
        'gpu_count':1,'gpu_class':'4090D24GB','worker_seconds_max':5400,'num_envs':20,
        'additional_updates':1000,'save_interval':500,'learning_rate':3e-4,'seed':44,
        'source_updates':3686,'source_checkpoint_sha256':SOURCE_CHECKPOINT_SHA,
        'resume_mode':'weights_only_fresh_Adam','native_periodic_saves':False,
        'original_train_sha256':SOURCE_TRAIN_SHA,'eval_sha256':SOURCE_EVAL_SHA,'split_sha256':SPLIT_SHA,
        'augmented_train_sha256':AUGMENTED_SHA,'standing_loss_weights':[.5,.25,.25],
        'teacher_preflight':{'steps':250,'control_hz':50,'all_anchors_required':16,
            'max_xy_displacement_m':.2,'max_terminal_mean_xy_speed_m_s':.1,
            'min_root_height_m':.8,'max_root_tilt_degrees':20.},
        'skills_evaluated':False}

def validate_plan(plan,require_approval=False):
    expected=proposal(plan.get('_wb_agent',{}))
    approved=plan.get('execution_approved')
    if type(approved) is not bool:raise ValueError('Explicit approval boolean required')
    expected['execution_approved']=approved
    if json.dumps(plan,sort_keys=True,allow_nan=False)!=json.dumps(expected,sort_keys=True,allow_nan=False):
        raise ValueError('Fixed proposed experiment scope changed')
    if not all(isinstance(plan['_wb_agent'].get(k),str) and plan['_wb_agent'][k] for k in ('thread_id','turn_id')):
        raise ValueError('Missing conversation provenance')
    if require_approval and not approved:raise PermissionError('Preparation is not compute approval')
    return plan

def validate_request(request,require_approval=False):
    if request.get('schema')!='hud04-standing-worker-request-v1':raise ValueError('Unknown request')
    keys={'schema','plan','approval','task_id','runtime_root','patch_root','data_root','bundle','teacher_root',
        'checkpoint','output','vendor_python','runtime_manifest_sha256'}
    if set(request)!=keys:raise ValueError('Unexpected/missing request fields')
    plan=validate_plan(request['plan'],require_approval=require_approval)
    if require_approval:
        approval=request.get('approval',{})
        expected_approval={'confirmed_by_user':True,'trial_count':1,'gpu_count':1,'worker_seconds_max':5400,
            'additional_updates':1000,'num_envs':20,'automatic_retries':0}
        if json.dumps(approval,sort_keys=True)!=json.dumps(expected_approval,sort_keys=True):
            raise PermissionError('Task-specific budget approval required')
        if not isinstance(request.get('task_id'),str) or not request['task_id'].startswith('TASK_'):
            raise ValueError('Fresh Flux task identity required')
    for key in ['runtime_root','patch_root','data_root','bundle','teacher_root','checkpoint','output','vendor_python']:
        if not isinstance(request.get(key),str) or not Path(request[key]).is_absolute():raise ValueError('Absolute worker path required: '+key)
    runtime=Path(request['runtime_root']).resolve()
    for key in ['patch_root','data_root','bundle','teacher_root','checkpoint']:
        if not Path(request[key]).resolve().is_relative_to(runtime):raise ValueError('Input escapes pinned runtime')
    if Path(request['output']).resolve().is_relative_to(runtime):raise ValueError('Outputs must be outside immutable input tree')
    if not isinstance(request.get('runtime_manifest_sha256'),str) or len(request['runtime_manifest_sha256'])!=64:
        raise ValueError('Runtime manifest pin required')
    return request

def verify_inputs(request):
    """Run only under parent's already-running absolute worker clock."""
    root=Path(request['runtime_root']);manifest=root/'standing-runtime-manifest.json'
    if digest(manifest)!=request['runtime_manifest_sha256']:raise ValueError('Runtime/code manifest mismatch')
    entries=json.loads(manifest.read_text())['files']
    if not entries:raise ValueError('Empty runtime manifest')
    for name,value in entries.items():
        path=root/name
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or not path.is_file() or digest(path)!=value:
            raise ValueError('Runtime/code input mismatch')
    for path in root.rglob('*'):
        if path.is_symlink():raise ValueError('Symlinked input')
        if path.is_file() and '__pycache__' not in path.parts and path.suffix!='.pyc' and path!=manifest:
            if str(path.relative_to(root)) not in entries:raise ValueError('Unlisted runtime input')
    p=request['plan'];data=Path(request['data_root'])
    for name,key in [('train-motion.npz','original_train_sha256'),('eval-motion.npz','eval_sha256'),
        ('split-manifest.json','split_sha256'),('standing-train-motion.npz','augmented_train_sha256')]:
        if digest(data/name)!=p[key]:raise ValueError('Data identity mismatch: '+name)
    if digest(request['checkpoint'])!=p['source_checkpoint_sha256']:raise ValueError('Wrong source student')
    split=json.loads((data/'split-manifest.json').read_text());report=json.loads((data/'standing-data.json').read_text())
    if (report['original_frame_count'],report['original_clip_count'],report['added_clip_count'],report['hold_frames'])!=(136606,224,16,501):
        raise ValueError('Wrong standing preparation')
    if report['augmented_train_sha256']!=p['augmented_train_sha256'] or not report['train_anchors_only']:
        raise ValueError('Standing report identity mismatch')
    training={r['motion_sha256'] for r in split['cases'] if r['split']=='train'}
    heldout={r['motion_sha256'] for r in split['cases'] if r['split']=='eval'}
    if len({a['motion_sha256'] for a in report['anchors']})!=16:raise ValueError('Duplicate anchor')
    if not all(a['motion_sha256'] in training and a['motion_sha256'] not in heldout for a in report['anchors']):
        raise ValueError('Standing train/eval leakage')
    for name in ['terrain.obj','terrain_mesh.npz','locomotion-teacher-config.json']:
        if digest(data/name)!=split['files'][name]['sha256']:raise ValueError('Original terrain/template changed')
    return report

def build_config(request,template,mesh_vertices,mesh_faces):
    """Use the original authenticated builder, not an unrelated robot preset."""
    from student_adapter.smoke_config import build_smoke_dict
    p=validate_plan(request['plan']);data=Path(request['data_root'])
    config=build_smoke_dict(template,bundle=request['bundle'],smoke=data,
        teachers=[str(Path(request['teacher_root'])/f'{i}.pt') for i in range(5)],
        output=request['output'],mesh_vertices=mesh_vertices,mesh_faces=mesh_faces)
    config['algo']['_target_']='standing_native.TargetedStandingDistillation'
    # Native default uses absolute old iteration indices for periodic filenames;
    # only our two complete-boundary checkpoints plus final are requested.
    config['algo']['config'].update(num_learning_iterations=p['additional_updates'],save_interval=1000000,
        distillation_warmup_steps=0,learning_rate=p['learning_rate'])
    config['training'].update(num_envs=p['num_envs'],seed=p['seed'],checkpoint=request['checkpoint'],
        name='hud04-3686-standing-targeted-continuation',headless=True,multigpu=False)
    for name in ['setup_terms','reset_terms','step_terms']:
        config['command'][name]['motion_command']['func']='standing_native:TargetedStandingCommand'
    motion=config['command']['setup_terms']['motion_command']['params']['motion_config']
    motion['motion_file']=str(data/'standing-train-motion.npz')
    if motion['start_at_timestep_zero_prob']!=0 or motion['freeze_at_timestep_zero_prob']!=0:
        raise ValueError('Incompatible reference reset phase')
    if config['logger']['type']!='disabled':raise ValueError('Parent-only result transport required')
    return config

def collect_outputs(output,destination,max_bytes=500*1024**2):
    """Copy-free sealed archive; paths, symlinks, file bytes and total bounded.

    No credentials, input data, repo or environment inventory are collected.
    A parent/outer worker performs private transport separately.
    """
    import tarfile
    output=Path(output);destination=Path(destination)
    if destination.resolve().is_relative_to(output.resolve()):raise ValueError('Archive inside output tree')
    files={};total=0
    allowed={'.json','.jsonl','.log','.txt','.pt','.yaml','.yml','.tfevents'}
    for path in sorted(output.rglob('*')):
        if path.is_symlink():raise ValueError('Symlinked result')
        if not path.is_file():continue
        if path.name=='result-manifest.json':raise FileExistsError('Output already sealed')
        if path.suffix not in allowed and not path.name.startswith('events.out.tfevents.'):
            raise ValueError('Unexpected output file type')
        size=path.stat().st_size;total+=size
        if total>max_bytes:raise ValueError('Output size limit')
        files[str(path.relative_to(output))]={'bytes':size,'sha256':digest(path)}
    manifest=output/'result-manifest.json'
    with manifest.open('x') as stream:json.dump({'schema':'hud04-standing-results-v1','files':files},stream,indent=2)
    with tarfile.open(destination,'x:gz',compresslevel=1) as archive:
        for name in [*files,'result-manifest.json']:archive.add(output/name,arcname=name,recursive=False)
    return {'archive_bytes':destination.stat().st_size,'archive_sha256':digest(destination),'file_count':len(files)+1}