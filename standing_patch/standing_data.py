"""Split-safe frozen-standing references and explicit 50/25/25 online groups.

Synthetic held references are NOT verified expert trajectories. Teacher-control
and student-control groups must be measured separately in the native pilot.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

SOURCE_TRAIN_SHA='6926d2e80b7e676b696a310591962246148ec1bf88297cf3ee95734746b3def9'
SOURCE_EVAL_SHA='0cabac26654281a461b14ba0c55403cb1b6e40b116c52ba852e453cb350d4f7d'
SPLIT_SHA='8e0f3ef89479ddf39e66b4697389ea5d42305a501f9116d52f909652e3161f8e'

def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def choose_references(arrays,split,maximum=16):
    """One low-motion anchor per distinct TRAIN motion; no eval trajectory use."""
    if type(maximum) is not int or maximum<1:raise ValueError('Invalid maximum')
    forbidden={r['motion_sha256'] for r in split['cases'] if r['split']=='eval'}
    roots=list(arrays['body_names']).index('base_link')
    v=arrays['body_lin_vel_w'][:,roots];w=arrays['body_ang_vel_w'][:,roots]
    # Source NPZ is wxyz. Native MotionLoader then converts to xyzw; applying
    # the runtime ordering to SOURCE data incorrectly rejects upright poses.
    q=arrays['body_quat_w'][:,roots]
    up=1-2*(q[:,1]**2+q[:,2]**2)
    joint_speed=np.max(np.abs(arrays['joint_vel'][:,6:]),axis=1)
    speed=np.linalg.norm(v[:,:2],axis=1)
    mask=(speed<.02)&(np.abs(w[:,2])<.05)&(joint_speed<.1)&(up>.95)&(arrays['body_pos_w'][:,roots,2]>.8)
    candidates=[];used=set()
    for row in sorted(split['cases'],key=lambda r:(r['motion_sha256'],r['source_case_index'])):
        if row['split']!='train' or row['teacher_index']!=0 or row['motion_sha256'] in used:continue
        if row['motion_sha256'] in forbidden:raise ValueError('Cross-split motion leakage')
        start,end=row['output_frame_range'];valid=mask[start:end-1]
        d=np.diff(np.r_[False,valid,False].astype(np.int8))
        spans=list(zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)))
        spans=[(a,b) for a,b in spans if b-a>=50]  # >=1s source window, not 5s expert proof
        if not spans:continue
        a,b=max(spans,key=lambda v:v[1]-v[0])
        eligible=np.arange(start+a,start+b)
        scores=speed[eligible]+np.abs(w[eligible,2])+joint_speed[eligible]
        frame=int(eligible[np.argmin(scores)])
        if arrays['motion_idxs'][frame]!=0:raise ValueError('Anchor route mismatch')
        candidates.append({'motion_sha256':row['motion_sha256'],'source_case_index':row['source_case_index'],
            'train_frame':frame,'clip':row['clip'],'source_nearzero_span_frames':int(b-a),
            'source_speed_m_s':float(speed[frame]),'source_max_joint_speed_rad_s':float(joint_speed[frame])})
        used.add(row['motion_sha256'])
        if len(candidates)==maximum:break
    if not candidates:raise ValueError('No eligible TRAIN standing anchor')
    return candidates

def augment(arrays,anchors,hold_frames=501):
    if type(hold_frames) is not int or hold_frames<251:raise ValueError('At least5s hold reference required')
    metadata={'fps','body_names','joint_names'}
    result={};original_count=len(arrays['motion_idxs']);expected=set(arrays)-metadata
    if expected!={'joint_pos','joint_vel','body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w','motion_ends','motion_idxs'}:
        raise ValueError('Unexpected motion fields')
    for key,value in arrays.items():
        if key in metadata:result[key]=value.copy();continue
        pieces=[value]
        for anchor in anchors:
            frame=anchor['train_frame'];piece=np.repeat(value[frame:frame+1],hold_frames,axis=0)
            if key in {'joint_vel','body_lin_vel_w','body_ang_vel_w'}:piece.fill(0)
            if key=='motion_idxs':piece.fill(0)
            if key=='motion_ends':piece.fill(False);piece[-1]=True
            pieces.append(piece)
        result[key]=np.concatenate(pieces,axis=0)
    return result,{'original_frame_count':original_count,'original_clip_count':int(arrays['motion_ends'].sum()),
        'added_clip_count':len(anchors),'hold_frames':hold_frames,'anchors':anchors,
        'teacher_standing_verified':False,'standing_pose_qualification':'kinematic filter only',
        'source_quaternion_order':'wxyz; confirmed native MotionLoader lines138-139',
        'standing_velocities':'reference root/body/joint velocities explicitly zeroed',
        'validation_motion_bytes_unchanged':True}

def build(train_path,eval_path,split_path,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    if digest(train_path)!=SOURCE_TRAIN_SHA or digest(eval_path)!=SOURCE_EVAL_SHA or digest(split_path)!=SPLIT_SHA:
        raise ValueError('Original data pin mismatch')
    split=json.loads(Path(split_path).read_text())
    with np.load(train_path,allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
    anchors=choose_references(arrays,split)
    augmented,report=augment(arrays,anchors)
    path=output/'standing-train-motion.npz';np.savez(path,**augmented)
    report.update(schema='hud04-standing-augmentation-v1',original_train_sha256=SOURCE_TRAIN_SHA,
        untouched_eval_sha256=SOURCE_EVAL_SHA,original_split_sha256=SPLIT_SHA,
        augmented_train_sha256=digest(path),augmented_train_bytes=path.stat().st_size,
        train_anchors_only=True,diagnostic_trajectories_used_as_training_data=False)
    if digest(eval_path)!=SOURCE_EVAL_SHA:raise ValueError('Validation unexpectedly changed')
    (output/'standing-data.json').write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--train',required=True);p.add_argument('--eval',required=True)
    p.add_argument('--split',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    print(json.dumps(build(a.train,a.eval,a.split,a.output),indent=2),flush=True)