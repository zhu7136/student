"""Exactly one native simulator session; invoked only by bounded parent."""
import argparse
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import sys
import time

def run(request):
    from standing_execution import validate_request,build_config
    validate_request(request,require_approval=True)
    from student_adapter.runtime_imports import verify_overlay_resolution
    from student_adapter.native_child import hydrate
    from student_adapter.contract import load_verified
    import numpy as np
    verify_overlay_resolution(request['bundle'])
    if time.monotonic()>=float(os.environ['HUD04_STANDING_TRAIN_DEADLINE']):raise TimeoutError('Initialization budget exhausted')
    teachers=[str(Path(request['teacher_root'])/f'{i}.pt') for i in range(5)]
    checked=load_verified(teachers);del checked
    data=Path(request['data_root']);out=Path(request['output'])
    template=json.loads((data/'locomotion-teacher-config.json').read_text())
    with np.load(data/'terrain_mesh.npz',allow_pickle=False) as mesh:
        raw=build_config(request,template,mesh['vertices'].tolist(),mesh['faces'].tolist())
    (out/'effective-standing-config.json').write_text(json.dumps(raw,indent=2))
    cfg=hydrate(raw)
    from holosoma.utils.sim_utils import setup_simulator_imports
    setup_simulator_imports(cfg)
    from holosoma.utils.eval_utils import init_sim_imports
    from holosoma import train_agent
    from student_adapter.formal_lifecycle import configure,close
    from student_adapter.formal_worker import write_json
    report={'train_returned':False,'close_returned':False,'child_returned':False,
        '_wb_agent':request['plan']['_wb_agent']}
    app=None;previous=sys.argv;sys.argv=[previous[0]]
    try:
        app=init_sim_imports(cfg);configure(app,out,report)
        context=type('ExistingAppContext',(),{'simulation_app':app})()
        train_agent.train(cfg,training_context=context)
        report['train_returned']=True;write_json(out/'formal-lifecycle.json',report)
    finally:
        try:
            if app is not None:close(app,out,report)
        finally:sys.argv=previous
    report['child_returned']=True;write_json(out/'formal-lifecycle.json',report)
    # Interpreter teardown can still fail after this point. Parent checks the
    # REAL OS exit status; no fast-shutdown, cleanup bypass, or forced success.

def main():
    faulthandler.enable(all_threads=True)
    parser=argparse.ArgumentParser();parser.add_argument('--request',type=Path,required=True)
    parser.add_argument('--request-sha256',required=True);args=parser.parse_args()
    raw=args.request.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=args.request_sha256:raise ValueError('Parent-child request pin mismatch')
    run(json.loads(raw))

if __name__=='__main__':main()