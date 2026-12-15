"""Use a fixed local asset package with the currently pinned Git code."""
import argparse,json,os,sys,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--assets-path',required=True,help='Actual absolute ZIP or extracted asset-root path')
    p.add_argument('--check-only',action='store_true')
    a,remaining=p.parse_known_args()
    source=Path(a.assets_path)
    if not source.is_absolute():p.error('--assets-path must be an absolute path')
    if a.check_only:
        if remaining:p.error('--check-only does not accept training arguments')
        from prepare_runtime import verify_assets
        info=verify_assets(source,absolute_deadline=time.monotonic()+600)
        print(json.dumps({'assets_check_passed':True,**info,'native_gpu_verified':False}),flush=True)
        return 0
    # No work or data validation outside the original submission-based deadline.
    os.environ['HUD04_ASSETS_PATH']=str(source)
    import flux_bootstrap
    sys.argv=[str(Path(__file__).with_name('flux_bootstrap.py')),*remaining]
    return flux_bootstrap.main()

if __name__=='__main__':raise SystemExit(main())