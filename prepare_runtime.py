"""Authenticated-by-SHA public input preparation ONLY. Never trains or installs.

All downloads are unauthenticated, from the pinned original public repository.
Use --source-shards for a deterministic offline CPU check of the same path.
Every output is new. The enclosing worker must count preparation time.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path,PurePosixPath
import shutil
import stat
import sys
import time
import urllib.request
import zipfile

ORIGINAL_COMMIT='f081930601da63212522b4165489ddb24a29cf96'
ORIGINAL_REPO='zhu7136/1021php'
CORE_SHA='4597140a1b797d4c743b9bd86fecaf7bafd1862557d4dfbcf9f8a759e73721cc'
CHECKPOINT_SHA='e4e92fd80abacc3023339dd379d48e3f7eee64eb63ff84928cf0c6e5a795d3af'
AUGMENTED_SHA='27c61b835955eee562d686d4610969dfff80009b2cbe3c3103dae5eb07816b02'

def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def require(end):
    if time.monotonic()>=end:raise TimeoutError('Absolute input preparation deadline')

def verify_source_manifest(manifest):
    expected=[('core.zip',162011457,CORE_SHA),
        ('train-motion.npz',488882835,'6926d2e80b7e676b696a310591962246148ec1bf88297cf3ee95734746b3def9'),
        ('eval-motion.npz',159626767,'0cabac26654281a461b14ba0c55403cb1b6e40b116c52ba852e453cb350d4f7d')]
    if [(r['name'],r['bytes'],r['sha256']) for r in manifest['files']]!=expected:raise ValueError('Wrong original assets')
    cap=48*1024**2
    if manifest['chunk_bytes']!=cap or manifest['version']!=1:raise ValueError('Unexpected shard layout')
    for i,row in enumerate(manifest['files']):
        if len(row['shards'])!=(row['bytes']+cap-1)//cap:raise ValueError('Shard count')
        for j,part in enumerate(row['shards']):
            if part['path']!=f'f{i:02d}-p{j:05d}.bin':raise ValueError('Unsafe/out-of-order shard')
            if part['bytes']!=min(cap,row['bytes']-j*cap):raise ValueError('Shard size')
            if len(part['sha256'])!=64 or any(c not in '0123456789abcdef' for c in part['sha256']):raise ValueError('Shard hash')
    return manifest

def unpack_core(source,destination,end):
    if digest(source)!=CORE_SHA:raise ValueError('Core identity')
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(source) as archive:
        rows=archive.infolist();names=[r.filename for r in rows]
        if len(rows)>2000 or len(names)!=len(set(names)) or sum(r.file_size for r in rows)>400*1024**2:raise ValueError('Archive bounds')
        for row in rows:
            name=PurePosixPath(row.filename);mode=row.external_attr>>16
            if name.is_absolute() or '..' in name.parts or '\\' in row.filename or stat.S_ISLNK(mode):raise ValueError('Unsafe archive member')
            if not (stat.S_IFMT(mode) in [0,stat.S_IFREG,stat.S_IFDIR]):raise ValueError('Nonregular archive member')
        for row in rows:
            require(end);target=destination/row.filename
            if row.is_dir():target.mkdir(parents=True,exist_ok=True);continue
            target.parent.mkdir(parents=True,exist_ok=True)
            with archive.open(row) as inp,target.open('xb') as out:
                while True:
                    require(end);chunk=inp.read(1024**2)
                    if not chunk:break
                    out.write(chunk)
    original=json.loads((destination/'payload-manifest.json').read_text())
    listed=set()
    for entry in original['files']:
        require(end);name=entry['path'];path=destination/name
        if not path.resolve().is_relative_to(destination.resolve()) or name in listed:raise ValueError('Unsafe payload manifest')
        listed.add(name)
        if path.stat().st_size!=entry['bytes'] or digest(path)!=entry['sha256']:raise ValueError('Inner payload integrity')
    actual={str(p.relative_to(destination)) for p in destination.rglob('*') if p.is_file()}
    if actual!=listed|{'payload-manifest.json'}:raise ValueError('Unlisted payload file')

def prepare(repository,work,*,absolute_deadline,source_shards=None):
    repository=Path(repository).resolve();work=Path(work).resolve()
    if work.is_relative_to(repository):raise ValueError('Work must be outside immutable repository')
    require(absolute_deadline);work.mkdir(parents=True,exist_ok=False)
    manifest=verify_source_manifest(json.loads((repository/'delivery/original-shard-manifest.json').read_text()))
    pieces=work/'pieces';pieces.mkdir();assembled=work/'assembled';assembled.mkdir()
    all_parts=[p for row in manifest['files'] for p in row['shards']]
    def fetch(part):
        require(absolute_deadline);target=pieces/part['path'];h=hashlib.sha256();count=0
        if source_shards is not None:
            source=Path(source_shards)/part['path']
            if source.is_symlink():raise ValueError('Symlinked source shard')
            inp=source.open('rb')
        else:
            url=f'https://api.github.com/repos/{ORIGINAL_REPO}/contents/inputs/{part["path"]}?ref={ORIGINAL_COMMIT}'
            request=urllib.request.Request(url,headers={'Accept':'application/vnd.github.raw+json','User-Agent':'HuD04-public-delivery'})
            inp=urllib.request.urlopen(request,timeout=max(.1,min(15.,absolute_deadline-time.monotonic())))
            if inp.status!=200 or inp.url!=url:raise ValueError('Unexpected public source response')
        with inp,target.open('xb') as out:
            while True:
                require(absolute_deadline);chunk=inp.read(1024**2)
                if not chunk:break
                count+=len(chunk)
                if count>part['bytes']:raise ValueError('Oversized shard')
                h.update(chunk);out.write(chunk)
        if count!=part['bytes'] or h.hexdigest()!=part['sha256']:raise ValueError('Shard integrity')
        print(json.dumps({'event':'public_shard_verified','path':part['path'],'bytes':count}),flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(fetch,all_parts))
    for row in manifest['files']:
        with (assembled/row['name']).open('xb') as out:
            for part in row['shards']:
                with (pieces/part['path']).open('rb') as inp:
                    while True:
                        require(absolute_deadline);chunk=inp.read(1024**2)
                        if not chunk:break
                        out.write(chunk)
        if digest(assembled/row['name'])!=row['sha256']:raise ValueError('Whole input integrity')
    runtime=work/'runtime';unpack_core(assembled/'core.zip',runtime,absolute_deadline)
    data=runtime/'formal_data'
    for name in ['train-motion.npz','eval-motion.npz']:shutil.copyfile(assembled/name,data/name)
    patch=runtime/'standing_patch';patch.mkdir()
    for source in sorted((repository/'standing_patch').iterdir()):
        if source.suffix=='.py':shutil.copyfile(source,patch/source.name)
    checkpoint=repository/'inputs/formal_final_3686.pt'
    if digest(checkpoint)!=CHECKPOINT_SHA:raise ValueError('Source student integrity')
    shutil.copyfile(checkpoint,runtime/'source_student_3686.pt')
    require(absolute_deadline);sys.path.insert(0,str(patch))
    from standing_data import build
    generated=build(data/'train-motion.npz',data/'eval-motion.npz',data/'split-manifest.json',work/'generated_standing')
    if generated['augmented_train_sha256']!=AUGMENTED_SHA:raise ValueError('Generated standing bytes differ from approved pin')
    for name in ['standing-train-motion.npz','standing-data.json']:shutil.copyfile(work/'generated_standing'/name,data/name)
    result={'prepared':True,'training_started':False,'optimizer_updates':0,'source_student_completed_updates':3686,
        'runtime_root':str(runtime),'teacher_count':5,'added_train_anchors':generated['added_clip_count'],
        'augmented_train_sha256':generated['augmented_train_sha256'],
        'dependencies_installed':False,'native_execution_verified':False,'original_commit':ORIGINAL_COMMIT}
    require(absolute_deadline);(work/'preparation-receipt.json').write_text(json.dumps(result,indent=2))
    return result

if __name__=='__main__':
    start=time.monotonic();p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True)
    p.add_argument('--source-shards',type=Path);p.add_argument('--max-preparation-seconds',type=int,default=600)
    args=p.parse_args()
    if not 1<=args.max_preparation_seconds<=600:raise ValueError('Preparation must be <=600seconds')
    result=prepare(Path(__file__).resolve().parent,args.work,absolute_deadline=start+args.max_preparation_seconds,source_shards=args.source_shards)
    print(json.dumps(result,indent=2),flush=True)