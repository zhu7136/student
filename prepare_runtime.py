"""Local personal-storage assets only. No downloads, simulation or optimizers."""
import hashlib,json,os,stat,time,zipfile
from pathlib import Path,PurePosixPath

HERE=Path(__file__).resolve().parent
CHECKPOINT_SHA='e4e92fd80abacc3023339dd379d48e3f7eee64eb63ff84928cf0c6e5a795d3af'
STANDING_SHA='27c61b835955eee562d686d4610969dfff80009b2cbe3c3103dae5eb07816b02'

def require(end):
    if time.monotonic()>=end:raise TimeoutError('Absolute asset preparation deadline')

def relative_name(name):
    if not isinstance(name,str) or not name:raise ValueError('Missing asset name')
    p=PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name or str(p)!=name:
        raise ValueError('Unsafe asset path')
    return p

def safe_file(root,name):
    root=Path(root);parts=relative_name(name).parts
    p=root
    for part in parts:
        p=p/part
        if p.is_symlink():raise ValueError('Symlinked asset')
    if root.is_symlink() or not p.resolve().is_relative_to(root.resolve()) or not p.is_file():
        raise ValueError('Missing or escaping asset')
    return p

def consume(inp,*,end,expected_bytes=None,output=None):
    count=0;h=hashlib.sha256()
    while True:
        require(end);chunk=inp.read(1024**2)
        if not chunk:break
        count+=len(chunk)
        if expected_bytes is not None and count>expected_bytes:raise ValueError('Oversized asset')
        h.update(chunk)
        if output is not None:output.write(chunk)
    if expected_bytes is not None and count!=expected_bytes:raise ValueError('Truncated asset')
    return h.hexdigest()

def digest(path,*,end):
    with Path(path).open('rb') as f:return consume(f,end=end)

def contracts(repository=HERE):
    repository=Path(repository)
    expected=json.loads((repository/'delivery/ASSETS_ARCHIVE.json').read_text())
    raw=(repository/'delivery/ASSETS_MANIFEST.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected['manifest_sha256']:raise ValueError('Asset manifest pin mismatch')
    manifest=json.loads(raw)
    if manifest['schema']!='hud04-standing-personal-assets-v1' or not manifest['files']:
        raise ValueError('Unknown asset schema')
    for name,row in manifest['files'].items():
        relative_name(name)
        if not name.startswith('runtime/') or name.startswith('runtime/standing_patch/'):
            raise ValueError('Assets must not contain mutable training patch')
        if type(row['bytes']) is not int or row['bytes']<0 or len(row['sha256'])!=64:
            raise ValueError('Invalid asset bounds/hash')
    if manifest['files']['runtime/source_student_3686.pt']['sha256']!=CHECKPOINT_SHA:
        raise ValueError('Wrong original student')
    if manifest['files']['runtime/formal_data/standing-train-motion.npz']['sha256']!=STANDING_SHA:
        raise ValueError('Wrong standing data')
    if expected['member_count']!=len(manifest['files'])+1:raise ValueError('Asset member count mismatch')
    relative_name(expected['archive_prefix'].rstrip('/'))
    return expected,manifest,raw

def directory_members(source,manifest,raw,*,end,destination=None):
    if safe_file(source,'ASSETS_MANIFEST.json').read_bytes()!=raw:raise ValueError('Mounted manifest differs')
    for name,row in manifest['files'].items():
        require(end);p=safe_file(source,name)
        if p.stat().st_size!=row['bytes']:raise ValueError('Asset size mismatch: '+name)
        with p.open('rb') as inp:
            if destination is None:
                actual=consume(inp,end=end,expected_bytes=row['bytes'])
            else:
                target=Path(destination)/name;target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('xb') as out:actual=consume(inp,end=end,expected_bytes=row['bytes'],output=out)
        if actual!=row['sha256']:raise ValueError('Asset hash mismatch: '+name)

def zip_members(source,expected,manifest,raw,*,end,destination=None):
    source=Path(source)
    if source.is_symlink() or source.stat().st_size!=expected['archive_bytes']:
        raise ValueError('Wrong asset ZIP size or link')
    if digest(source,end=end)!=expected['archive_sha256']:raise ValueError('Asset ZIP SHA256 mismatch')
    prefix=expected['archive_prefix'];wanted={prefix+n for n in [*manifest['files'],'ASSETS_MANIFEST.json']}
    with zipfile.ZipFile(source) as z:
        entries=z.infolist();names=[i.filename for i in entries]
        if len(names)!=len(set(names)) or set(names)!=wanted:raise ValueError('Unexpected ZIP members')
        for i in entries:
            require(end);relative_name(i.filename);mode=i.external_attr>>16
            if i.is_dir() or stat.S_IFMT(mode) not in [0,stat.S_IFREG] or i.flag_bits&1:
                raise ValueError('Unsafe ZIP member type')
            name=i.filename[len(prefix):]
            limit=len(raw) if name=='ASSETS_MANIFEST.json' else manifest['files'][name]['bytes']
            if i.file_size!=limit:raise ValueError('Unexpected ZIP member size')
        if z.read(prefix+'ASSETS_MANIFEST.json')!=raw:raise ValueError('ZIP manifest differs')
        for name,row in manifest['files'].items():
            with z.open(prefix+name) as inp:
                if destination is None:actual=consume(inp,end=end,expected_bytes=row['bytes'])
                else:
                    target=Path(destination)/name;target.parent.mkdir(parents=True,exist_ok=True)
                    with target.open('xb') as out:actual=consume(inp,end=end,expected_bytes=row['bytes'],output=out)
            if actual!=row['sha256']:raise ValueError('ZIP member hash mismatch: '+name)

def verify_assets(source,*,absolute_deadline,repository=HERE,destination=None):
    source=Path(source)
    expected,manifest,raw=contracts(repository)
    if source.is_dir():directory_members(source,manifest,raw,end=absolute_deadline,destination=destination)
    elif source.is_file():zip_members(source,expected,manifest,raw,end=absolute_deadline,destination=destination)
    else:raise FileNotFoundError('Explicit personal-storage asset path not found')
    return {'asset_manifest_sha256':expected['manifest_sha256'],
            'asset_archive_sha256':expected['archive_sha256'],'asset_files_verified':len(manifest['files']),
            'source_kind':'directory' if source.is_dir() else 'zip','training_started':False}

def prepare(repository,work,*,absolute_deadline,source_shards=None):
    if source_shards is not None:raise ValueError('This entry uses explicit local assets, not download shards')
    repository=Path(repository).resolve();work=Path(work).resolve()
    source_text=os.environ.get('HUD04_ASSETS_PATH')
    if not source_text:raise ValueError('Specify --assets-path; automatic path guessing is disabled')
    source=Path(source_text)
    if not source.is_absolute():raise ValueError('Absolute personal-storage path required')
    if work.is_relative_to(repository) or (source.is_dir() and work.is_relative_to(source.resolve())):
        raise ValueError('Work must not modify code or mounted assets')
    require(absolute_deadline);work.mkdir(parents=True,exist_ok=False)
    info=verify_assets(source,absolute_deadline=absolute_deadline,repository=repository,destination=work)
    target=work/'runtime';patch=target/'standing_patch';patch.mkdir()
    public=json.loads((repository/'delivery/PUBLIC_FILE_MANIFEST.json').read_text())['files']
    names=[n for n in public if n.startswith('standing_patch/') and n.endswith('.py')]
    if 'standing_patch/standing_native.py' not in names:raise ValueError('Native patch absent')
    for name in names:
        require(absolute_deadline);p=safe_file(repository,name);row=public[name]
        if p.stat().st_size!=row['bytes'] or digest(p,end=absolute_deadline)!=row['sha256']:
            raise ValueError('Mutable code manifest differs')
        with p.open('rb') as inp,(target/name).open('xb') as out:
            if consume(inp,end=absolute_deadline,expected_bytes=row['bytes'],output=out)!=row['sha256']:
                raise ValueError('Mutable code copy differs')
    (target/'ASSET_PROVENANCE.json').write_text(json.dumps(info,indent=2))
    print(json.dumps({'event':'personal_assets_verified',**info,'mutable_code_files':len(names)}),flush=True)
    return {'runtime_root':str(target),'prepared':True,'offline_inputs':True,
            'training_started':False,'optimizer_updates':0,'source_student_completed_updates':3686,
            'teacher_count':5,'augmented_train_sha256':STANDING_SHA}