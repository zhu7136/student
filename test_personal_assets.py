"""Small CPU-only tests. No service calls, simulation, or optimizer updates."""
import copy,hashlib,json,stat,tempfile,time,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import prepare_runtime as m

class PersonalAssetTests(unittest.TestCase):
    def setUp(self):
        home=Path(__file__).resolve().parent/'cpu-fixtures';home.mkdir(exist_ok=True)
        self.root=Path(tempfile.mkdtemp(dir=home,prefix='assets-'))
        self.content={'runtime/a.bin':b'one fixed test asset','runtime/data/b.bin':b'another asset'}
        self.manifest={'files':{k:{'bytes':len(v),'sha256':hashlib.sha256(v).hexdigest()} for k,v in self.content.items()}}
        self.raw=json.dumps(self.manifest,sort_keys=True).encode();self.prefix='assets/'
        self.end=time.monotonic()+30
    def archive(self,extra=None,duplicate=False,symlink=False):
        p=self.root/(str(len(list(self.root.glob('*.zip'))))+'.zip')
        with zipfile.ZipFile(p,'x') as z:
            z.writestr(self.prefix+'ASSETS_MANIFEST.json',self.raw)
            for k,v in self.content.items():
                name=self.prefix+k
                if symlink:
                    i=zipfile.ZipInfo(name);i.create_system=3;i.external_attr=(stat.S_IFLNK|0o777)<<16
                    z.writestr(i,v);symlink=False
                else:z.writestr(name,v)
            if extra:z.writestr(extra,b'unexpected')
            if duplicate:z.writestr(self.prefix+'runtime/a.bin',b'one fixed test asset')
        expected={'archive_bytes':p.stat().st_size,'archive_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'archive_prefix':self.prefix}
        return p,expected
    def directory(self):
        p=self.root/'mounted';p.mkdir()
        (p/'ASSETS_MANIFEST.json').write_bytes(self.raw)
        for k,v in self.content.items():
            f=p/k;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(v)
        return p
    def test_zip_verified_copy(self):
        p,e=self.archive();out=self.root/'output'
        m.zip_members(p,e,self.manifest,self.raw,end=self.end,destination=out)
        for k,v in self.content.items():self.assertEqual((out/k).read_bytes(),v)
    def test_zip_check_only_writes_no_extracted_data(self):
        p,e=self.archive();m.zip_members(p,e,self.manifest,self.raw,end=self.end)
        self.assertFalse((self.root/'runtime').exists())
    def test_directory_verified_copy(self):
        p=self.directory();out=self.root/'out'
        m.directory_members(p,self.manifest,self.raw,end=self.end,destination=out)
        self.assertEqual((out/'runtime/a.bin').read_bytes(),self.content['runtime/a.bin'])
    def test_source_directory_not_modified(self):
        p=self.directory();before={str(f.relative_to(p)):f.read_bytes() for f in p.rglob('*') if f.is_file()}
        m.directory_members(p,self.manifest,self.raw,end=self.end,destination=self.root/'out')
        self.assertEqual(before,{str(f.relative_to(p)):f.read_bytes() for f in p.rglob('*') if f.is_file()})
    def test_wrong_whole_zip_sha_rejected(self):
        p,e=self.archive();e['archive_sha256']='0'*64
        with self.assertRaises(ValueError):m.zip_members(p,e,self.manifest,self.raw,end=self.end)
    def test_wrong_member_sha_rejected(self):
        p,e=self.archive();bad=copy.deepcopy(self.manifest);bad['files']['runtime/a.bin']['sha256']='0'*64
        with self.assertRaises(ValueError):m.zip_members(p,e,bad,self.raw,end=self.end)
    def test_wrong_member_size_rejected(self):
        p,e=self.archive();bad=copy.deepcopy(self.manifest);bad['files']['runtime/a.bin']['bytes']+=1
        with self.assertRaises(ValueError):m.zip_members(p,e,bad,self.raw,end=self.end)
    def test_manifest_replacement_rejected(self):
        p,e=self.archive()
        with self.assertRaises(ValueError):m.zip_members(p,e,self.manifest,b'{}',end=self.end)
    def test_extra_zip_member_rejected(self):
        p,e=self.archive(extra='assets/unlisted')
        with self.assertRaises(ValueError):m.zip_members(p,e,self.manifest,self.raw,end=self.end)
    def test_traversal_member_rejected(self):
        p,e=self.archive(extra='assets/../../outside')
        with self.assertRaises(ValueError):m.zip_members(p,e,self.manifest,self.raw,end=self.end)
    def test_duplicate_member_rejected(self):
        p,e=self.archive(duplicate=True)
        with self.assertRaises(ValueError):m.zip_members(p,e,self.manifest,self.raw,end=self.end)
    def test_zip_symlink_rejected(self):
        p,e=self.archive(symlink=True)
        with self.assertRaises(ValueError):m.zip_members(p,e,self.manifest,self.raw,end=self.end)
    def test_directory_symlink_rejected(self):
        p=self.directory();target=self.root/'symlink-source';target.symlink_to(p,target_is_directory=True)
        with self.assertRaises(ValueError):m.directory_members(target,self.manifest,self.raw,end=self.end)
    def test_directory_corruption_rejected(self):
        p=self.directory();(p/'runtime/a.bin').write_bytes(b'bad')
        with self.assertRaises(ValueError):m.directory_members(p,self.manifest,self.raw,end=self.end)
    def test_zip_expired_deadline_rejected(self):
        p,e=self.archive()
        with self.assertRaises(TimeoutError):m.zip_members(p,e,self.manifest,self.raw,end=time.monotonic()-1)
    def test_explicit_path_required(self):
        with patch.dict(m.os.environ,{},clear=True):
            with self.assertRaises(ValueError):m.prepare(Path(__file__).parent,self.root/'out',absolute_deadline=self.end)
    def test_no_online_shard_fallback(self):
        with self.assertRaises(ValueError):m.prepare(Path(__file__).parent,self.root/'out',absolute_deadline=self.end,source_shards='anything')
    def test_relative_traversal_rejected(self):
        for name in ['../a','/a','runtime/../a','runtime\\a','runtime//a']:
            with self.assertRaises(ValueError):m.relative_name(name)

if __name__=='__main__':unittest.main(verbosity=2)