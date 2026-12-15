"""CPU regressions only; no Flux requests, installs, simulator or learning."""
import hashlib,json,math,tempfile,time,unittest
from pathlib import Path
import torch
import sys
from unittest.mock import patch
sys.path[:0]=[str(Path(__file__).parent/'standing_patch'),'/workspace/hud04_native_parity/core']
from flux_bootstrap import deadline_for,stage_container
from test_standing_worker import approved_request
from standing_worker import execute_approved,Deadline

class BootstrapTests(unittest.TestCase):
    def test_clock_includes_startup(self):self.assertEqual(deadline_for(1000,now_utc=1120,now_mono=20),4700)
    def test_no_late_restart(self):
        with self.assertRaises(ValueError):deadline_for(1000,now_utc=4600,now_mono=2)
    def test_no_future_clock(self):
        with self.assertRaises(ValueError):deadline_for(1000,now_utc=999,now_mono=2)
    def test_no_nonfinite_clock(self):
        for x in [True,float('inf'),float('nan')]:
            with self.assertRaises(ValueError):deadline_for(x,now_utc=1000,now_mono=2)
    def fixture(self):
        # Retain CPU evidence; never remove user files or published inputs.
        root=Path('/workspace/hud04_native_parity/flux_bootstrap_cpu_fixtures');root.mkdir(exist_ok=True)
        return Path(tempfile.mkdtemp(dir=root))
    def test_container_roundtrip_is_not_remote_publication(self):
        d=self.fixture();raw=b'cpu fixture, not a training checkpoint';a=d/'result.tar.gz';a.write_bytes(raw)
        sha=hashlib.sha256(raw).hexdigest();out=d/'standing_result_bundle_TASK_CPU.pt'
        r=stage_container(a,sha,60,destination=out,task_id='TASK_CPU',revision='a'*40,provenance={'thread_id':'cpu','turn_id':'cpu'})
        self.assertTrue(r['local_container_verified']);self.assertFalse(r['readback_verified'])
        p=torch.load(out,map_location='cpu',weights_only=True)
        self.assertEqual(p['archive'].numpy().tobytes(),raw);self.assertTrue(p['not_a_policy_checkpoint'])
        self.assertEqual(p['task_id'],'TASK_CPU');self.assertFalse(out.with_suffix('.partial').exists())
    def test_reject_wrong_archive_hash(self):
        d=self.fixture();a=d/'x';a.write_bytes(b'bad')
        with self.assertRaises(ValueError):stage_container(a,'a'*64,60,destination=d/'x.pt',task_id='TASK_CPU',revision='a'*40,provenance={})
    def test_reserve_required(self):
        d=self.fixture();a=d/'x';a.write_bytes(b'x')
        with self.assertRaises(ValueError):stage_container(a,hashlib.sha256(b'x').hexdigest(),29,destination=d/'x.pt',task_id='TASK_CPU',revision='a'*40,provenance={})
    def test_absolute_deadline_cannot_extend_approval(self):
        with self.assertRaises(ValueError):execute_approved(approved_request(),worker_started=time.monotonic(),publisher=lambda *x:None,absolute_deadline=time.monotonic()+6000)
    def test_expired_absolute_deadline_rejected(self):
        with self.assertRaises(ValueError):execute_approved(approved_request(),worker_started=time.monotonic(),publisher=lambda *x:None,absolute_deadline=time.monotonic()-1)
    def fake_execution(self,allow_deferred):
        r=approved_request()
        def publisher(a,sha,t):return {'archive_sha256':sha,'readback_verified':False,'transport':'flux_sdk_pt_scan',
            'local_container_verified':True,'container':'test.pt','container_sha256':'b'*64}
        with patch('standing_worker.verify_inputs',return_value={}),patch.object(Deadline,'start_guard'),\
            patch.object(Deadline,'run',return_value={'returncode':0,'timed_out':False}),\
            patch('standing_worker.validate_result',return_value={'completed_additional_updates':1}),\
            patch('standing_worker.collect_outputs',return_value={'archive_sha256':'a'*64,'archive_bytes':2}):
            return execute_approved(r,worker_started=time.monotonic(),publisher=publisher,allow_deferred_readback=allow_deferred)
    def test_deferred_staging_does_not_claim_success(self):
        s=self.fake_execution(True)
        self.assertTrue(s['external_readback_pending']);self.assertTrue(s['native_validation_passed'])
        self.assertFalse(s['publication_verified']);self.assertFalse(s['pipeline_passed'])
    def test_deferred_requires_explicit_channel_mode(self):
        s=self.fake_execution(False)
        self.assertFalse(s['pipeline_passed']);self.assertEqual(s['delivery_failure_type'],'ValueError')

if __name__=='__main__':unittest.main(verbosity=2)