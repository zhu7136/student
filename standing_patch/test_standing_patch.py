"""CPU contract tests only: no simulator, optimizer updates, or model calls."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,'/workspace/hud04_native_parity/core')
from standing_sampling import StandingSampler,environment_groups,balanced_group_loss
from standing_data import choose_references,augment
from student_adapter.command_contract import BalancedClipSampler

def fixture():
    n=100
    return {'fps':np.array([50.]),'joint_names':np.array(['j']*31),'body_names':np.array(['base_link']),
        'joint_pos':np.zeros((n,38)),'joint_vel':np.zeros((n,37)),
        'body_pos_w':np.tile([[[0.,0.,.94]]],(n,1,1)),
        'body_quat_w':np.tile([[[1.,0.,0.,0.]]],(n,1,1)),
        'body_lin_vel_w':np.zeros((n,1,3)),'body_ang_vel_w':np.zeros((n,1,3)),
        'motion_ends':np.r_[np.zeros(n-1,dtype=bool),True],'motion_idxs':np.zeros(n,dtype=np.int64)}
def split():
    return {'cases':[{'split':'train','teacher_index':0,'motion_sha256':'train-motion',
        'source_case_index':1,'clip':'fixture','output_frame_range':[0,100]},
        {'split':'eval','teacher_index':0,'motion_sha256':'eval-motion','source_case_index':2,'output_frame_range':[0,100]}]}

class DataTests(unittest.TestCase):
    def test_training_only_anchor(self):self.assertEqual(choose_references(fixture(),split())[0]['motion_sha256'],'train-motion')
    def test_one_anchor_per_motion(self):
        s=split();s['cases'].append(copy.deepcopy(s['cases'][0]));self.assertEqual(len(choose_references(fixture(),s)),1)
    def test_cross_split_identity_rejected(self):
        s=split();s['cases'][1]['motion_sha256']='train-motion'
        with self.assertRaisesRegex(ValueError,'leakage'):choose_references(fixture(),s)
    def test_fast_motion_rejected(self):
        a=fixture();a['body_lin_vel_w'][:,:,0]=1.
        with self.assertRaisesRegex(ValueError,'No eligible'):choose_references(a,split())
    def test_spinning_motion_rejected(self):
        a=fixture();a['body_ang_vel_w'][:,:,2]=1.
        with self.assertRaises(ValueError):choose_references(a,split())
    def test_short_window_rejected(self):
        a=fixture();a['body_lin_vel_w'][40:,:,0]=1.
        with self.assertRaises(ValueError):choose_references(a,split())
    def test_fallen_pose_rejected(self):
        a=fixture();a['body_quat_w'][:]=[0.,1.,0.,0.]
        with self.assertRaises(ValueError):choose_references(a,split())
    def test_source_wxyz_yaw_is_upright(self):
        a=fixture();a['body_quat_w'][:]=[0.,0.,0.,1.]
        self.assertEqual(len(choose_references(a,split())),1)
    def test_route_mismatch_rejected(self):
        a=fixture();a['motion_idxs'][:]=1
        with self.assertRaises(ValueError):choose_references(a,split())
    def test_original_arrays_unchanged(self):
        a=fixture();before={k:v.copy() for k,v in a.items()};b,_=augment(a,choose_references(a,split()))
        for k,v in a.items():
            np.testing.assert_array_equal(v,before[k])
            np.testing.assert_array_equal(b[k] if k in ['fps','joint_names','body_names'] else b[k][:len(v)],v)
    def test_frozen_reference_ends_and_zero_velocities(self):
        a=fixture();b,report=augment(a,choose_references(a,split()))
        self.assertEqual(len(b['motion_idxs']),601);self.assertEqual(int(b['motion_ends'].sum()),2)
        self.assertFalse(report['teacher_standing_verified'])
        for k in ['joint_vel','body_lin_vel_w','body_ang_vel_w']:self.assertEqual(float(abs(b[k][100:]).max()),0.)
    def test_too_short_hold_rejected(self):
        with self.assertRaises(ValueError):augment(fixture(),[{'train_frame':0}],100)

class SamplingTests(unittest.TestCase):
    def sampler(self):
        routes=torch.arange(5,dtype=torch.long).repeat_interleave(10)
        ends=torch.zeros(50,dtype=torch.bool);ends[9::10]=True
        normal=BalancedClipSampler(routes,ends,generator=torch.Generator().manual_seed(4))
        return StandingSampler(normal,torch.tensor([50,551]),environment_groups(20)),routes
    def test_group_counts(self):self.assertEqual(torch.bincount(environment_groups(20)).tolist(),[10,5,5])
    def test_bad_env_count(self):
        with self.assertRaises(ValueError):environment_groups(10)
    def test_normal_and_standing_indices_separated(self):
        sampler,_=self.sampler();ids=torch.arange(20);steps=sampler.sample(ids);g=sampler.groups
        self.assertTrue((steps[g==0]<50).all());self.assertTrue(torch.isin(steps[g>0],torch.tensor([50,551])).all())
    def test_all_five_experts_in_normal_full_cycle(self):
        sampler,routes=self.sampler();steps=sampler.sample(torch.arange(20));chosen=routes[steps[sampler.groups==0]]
        self.assertEqual(torch.bincount(chosen,minlength=5).tolist(),[2]*5)
    def test_partial_resets_keep_roles(self):
        sampler,_=self.sampler();steps=sampler.sample(torch.tensor([2,3,0]));self.assertTrue((steps[:2]>=50).all());self.assertLess(int(steps[-1]),50)
    def test_duplicate_reset_id_rejected(self):
        sampler,_=self.sampler()
        with self.assertRaises(ValueError):sampler.sample(torch.tensor([1,1]))
    def test_empty_reset(self):
        sampler,_=self.sampler();self.assertEqual(len(sampler.sample(torch.empty(0,dtype=torch.long))),0)

class LossTests(unittest.TestCase):
    def test_explicit_group_weights(self):
        p=torch.tensor([[1.],[2.],[3.]]);v=torch.ones(3,dtype=torch.bool);g=torch.arange(3)
        loss,_=balanced_group_loss(p,torch.zeros_like(p),v,g);self.assertAlmostEqual(float(loss),.5+1.+2.25)
    def test_invalid_teacher_label_not_used(self):
        p=torch.tensor([[1.],[1000.],[2.],[3.]]);v=torch.tensor([True,False,True,True]);g=torch.tensor([0,0,1,2])
        loss,_=balanced_group_loss(p,torch.zeros_like(p),v,g);self.assertAlmostEqual(float(loss),3.75)
    def test_missing_valid_group_fails(self):
        with self.assertRaises(ValueError):balanced_group_loss(torch.zeros(3,1),torch.zeros(3,1),torch.tensor([True,False,True]),torch.arange(3))
    def test_nonfinite_loss_fails(self):
        with self.assertRaises(FloatingPointError):balanced_group_loss(torch.full((3,1),float('nan')),torch.zeros(3,1),torch.ones(3,dtype=torch.bool),torch.arange(3))
    def test_group_id_rejected(self):
        with self.assertRaises(ValueError):balanced_group_loss(torch.zeros(3,1),torch.zeros(3,1),torch.ones(3,dtype=torch.bool),torch.tensor([0,1,9]))
    def test_native_file_parses(self):ast.parse((HERE/'standing_native.py').read_text())

if __name__=='__main__':unittest.main(verbosity=2)