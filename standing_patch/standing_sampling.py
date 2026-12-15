"""CPU-testable split-safe, fixed-role sampler. No simulator imports."""
import torch

def environment_groups(num_envs,device='cpu'):
    if type(num_envs) is not int or num_envs<20 or num_envs%20:
        raise ValueError('Multiple of20: normal10 + teacher-standing5 + student-standing5')
    slot=torch.arange(num_envs,device=device)%4
    return torch.where(slot<2,0,torch.where(slot==2,1,2))

class StandingSampler:
    def __init__(self,normal_sampler,standing_starts,groups,generator=None):
        if standing_starts.ndim!=1 or not len(standing_starts):raise ValueError('No synthetic training anchors')
        if standing_starts.dtype!=torch.long or groups.dtype!=torch.long:raise ValueError('Integer indices required')
        if standing_starts.device!=groups.device:raise ValueError('Device mismatch')
        self.normal=normal_sampler;self.starts=standing_starts;self.groups=groups;self.generator=generator
    def sample(self,env_ids):
        if env_ids.ndim!=1 or env_ids.dtype!=torch.long:raise ValueError('Invalid reset IDs')
        if (env_ids<0).any() or (env_ids>=len(self.groups)).any():raise ValueError('Out-of-range reset ID')
        if env_ids.unique().numel()!=env_ids.numel():raise ValueError('Duplicate reset ID')
        group=self.groups[env_ids];result=torch.empty_like(env_ids)
        normal=group==0;n=int(normal.sum())
        if n:result[normal]=self.normal.sample(n)[1]
        n=int((~normal).sum())
        if n:
            choices=torch.randint(len(self.starts),(n,),device=env_ids.device,generator=self.generator)
            result[~normal]=self.starts[choices]
        return result

def balanced_group_loss(prediction,target,valid,groups):
    if prediction.shape!=target.shape or prediction.ndim!=2:raise ValueError('Action shape mismatch')
    if valid.dtype!=torch.bool or valid.shape!=prediction.shape[:1] or groups.shape!=valid.shape:
        raise ValueError('Invalid group/mask shape')
    if groups.dtype!=torch.long or ((groups<0)|(groups>2)).any():raise ValueError('Invalid cohort')
    # Missing a group is a setup/data-coverage failure, never silently renormalize.
    weights=(.5,.25,.25);means=[]
    for group in range(3):
        chosen=valid&(groups==group)
        if not chosen.any():raise ValueError('Missing valid online training cohort '+str(group))
        error=(prediction[chosen]-target[chosen]).square().mean()
        if not torch.isfinite(error):raise FloatingPointError('Nonfinite cohort loss')
        means.append(error)
    return sum(w*m for w,m in zip(weights,means)),means