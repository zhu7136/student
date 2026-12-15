"""Native-only targeted continuation adapter. No task submission.

Online collection: 50% original-five-skill student control, 25% teacher-standing
control, 25% student-standing control. Group ID is bookkeeping, NEVER actor input.
Teacher route -1 is never relabelled. Unverified standing teachers abort pilot.
"""
import functools
import hashlib
import json
import os
from pathlib import Path
import time
import torch
from holosoma.agents.distillation.distillation import Distillation
from holosoma.agents.modules.module_utils import setup_depth_student_teacher_module
from student_adapter.native_algo import StrictRoutedTeacher,cpu_state,require_equal
from student_adapter.masked_training import routing_validity
from student_adapter.smoke_config import check_live_observations
from student_adapter.command_contract import BalancedClipSampler
from student_adapter.native_command import HuD04BalancedMotionCommand
from student_adapter.contract import load_verified
from wbt_training.utils.student_teacher import routing_column_index
from standing_sampling import StandingSampler,environment_groups,balanced_group_loss

CHECKPOINT_SHA='e4e92fd80abacc3023339dd379d48e3f7eee64eb63ff84928cf0c6e5a795d3af'

def read_plan():return json.loads(Path(os.environ['HUD04_STANDING_PLAN']).read_text())

class _ResetProxy:
    def __init__(self,old,command):self.old=old;self.command=command
    def __getattr__(self,name):return getattr(self.old,name)
    def sample_global_time_steps(self,n):
        ids=self.command._standing_reset_ids
        if ids is None or len(ids)!=int(n):raise RuntimeError('Reset IDs not bound to sampler')
        forced=getattr(self.command,'_teacher_preflight_starts',None)
        if forced is not None:return forced[ids]
        return self.command.standing_sampler.sample(ids)

class TargetedStandingCommand(HuD04BalancedMotionCommand):
    def setup(self):
        super().setup()
        self._standing_reset_ids=None
        report=json.loads(Path(os.environ['HUD04_STANDING_DATA_JSON']).read_text())
        count=report['original_frame_count'];hold=report['hold_frames'];added=report['added_clip_count']
        if self.motion.motion_idxs.numel()!=count+hold*added:raise ValueError('Augmented data length mismatch')
        original=BalancedClipSampler(self.motion.motion_idxs[:count],self.motion.motion_ends[:count])
        starts=torch.arange(count,count+added*hold,hold,device=self.device,dtype=torch.long)
        self.standing_groups=environment_groups(self.num_envs,self.device)
        self.standing_sampler=StandingSampler(original,starts,self.standing_groups)
        self.adaptive_timesteps_sampler=_ResetProxy(self.adaptive_timesteps_sampler,self)
        if self.motion_cfg.start_at_timestep_zero_prob!=0 or self.motion_cfg.freeze_at_timestep_zero_prob!=0:
            raise ValueError('Reset phase overrides must remain zero for explicit sampling')
    def reset(self,env_ids):
        ids=self._ensure_index_tensor(env_ids)
        if not ids.numel():return
        previous=self._standing_reset_ids;self._standing_reset_ids=ids
        try:super().reset(ids)
        finally:self._standing_reset_ids=previous

class SoftTrainingStop(TimeoutError):pass

class TargetedStandingDistillation(Distillation):
    def _resolve_obs_dims(self):
        super()._resolve_obs_dims();self.live_contract=check_live_observations(self.env.observation_manager)
        if (self.actor_obs_dim,self.teacher_obs_dim,self.num_act,self.depth_shape)!=(96,450,29,(58,87)):
            raise ValueError('Original student interface changed')
    def _build_policy(self):
        self.policy=setup_depth_student_teacher_module(num_actor_obs=self.actor_obs_dim,num_teacher_obs=self.teacher_obs_dim,
            num_actions=self.num_act,module_config=self.config.module,device=self.device,init_noise_std=self.config.init_noise_std,
            num_teachers=self.num_teachers,module_cls=functools.partial(StrictRoutedTeacher,routing_column=routing_column_index(self.env)))
    def _build_storage(self):
        super()._build_storage();self.storage.register('standing_group',shape=(1,),dtype=torch.long)
    def load_teacher(self,paths):
        paths=paths.split(',') if isinstance(paths,str) else paths
        verified=load_verified(paths);del verified
        return super().load_teacher(paths)
    def load(self,path):
        if path is None:raise ValueError('Original3686checkpoint required')
        with Path(path).open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
        if sha!=CHECKPOINT_SHA:raise ValueError('Wrong source checkpoint')
        data=torch.load(path,map_location='cpu',weights_only=True)
        if data.get('completed_updates')!=3686 or data.get('iter')!=3686:raise ValueError('Wrong original update count')
        self.policy.load_state_dict(data['model_state_dict'],strict=True)
        self.policy.set_loaded_teachers([True]*5);self.policy.teachers.eval();self.policy.teachers.requires_grad_(False)
        # Intentional weights-only continuation: changed env/sampling recipe,
        # fresh Adam; do NOT claim original optimizer/RNG/trajectory restoration.
        if self.optimizer.state:raise ValueError('Expected fresh Adam optimizer')
        self.current_learning_iteration=3686;self.source_loaded=True;self.completed_added=0
        return None
    def _rollout_step(self,obs_dict):
        if time.monotonic()>=self.deadline-30:raise SoftTrainingStop('Reserve checkpoint/cleanup time')
        command=self.env.command_manager.get_state('motion_command');groups=command.standing_groups
        self.rollout_counts={'seen_by_group':[0]*3,'valid_by_group':[0]*3,'seen_by_expert':[0]*5,'valid_by_expert':[0]*5}
        with torch.inference_mode():
            for _ in range(self.config.num_steps_per_env):
                if time.monotonic()>=self.deadline-30:raise SoftTrainingStop('Reserve final save time')
                a,t,d=self._extract_groups(obs_dict)
                # Snapshot BEFORE env.step: manager buffers can be mutated in place.
                a=a.clone();t=t.clone();d=d.clone()
                valid=routing_validity(t,self.policy.routing_column)
                teacher_control=groups==1
                if (teacher_control&~valid).any():
                    # Capture evidence before any action, label, reset or update.
                    # A diagnostic failure must never turn this into a fallback.
                    try:self._record_standing_supervision_failure(t,command)
                    except Exception as error:
                        print(json.dumps({'event':'standing_route_diagnostic_failed','failure_type':type(error).__name__}),flush=True)
                    raise RuntimeError('Standing teacher lost valid supervision; no fallback action')
                routes=command.motion.motion_idxs[command.time_steps].long().flatten().clone()
                if not torch.equal(t[valid,self.policy.routing_column].long(),routes[valid]):raise ValueError('Expert route mismatch')
                actions=self.policy.act({'actor_obs':a,'depth_obs':d}).clone()
                labels=self.policy.teacher_act(t).detach().clone()
                applied=torch.where(teacher_control[:,None],labels,actions)
                for i in range(3):
                    self.rollout_counts['seen_by_group'][i]+=int((groups==i).sum())
                    self.rollout_counts['valid_by_group'][i]+=int(((groups==i)&valid).sum())
                for i in range(5):
                    self.rollout_counts['seen_by_expert'][i]+=int((routes==i).sum())
                    self.rollout_counts['valid_by_expert'][i]+=int(((routes==i)&valid).sum())
                before_steps=command.time_steps.detach().clone()
                nxt,rewards,dones,infos=self.env.step({'actions':applied})
                # Keep only the previous transition, detached on its device.
                # Transfer these small tensors to CPU only if the guard fails.
                self._standing_previous_transition={
                    'before_time_steps':before_steps,
                    'after_time_steps':command.time_steps.detach().clone(),
                    'dones':dones.detach().clone().flatten(),
                    'motion_end_reset':command.motion_end_reset.detach().clone()}
                self.storage.add(actor_obs=a,teacher_obs=t,depth_obs=d,actions=applied,
                    teacher_actions=labels,dones=dones.to(self.device).view(-1,1),standing_group=groups[:,None])
                self.policy.reset(dones)
                self.logging_helper.update_episode_stats(rewards.to(self.device),dones.to(self.device),infos)
                obs_dict={k:({kk:vv.to(self.device) for kk,vv in v.items()} if isinstance(v,dict) else v.to(self.device)) for k,v in nxt.items()}
        for i in range(5):
            self.cumulative_valid_by_expert[i]+=self.rollout_counts['valid_by_expert'][i]
        return obs_dict
    @torch.no_grad()
    def _record_standing_supervision_failure(self,teacher,command):
        """Read-only failure-site evidence, not a recovery or threshold change."""
        import math
        from wbt_training.config_values.motion_command import which_motion,gravity_vector,_quat_rotate_inverse
        params=dict(self.env.observation_manager.cfg.groups['teacher_obs'].terms['which_motion'].params)
        names=list(params['bad_motion_body_pos_body_names'])
        indices=torch.tensor([list(command.motion_cfg.body_names_to_track).index(n) for n in names],
                             device=self.device,dtype=torch.long)
        ref_distance=torch.linalg.vector_norm(command.ref_pos_w-command.robot_ref_pos_w,dim=1)
        gravity=gravity_vector(self.env)
        ref_g=_quat_rotate_inverse(command.ref_quat_w,gravity,w_last=True)
        robot_g=_quat_rotate_inverse(command.robot_ref_quat_w,gravity,w_last=True)
        gravity_z_error=(ref_g[:,2]-robot_g[:,2]).abs()
        body_distance=torch.linalg.vector_norm(command.body_pos_relative_w[:,indices]-command.robot_body_pos_w[:,indices],dim=-1)
        route=teacher[:,self.policy.routing_column].detach().clone()
        invalid=(command.standing_groups==1)&(route<0)
        previous=getattr(self,'_standing_previous_transition',{})
        # JSON null explicitly denotes nonfinite values; keep a separate flag.
        def serial(value):
            if isinstance(value,torch.Tensor):return serial(value.detach().cpu().tolist())
            if isinstance(value,dict):return {k:serial(v) for k,v in value.items()}
            if isinstance(value,(tuple,list)):return [serial(v) for v in value]
            if isinstance(value,float) and not math.isfinite(value):return None
            return value
        record={
            'schema':'hud04-standing-invalid-supervision-v1',
            'diagnostic_only':True,'recovery_attempted':False,'fallback_action_used':False,
            'completed_additional_updates':self.completed_added,
            'actual_optimizer_minibatches':self.actual_optimizer_minibatches,
            'env_ids':invalid.nonzero().flatten(),'standing_groups':command.standing_groups,
            'observed_teacher_route':route,'recomputed_teacher_route':which_motion(self.env,**params).flatten(),
            'raw_motion_route':command.motion.motion_idxs[command.time_steps],
            'time_steps':command.time_steps,'motion_ids':command.motion_ids,
            'motion_end_reset':command.motion_end_reset,
            'episode_length':self.env.episode_length_buf,
            'route_thresholds':params,'route_body_names':names,
            'ref_position_error_m':ref_distance,'gravity_z_error':gravity_z_error,
            'tracked_body_position_errors_m':body_distance,
            'bad_ref_pos':ref_distance>params['bad_ref_pos_threshold'],
            'bad_ref_ori':gravity_z_error>params['bad_ref_ori_threshold'],
            'bad_motion_body_pos':(body_distance>params['bad_motion_body_pos_threshold']).any(dim=-1),
            'geometry_metrics_all_finite':bool(torch.isfinite(ref_distance).all() and torch.isfinite(gravity_z_error).all() and torch.isfinite(body_distance).all()),
            'previous_transition':previous,
            'root_state_xyzw':self.env.simulator.robot_root_states[:],
            'ref_quat_xyzw':command.ref_quat_w,'robot_ref_quat_xyzw':command.robot_ref_quat_w,
            'skills_evaluated':False}
        with (Path(self.log_dir)/'standing_invalid_supervision.json').open('x') as stream:
            json.dump(serial(record),stream,indent=2,allow_nan=False)
        print(json.dumps({'event':'standing_invalid_supervision_recorded',
                          'completed_additional_updates':self.completed_added,
                          'file':'standing_invalid_supervision.json'}),flush=True)

    def _training_step(self):
        self.at_stable_boundary=False
        loss_sum=0.;group_sums=[0.,0.,0.];n=0
        for batch in self.storage.mini_batch_generator(self.config.num_mini_batches,self.config.num_learning_epochs):
            if time.monotonic()>=self.deadline-30:raise SoftTrainingStop('Do not save partial epoch as complete update')
            valid=routing_validity(batch['teacher_obs'],self.policy.routing_column)
            prediction=self.policy.student(self.policy._student_input(batch['actor_obs'],batch['depth_obs']))
            loss,means=balanced_group_loss(prediction,batch['teacher_actions'],valid,batch['standing_group'][:,0])
            self.optimizer.zero_grad(set_to_none=True);loss.backward()
            parameters=[p for group in self.optimizer.param_groups for p in group['params']]
            torch.nn.utils.clip_grad_norm_(parameters,self.config.max_grad_norm,error_if_nonfinite=True)
            if any(p.grad is not None for p in self.policy.teachers.parameters()):raise RuntimeError('Teacher gradient leak')
            self.optimizer.step();n+=1;loss_sum+=float(loss.detach())
            self.actual_optimizer_minibatches+=1
            for i,value in enumerate(means):group_sums[i]+=float(value.detach())
        if not n:raise RuntimeError('No optimizer minibatches')
        self.storage.clear();self.completed_added+=1;self.last_complete_iteration=3686+self.completed_added
        self.at_stable_boundary=True
        # Stable boundary: periodic save after a whole native DAgger update.
        if self.completed_added%read_plan()['save_interval']==0:self.save(str(Path(self.log_dir)/f'candidate_{self.last_complete_iteration}.pt'))
        return {'behavior':loss_sum/n,'normal_behavior':group_sums[0]/n,'teacher_standing_behavior':group_sums[1]/n,
                'student_standing_behavior':group_sums[2]/n,'optimizer_minibatches':float(n)}
    def _post_epoch_logging(self,it,loss_dict):
        super()._post_epoch_logging(it,loss_dict)
        row={'source_updates':3686,'completed_additional_updates':self.completed_added,
             'actual_optimizer_minibatches':self.actual_optimizer_minibatches,'losses':loss_dict,**self.rollout_counts}
        with (Path(self.log_dir)/'standing_progress.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        print(json.dumps({'event':'hud04_standing_continuation_update',**row}),flush=True)
    def save(self,path=None,name='student_standing_candidate.pt'):
        if getattr(self,'completed_added',0)==0:return
        if not self.at_stable_boundary:raise RuntimeError('Refuse to label partial update as complete checkpoint')
        target=Path(path) if path else Path(self.log_dir)/name
        if target.exists():
            # Native learn() can request the same final file twice. Verify an
            # identical existing boundary, never overwrite or hide a collision.
            previous=torch.load(target,map_location='cpu',weights_only=True)
            if previous.get('completed_updates')!=self.last_complete_iteration:raise FileExistsError('Checkpoint collision')
            require_equal(cpu_state(self.policy),previous['model_state_dict'])
            require_equal(self.optimizer.state_dict(),previous['optimizer_state_dict'])
            return
        data={'model_state_dict':cpu_state(self.policy),'optimizer_state_dict':self.optimizer.state_dict(),
            'iter':self.last_complete_iteration,'completed_updates':self.last_complete_iteration,
            'additional_completed_updates':self.completed_added,'source_updates':3686,'source_checkpoint_sha256':CHECKPOINT_SHA,
            'num_teachers':5,'teacher_loaded':[True]*5,'actual_optimizer_minibatches':self.actual_optimizer_minibatches,
            'resume_mode':'original model weights only; fresh Adam; no trajectory/RNG resume',
            'candidate_only':True,'not_for_hardware':True,'closed_loop_validated':False,'_wb_agent':read_plan()['_wb_agent']}
        if any(not torch.isfinite(v).all() for v in data['model_state_dict'].values()):raise FloatingPointError('Nonfinite checkpoint')
        torch.save(data,target)
        check=torch.load(target,map_location='cpu',weights_only=True)
        require_equal(data['model_state_dict'],check['model_state_dict'])
        require_equal(data['optimizer_state_dict'],check['optimizer_state_dict'])
        print(json.dumps({'event':'candidate_saved','file':target.name,'completed_updates':self.last_complete_iteration}),flush=True)
    def learn(self,num_learning_iterations=None):
        plan=read_plan()
        # The real trainer calls algo.learn() WITHOUT a positional count.
        if num_learning_iterations is None:num_learning_iterations=self.config.num_learning_iterations
        if getattr(self,'source_loaded',False) is not True:raise RuntimeError('Source not loaded')
        if num_learning_iterations!=plan['additional_updates'] or self.config.num_learning_iterations!=num_learning_iterations or self.env.num_envs!=plan['num_envs'] or self.is_multi_gpu:
            raise ValueError('Approved run scope mismatch')
        if hasattr(self,'deadline'):raise RuntimeError('A training attempt cannot restart')
        self.deadline=float(os.environ['HUD04_STANDING_TRAIN_DEADLINE']);self.actual_optimizer_minibatches=0
        self.cumulative_valid_by_expert=[0]*5
        self.last_complete_iteration=3686;self.at_stable_boundary=True
        expected={id(p) for module in [self.policy.student,self.policy.depth_backbone] for p in module.parameters()}
        actual={id(p) for group in self.optimizer.param_groups for p in group['params']}
        if expected!=actual or any(p.requires_grad for p in self.policy.teachers.parameters()):raise ValueError('Optimizer/freeze mismatch')
        teachers_before=cpu_state(self.policy.teachers)
        student_before=cpu_state(self.policy.student);depth_before=cpu_state(self.policy.depth_backbone)
        self._teacher_standing_preflight(plan)
        reason='max_updates'
        try:Distillation.learn(self,num_learning_iterations=num_learning_iterations)
        except SoftTrainingStop:reason='soft_deadline'
        require_equal(teachers_before,cpu_state(self.policy.teachers))
        if self.completed_added<1 or not self.at_stable_boundary:raise RuntimeError('No complete final update')
        if not all(self.cumulative_valid_by_expert):raise RuntimeError('Missing cumulative five-skill supervision')
        student_changed=any(not torch.equal(v,self.policy.student.state_dict()[k].cpu()) for k,v in student_before.items())
        depth_changed=any(not torch.equal(v,self.policy.depth_backbone.state_dict()[k].cpu()) for k,v in depth_before.items())
        if not student_changed or not depth_changed:raise RuntimeError('Student/depth update evidence missing')
        self.current_learning_iteration=self.last_complete_iteration
        self.save()
        report={'source_checkpoint_sha256':CHECKPOINT_SHA,'source_updates':3686,'completed_additional_updates':self.completed_added,
            'completed_updates':self.last_complete_iteration,'actual_optimizer_minibatches':self.actual_optimizer_minibatches,
            'stop_reason':reason,'teachers_unchanged':True,'skills_evaluated':False,'checkpoint':'student_standing_candidate.pt',
            'student_changed':student_changed,'depth_backbone_changed':depth_changed,'teacher_preflight_passed':True,
            'cumulative_valid_by_expert':self.cumulative_valid_by_expert,
            'process_exit_not_yet_known':True,'_wb_agent':plan['_wb_agent']}
        (Path(self.log_dir)/'standing_training_result.json').write_text(json.dumps(report,indent=2))

    @torch.no_grad()
    def _teacher_standing_preflight(self,plan):
        """One concurrent 5s check of all16 new TRAIN anchors, same simulator.

        Gate is engineering qualification for generating labels, not a heldout
        skill result. No student optimization or changed controller settings.
        """
        command=self.env.command_manager.get_state('motion_command');gate=plan['teacher_preflight']
        starts=command.standing_sampler.starts
        if len(starts)!=gate['all_anchors_required']:raise ValueError('Preflight must cover all16 train anchors')
        ids=torch.arange(self.env.num_envs,device=self.device)%len(starts)
        command._teacher_preflight_starts=starts[ids]
        report={'passed':False,'optimizer_minibatches':0,'requested_steps':gate['steps'],'completed_steps':0,
            'all_anchors_required':len(starts),'_wb_agent':plan['_wb_agent'],'heldout_evaluation':False}
        self.policy.eval()
        try:
            obs=self.env.reset_all();initial=self.env.simulator.robot_root_states[:,:2].clone()
            drift=torch.zeros(self.env.num_envs,device=self.device)
            height=torch.full_like(drift,float('inf'));tilt=torch.zeros_like(drift);speeds=[]
            done_any=torch.zeros(self.env.num_envs,device=self.device,dtype=torch.bool)
            for step in range(gate['steps']):
                if time.monotonic()>=self.deadline-30:raise SoftTrainingStop('Deadline during teacher qualification')
                _,teacher,_=self._extract_groups(obs);valid=routing_validity(teacher,self.policy.routing_column)
                if not valid.all() or not (teacher[:,self.policy.routing_column]==0).all():
                    raise RuntimeError('New standing anchor teacher route invalid')
                actions=self.policy.teacher_act(teacher).detach()
                obs,_,dones,_=self.env.step({'actions':actions})
                state=self.env.simulator.robot_root_states[:]
                if not torch.isfinite(state).all():raise FloatingPointError('Nonfinite teacher preflight state')
                drift=torch.maximum(drift,torch.linalg.vector_norm(state[:,:2]-initial,dim=1))
                height=torch.minimum(height,state[:,2])
                up=(1-2*(state[:,3]**2+state[:,4]**2)).clamp(-1,1)
                tilt=torch.maximum(tilt,torch.rad2deg(torch.acos(up)))
                if step>=gate['steps']-gate['control_hz']:speeds.append(torch.linalg.vector_norm(state[:,7:9],dim=1).clone())
                done_any|=dones.to(self.device).bool().flatten()
                report['completed_steps']=step+1
                if done_any.any():raise RuntimeError('Early reset in teacher-standing qualification')
            terminal_speed=torch.stack(speeds).mean(0)
            passed=(drift<=gate['max_xy_displacement_m'])&(height>=gate['min_root_height_m'])&(
                tilt<=gate['max_root_tilt_degrees'])&(terminal_speed<=gate['max_terminal_mean_xy_speed_m_s'])&~done_any
            report.update(passed=bool(passed.all()),anchor_indices=ids.tolist(),max_drift_m=drift.tolist(),
                min_root_height_m=height.tolist(),max_tilt_degrees=tilt.tolist(),
                terminal_mean_root_state_xy_speed_m_s=terminal_speed.tolist(),per_environment_passed=passed.tolist())
            if not report['passed']:raise RuntimeError('Teacher qualification failed; do not train student on this recipe')
        except Exception as error:
            report['failure_type']=type(error).__name__;raise
        finally:
            command._teacher_preflight_starts=None
            (Path(self.log_dir)/'standing_teacher_preflight.json').write_text(json.dumps(report,indent=2))

    # Distillation calls _training_step directly: mark partial update state so a
    # deadline in the middle of four minibatches cannot masquerade as saved update.
    def _train_mode(self):
        super()._train_mode()
        self.policy.teachers.eval()

# Native class intentionally has no self-start or scheduler integration.