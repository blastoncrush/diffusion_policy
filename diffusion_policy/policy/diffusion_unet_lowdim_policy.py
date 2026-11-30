from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.policy.base_lowdim_policy import BaseLowdimPolicy
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy.model.diffusion.mask_generator import LowdimMaskGenerator

class DiffusionUnetLowdimPolicy(BaseLowdimPolicy):
    def __init__(self, 
            model: ConditionalUnet1D,
            noise_scheduler: DDPMScheduler,
            horizon, 
            obs_dim, 
            action_dim, 
            n_action_steps, 
            n_obs_steps,
            num_inference_steps=None,
            obs_as_local_cond=False,
            obs_as_global_cond=False,
            pred_action_steps_only=False,
            oa_step_convention=False,
            # parameters passed to step
            **kwargs):
        super().__init__()
        assert not (obs_as_local_cond and obs_as_global_cond)
        if pred_action_steps_only:
            assert obs_as_global_cond
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.mask_generator = LowdimMaskGenerator(
            action_dim=action_dim,
            obs_dim=0 if (obs_as_local_cond or obs_as_global_cond) else obs_dim,
            max_n_obs_steps=n_obs_steps,
            fix_obs_steps=True,
            action_visible=False
        )
        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.obs_as_local_cond = obs_as_local_cond
        self.obs_as_global_cond = obs_as_global_cond
        self.pred_action_steps_only = pred_action_steps_only
        self.oa_step_convention = oa_step_convention
        self.kwargs = kwargs

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps

        # ---- inference-time cost guidance (no retraining). Disabled by default. ----
        # guidance_cost: normalized action trajectory (B,T,Da) -> per-sample cost (B,)
        self.guidance_cost = None
        self.guidance_scale = 0.0
        # 'x0'      : eps <- eps + lambda*sqrt(1-abar_t) * grad_{x0} c(x0_hat), the gradient
        #             is taken w.r.t. the Tweedie estimate x0_hat with eps held fixed
        #             (i.e. d x0_hat / d x_t approximated by 1/sqrt(abar_t)).
        # 'dps'     : same update but the gradient is back-propagated through eps_theta
        #             (Diffusion Posterior Sampling, Chung et al. 2023):
        #             eps <- eps + lambda*sqrt(1-abar_t)*sqrt(abar_t) * grad_{x_t} c(x0_hat(x_t)).
        #             Identical to 'x0' if the Jacobian of eps_theta were zero.
        # 'backward': constant-size step on x0_hat (backward guidance, Bansal et al. 2023):
        #             x0' = x0_hat + lambda * (guidance_backward(x0_hat) - x0_hat), lambda in [0,1],
        #             then eps is recomputed so that the DDPM step uses x0'.
        self.guidance_mode = 'x0'
        self.guidance_backward = None
        # self-recurrence (Bansal et al. 2023): at every noise level, re-noise x_{t-1} -> x_t
        # and denoise again, R times (R=1: plain DDPM). A cheap stochastic/Langevin-like
        # sampler that lets the guidance act several times per level.
        self.recurrence = 1
        # optional post-hoc projection: callable mapping a normalized action
        # trajectory (B,T,Da) to a corrected one, applied after the last
        # denoising step (where the guidance step vanishes, see rapport.md).
        self.guidance_project = None
        # best-of-K: draw K samples per observation, keep the lowest-cost one.
        self.best_of_k = 1
        self._last_plan = None

    def _guide(self, eps, x_t, t, local_cond=None, global_cond=None):
        Da = self.action_dim
        abar = self.noise_scheduler.alphas_cumprod[t].to(x_t.device, x_t.dtype)
        lam = self.guidance_scale
        if self.guidance_mode == 'dps':
            with torch.enable_grad():
                xt = x_t.detach().requires_grad_(True)
                e = self.model(xt, t, local_cond=local_cond, global_cond=global_cond)
                x0 = (xt - (1 - abar).sqrt() * e) / abar.sqrt()
                grad, = torch.autograd.grad(self.guidance_cost(x0[..., :Da]).sum(), xt)
            return e.detach() + lam * (1 - abar).sqrt() * abar.sqrt() * grad
        x0 = (x_t - (1 - abar).sqrt() * eps) / abar.sqrt()
        if self.guidance_mode == 'backward':
            x0a = x0[..., :Da]
            x0a_new = x0a + lam * (self.guidance_backward(x0a.detach()) - x0a)
            eps_a = (x_t[..., :Da] - abar.sqrt() * x0a_new) / (1 - abar).sqrt()
            return torch.cat([eps_a, eps[..., Da:]], dim=-1)
        with torch.enable_grad():
            x0 = x0.detach().requires_grad_(True)
            grad, = torch.autograd.grad(self.guidance_cost(x0[..., :Da]).sum(), x0)
        return eps + lam * (1 - abar).sqrt() * grad

    # ========= inference  ============
    def conditional_sample(self, 
            condition_data, condition_mask,
            local_cond=None, global_cond=None,
            generator=None,
            # keyword arguments to scheduler.step
            **kwargs
            ):
        model = self.model
        scheduler = self.noise_scheduler

        trajectory = torch.randn(
            size=condition_data.shape, 
            dtype=condition_data.dtype,
            device=condition_data.device,
            generator=generator)
    
        # set step values
        scheduler.set_timesteps(self.num_inference_steps)
        guided = self.guidance_cost is not None and self.guidance_scale > 0

        for t in scheduler.timesteps:
            for r in range(self.recurrence):
                # 1. apply conditioning
                trajectory = torch.where(condition_mask, condition_data, trajectory)

                # 2. predict model output
                model_output = model(trajectory, t,
                    local_cond=local_cond, global_cond=global_cond)

                # 2b. cost guidance (see self.guidance_mode)
                if guided:
                    model_output = self._guide(model_output, trajectory, t,
                                               local_cond, global_cond)

                # 3. compute previous image: x_t -> x_t-1
                prev = scheduler.step(
                    model_output, t, trajectory, 
                    generator=generator,
                    **kwargs
                    ).prev_sample

                # 3b. self-recurrence: re-noise x_{t-1} -> x_t and denoise again
                if r < self.recurrence - 1:
                    a_t = scheduler.alphas[t].to(prev.device, prev.dtype)
                    noise = torch.randn(prev.shape, dtype=prev.dtype, device=prev.device,
                                        generator=generator)
                    trajectory = a_t.sqrt() * prev + (1 - a_t).sqrt() * noise
                else:
                    trajectory = prev
        
        # finally make sure conditioning is enforced
        trajectory = torch.where(condition_mask, condition_data, trajectory)

        # 4. optional projection of the actions onto the feasible set. The raw (unprojected)
        # plan is kept: how far the projection moves it measures the conflict between what
        # the policy wants and the constraint (exp. 14).
        self._last_raw = trajectory[..., :self.action_dim].detach()
        if self.guidance_project is not None:
            Da = self.action_dim
            proj = self.guidance_project(trajectory[..., :Da].detach())
            trajectory = torch.cat([proj, trajectory[..., Da:]], dim=-1)

        return trajectory

    @torch.no_grad()
    def plan_denoising_loss(self, timesteps=(10, 30, 60), seed=0):
        """Out-of-distribution proxy for the last plan returned by predict_action:
        the model's denoising loss on it (a variational bound on -log p, up to
        constants), averaged over a few fixed noise levels with fixed noise.
        Returns (B,). Higher = less likely under the learned distribution."""
        lp = self._last_plan
        x0 = lp['nsample']
        g = torch.Generator(device=x0.device).manual_seed(seed)
        out = []
        for t in timesteps:
            noise = torch.randn(x0.shape, generator=g, device=x0.device, dtype=x0.dtype)
            tt = torch.full((x0.shape[0],), t, device=x0.device, dtype=torch.long)
            xt = self.noise_scheduler.add_noise(x0, noise, tt)
            xt = torch.where(lp['cond_mask'], lp['cond_data'], xt)
            pred = self.model(xt, tt, local_cond=lp['local_cond'], global_cond=lp['global_cond'])
            out.append(((pred - noise) ** 2)[..., :self.action_dim].mean(dim=(1, 2)))
        return torch.stack(out).mean(0)


    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        obs_dict: must include "obs" key
        result: must include "action" key
        """

        assert 'obs' in obs_dict
        assert 'past_action' not in obs_dict # not implemented yet
        nobs = self.normalizer['obs'].normalize(obs_dict['obs'])
        B, _, Do = nobs.shape
        To = self.n_obs_steps
        assert Do == self.obs_dim
        T = self.horizon
        Da = self.action_dim

        # build input
        device = self.device
        dtype = self.dtype

        # handle different ways of passing observation
        local_cond = None
        global_cond = None
        if self.obs_as_local_cond:
            # condition through local feature
            # all zero except first To timesteps
            local_cond = torch.zeros(size=(B,T,Do), device=device, dtype=dtype)
            local_cond[:,:To] = nobs[:,:To]
            shape = (B, T, Da)
            cond_data = torch.zeros(size=shape, device=device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        elif self.obs_as_global_cond:
            # condition throught global feature
            global_cond = nobs[:,:To].reshape(nobs.shape[0], -1)
            shape = (B, T, Da)
            if self.pred_action_steps_only:
                shape = (B, self.n_action_steps, Da)
            cond_data = torch.zeros(size=shape, device=device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        else:
            # condition through impainting
            shape = (B, T, Da+Do)
            cond_data = torch.zeros(size=shape, device=device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
            cond_data[:,:To,Da:] = nobs[:,:To]
            cond_mask[:,:To,Da:] = True

        # run sampling (best-of-K: K samples per observation, keep min cost)
        K = self.best_of_k if self.guidance_cost is not None else 1
        rep = lambda x: None if x is None else x.repeat_interleave(K, dim=0)
        nsample = self.conditional_sample(
            rep(cond_data),
            rep(cond_mask),
            local_cond=rep(local_cond),
            global_cond=rep(global_cond),
            **self.kwargs)
        if K > 1:
            with torch.no_grad():
                cost = self.guidance_cost(nsample[..., :Da]).view(B, K)
            best = cost.argmin(dim=1)
            nsample = nsample.view(B, K, *nsample.shape[1:])[torch.arange(B, device=device), best]
        self._last_plan = dict(nsample=nsample, cond_data=cond_data, cond_mask=cond_mask,
                               local_cond=local_cond, global_cond=global_cond)

        # unnormalize prediction
        naction_pred = nsample[...,:Da]
        action_pred = self.normalizer['action'].unnormalize(naction_pred)

        # get action
        if self.pred_action_steps_only:
            action = action_pred
        else:
            start = To
            if self.oa_step_convention:
                start = To - 1
            end = start + self.n_action_steps
            action = action_pred[:,start:end]
        
        result = {
            'action': action,
            'action_pred': action_pred
        }
        if not (self.obs_as_local_cond or self.obs_as_global_cond):
            nobs_pred = nsample[...,Da:]
            obs_pred = self.normalizer['obs'].unnormalize(nobs_pred)
            action_obs_pred = obs_pred[:,start:end]
            result['action_obs_pred'] = action_obs_pred
            result['obs_pred'] = obs_pred
        return result

    # ========= training  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, batch):
        # normalize input
        assert 'valid_mask' not in batch
        nbatch = self.normalizer.normalize(batch)
        obs = nbatch['obs']
        action = nbatch['action']

        # handle different ways of passing observation
        local_cond = None
        global_cond = None
        trajectory = action
        if self.obs_as_local_cond:
            # zero out observations after n_obs_steps
            local_cond = obs
            local_cond[:,self.n_obs_steps:,:] = 0
        elif self.obs_as_global_cond:
            global_cond = obs[:,:self.n_obs_steps,:].reshape(
                obs.shape[0], -1)
            if self.pred_action_steps_only:
                To = self.n_obs_steps
                start = To
                if self.oa_step_convention:
                    start = To - 1
                end = start + self.n_action_steps
                trajectory = action[:,start:end]
        else:
            trajectory = torch.cat([action, obs], dim=-1)

        # generate impainting mask
        if self.pred_action_steps_only:
            condition_mask = torch.zeros_like(trajectory, dtype=torch.bool)
        else:
            condition_mask = self.mask_generator(trajectory.shape)

        # Sample noise that we'll add to the images
        noise = torch.randn(trajectory.shape, device=trajectory.device)
        bsz = trajectory.shape[0]
        # Sample a random timestep for each image
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, 
            (bsz,), device=trajectory.device
        ).long()
        # Add noise to the clean images according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_trajectory = self.noise_scheduler.add_noise(
            trajectory, noise, timesteps)
        
        # compute loss mask
        loss_mask = ~condition_mask

        # apply conditioning
        noisy_trajectory[condition_mask] = trajectory[condition_mask]
        
        # Predict the noise residual
        pred = self.model(noisy_trajectory, timesteps, 
            local_cond=local_cond, global_cond=global_cond)

        pred_type = self.noise_scheduler.config.prediction_type 
        if pred_type == 'epsilon':
            target = noise
        elif pred_type == 'sample':
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        loss = F.mse_loss(pred, target, reduction='none')
        loss = loss * loss_mask.type(loss.dtype)
        loss = reduce(loss, 'b ... -> b (...)', 'mean')
        loss = loss.mean()
        return loss
