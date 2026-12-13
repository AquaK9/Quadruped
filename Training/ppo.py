






from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn


@dataclass
class Step:
    history: torch.Tensor         
    privileged: torch.Tensor      
    action: torch.Tensor          
    log_prob: torch.Tensor        
    value: torch.Tensor           
    reward: torch.Tensor          
    done: torch.Tensor            
    timeout: torch.Tensor         
    next_privileged: torch.Tensor 
    action_mean: torch.Tensor     
    action_sigma: torch.Tensor    


class Rollout:
    def __init__(self, num_envs, horizon, device):
        self.num_envs = num_envs
        self.horizon = horizon
        self.device = torch.device(device)
        self.steps = []
        self.advantages = None
        self.returns = None

    def add(self, step: Step):
        if len(self.steps) >= self.horizon:
            raise RuntimeError("Rollout already complete")
        for key, shape in (
            ("history", (self.num_envs, 270)),
            ("privileged", (self.num_envs, 238)),
            ("action", (self.num_envs, 12)),
            ("next_privileged", (self.num_envs, 238)),
            ("action_mean", (self.num_envs, 12)),
            ("action_sigma", (self.num_envs, 12)),
        ):
            got = getattr(step, key)
            if not isinstance(got, torch.Tensor) or tuple(got.shape) != shape or got.device != self.device:
                raise ValueError(f"{key} must be a tensor of shape {shape} on {self.device}")
        for key in ("log_prob", "value", "reward", "done", "timeout"):
            got = getattr(step, key)
            if not isinstance(got, torch.Tensor) or tuple(got.shape) != (self.num_envs,) or got.device != self.device:
                raise ValueError(f"{key} must be shape ({self.num_envs},) on {self.device}")
        
        
        
        self.steps.append(Step(**{name: getattr(step, name).detach().clone()
                                  for name in Step.__dataclass_fields__}))

    @torch.no_grad()
    def finish(self, critic, last_privileged, gamma, gae_lambda):
        if len(self.steps) != self.horizon:
            raise RuntimeError(f"Need {self.horizon} transitions, got {len(self.steps)}")
        self.data = {name: torch.stack([getattr(s, name) for s in self.steps], 0)
                     for name in Step.__dataclass_fields__}
        if torch.any(self.data["timeout"].bool() & ~self.data["done"].bool()):
            raise ValueError("timeout must imply done")
        if (not torch.isfinite(self.data["action_sigma"]).all() or
                not torch.all(self.data["action_sigma"] > 0)):
            raise ValueError("Stored action_sigma must be finite and positive")
        last_values = critic(last_privileged).flatten()
        adv = torch.zeros(self.num_envs, device=self.device)
        advantages = torch.zeros_like(self.data["reward"])
        rewards = self.data["reward"]
        dones = self.data["done"].bool()
        timeouts = self.data["timeout"].bool()
        terminal_values = critic(self.data["next_privileged"].reshape(-1, 238)).reshape(
            self.horizon, self.num_envs)
        for t in range(self.horizon - 1, -1, -1):
            next_value = last_values if t == self.horizon - 1 else self.data["value"][t+1]
            next_value = torch.where(timeouts[t], terminal_values[t], next_value)
            effective_nonterminal = (~dones[t] | timeouts[t]).float()
            delta = rewards[t] + gamma * next_value * effective_nonterminal - self.data["value"][t]
            
            adv = delta + gamma * gae_lambda * (~dones[t]).float() * adv
            advantages[t] = adv
        self.advantages = advantages
        self.returns = advantages + self.data["value"]

    def minibatches(self, epochs, count):
        





        if self.advantages is None:
            raise RuntimeError("Call finish first")
        if epochs < 1 or count < 1:
            raise ValueError("epochs and mini_batches must be positive")
        n = self.horizon * self.num_envs
        size = n // count
        if size < 1:
            raise ValueError("More minibatches than transitions")
        flat = {name: value.reshape(n, *value.shape[2:]) for name, value in self.data.items()}
        flat["advantage"] = self.advantages.reshape(n)
        flat["return"] = self.returns.reshape(n)
        flat["advantage"] = (flat["advantage"] - flat["advantage"].mean()) / (
            flat["advantage"].std() + 1e-8)
        permutation = torch.randperm(size * count, device=self.device)
        for _ in range(epochs):
            for i in range(count):
                ids = permutation[i * size: (i + 1) * size]
                yield {key: value[ids] for key, value in flat.items()}


class StateEstimationEncoderPPO:
    def __init__(self, model, cfg):
        self.model = model
        self.cfg = cfg
        self.device = next(model.parameters()).device
        
        
        ppo_params = list(model.actor.parameters()) + list(model.critic.parameters()) + [model.std]
        self.ppo_params = ppo_params
        self.optimizer = torch.optim.Adam(ppo_params, lr=cfg["learning_rate"], eps=cfg["adam_eps"],
            betas=(cfg["adam_beta1"],cfg["adam_beta2"]),weight_decay=cfg["adam_weight_decay"])
        self.estimator_optimizer = torch.optim.Adam(model.estimator.parameters(),
                                                     lr=cfg["estimator_learning_rate"], eps=cfg["estimator_adam_eps"],
            betas=(cfg["adam_beta1"],cfg["adam_beta2"]),weight_decay=cfg["adam_weight_decay"])
        self.lr = float(cfg["learning_rate"])
        self.num_updates = 0

    @torch.no_grad()
    def act(self, history, privileged):
        distribution = self.model.distribution(history)
        action = distribution.sample()
        log_prob = distribution.log_prob(action).sum(-1)
        value = self.model.evaluate(privileged)
        
        
        return (action, log_prob, value,
                distribution.mean.detach(), distribution.stddev.detach())

    def learn(self, roll: Rollout):
        loss_sums = {"policy": 0., "value": 0., "entropy": 0.,
                     "est_velocity": 0., "est_contrastive": 0., "kl": 0.}
        batches_seen = 0
        for batch in roll.minibatches(self.cfg["epochs"], self.cfg["mini_batches"]):
            history = batch["history"]
            priv = batch["privileged"]
            action = batch["action"]
            old_logp = batch["log_prob"].detach()
            adv = batch["advantage"]
            old_value = batch["value"].detach()
            ret = batch["return"].detach()

            
            distribution = self.model.distribution(history)
            logp = distribution.log_prob(action).sum(-1)
            entropy = distribution.entropy().sum(-1).mean()
            values = self.model.evaluate(priv)
            with torch.no_grad():
                new_mu, new_sigma = distribution.mean, distribution.stddev
                old_mu, old_sigma = batch["action_mean"], batch["action_sigma"]
                
                kl = (torch.log(new_sigma / old_sigma + 1.e-5)
                      + (old_sigma.square() + (old_mu - new_mu).square())
                      / (2.0 * new_sigma.square()) - 0.5).sum(-1).mean()
                kl_estimate = float(kl.item())
            if self.cfg.get("schedule", "adaptive") == "adaptive":
                desired = float(self.cfg["desired_kl"])
                if kl_estimate > 2 * desired:
                    self.lr = max(self.cfg["min_learning_rate"], self.lr / self.cfg["adaptive_lr_factor"])
                elif 0 < kl_estimate < desired / 2:
                    self.lr = min(self.cfg["max_learning_rate"], self.lr * self.cfg["adaptive_lr_factor"])
                
                for opt in (self.optimizer, self.estimator_optimizer):
                    for group in opt.param_groups:
                        group["lr"] = self.lr

            
            self.estimator_optimizer.zero_grad(set_to_none=True)
            velocity_loss, swap_loss = self.model.estimator.loss(
                history.detach(), batch["next_privileged"].detach())
            estimator_loss = (self.cfg["estimator_loss_scale"] * velocity_loss
                              + self.cfg["swapped_loss_scale"] * swap_loss)
            estimator_loss.backward()
            nn.utils.clip_grad_norm_(self.model.estimator.parameters(),
                                     self.cfg.get("estimator_gradient_clip", 10.0))
            self.estimator_optimizer.step()

            ratio = (logp - old_logp).exp()
            pg_loss = torch.maximum(-adv * ratio,
                                    -adv * ratio.clamp(1-self.cfg["clip_ratio"],
                                                       1+self.cfg["clip_ratio"])).mean()
            v_clip = old_value + (values - old_value).clamp(-self.cfg["clip_ratio"],
                                                            self.cfg["clip_ratio"])
            vf_loss = torch.maximum((values-ret).square(), (v_clip-ret).square()).mean()
            ppo_loss = (pg_loss + self.cfg["value_loss_coef"] * vf_loss
                        - self.cfg["entropy_coef"] * entropy)
            self.optimizer.zero_grad(set_to_none=True)
            ppo_loss.backward()
            nn.utils.clip_grad_norm_(self.ppo_params, self.cfg["gradient_clip"])
            self.optimizer.step()
            for name, value in (("policy", pg_loss), ("value", vf_loss),
                                ("entropy", entropy), ("est_velocity", velocity_loss),
                                ("est_contrastive", swap_loss)):
                loss_sums[name] += float(value.detach())
            loss_sums["kl"] += kl_estimate
            batches_seen += 1
        if batches_seen == 0:
            raise RuntimeError("No PPO minibatches")
        self.num_updates += 1
        return {**{key: value/batches_seen for key, value in loss_sums.items()},
                "learning_rate": self.lr,
                "batch/minibatch_size": (roll.horizon*roll.num_envs)//self.cfg["mini_batches"],
                "batch/updates_per_iteration": batches_seen}

    def state_dict(self):
        return {"optimizer": self.optimizer.state_dict(),
                "estimator_optimizer": self.estimator_optimizer.state_dict(),
                "lr": self.lr, "num_updates": self.num_updates}

    def load_state_dict(self, data):
        self.optimizer.load_state_dict(data["optimizer"])
        self.estimator_optimizer.load_state_dict(data["estimator_optimizer"])
        self.lr = float(data["lr"])
        self.num_updates = int(data["num_updates"])
        
        for opt in (self.optimizer, self.estimator_optimizer):
            for group in opt.param_groups:
                group["lr"] = self.lr
