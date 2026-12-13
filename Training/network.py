
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal


def mlp(dims):
    modules = []
    for i in range(len(dims)-1):
        modules.append(nn.Linear(dims[i], dims[i+1]))
        if i < len(dims)-2:
            modules.append(nn.ELU())
    return nn.Sequential(*modules)


@torch.no_grad()
def sinkhorn(scores, epsilon=.05, iterations=3):
    
    q = torch.exp((scores.float()/epsilon).clamp(max=60)).T
    q /= torch.sum(q).clamp_min(1e-12)
    K, B = q.shape
    for _ in range(iterations):
        q /= torch.sum(q, dim=1, keepdim=True).clamp_min(1e-12)
        q /= K
        q /= torch.sum(q, dim=0, keepdim=True).clamp_min(1e-12)
        q /= B
    q *= B
    return q.T


class StateEstimationEncoder(nn.Module):
    def __init__(self, prototype_count=32, config=None):
        super().__init__()
        from .config import load_config
        c = config or load_config(); m=c['model']; o=c['observation']
        self.settings = m
        self.encoder = mlp([o['one_step']*o['history_steps'], *m['estimator_encoder_hidden'], 3+m['latent_dim']])
        self.target = mlp([o['one_step'], *m['estimator_target_hidden'], m['latent_dim']])
        self.proto = nn.Embedding(prototype_count, m['latent_dim'])

    def forward(self, history):
        output = self.encoder(history)
        return output[:, :3], F.normalize(output[:, 3:], p=2, dim=-1)

    def loss(self, history, next_critic):
        if next_critic.shape[-1] != 238:
            raise ValueError("Critic targets require 238 privileged dims")
        
        
        vel_gt = next_critic[:, 45:48].detach()
        target_45 = next_critic[:, 3:48].detach()
        vel_pred, z = self.forward(history)
        zt = F.normalize(self.target(target_45), p=2, dim=-1)
        with torch.no_grad():
            self.proto.weight.data.copy_(F.normalize(self.proto.weight.data, p=2, dim=-1))
        s = z @ self.proto.weight.T
        t = zt @ self.proto.weight.T
        qs = sinkhorn(s, self.settings['sinkhorn_epsilon'], self.settings['sinkhorn_iterations']).detach()
        qt = sinkhorn(t, self.settings['sinkhorn_epsilon'], self.settings['sinkhorn_iterations']).detach()
        swapped = -0.5*((qs * F.log_softmax(t/self.settings['contrastive_temperature'], dim=-1)).mean()
                        + (qt * F.log_softmax(s/self.settings['contrastive_temperature'], dim=-1)).mean())
        vel_loss = F.mse_loss(vel_pred, vel_gt)
        return vel_loss, swapped


class StateEstimationEncoderActorCritic(nn.Module):
    def __init__(self, prototypes=32, config=None):
        super().__init__()
        from .config import load_config
        c=config or load_config(); m=c['model']; o=c['observation']
        if (o['one_step'],o['history_steps'],o['critic'],m['latent_dim']) != (45,6,238,16):
            raise ValueError('Original state estimation contract requires 45/6/238 and latent 16')
        if m['activation'] != 'elu': raise ValueError('Original state estimation uses ELU')
        self.estimator = StateEstimationEncoder(prototypes,c)
        self.actor = mlp([o['one_step']+3+m['latent_dim'], *m['actor_hidden'], 12])
        self.critic = mlp([o['critic'], *m['critic_hidden'], 1])
        self.std = nn.Parameter(torch.ones(12)*m['action_std_init'])

    def actor_mean(self, history):
        if history.shape[-1] != 270:
            raise ValueError(f"Expected 270 obs, received {history.shape[-1]}")
        
        with torch.no_grad():
            vel, z = self.estimator(history)
        return self.actor(torch.cat([history[:, :45], vel, z], dim=-1))

    def distribution(self, history):
        return Normal(self.actor_mean(history), self.std.clamp(min=1e-4).expand(history.shape[0], -1))

    @torch.no_grad()
    def act_inference(self, history):
        return self.actor_mean(history)

    def evaluate(self, critic_obs):
        return self.critic(critic_obs).squeeze(-1)
