"""The convolutional actor-critic that plays Mario.

Three convolutions (the classic Nature-DQN trunk) turn the 4x84x84 stack of
grayscale frames into 3136 features, a 512-unit dense layer summarises them,
and two heads read off the action distribution and the state value.

``forward_with_activations`` returns every intermediate feature map so the
dashboard can draw what each convolution is responding to.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _ortho(layer, gain=np.sqrt(2), bias=0.0):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.constant_(layer.bias, bias)
    return layer


class ActorCritic(nn.Module):
    """CNN policy + value network. Input is uint8 in [0, 255]."""

    def __init__(self, n_actions: int, in_channels: int = 4):
        super().__init__()
        self.n_actions = n_actions
        self.conv1 = _ortho(nn.Conv2d(in_channels, 32, 8, stride=4))   # -> 32x20x20
        self.conv2 = _ortho(nn.Conv2d(32, 64, 4, stride=2))            # -> 64x9x9
        self.conv3 = _ortho(nn.Conv2d(64, 64, 3, stride=1))            # -> 64x7x7
        self.fc = _ortho(nn.Linear(64 * 7 * 7, 512))
        self.pi = _ortho(nn.Linear(512, n_actions), gain=0.01)
        self.vf = _ortho(nn.Linear(512, 1), gain=1.0)

    # ------------------------------------------------------------------ core
    def trunk(self, x):
        x = x.float() / 255.0
        a1 = F.relu(self.conv1(x))
        a2 = F.relu(self.conv2(a1))
        a3 = F.relu(self.conv3(a2))
        h = F.relu(self.fc(a3.flatten(1)))
        return h, (a1, a2, a3)

    def forward(self, x):
        h, _ = self.trunk(x)
        return self.pi(h), self.vf(h).squeeze(-1)

    @torch.no_grad()
    def forward_with_activations(self, x):
        h, acts = self.trunk(x)
        logits = self.pi(h)
        return logits, self.vf(h).squeeze(-1), acts, h

    # ------------------------------------------------------------- rollout api
    @torch.no_grad()
    def act(self, x, deterministic=False):
        logits, value = self(x)
        dist = torch.distributions.Categorical(logits=logits)
        action = logits.argmax(-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value

    def evaluate(self, x, actions):
        logits, value = self(x)
        dist = torch.distributions.Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), value
