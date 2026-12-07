"""Self-play training: run episodes, store the samples, fit the network with the AlphaZero loss."""

import random
from collections import deque
from pathlib import Path

import numpy as np
import torch

from bilevel_marl_bench import make
from bilevel_marl_bench.bilevel_env_wrapper import BilevelEnvWrapper
from model import Net
from run_episode import run_episode

EPISODES = 1000
MAX_STEPS = 100  # Sample value for now (env default 1200).
NUM_SIMULATIONS = 100  # Sample value for now (notes: 800).
BUFFER, BATCH, TRAIN_STEPS = 5000, 64, 10  # Samples kept, minibatch size, gradient steps per episode.
LR, MOMENTUM, C = 0.01, 0.9, 1e-4
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CHECKPOINTS, SAVE_EVERY = Path(__file__).parent / "checkpoints", 100  # Gitignored.


def to_samples(experience):
    """One sample per agent per step: (x, mask, pi, z, is agent 0)."""
    return [(step["x"][a], step["mask"][a], step["pi"][a], step["z"][a], a.endswith("_0"))
            for step in experience for a in step["x"]]


def loss_fn(model, batch):
    """AlphaZero loss: (z - v)^2 - pi^T log p + c ||theta||^2. Value term only on agent 0's samples."""
    device = next(model.parameters()).device
    x, mask, pi, z, first = (torch.as_tensor(np.array(b), dtype=torch.float32, device=device) for b in zip(*batch))
    logits, v = model(x, mask)
    # Invalid actions: log p = -inf and pi = 0; set log p to 0 there to avoid 0 * -inf = NaN.
    log_p = torch.log_softmax(logits, -1).masked_fill(mask == 0, 0)
    policy = -(pi * log_p).sum(-1).mean()
    value = ((z - v) ** 2 * first).sum() / first.sum().clamp(min=1)
    l2 = C * sum((p ** 2).sum() for p in model.parameters())
    return value + policy + l2, value, policy


def save(model, name):
    CHECKPOINTS.mkdir(exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINTS / name)


def train():
    env = BilevelEnvWrapper(make("pacman_ctf", map_name="random", end_reward_only=True, max_steps=MAX_STEPS))
    model = Net().to(DEVICE)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
    buffer = deque(maxlen=BUFFER)
    for episode in range(EPISODES):
        # Self-play: run_episode sets eval mode.
        experience = run_episode(model, env, NUM_SIMULATIONS)
        buffer.extend(to_samples(experience))
        # Training: train mode, minibatches sampled from the buffer.
        model.train()
        for _ in range(min(TRAIN_STEPS, len(buffer) // BATCH)):
            loss, value, policy = loss_fn(model, random.sample(buffer, BATCH))
            opt.zero_grad()
            loss.backward()
            opt.step()
            # Last minibatch's losses.
            losses = f"loss {loss.item():.3f}, value {value.item():.3f}, policy {policy.item():.3f}"
        print(f"episode {episode}: z {experience[0]['z']['blue_0']:+d} (blue), steps {len(experience)}, "
              f"buffer {len(buffer)}, {losses if len(buffer) >= BATCH else 'not training yet'}")
        if (episode + 1) % SAVE_EVERY == 0:
            save(model, f"episode_{episode + 1}.pt")
    save(model, "final.pt")
    return model


if __name__ == "__main__":
    train()
