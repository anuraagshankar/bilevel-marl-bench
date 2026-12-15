"""AlphaZero-style ResNet with a policy and a value head."""

import os
from pathlib import Path

import torch
from torch import nn

from utils import load_yaml

CHANNELS = 38
AGENT_0, AGENT_1, PLAY_AREA = 6, 7, 37  # Channels of x (observation_builder) read by the heads.
# Input size: the config's input_size if set, else 26 x 46, which fits every map (jumbo's size). The config is
# PACMAN_CONFIG if set (evaluate.py sets it to the checkpoint's run's), else mcts_config.yaml.
CONFIG_PATH = os.environ.get("PACMAN_CONFIG", Path(__file__).parent / "mcts_config.yaml")
HEIGHT, WIDTH = load_yaml(CONFIG_PATH)["game"].get("input_size") or (26, 46)
FILTERS, BLOCKS, ACTIONS, AGENTS = 64, 6, 5, 2


def conv_bn(c_in, c_out, k):
    return nn.Sequential(nn.Conv2d(c_in, c_out, k, padding=k // 2, bias=False), nn.BatchNorm2d(c_out))


class ResBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = conv_bn(FILTERS, FILTERS, 3)
        self.conv2 = conv_bn(FILTERS, FILTERS, 3)

    def forward(self, x):
        return torch.relu(x + self.conv2(torch.relu(self.conv1(x))))


def masked_mean(h, where):
    """h: (B, C, H, W). where: (B, H, W), 0 or 1. Mean of h over the cells where it is 1; over all cells if there
    are none (the role step's observation has no positions)."""
    where = torch.where(where.sum((1, 2), keepdim=True) > 0, where, torch.ones_like(where))[:, None]
    return (h * where).sum((2, 3)) / where.sum((2, 3))


class Net(nn.Module):
    """The heads read the features at the two agents' cells and their mean over the map, not the whole grid: they
    have no weights per cell, so what is learned on small maps carries over to larger ones."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv_bn(CHANNELS, FILTERS, 3), nn.ReLU())
        self.blocks = nn.Sequential(*[ResBlock() for _ in range(BLOCKS)])
        self.policy = nn.Sequential(nn.Linear(3 * FILTERS, 64), nn.ReLU(), nn.Linear(64, AGENTS * ACTIONS))
        self.value = nn.Sequential(nn.Linear(3 * FILTERS, 64), nn.ReLU(), nn.Linear(64, 1), nn.Tanh())

    def forward(self, x, mask):
        """x: (B, CHANNELS, HEIGHT, WIDTH). mask: (B, 2, 5), 1 for valid actions, per agent.
        Returns logits (B, 2, 5), one softmax per agent; value (B,)."""
        h = self.blocks(self.stem(x))
        h = torch.cat([masked_mean(h, x[:, c]) for c in (AGENT_0, AGENT_1, PLAY_AREA)], 1)
        logits = self.policy(h).view(-1, AGENTS, ACTIONS).masked_fill(mask == 0, float("-inf"))
        return logits, self.value(h).squeeze(-1)


if __name__ == "__main__":
    net = Net()
    logits, value = net(torch.randn(2, CHANNELS, HEIGHT, WIDTH), torch.ones(2, AGENTS, ACTIONS))
    print("parameters:", sum(p.numel() for p in net.parameters()))
    print("policy:", torch.softmax(logits, -1))
    print("value:", value)
