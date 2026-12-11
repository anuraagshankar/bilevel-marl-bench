"""AlphaZero-style ResNet with a policy and a value head."""

import torch
from torch import nn

CHANNELS, HEIGHT, WIDTH = 43, 8, 20  # The open map's size (26, 46 fits every preset map).
FILTERS, BLOCKS, ACTIONS = 64, 6, 5


def conv_bn(c_in, c_out, k):
    return nn.Sequential(nn.Conv2d(c_in, c_out, k, padding=k // 2, bias=False), nn.BatchNorm2d(c_out))


class ResBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = conv_bn(FILTERS, FILTERS, 3)
        self.conv2 = conv_bn(FILTERS, FILTERS, 3)

    def forward(self, x):
        return torch.relu(x + self.conv2(torch.relu(self.conv1(x))))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv_bn(CHANNELS, FILTERS, 3), nn.ReLU())
        self.blocks = nn.Sequential(*[ResBlock() for _ in range(BLOCKS)])
        self.policy = nn.Sequential(conv_bn(FILTERS, 2, 1), nn.ReLU(), nn.Flatten(),
                                    nn.Linear(2 * HEIGHT * WIDTH, ACTIONS))
        self.value = nn.Sequential(conv_bn(FILTERS, 1, 1), nn.ReLU(), nn.Flatten(),
                                   nn.Linear(HEIGHT * WIDTH, 64), nn.ReLU(), nn.Linear(64, 1), nn.Tanh())

    def forward(self, x, mask):
        """x: (B, CHANNELS, HEIGHT, WIDTH). mask: (B, 5), 1 for valid actions. Returns logits (B, 5), value (B,)."""
        h = self.blocks(self.stem(x))
        logits = self.policy(h).masked_fill(mask == 0, float("-inf"))
        return logits, self.value(h).squeeze(-1)


if __name__ == "__main__":
    net = Net()
    logits, value = net(torch.randn(2, CHANNELS, HEIGHT, WIDTH), torch.ones(2, ACTIONS))
    print("parameters:", sum(p.numel() for p in net.parameters()))
    print("policy:", torch.softmax(logits, -1))
    print("value:", value)
