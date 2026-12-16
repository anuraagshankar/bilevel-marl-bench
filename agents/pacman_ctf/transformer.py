"""Transformer over the observation grid: one token per cell, the cell's channels as its features, plus five learned
tokens that read the grid and give the outputs: one per agent (its action logits), one per opponent (its predicted
next action's logits) and one for the value.
Pre-RMSNorm blocks, 2D rotary position encoding on the cells (relative, so any map size), and attention masked to the
play area: the padding outside the map is invisible, so the same network plays on every map size."""

import torch
import torch.nn.functional as F
from torch import nn

CHANNELS = 38
PLAY_AREA = 37  # Channel of x (observation_builder): 1 inside the map, 0 in padding.
DIM, HEADS, LAYERS, MLP = 128, 4, 6, 4 * 128
ACTIONS, AGENTS = 5, 2
OUTPUT_TOKENS = 2 * AGENTS + 1  # Agent 0, agent 1, opponent 0, opponent 1, value.
ROPE_BASE = 100.0  # Small: the grid is at most a few dozen cells per axis.


def rope_angles(height, width, head_dim, device):
    """Rotation angles, (OUTPUT_TOKENS + height * width, head_dim // 2): for a cell, the first half from its row and
    the second from its column; 0 (no rotation) for the output tokens, which have no position."""
    quarter = head_dim // 4
    freqs = ROPE_BASE ** (-torch.arange(quarter, device=device) / quarter)
    rows, cols = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device),
                                indexing="ij")
    cells = torch.cat([rows.reshape(-1, 1) * freqs, cols.reshape(-1, 1) * freqs], -1)
    return torch.cat([torch.zeros(OUTPUT_TOKENS, 2 * quarter, device=device), cells])


def rotate(x, cos, sin):
    """x: (B, heads, N, head_dim). Rotates pairs (x1[i], x2[i]) of its two halves by the token's angles."""
    x1, x2 = x.chunk(2, -1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(DIM, 3 * DIM, bias=False)
        self.out = nn.Linear(DIM, DIM, bias=False)

    def forward(self, h, cos, sin, attend):
        B, N, _ = h.shape
        q, k, v = self.qkv(h).view(B, N, 3, HEADS, DIM // HEADS).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=attend)
        return self.out(h.transpose(1, 2).reshape(B, N, DIM))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.RMSNorm(DIM), nn.RMSNorm(DIM)
        self.attn = Attention()
        self.mlp = nn.Sequential(nn.Linear(DIM, MLP), nn.GELU(), nn.Linear(MLP, DIM))

    def forward(self, h, cos, sin, attend):
        h = h + self.attn(self.norm1(h), cos, sin, attend)
        return h + self.mlp(self.norm2(h))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(CHANNELS, DIM)
        self.output_tokens = nn.Parameter(torch.randn(OUTPUT_TOKENS, DIM) * 0.02)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.norm = nn.RMSNorm(DIM)
        self.policy = nn.Linear(DIM, ACTIONS)  # Shared by the agent tokens.
        self.opponent = nn.Linear(DIM, ACTIONS)  # Shared by the opponent tokens.
        self.value = nn.Linear(DIM, 1)

    def forward(self, x, mask):
        """x: (B, CHANNELS, H, W), any H and W. mask: (B, 2, 5), 1 for valid actions, per agent.
        Returns logits (B, 4, 5), one softmax per row: agent 0, agent 1 (masked to valid actions), then opponent 0,
        opponent 1 (their predicted next actions; unmasked, as their valid actions are not always known);
        value (B,)."""
        B, _, H, W = x.shape
        cells = x.flatten(2).transpose(1, 2)  # (B, H * W, CHANNELS)
        h = torch.cat([self.output_tokens.expand(B, -1, -1), self.embed(cells)], 1)
        # Keys a token may attend to: the output tokens and the play area's cells.
        attend = torch.cat([torch.ones(B, OUTPUT_TOKENS, dtype=torch.bool, device=x.device),
                            cells[..., PLAY_AREA] > 0], 1)[:, None, None, :]
        angles = rope_angles(H, W, DIM // HEADS, x.device)
        cos, sin = angles.cos(), angles.sin()
        for block in self.blocks:
            h = block(h, cos, sin, attend)
        h = self.norm(h[:, :OUTPUT_TOKENS])
        logits = torch.cat([self.policy(h[:, :AGENTS]).masked_fill(mask == 0, float("-inf")),
                            self.opponent(h[:, AGENTS:2 * AGENTS])], 1)
        return logits, self.value(h[:, 2 * AGENTS]).squeeze(-1)


if __name__ == "__main__":
    net = Net()
    print("parameters:", sum(p.numel() for p in net.parameters()))
    logits, value = net(torch.randn(2, CHANNELS, 20, 32), torch.ones(2, AGENTS, ACTIONS))
    print("policy:", torch.softmax(logits, -1), "\nvalue:", value)
