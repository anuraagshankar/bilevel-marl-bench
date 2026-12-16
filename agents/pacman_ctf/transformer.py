"""Transformer over the map's open cells, one token each (what is on the cell), plus five tokens that hold everything
else and give the outputs: one per agent (its state; its action logits), one per opponent (its state; its predicted
next action's logits) and one for the game (score, time; the value). Each kind of token has its own linear
embedding; the five also have a learned vector each, which tells them apart.
Walls get no token: a missing cell is a wall. Pre-RMSNorm blocks and 2D rotary position encoding from each cell's row
and column (relative), so the same network plays on every map size."""

import torch
import torch.nn.functional as F
from torch import nn

CELL, AGENT, OPPONENT, GAME = 8, 9, 6, 2  # Inputs per kind of token: see team_input in train_ppo.py.
DIM, HEADS, LAYERS, MLP = 128, 4, 6, 4 * 128
ACTIONS, AGENTS = 5, 2
OUTPUT_TOKENS = 2 * AGENTS + 1  # Agent 0, agent 1, opponent 0, opponent 1, value.
ROPE_BASE = 100.0  # Small: the grid is at most a few dozen cells per axis.


def rope_angles(cells, head_dim):
    """Rotation angles, (B, OUTPUT_TOKENS + N, head_dim // 2), of cells (B, N, 2): for a cell, the first half from its
    row and the second from its column; 0 (no rotation) for the output tokens, which have no position."""
    quarter = head_dim // 4
    freqs = ROPE_BASE ** (-torch.arange(quarter, device=cells.device) / quarter)
    return F.pad((cells[..., None] * freqs).flatten(2), (0, 0, OUTPUT_TOKENS, 0))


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
        self.embed_cell, self.embed_agent = nn.Linear(CELL, DIM), nn.Linear(AGENT, DIM)
        self.embed_opponent, self.embed_game = nn.Linear(OPPONENT, DIM), nn.Linear(GAME, DIM)
        self.output_tokens = nn.Parameter(torch.randn(OUTPUT_TOKENS, DIM) * 0.02)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.norm = nn.RMSNorm(DIM)
        self.policy = nn.Linear(DIM, ACTIONS)  # Shared by the agent tokens.
        self.opponent = nn.Linear(DIM, ACTIONS)  # Shared by the opponent tokens.
        self.value = nn.Linear(DIM, 1)

    def forward(self, x, cells, units, mask):
        """x: (B, N, CELL), what is on each map's open cells. cells: (B, N, 2), their rows and columns; -1 for the
        filler of maps with fewer than N, which is invisible. units: (B, 5, AGENT), inputs of the output tokens, in
        their order; opponents and game use the first OPPONENT and GAME. mask: (B, 2, 5), 1 for valid actions.
        Returns logits (B, 4, 5), one softmax per row: agent 0, agent 1 (masked to valid actions), then opponent 0,
        opponent 1 (their predicted next actions; unmasked, as their valid actions are not always known);
        value (B,)."""
        units = torch.cat([self.embed_agent(units[:, :AGENTS]),
                           self.embed_opponent(units[:, AGENTS:2 * AGENTS, :OPPONENT]),
                           self.embed_game(units[:, 2 * AGENTS:, :GAME])], 1)
        h = torch.cat([units + self.output_tokens, self.embed_cell(x)], 1)
        # Keys a token may attend to: the output tokens and the cells, not the filler.
        attend = F.pad(cells[..., 0] >= 0, (OUTPUT_TOKENS, 0), value=True)[:, None, None, :]
        angles = rope_angles(cells, DIM // HEADS)[:, None]  # Same for every head.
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
    logits, value = net(torch.randn(2, 70, CELL), torch.randint(20, (2, 70, 2)),
                        torch.randn(2, OUTPUT_TOKENS, AGENT), torch.ones(2, AGENTS, ACTIONS))
    print("policy:", torch.softmax(logits, -1), "\nvalue:", value)
