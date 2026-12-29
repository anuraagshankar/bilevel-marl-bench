"""Training and evaluation environments, with random maps of several sizes."""

import heapq
import random
from pathlib import Path

from bilevel_marl_bench import make
from bilevel_marl_bench._internal.pacman_ctf import layout
from bilevel_marl_bench.bilevel_env_wrapper import BilevelEnvWrapper
from bilevel_marl_bench.pacman_ctf import MAPS, MAX_SEED, _random_layout
from model import HEIGHT, WIDTH

# Inspired maps (inspired_layout): random mazes with parts of the preset maps in them.
PRESETS = [p.read_text().strip().split("\n") for p in sorted(Path(MAPS).glob("*.txt")) if p.stem != "test"]
MAX_PARTS = 2  # Parts per map: 1 to MAX_PARTS.
SPAWN_PART = 0.5  # How often the first part is a preset's red spawn area, which replaces the maze's.
SPAWN_MARGIN = 3  # A spawn area: the box around the red spawns, with 1 to SPAWN_MARGIN more cells on each side.
WALL_COST = 50  # Opening a wall in a part, against 1 elsewhere (connect): only if there is no other way.
MIRROR = str.maketrans("13", "24")  # A red spawn's cell, turned 180 degrees, is a blue spawn's.


def random_sizes():
    """Sizes (width, height) of "random" maps: those of the preset maps that fit the network input.
    The test map is left out: it has no food."""
    presets = [layout.get_layout(str(path)) for path in Path(MAPS).glob("*.txt")]
    return sorted({(p.width, p.height) for p in presets if p.total_food and p.width <= WIDTH and p.height <= HEIGHT})


RANDOM_SIZES = random_sizes()


def make_env(map_name, max_steps, random_max_size=None, random_sizes=None, preset_parts=0):
    """The wrapped env on a map, and the map's label for the logs. "random": a new maze, of a size drawn from
    RANDOM_SIZES with the global random module; its label has the size, e.g. random_20x8.
    random_max_size: (height, width), like the config's input_size: only the sizes up to it. None: all.
    random_sizes: if given, the (width, height) to draw from instead.
    preset_parts: the share of random maps that are inspired_layout's instead; labelled e.g. inspired_20x8."""
    label, settings = map_name, {}
    if map_name == "random":
        max_h, max_w = random_max_size or (HEIGHT, WIDTH)
        sizes = random_sizes or [(w, h) for w, h in RANDOM_SIZES if w <= max_w and h <= max_h]
        if not sizes:
            raise ValueError(f"no random map size fits random_max_size {random_max_size}: {RANDOM_SIZES}")
        w, h = random.choice(sizes)
        label, settings = f"random_{w}x{h}", {"map_size": (w, h)}
    env = make("pacman_ctf", map_name=map_name, end_reward_only=True, max_steps=max_steps, **settings)
    if map_name == "random" and random.random() < preset_parts:
        set_layout(env.unwrapped, inspired_layout(random.randint(1, MAX_SEED), (w, h)), "inspired")
        label = f"inspired_{w}x{h}"
    return BilevelEnvWrapper(env), label


def set_layout(game, layout, name):
    """Puts the env (unwrapped) on layout, for every reset: it makes a new maze at each reset only if its map_name is
    "random". name: its map_name from now on."""
    game.layout, game.map_name = layout, name
    game._set_zones()


def inspired_layout(seed, size):
    """A random maze of size (width, height) with parts of preset maps in it: 1 to MAX_PARTS rectangles of their red
    (left) halves, each also turned 180 degrees onto the blue half, as maps are symmetric. A part is as far from the
    nearest of the top and bottom walls, and of the left wall and the middle, as in its preset (move). Then walls are
    opened until every open cell can be reached (connect)."""
    rng = random.Random(seed)
    grid = [list(row) for row in _random_layout(rng.randint(1, MAX_SEED), size).layout_text]
    H, W = len(grid), len(grid[0])
    fixed = set()  # The parts' cells.
    for number in range(rng.randint(1, MAX_PARTS)):
        spawn = number == 0 and rng.random() < SPAWN_PART
        for _ in range(100):  # A part must fit, and not cover another part or a spawn.
            src = rng.choice(PRESETS)
            Hs, Ws = len(src), len(src[0])
            if spawn:
                cells = [(r, c) for r, row in enumerate(src) for c, ch in enumerate(row) if ch in "13"]
                m = rng.randint(1, SPAWN_MARGIN)
                r0, r1 = max(min(r for r, _ in cells) - m, 1), min(max(r for r, _ in cells) + m + 1, Hs - 1)
                c0, c1 = max(min(c for _, c in cells) - m, 1), min(max(c for _, c in cells) + m + 1, Ws // 2)
            else:  # Up to half the height and half the width of the map's half.
                h, w = rng.randint(3, max(3, (H - 2) // 2)), rng.randint(3, max(3, (W // 2 - 1) // 2))
                if h > Hs - 2 or w > Ws // 2 - 1:
                    continue
                r0, c0 = rng.randint(1, Hs - 1 - h), rng.randint(1, Ws // 2 - w)
                r1, c1 = r0 + h, c0 + w
            if r1 - r0 > H - 2 or c1 - c0 > W // 2 - 1:
                continue
            r, c = move(r0, r1 - r0, Hs - 1, H - 1), move(c0, c1 - c0, Ws // 2, W // 2)
            part = {(r + i, c + j) for i in range(r1 - r0) for j in range(c1 - c0)}
            if not part & fixed and (spawn or not any(grid[i][j] in "13" for i, j in part)):
                break
        else:
            continue
        if spawn:
            grid = [[" " if ch.isdigit() else ch for ch in row] for row in grid]
        for i, j in part:
            ch = src[r0 + i - r][c0 + j - c]
            ch = ch if not ch.isdigit() or spawn and ch in "13" else " "
            grid[i][j], grid[H - 1 - i][W - 1 - j] = ch, ch.translate(MIRROR)
        fixed |= part | {(H - 1 - i, W - 1 - j) for i, j in part}
    connect(grid, fixed)
    return layout.Layout(f"inspired{seed}", ["".join(row) for row in grid])


def move(start, length, end, new_end):
    """A part's first row or column, from a span of cells 1 to end - 1 (rows: end is the bottom wall; columns: the
    middle) to one ending at new_end: with as many cells between it and the nearer end of the span as before, clipped
    to fit."""
    if start - 1 > end - start - length:
        start += new_end - end
    return min(max(start, 1), new_end - length)


def neighbours(r, c):
    return (r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)


def connect(grid, fixed):
    """Opens walls, each with its cell turned 180 degrees, until every open cell can be reached from red's first spawn:
    along the cheapest paths, where a wall in fixed costs WALL_COST and any other 1. The outer walls stay."""
    H, W = len(grid), len(grid[0])
    while True:
        start = next((r, c) for r in range(H) for c in range(W) if grid[r][c] == "1")
        reached, todo = {start}, [start]
        while todo:
            for n in neighbours(*todo.pop()):
                if grid[n[0]][n[1]] != "%" and n not in reached:
                    reached.add(n)
                    todo.append(n)
        if all(ch == "%" or (r, c) in reached for r, row in enumerate(grid) for c, ch in enumerate(row)):
            return
        dist, prev, heap = dict.fromkeys(reached, 0), {}, [(0, cell) for cell in reached]
        while True:  # Dijkstra, to the nearest open cell not reached.
            d, cell = heapq.heappop(heap)
            if grid[cell[0]][cell[1]] != "%" and cell not in reached:
                break
            if d > dist[cell]:
                continue
            for n in neighbours(*cell):
                if 0 < n[0] < H - 1 and 0 < n[1] < W - 1:
                    nd = d + (0 if grid[n[0]][n[1]] != "%" else WALL_COST if n in fixed else 1)
                    if nd < dist.get(n, float("inf")):
                        dist[n], prev[n] = nd, cell
                        heapq.heappush(heap, (nd, n))
        while cell not in reached:
            r, c = cell
            if grid[r][c] == "%":
                grid[r][c] = grid[H - 1 - r][W - 1 - c] = " "
            cell = prev[cell]
