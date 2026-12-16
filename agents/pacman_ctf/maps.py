"""Training and evaluation environments, with random maps of several sizes."""

import random
from pathlib import Path

from bilevel_marl_bench import make
from bilevel_marl_bench._internal.pacman_ctf import layout
from bilevel_marl_bench.bilevel_env_wrapper import BilevelEnvWrapper
from bilevel_marl_bench.pacman_ctf import MAPS
from model import HEIGHT, WIDTH


def random_sizes():
    """Sizes (width, height) of "random" maps: those of the preset maps that fit the network input.
    The test map is left out: it has no food."""
    presets = [layout.get_layout(str(path)) for path in Path(MAPS).glob("*.txt")]
    return sorted({(p.width, p.height) for p in presets if p.total_food and p.width <= WIDTH and p.height <= HEIGHT})


RANDOM_SIZES = random_sizes()


def make_env(map_name, max_steps, random_max_size=None, random_sizes=None):
    """The wrapped env on a map, and the map's label for the logs. "random": a new maze, of a size drawn from
    RANDOM_SIZES with the global random module; its label has the size, e.g. random_20x8.
    random_max_size: (height, width), like the config's input_size: only the sizes up to it. None: all.
    random_sizes: if given, the (width, height) to draw from instead."""
    label, settings = map_name, {}
    if map_name == "random":
        max_h, max_w = random_max_size or (HEIGHT, WIDTH)
        sizes = random_sizes or [(w, h) for w, h in RANDOM_SIZES if w <= max_w and h <= max_h]
        if not sizes:
            raise ValueError(f"no random map size fits random_max_size {random_max_size}: {RANDOM_SIZES}")
        w, h = random.choice(sizes)
        label, settings = f"random_{w}x{h}", {"map_size": (w, h)}
    env = make("pacman_ctf", map_name=map_name, end_reward_only=True, max_steps=max_steps, **settings)
    return BilevelEnvWrapper(env), label
