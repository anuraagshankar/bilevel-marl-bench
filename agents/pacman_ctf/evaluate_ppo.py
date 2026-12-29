"""Evaluates a train_ppo.py checkpoint on new random maps of each size, with the network's policy (sampled, no search).
Against another checkpoint: is it getting better? Against itself (no --opponent): how often does a game have a winner,
to decide when to train on bigger maps?

    python evaluate_ppo.py checkpoints/<run>/update_500.pt --opponent checkpoints/<run>/update_100.pt
    python evaluate_ppo.py checkpoints/<run>/update_500.pt --sizes 20x15 32x10 --maps random inspired

Each map is played twice, once as each team. The same --seed gives the same maps. Prints win/draw/loss per map kind
(random: the contest's generator; inspired: maps.inspired_layout) and size, from the checkpoint's side, and appends them
to eval_log.jsonl in its folder.
"""

import argparse
import json
import multiprocessing as mp
import random
from pathlib import Path

import numpy as np
import torch

from train_ppo import CONFIG, TEAMS, play_episode  # First: it sets the config that maps reads.
from bilevel_marl_bench import make
from bilevel_marl_bench.bilevel_env_wrapper import BilevelEnvWrapper
from maps import RANDOM_SIZES, inspired_layout, set_layout
from transformer import Net
from utils import file_logger


def load(path):
    state = torch.load(path, map_location="cpu")
    net = Net()
    net.load_state_dict(state.get("model", state))  # latest.pt also has the optimizer.
    return net


def init_worker(checkpoint, opponent):
    global _model, _opponent
    torch.set_num_threads(1)
    _model = load(checkpoint)
    _opponent = load(opponent) if opponent else _model


def play(task):
    """One game, the checkpoint as team. Returns the map kind and size and the result: 1 win, 0 draw, -1 loss."""
    kind, size, team, seed = task
    random.seed(seed)
    torch.manual_seed(seed)
    game = make("pacman_ctf", map_name="random", end_reward_only=True, map_size=size,
                max_steps=CONFIG["game"]["max_steps"])
    if kind == "inspired":
        set_layout(game.unwrapped, inspired_layout(seed, size), kind)
    env = BilevelEnvWrapper(game)
    return (kind, size), sum(s["reward"] for s in play_episode(_model, _opponent, env, team)[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--opponent", help="another checkpoint; default: the checkpoint itself")
    parser.add_argument("--sizes", nargs="+", default=[f"{w}x{h}" for w, h in RANDOM_SIZES], help="width x height")
    parser.add_argument("--maps", nargs="+", default=["random"], choices=["random", "inspired"], help="map kinds")
    parser.add_argument("--games", type=int, default=100, help="per map kind and size; half as each team")
    parser.add_argument("--workers", type=int, default=CONFIG["parallel"]["workers"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    sizes = [tuple(map(int, s.split("x"))) for s in args.sizes]
    tasks = [(kind, size, TEAMS[i % 2], args.seed * 100_000 + i // 2) for kind in args.maps for size in sizes
             for i in range(args.games)]
    results = {(kind, size): [] for kind in args.maps for size in sizes}
    print(f"{args.checkpoint} vs {args.opponent or 'itself'}, {args.games} games per map kind and size")
    with mp.get_context("spawn").Pool(args.workers, init_worker, (args.checkpoint, args.opponent)) as pool:
        for key, result in pool.imap_unordered(play, tasks):
            results[key].append(result)
    log = file_logger("eval", Path(args.checkpoint).parent / "eval_log.jsonl")
    for (kind, (w, h)), r in results.items():
        r = np.array(r)
        stats = {"win": float((r > 0).mean()), "draw": float((r == 0).mean()), "loss": float((r < 0).mean())}
        print(f"{kind} {w}x{h}: " + (f"win {stats['win']:.0%}, draw {stats['draw']:.0%}, loss {stats['loss']:.0%}"
                                     if args.opponent else f"games with a winner {1 - stats['draw']:.0%}"))
        log.info(json.dumps({"checkpoint": Path(args.checkpoint).name, "opponent": args.opponent, "map": kind,
                             "size": f"{w}x{h}", "games": len(r), "seed": args.seed, **stats}))


if __name__ == "__main__":
    main()
