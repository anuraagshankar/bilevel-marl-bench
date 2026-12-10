"""Cross-play: every blue checkpoint against every red checkpoint, both playing their network policy alone (sampled,
no search). Games run in parallel worker processes.

    python crossplay.py --blue <ckpt> [<ckpt> ...] --red <ckpt> [<ckpt> ...] [--games 80] [--out crossplay.json]

Maps and max steps come from the config (MCTS_CONFIG or mcts_config.yaml). Prints, per pair, blue's and red's win
rates (the rest are draws), and writes them to --out.
"""

import argparse
import contextlib
import io
import json
import multiprocessing as mp
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from bilevel_marl_bench import make
from bilevel_marl_bench.bilevel_env_wrapper import BilevelEnvWrapper
from evaluate import play_policy
from observation_builder import Team, build_initial_observation
from run_simulations import evaluate
from model import Net
from train import CONFIG, DEVICE, load_frozen


def init_worker(lock):
    global _models
    torch.set_num_threads(1)
    _models = {}
    # One worker at a time: concurrent MPS init can deadlock on the Metal shader cache's file lock.
    with lock:  # Warm-up: compiles the GPU kernels. The checkpoints load on first use.
        evaluate(Net().to(DEVICE).eval(), build_initial_observation(Team.BLUE), np.ones(5, np.int8),
                 np.ones(5, np.int8))


def model(path, device=DEVICE):
    """The network at path, loaded once per worker on device."""
    if (path, device) not in _models:
        _models[path, device] = load_frozen(path, device)
    return _models[path, device]


def play(task):
    """One game, blue checkpoint vs red checkpoint. Returns (blue, red, score margin from blue's view)."""
    blue, red, seed = task
    random.seed(seed)
    np.random.seed(seed)
    game = CONFIG["game"]
    env = BilevelEnvWrapper(make("pacman_ctf", map_name=random.choice(game["maps"]), end_reward_only=True,
                                 max_steps=game["max_steps"]))
    with contextlib.redirect_stdout(io.StringIO()):  # The game prints a line when it ends.
        # Red on the CPU, as evaluate.py's opponent: its small batches beat waiting for the shared GPU.
        play_policy(model(blue), env, "blue", game["max_steps"], model(red, "cpu"))
    return blue, red, -env.unwrapped.state.get_score()  # The score is positive when red is ahead.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blue", nargs="+", required=True, help="checkpoints playing blue")
    parser.add_argument("--red", nargs="+", required=True, help="checkpoints playing red")
    parser.add_argument("--games", type=int, default=80, help="games per pair")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="JSON file for the results")
    args = parser.parse_args()
    blues = [str(Path(p).resolve()) for p in args.blue]
    reds = [str(Path(p).resolve()) for p in args.red]
    tasks = [(b, r, args.seed * 1_000_000 + i) for i, (b, r, _) in
             enumerate((b, r, g) for g in range(args.games) for b in blues for r in reds)]
    start, margins = time.time(), {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, init_worker, (ctx.Lock(),)) as pool:
        for b, r, margin in pool.imap_unordered(play, tasks, chunksize=4):
            margins.setdefault((b, r), []).append(margin)
    root = os.path.commonpath([os.path.dirname(p) for p in blues + reds])
    label = lambda path: os.path.relpath(path, root)  # Short names: from the checkpoints' common folder.
    results = []
    for b in blues:
        for r in reds:
            m = np.array(margins[b, r])
            results.append({"blue": label(b), "red": label(r), "games": len(m), "blue_win": float((m > 0).mean()),
                            "red_win": float((m < 0).mean()), "draw": float((m == 0).mean()),
                            "margin": float(m.mean())})
    width, col = max(len(label(b)) for b in blues), max(len(label(r)) for r in reds) + 2
    lines = [f"cross-play, network policy alone, {args.games} games per pair ({round(time.time() - start)}s); "
             f"cells: blue win % / red win % (rest draws); rows blue, columns red",
             " " * width + "".join(f"{label(r):>{col}}" for r in reds)]
    for b in blues:
        cells = [next(x for x in results if x["blue"] == label(b) and x["red"] == label(r)) for r in reds]
        cells = [f"{c['blue_win']:.0%} / {c['red_win']:.0%}" for c in cells]
        lines.append(f"{label(b):>{width}}" + "".join(f"{c:>{col}}" for c in cells))
    print("\n".join(lines))
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
