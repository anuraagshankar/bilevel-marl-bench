"""Evaluates a checkpoint against random legal moves, or with --opponent against a frozen network's policy alone
(sampled, no search): by default the checkpoint's policy alone; with --simulations, the search as in training.
Games run in parallel worker processes.

    python evaluate.py checkpoints/<run>/final.pt [--games 3] [--simulations 400] [--workers 24] [--opponent <ckpt>]

Settings (maps, max steps, teams, discount, Q rescaling) come from the last config the checkpoint's run used. Plays
every map, as each team that trained, --games times. Prints win/draw/loss and the mean score margin (the network's
side) and appends them to eval_log.jsonl in the checkpoint's folder.
"""

import argparse
import contextlib
import io
import json
import multiprocessing as mp
import random
import time
from pathlib import Path

import numpy as np
import torch

from bilevel_marl_bench import make
from bilevel_marl_bench.bilevel_env_wrapper import BilevelEnvWrapper
from bilevel_marl_bench.pacman_ctf import CHANNELS
from observation_builder import Team, build_initial_observation, build_observation
from run_episode import run_episode
from run_simulations import TEAMS, evaluate, opponent_actions, sample
from train import CONFIG_PATH, DEVICE, load_frozen
from utils import config_copies, file_logger, load_yaml


def play_policy(model, env, team, max_steps, opponent=None):
    """One game: the network's policy alone (sampled) plays team; the other team random legal moves, or the opponent
    network's policy alone."""
    obs, infos = env.reset()
    grid = env.unwrapped.observe("red_0")["grid"]
    total_food = max(grid[CHANNELS.index("my_food")].sum(), grid[CHANNELS.index("enemy_food")].sum())
    choosing, done = True, False
    while not done:
        masks = {a: infos[a]["action_mask"] for a in env.agents}
        x = {t: build_initial_observation(Team[t.upper()]) if choosing
             else build_observation(obs[f"{t}_0"], Team[t.upper()], total_food, max_steps) for t in TEAMS}
        P, _ = evaluate(model, x[team], masks[f"{team}_0"], masks[f"{team}_1"])
        actions = opponent_actions(opponent, x, masks, (team,))
        actions[f"{team}_0"] = a0 = sample(P[0])
        actions[f"{team}_1"] = sample(P[1 + a0])
        obs, _, terms, truncs, infos = env.step(actions)
        choosing = False
        done = any(terms.values()) or any(truncs.values())


def init_worker(lock, checkpoint, opponent):
    global _model, _opponent
    torch.set_num_threads(1)
    # One worker at a time: concurrent MPS init can deadlock on the Metal shader cache's file lock.
    with lock:
        _model = load_frozen(checkpoint)
        _opponent = load_frozen(opponent, "cpu")  # Small batches: faster on the CPU than the shared GPU.
        x = build_initial_observation(Team.BLUE)
        evaluate(_model, x, np.ones(5, np.int8), np.ones(5, np.int8))  # Warm-up: compiles the GPU kernels.


def play(task):
    """One game, the network as team against the opponent. Returns (map, score margin, network's side)."""
    map_name, team, simulations, config, seed = task
    random.seed(seed)
    np.random.seed(seed)
    game, search = config["game"], config["search"]
    env = BilevelEnvWrapper(make("pacman_ctf", map_name=map_name, end_reward_only=True, max_steps=game["max_steps"]))
    with contextlib.redirect_stdout(io.StringIO()):  # The game prints a line when it ends.
        if simulations:
            run_episode(_model, env, simulations, (team,), search["gamma"], search["normalize_q"], _opponent)
        else:
            play_policy(_model, env, team, game["max_steps"], _opponent)
    score = env.unwrapped.state.get_score()  # Positive: red ahead.
    return map_name, score if team == "red" else -score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--games", type=int, default=3, help="games per map and team")
    parser.add_argument("--simulations", type=int, default=0, help="0: network policy alone; else search")
    parser.add_argument("--workers", type=int, default=24, help="parallel games")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--opponent", help="frozen network checkpoint for the other team (default: random moves)")
    args = parser.parse_args()
    folder = Path(args.checkpoint).parent
    copies = config_copies(folder, CONFIG_PATH.stem)
    config = load_yaml(copies[-1] if copies else CONFIG_PATH)
    games = [(m, t) for m in config["game"]["maps"] for t in config["search"]["teams"] for _ in range(args.games)]
    tasks = [(m, t, args.simulations, config, args.seed * 100_000 + i) for i, (m, t) in enumerate(games)]
    start, per_map = time.time(), {}
    ctx = mp.get_context("spawn")
    opponent = str(Path(args.opponent).resolve()) if args.opponent else None
    checkpoint = str(Path(args.checkpoint).resolve())
    with ctx.Pool(min(args.workers, len(tasks)), init_worker, (ctx.Lock(), checkpoint, opponent)) as pool:
        for map_name, margin in pool.imap_unordered(play, tasks):
            per_map.setdefault(map_name, []).append(margin)
    # With end_reward_only, the result is the sign of the final score.
    margins = np.concatenate(list(per_map.values()))
    summary = {
        "checkpoint": Path(args.checkpoint).name, "games": len(margins), "simulations": args.simulations,
        "opponent": "/".join(Path(opponent).parts[-2:]) if opponent else "random",  # Run folder / checkpoint.
        "win": float((margins > 0).mean()), "draw": float((margins == 0).mean()), "loss": float((margins < 0).mean()),
        "margin": float(margins.mean()), "per_map_margin": {m: float(np.mean(v)) for m, v in per_map.items()},
        "secs": round(time.time() - start),
    }
    mode = f"search {args.simulations} simulations" if args.simulations else "network policy, no search"
    print(f"{summary['checkpoint']} ({mode}) vs {summary['opponent']}: win {summary['win']:.0%}, draw {summary['draw']:.0%}, "
          f"loss {summary['loss']:.0%}, mean margin {summary['margin']:+.2f} over {summary['games']} games "
          f"({summary['secs']}s)")
    print("  per map margin:", {m: round(v, 2) for m, v in summary["per_map_margin"].items()})
    file_logger("eval", folder / "eval_log.jsonl").info(json.dumps(summary))


if __name__ == "__main__":
    main()
