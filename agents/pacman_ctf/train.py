"""Alternating training: worker processes run episodes in parallel; the main process stores the samples and fits
the network with the AlphaZero loss, and publishes the new weights for the workers' next episodes.
mode alternating, in phases: one team learns (first_team first) while frozen checkpoints of the network play the other;
then they swap. mode mixed: blue learns in even tasks, red in odd ones, each against frozen checkpoints.
Parameters: mcts_config.yaml.

    python train.py                                         # Fresh run.
    python train.py --resume checkpoints/<run>/latest.pt    # Continue a run in its folder (the buffer starts empty).
"""

import argparse
import multiprocessing as mp
import os
import random
import shutil
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from bilevel_marl_bench import make
from bilevel_marl_bench.bilevel_env_wrapper import BilevelEnvWrapper
from metrics import episode_stats
from model import Net
from run_episode import run_episode
from run_simulations import TEAMS
from utils import TrainLogger, load_checkpoint, load_yaml, prepare_run, save

# Parameters: see mcts_config.yaml.
CONFIG_PATH = Path(__file__).parent / "mcts_config.yaml"
CONFIG = load_yaml(CONFIG_PATH)
GAME, SEARCH, TRAINING = CONFIG["game"], CONFIG["search"], CONFIG["training"]
DEVICE = TRAINING["device"] if TRAINING["device"] != "auto" else "mps" if torch.backends.mps.is_available() else "cpu"
CHECKPOINTS = Path(__file__).parent / CONFIG["checkpoints"]["dir"]  # Each run gets a dated folder in it.


def to_samples(experience):
    """One sample per team per step: (x, masks (2, 5), pis (2, 5), z); x is keyed by the team's agent 0."""
    samples = []
    for step in experience:
        for a0 in step["x"]:
            a1 = a0[:-1] + "1"
            samples.append((step["x"][a0], np.stack([step["mask"][a0], step["mask"][a1]]),
                            np.stack([step["pi"][a0], step["pi"][a1]]), step["z"][a0]))
    return samples


def loss_fn(model, batch):
    """AlphaZero loss: (z - v)^2 - pi^T log p + c ||theta||^2; the policy term sums the two agents' terms."""
    device = next(model.parameters()).device
    x, mask, pi, z = (torch.as_tensor(np.array(b), dtype=torch.float32, device=device) for b in zip(*batch))
    logits, v = model(x, mask)
    # Invalid actions: log p = -inf and pi = 0; set log p to 0 there to avoid 0 * -inf = NaN.
    log_p = torch.log_softmax(logits, -1).masked_fill(mask == 0, 0)
    policy = -(pi * log_p).sum((-2, -1)).mean()
    value = ((z - v) ** 2).mean()
    l2 = TRAINING["c"] * sum((p ** 2).sum() for p in model.parameters())
    return value + policy + l2, value, policy


def init_worker(lock, config, live):
    """Worker setup. The config is passed in: spawned workers re-import this module, which reads the config file,
    not the values the main process may have changed. live: the run's published weights (publish)."""
    global _model, _opponent, _opponent_path, _version, _config, _live
    torch.set_num_threads(1)
    _config, _version, _live, _opponent_path = config, None, live, None
    search = config["search"]
    # One worker at a time: concurrent MPS init can deadlock on the Metal shader cache's file lock.
    with lock:
        _model, _opponent = Net().to(DEVICE), Net().to(DEVICE)
        env = BilevelEnvWrapper(make("pacman_ctf", map_name=config["game"]["maps"][0], end_reward_only=True,
                                     max_steps=8))
        # Warm-up: compiles the GPU kernels.
        run_episode(_model, env, 5, ("blue",), search["gamma"], search["normalize_q"], _opponent,
                    search["opponent_search"])


def play(task):
    """Worker: one episode on a map from the config, with the latest published weights as the learning team and
    a random one of its opponents as the other. task: the task's index; in mixed mode, blue learns if even, red if odd."""
    global _version, _team, _opponents, _opponent_path
    version = os.stat(_live).st_mtime_ns
    if version != _version:
        live = torch.load(_live, map_location=DEVICE)
        _model.load_state_dict(live["model"])
        _team, _opponents, _version = live["team"], live["opponents"], version
    team = _team or TEAMS[task % 2]  # Mixed mode publishes no team.
    opponent_path = random.choice(_opponents)
    if opponent_path != _opponent_path:
        _opponent.load_state_dict(torch.load(opponent_path, map_location=DEVICE))
        _opponent_path = opponent_path
    # New env per episode, one per process: the game's win threshold is a module-level global set on reset.
    game, search = _config["game"], _config["search"]
    map_name = random.choice(game["maps"])
    env = BilevelEnvWrapper(make("pacman_ctf", map_name=map_name, end_reward_only=True, max_steps=game["max_steps"]))
    start = time.time()
    experience = run_episode(_model, env, search["simulations"], (team,), search["gamma"], search["normalize_q"],
                             _opponent, search["opponent_search"])  # Sets eval mode.
    stats = episode_stats(experience, env) | {"team": team, "opponent": Path(opponent_path).stem, "map": map_name,
                                              "secs": round(time.time() - start, 1)}
    return to_samples(experience), stats


def publish(model, run, episode, origin=0):
    """Writes the weights the workers read (live) with the phase's learning team and its opponents. Phase k (from
    episode origin + k * phase): first_team learns if k is even, the other team if odd; the opponents are the last
    pool_checkpoints of the run's checkpoints (episode_N.pt, either team's) saved up to the phase's start.
    Mixed mode: no team (the workers pick it); the opponents are the last pool_checkpoints saved so far."""
    if TRAINING["mode"] == "mixed":
        team, last = None, episode
    else:
        k = (episode - origin) // TRAINING["phase"]
        team = TRAINING["first_team"] if k % 2 == 0 else next(t for t in TEAMS if t != TRAINING["first_team"])
        last = origin + k * TRAINING["phase"]
    saved = sorted(int(f.stem.split("_")[1]) for f in run.glob("episode_*.pt"))
    opponents = [str(run / f"episode_{e}.pt") for e in saved if e <= last]
    save({"model": model.state_dict(), "team": team, "opponents": opponents[-TRAINING["pool_checkpoints"]:]},
         run / CONFIG["checkpoints"]["live"])


def train(resume=None, hours=CONFIG["parallel"]["hours"]):
    """Worker processes run episodes; this process keeps the buffer, takes the gradient steps and publishes the
    new weights for the workers' next episodes. resume: a run's latest.pt checkpoint. hours: time budget.
    Output goes to the run's folder: a new one named by the date and time (with a copy of the config file), or
    the resumed run's."""
    ckpt = CONFIG["checkpoints"]
    assert TRAINING["phase"] % ckpt["save_every"] == 0, "each phase must end with a checkpoint"
    run = prepare_run(CHECKPOINTS, CONFIG_PATH, CONFIG, resume)
    model = Net().to(DEVICE)
    opt = torch.optim.SGD(model.parameters(), lr=TRAINING["lr"], momentum=TRAINING["momentum"])
    # init: start from another run's latest.pt, with its checkpoints up to it as opponents; episodes continue
    # its numbering, and phases count from it.
    init = TRAINING["init"] and Path(__file__).parent / TRAINING["init"]
    origin = torch.load(init, map_location="cpu")["episode"] if init else 0
    assert origin % ckpt["save_every"] == 0, "init must be a checkpoint episode"
    if resume:
        first = load_checkpoint(resume, model, opt, DEVICE)
    elif init:
        first = load_checkpoint(init, model, opt, DEVICE)
        for e in range(0, origin + 1, ckpt["save_every"]):
            shutil.copy(init.parent / f"episode_{e}.pt", run / f"episode_{e}.pt")
    else:
        first = 0
        save(model.state_dict(), run / "episode_0.pt")  # Untrained: baseline for evaluation, phase 0's opponent.
    publish(model, run, first, origin)
    buffer = deque(maxlen=TRAINING["buffer"])
    batch = TRAINING["batch"]
    # Output: train.log (readable) and train_log.jsonl (stats) in the run's folder.
    logger = TrainLogger(run)
    start, episode, recent = time.time(), first, []
    logger.message(f"config: {CONFIG}")
    ctx = mp.get_context("spawn")
    with ctx.Pool(CONFIG["parallel"]["workers"], init_worker, (ctx.Lock(), CONFIG, run / ckpt["live"])) as pool:
        # Episodes are numbered in the order they finish.
        episodes = pool.imap_unordered(play, range(first, TRAINING["episodes"]))
        for episode, (samples, stats) in enumerate(episodes, first + 1):
            buffer.extend(samples)
            # Training: train mode, minibatches sampled from the buffer.
            model.train()
            for _ in range(min(TRAINING["train_steps"], len(buffer) // batch)):
                loss, value, policy = loss_fn(model, random.sample(buffer, batch))
                opt.zero_grad()
                loss.backward()
                opt.step()
                # Last minibatch's losses.
                stats |= {"loss": loss.item(), "value": value.item(), "policy": policy.item()}
            # Checkpoint before publish: a new phase's opponents include it.
            if episode % ckpt["save_every"] == 0:
                save(model.state_dict(), run / f"episode_{episode}.pt")
                save({"model": model.state_dict(), "opt": opt.state_dict(), "episode": episode},
                     run / "latest.pt")
            publish(model, run, episode, origin)
            stats |= {"episode": episode, "buffer": len(buffer), "hours": round((time.time() - start) / 3600, 3)}
            logger.episode(stats)
            recent.append(stats)
            if episode % ckpt["log_every"] == 0:
                logger.summary(recent)
                recent = []
            if time.time() - start > hours * 3600:
                logger.message(f"time budget of {hours} h reached after episode {episode}")
                break
    save(model.state_dict(), run / "final.pt")
    save({"model": model.state_dict(), "opt": opt.state_dict(), "episode": episode}, run / "latest.pt")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", help="checkpoint saved as latest.pt (model, optimizer, episode)")
    parser.add_argument("--hours", type=float, default=CONFIG["parallel"]["hours"], help="time budget")
    args = parser.parse_args()
    train(args.resume, args.hours)
