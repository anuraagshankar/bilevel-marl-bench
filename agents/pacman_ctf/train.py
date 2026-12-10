"""Self-play training: worker processes run episodes in parallel; the main process stores the samples and fits
the network with the AlphaZero loss, and publishes the new weights for the workers' next episodes.
Parameters: mcts_config.yaml.

    python train.py                                         # Fresh run.
    python train.py --resume checkpoints/<run>/latest.pt    # Continue a run in its folder (the buffer starts empty).
"""

import argparse
import multiprocessing as mp
import os
import random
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
from utils import TrainLogger, load_checkpoint, load_yaml, prepare_run, save

# Parameters: see mcts_config.yaml.
HERE = Path(__file__).parent
CONFIG_PATH = Path(os.environ.get("MCTS_CONFIG", HERE / "mcts_config.yaml"))  # MCTS_CONFIG: another config file.
CONFIG = load_yaml(CONFIG_PATH)
GAME, SEARCH, TRAINING = CONFIG["game"], CONFIG["search"], CONFIG["training"]
DEVICE = TRAINING["device"] if TRAINING["device"] != "auto" else "mps" if torch.backends.mps.is_available() else "cpu"
CHECKPOINTS = HERE / CONFIG["checkpoints"]["dir"]  # Each run gets a dated folder in it.


def to_samples(experience):
    """One sample per agent per step: (x, mask, pi, z, is agent 0)."""
    return [(step["x"][a], step["mask"][a], step["pi"][a], step["z"][a], a.endswith("_0"))
            for step in experience for a in step["x"]]


def loss_fn(model, batch):
    """AlphaZero loss: (z - v)^2 - pi^T log p + c ||theta||^2. Value term only on agent 0's samples."""
    device = next(model.parameters()).device
    x, mask, pi, z, first = (torch.as_tensor(np.array(b), dtype=torch.float32, device=device) for b in zip(*batch))
    logits, v = model(x, mask)
    # Invalid actions: log p = -inf and pi = 0; set log p to 0 there to avoid 0 * -inf = NaN.
    log_p = torch.log_softmax(logits, -1).masked_fill(mask == 0, 0)
    policy = -(pi * log_p).sum(-1).mean()
    value = ((z - v) ** 2 * first).sum() / first.sum().clamp(min=1)
    l2 = TRAINING["c"] * sum((p ** 2).sum() for p in model.parameters())
    return value + policy + l2, value, policy


def load_frozen(path, device=DEVICE):
    """The network saved at path (relative to this folder), in eval mode on device; None if path is None."""
    if path is None:
        return None
    model = Net().to(device)
    model.load_state_dict(torch.load(HERE / path, map_location=device))
    return model.eval()


def load_pool(paths, device=DEVICE):
    """Frozen opponents: (name, network) per path. paths: one path, a list of paths (a pool), or None (none)."""
    paths = [paths] if isinstance(paths, str) else paths or []
    return [("/".join(Path(p).parts[-2:]), load_frozen(p, device)) for p in paths]  # Name: run folder / file.


def stop_reason(results, stop):
    """Why to stop early, or None. results: the trained team's results (z) of this run's episodes so far, in order.
    stop: the config's training.stop (window, win, after, floor), or None for no early stop."""
    if not stop or len(results) < stop["window"]:
        return None
    rate = sum(z > 0 for z in results[-stop["window"]:]) / stop["window"]
    if rate >= stop["win"]:
        return f"win rate {rate:.0%} over the last {stop['window']} episodes reached {stop['win']:.0%}"
    if len(results) >= stop["after"] and rate >= stop["floor"]:
        return f"{len(results)} episodes (>= {stop['after']}) with win rate {rate:.0%} >= {stop['floor']:.0%}"
    return None


def init_worker(lock, config, live):
    """Worker setup. The config is passed in: spawned workers re-import this module, which reads the config file,
    not the values the main process may have changed. live: the run's published weights."""
    global _model, _opponents, _version, _config, _live
    torch.set_num_threads(1)
    _config, _version, _live = config, None, live
    search = config["search"]
    # One worker at a time: concurrent MPS init can deadlock on the Metal shader cache's file lock.
    with lock:
        _model = Net().to(DEVICE)
        # Frozen: loaded once, never updated.
        _opponents = load_pool(search.get("opponent"), config["parallel"].get("opponent_device", DEVICE))
        env = BilevelEnvWrapper(make("pacman_ctf", map_name=config["game"]["maps"][0], end_reward_only=True,
                                     max_steps=8))
        # Warm-up: compiles the GPU kernels.
        run_episode(_model, env, 5, tuple(search["teams"]), search["gamma"], search["normalize_q"],
                    _opponents[0][1] if _opponents else None, search.get("opponent_search", False))


def play(_):
    """Worker: one self-play episode on a map from the config, with the latest published weights; the frozen
    opponent (if any) drawn uniformly from the pool."""
    global _version
    version = os.stat(_live).st_mtime_ns
    if version != _version:
        _model.load_state_dict(torch.load(_live, map_location=DEVICE))
        _version = version
    # New env per episode, one per process: the game's win threshold is a module-level global set on reset.
    game, search = _config["game"], _config["search"]
    map_name = random.choice(game["maps"])
    env = BilevelEnvWrapper(make("pacman_ctf", map_name=map_name, end_reward_only=True, max_steps=game["max_steps"]))
    name, opponent = random.choice(_opponents) if _opponents else (None, None)
    start = time.time()
    experience = run_episode(_model, env, search["simulations"], tuple(search["teams"]), search["gamma"],
                             search["normalize_q"], opponent, search.get("opponent_search", False))  # Eval mode.
    stats = episode_stats(experience, env) | {"map": map_name, "secs": round(time.time() - start, 1)}
    if name:
        stats["opponent"] = name
    return to_samples(experience), stats


def train(resume=None, hours=CONFIG["parallel"]["hours"]):
    """Worker processes run episodes; this process keeps the buffer, takes the gradient steps and publishes the
    new weights for the workers' next episodes. resume: a run's latest.pt checkpoint. hours: time budget.
    Output goes to the run's folder: a new one named by the date and time (with a copy of the config file), or
    the resumed run's."""
    ckpt = CONFIG["checkpoints"]
    run = prepare_run(CHECKPOINTS, CONFIG_PATH, CONFIG, resume)
    live = run / ckpt["live"]
    model = Net().to(DEVICE)
    opt = torch.optim.SGD(model.parameters(), lr=TRAINING["lr"], momentum=TRAINING["momentum"])
    first = load_checkpoint(resume, model, opt, DEVICE) if resume else 0
    if not resume:
        if TRAINING.get("init"):  # Starting weights; the optimizer starts fresh.
            model.load_state_dict(torch.load(HERE / TRAINING["init"], map_location=DEVICE))
        save(model.state_dict(), run / "episode_0.pt")  # Starting weights, a baseline for evaluation.
    save(model.state_dict(), live)
    buffer = deque(maxlen=TRAINING["buffer"])
    batch = TRAINING["batch"]
    # Output: train.log (readable) and train_log.jsonl (stats) in the run's folder.
    logger = TrainLogger(run)
    start, episode, recent, results = time.time(), first, [], []
    logger.message(f"config: {CONFIG}")
    ctx = mp.get_context("spawn")
    with ctx.Pool(CONFIG["parallel"]["workers"], init_worker, (ctx.Lock(), CONFIG, live)) as pool:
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
            save(model.state_dict(), live)
            stats |= {"episode": episode, "buffer": len(buffer), "hours": round((time.time() - start) / 3600, 3)}
            logger.episode(stats)
            recent.append(stats)
            results.append(stats["z"])
            if episode % ckpt["log_every"] == 0:
                logger.summary(recent)
                recent = []
            if episode % ckpt["save_every"] == 0:
                save(model.state_dict(), run / f"episode_{episode}.pt")
                save({"model": model.state_dict(), "opt": opt.state_dict(), "episode": episode},
                     run / "latest.pt")
            if time.time() - start > hours * 3600:
                logger.message(f"time budget of {hours} h reached after episode {episode}")
                break
            reason = stop_reason(results, TRAINING.get("stop"))
            if reason:
                logger.message(f"early stop after episode {episode}: {reason}")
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
