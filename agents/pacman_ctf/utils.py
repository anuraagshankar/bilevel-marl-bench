"""Small helpers."""

import json
import logging
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml


class MinMaxScaler:
    """Smallest and largest Q seen in a team's tree, to rescale Q to [0, 1] in PUCT (MuZero's normalization:
    Q values on the scale of discounted, partly learned values are too close together to compete with U).
    Until it has seen two different values, normalize returns Q unchanged."""

    def __init__(self):
        self.lo, self.hi = np.inf, -np.inf

    def update(self, *qs):
        self.lo, self.hi = min(self.lo, *qs), max(self.hi, *qs)

    def normalize(self, q):
        return (q - self.lo) / (self.hi - self.lo) if self.hi > self.lo else q


def save(obj, path):
    """torch.save to path atomically, through a temporary file: a reader never sees a partly written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, model, opt, device):
    """Restores the model and optimizer from a checkpoint saved by train; returns its episode."""
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    return state["episode"]


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def file_logger(name, path, fmt="%(message)s"):
    """A logger that appends each message as a line to path, with no console output."""
    logger = logging.getLogger(f"{name}:{path}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)
    handler = logging.FileHandler(path)
    handler.setFormatter(logging.Formatter(fmt, "%Y-%m-%d %H:%M:%S"))
    logger.addHandler(handler)
    return logger


class TrainLogger:
    """Training output, appended to two files in folder: train.log, readable lines to follow a run (tail -f);
    train_log.jsonl, one JSON line of stats per episode, for analysis."""

    def __init__(self, folder):
        self.text = file_logger("text", Path(folder) / "train.log", "%(asctime)s  %(message)s")
        self.stats = file_logger("stats", Path(folder) / "train_log.jsonl")

    def message(self, text):
        self.text.info(text)

    def episode(self, stats):
        """One finished episode: its stats as a JSON line, and a readable line."""
        self.stats.info(json.dumps(stats))
        losses = (f"loss {stats['loss']:.3f}, value {stats['value']:.3f}, policy {stats['policy']:.3f}"
                  if "loss" in stats else "not training yet")
        self.text.info(f"episode {stats['episode']}: {stats['team']} learns vs {stats['opponent']}, "
                       f"map {stats['map']}, z {stats['z']:+d} (blue), "
                       f"steps {stats['steps']}, buffer {stats['buffer']}, {losses}, {stats['secs']}s, "
                       f"{stats['hours']:.2f}h")

    def summary(self, recent):
        """Averages over the stats of the recent episodes. Result and score: the learning team's view."""
        sign = np.array([1 if s["team"] == "blue" else -1 for s in recent])
        z = sign * np.array([s["z"] for s in recent])
        score = sign * np.array([s["score"] for s in recent])
        team = "/".join(sorted({s["team"] for s in recent}))
        mean = lambda k: np.mean([s[k] for s in recent if k in s])
        self.text.info(f"== episodes {recent[0]['episode']}-{recent[-1]['episode']}: {team} learns, win "
                       f"{np.mean(z > 0):.0%} draw {np.mean(z == 0):.0%} loss {np.mean(z < 0):.0%}, "
                       f"score {score.mean():+.1f}, "
                       f"steps {mean('steps'):.0f}, H(pi) {mean('H_pi'):.2f}, H(P) {mean('H_P'):.2f}, "
                       f"KL(pi|P) {mean('KL'):.3f}, "
                       f"|V| {mean('V_abs'):.2f}, V*z {mean('V_z'):+.2f}, value loss {mean('value'):.4f}, "
                       f"policy loss {mean('policy'):.3f}, {recent[-1]['hours']:.2f}h")


def config_copies(run, stem):
    """A run's config copies, in the order it used them: stem.yaml, then stem_resume_1.yaml, stem_resume_2.yaml..."""
    order = lambda p: int(p.stem.rsplit("_", 1)[1]) if "_resume_" in p.stem else 0
    return sorted(Path(run).glob(f"{stem}*.yaml"), key=order)


def prepare_run(base, config_path, config, resume=None):
    """Returns the run's folder. A new run gets one in base named by the date and time, with a copy of the config
    file. A resumed run (resume: a checkpoint in its folder) keeps its folder, and gets a numbered copy of the config
    file if config differs from the last config it used."""
    config_path = Path(config_path)
    if not resume:
        run = Path(base) / time.strftime("%Y-%m-%d-%H-%M-%S")
        run.mkdir(parents=True)
        shutil.copy(config_path, run / config_path.name)
        return run
    run = Path(resume).parent
    copies = config_copies(run, config_path.stem)
    if not copies:
        raise FileNotFoundError(f"no {config_path.stem}*.yaml in {run} to compare the config with")
    if config != load_yaml(copies[-1]):
        shutil.copy(config_path, run / f"{config_path.stem}_resume_{len(copies)}.yaml")
    return run
