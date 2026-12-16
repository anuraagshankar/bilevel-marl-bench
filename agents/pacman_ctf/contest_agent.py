"""The trained network as a team for the original Pacman contest: both agents play its policy, without search.
Loaded by the contest (or benchmark.py) through create_team, like the contest's my_team.py."""

import os
from pathlib import Path

import numpy as np
import torch
from contest.capture_agents import CaptureAgent

from bilevel_marl_bench.pacman_ctf import ACTIONS, ROLES, PacmanCTF
from utils import config_copies, load_yaml


def create_team(first_index, second_index, is_red, checkpoint, num_training=0):
    """checkpoint: an episode_N.pt in its run's folder, relative to this file's folder."""
    team = Team(Path(__file__).parent / checkpoint, "red" if is_red else "blue")
    return [NetworkAgent(first_index, team, 0), NetworkAgent(second_index, team, 1)]


class Team:
    """What the two agents share: the network, their roles and the observation code of the training env."""

    def __init__(self, checkpoint, color):
        config = config_copies(checkpoint.parent, "mcts_config")[-1]
        os.environ["PACMAN_CONFIG"] = str(config)  # The network's input size: read when model is imported.
        from model import Net

        torch.set_num_threads(1)
        self.net = Net()
        self.net.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        self.net.eval()
        self.color, self.max_steps = color, load_yaml(config)["game"]["max_steps"]

    def start(self, state):
        """Picks the roles, as at the first step of a training game."""
        from observation_builder import Team as Color, build_initial_observation

        self.total_food = max(state.get_red_food().count(), state.get_blue_food().count())
        any_role = np.ones(len(ROLES), dtype=np.int8)
        roles = self.sample(build_initial_observation(Color[self.color.upper()]), any_role, any_role)
        self.env = PacmanCTF()
        self.env.layout = state.data.layout
        self.env.set_roles({a: None for a in self.env.possible_agents}
                           | {f"{self.color}_{i}": ROLES[r] for i, r in enumerate(roles)})

    def actions(self, state):
        """A move for each of the two agents. state: the contest's observation, without the enemies out of sight."""
        from observation_builder import Team as Color, build_observation

        state.make_observation = lambda index: state  # Already an observation: the env must not make another.
        self.env.state = state
        obs = self.env.observe(f"{self.color}_0")
        x = build_observation(obs, Color[self.color.upper()], self.total_food, self.max_steps)
        return [ACTIONS[a] for a in self.sample(x, *(self.env._mask(f"{self.color}_{i}") for i in range(2)))]

    def sample(self, x, *masks):
        from run_simulations import evaluate, sample

        return [sample(p) for p in evaluate(self.net, x, *masks)[0]]


class NetworkAgent(CaptureAgent):
    def __init__(self, index, team, number):
        """number: 0 or 1, the agent's place in its team."""
        super().__init__(index)
        self.team, self.number = team, number

    def register_initial_state(self, state):
        if self.number == 0:
            self.team.start(state)

    def choose_action(self, state):
        return self.team.actions(state)[self.number]
