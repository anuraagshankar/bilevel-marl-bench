"""A train_ppo.py checkpoint as a team for the original Pacman contest: each move is sampled from the network's policy,
with no search. The contest's state is copied into the training env, so that the input is built as in training.
Loaded by the contest (or benchmark.py) through create_team, like the contest's my_team.py."""

from pathlib import Path

import numpy as np
import torch
from contest.capture import SIGHT_RANGE
from contest.capture_agents import CaptureAgent
from contest.util import manhattan_distance

from evaluate_ppo import load
from train_ppo import CONFIG, ENV_CHANNELS, act, team_input, turn
from bilevel_marl_bench import make
from bilevel_marl_bench._internal.pacman_ctf.capture import GameState
from bilevel_marl_bench._internal.pacman_ctf.game import Configuration
from bilevel_marl_bench._internal.pacman_ctf.layout import Layout
from bilevel_marl_bench.pacman_ctf import ACTIONS, ROLES


def create_team(first_index, second_index, is_red, checkpoint, num_training=0):
    """checkpoint: relative to this file's folder."""
    team = Team(Path(__file__).parent / checkpoint, "red" if is_red else "blue", (first_index, second_index))
    return [NetworkAgent(first_index, team, 0), NetworkAgent(second_index, team, 1)]


class Team:
    """What the two agents share: the network, roles, last noisy distances and a copy of the training env."""

    def __init__(self, checkpoint, color, indices):
        torch.set_num_threads(1)
        self.net, self.color, self.indices = load(checkpoint), color, indices

    def start(self, state):
        """Picks the roles, as at the first step of a training game."""
        self.total_food = max(state.get_red_food().count(), state.get_blue_food().count())
        self.enemies = [i for i in range(state.get_num_agents()) if i not in self.indices]
        # Before an agent's first turn: the distances to the enemies' starts, where they are.
        self.distances = [[manhattan_distance(state.get_agent_position(i), state.get_initial_agent_position(e))
                           for e in self.enemies] for i in self.indices]
        self.game = make("pacman_ctf", end_reward_only=True, max_steps=CONFIG["game"]["max_steps"]).unwrapped
        self.game.layout = Layout("contest", state.data.layout.layout_text)
        self.game.reset()
        walls = self.game.observe(f"{self.color}_0")["grid"][ENV_CHANNELS.index("walls")]
        self.cells = np.argwhere(walls == 0)
        any_role = {f"{self.color}_{i}": {"action_mask": np.ones(len(ROLES))} for i in range(2)}
        roles = self.policy(any_role, choosing=True)
        # The enemies' roles are unknown, and not an input: free.
        self.game.set_roles({a: "free" for a in self.game.possible_agents}
                            | {f"{self.color}_{i}": ROLES[r] for i, r in enumerate(roles)})

    def policy(self, infos, choosing):
        """An action for each of the two agents, sampled from the network's policy at the env's state."""
        obs = {f"{self.color}_{i}": self.game.observe(f"{self.color}_{i}") for i in range(2)}
        for i in range(2):
            obs[f"{self.color}_{i}"]["vector"][4:6] = self.distances[i]  # The contest's, not the env's.
        x = team_input(self.game, obs, infos, self.color, choosing, self.total_food, self.cells)
        return turn(act(self.net, [x])[0][0], self.color, choosing)

    def set_state(self, state):
        """Puts the env at the contest's state, with the enemies out of sight at any cell out of sight."""
        ours = [state.get_agent_position(i) for i in self.indices]
        height = self.game.layout.height
        hidden = next(((int(c), height - 1 - int(r)) for r, c in self.cells
                       if all(manhattan_distance((c, height - 1 - r), p) > SIGHT_RANGE for p in ours)), None)
        self.game.state = GameState()
        self.game.state.initialize(self.game.layout, state.get_num_agents())
        new, old = self.game.state.data, state.data
        new.food.data, new.capsules = old.food.data, list(old.capsules)
        new.score, new.timeleft = old.score, old.timeleft
        for i, (a, b) in enumerate(zip(new.agent_states, old.agent_states)):
            a.configuration = Configuration(state.get_agent_position(i) or hidden, a.configuration.direction)
            a.is_pacman, a.scared_timer = b.is_pacman, b.scared_timer
            a.num_carrying, a.num_returned = b.num_carrying, b.num_returned
        self.game._update_infos()

    def action(self, state, number):
        """The move of the team's agent number. state: its observation in the contest."""
        self.distances[number] = [state.get_agent_distances()[e] for e in self.enemies]
        self.set_state(state)
        return ACTIONS[self.policy(self.game.infos, choosing=False)[number]]


class NetworkAgent(CaptureAgent):
    def __init__(self, index, team, number):
        """number: 0 or 1, the agent's place in its team."""
        super().__init__(index)
        self.team, self.number = team, number

    def register_initial_state(self, state):
        if self.number == 0:
            self.team.start(state)

    def choose_action(self, state):
        return self.team.action(state, self.number)
