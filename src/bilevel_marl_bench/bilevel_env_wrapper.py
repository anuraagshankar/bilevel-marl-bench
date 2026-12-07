"""Bilevel wrapper: on the first step of an episode every agent picks its role, then the game runs as normal."""

import numpy as np
from pettingzoo import ParallelEnv


class BilevelEnvWrapper(ParallelEnv):
    """Wraps a parallel env whose unwrapped env has role_names and set_roles(roles), e.g. pacman_ctf.

    reset() returns observations filled with the team color (blue 0, red 1), so the agent sees nothing
    of the game before choosing, and every action allowed.
    The first step's actions are role indices into role_names, one per agent. Each team's roles stay
    hidden from the other team. That step gives zero reward and returns the first game observations;
    later steps go to the game unchanged.
    """

    def __init__(self, env):
        self.env = env
        self.metadata = env.metadata
        self.possible_agents = env.possible_agents
        self.render_mode = getattr(env, "render_mode", None)

    @property
    def unwrapped(self):
        return self.env.unwrapped

    def observation_space(self, agent):
        return self.env.observation_space(agent)

    def action_space(self, agent):
        return self.env.action_space(agent)

    def _observe(self):
        game = self.unwrapped
        if not self._choosing:
            return {a: game.observe(a) for a in self.agents}, {a: dict(game.infos[a]) for a in self.agents}
        obs, infos = {}, {}
        for a in self.agents:
            color = int(a.startswith("red"))  # blue = 0, red = 1: all the agent sees before choosing.
            space = self.observation_space(a)
            obs[a] = {k: np.full(s.shape, color, dtype=s.dtype) for k, s in space.spaces.items()}
            infos[a] = {"action_mask": np.ones(len(game.role_names), dtype=np.int8)}
        return obs, infos

    def reset(self, seed=None, options=None):
        self.env.reset(seed=seed, options=options)
        self.agents = list(self.env.agents)
        self._choosing = True
        self.unwrapped.set_roles({a: None for a in self.possible_agents})
        return self._observe()

    def step(self, actions):
        if not self._choosing:
            result = self.env.step(actions)
            self.agents = list(self.env.agents)
            return result
        names = self.unwrapped.role_names
        self.unwrapped.set_roles({a: names[int(actions[a])] for a in self.possible_agents})
        self._choosing = False
        obs, infos = self._observe()
        zeros = {a: 0 for a in self.agents}
        falses = {a: False for a in self.agents}
        return obs, zeros, falses, dict(falses), infos

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()
