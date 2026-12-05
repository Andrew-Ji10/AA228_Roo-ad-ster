"""Shared evaluation and rendering for every agent.

An agent is anything with

    reset(env, observation, info) -> None
    act(observation) -> np.ndarray      # commanded acceleration, m/s^2

and optionally ``type_belief() -> dict[str, float]`` (probability of each
opponent type), which is recorded per frame and drawn in renders.

``evaluate`` runs the same seeded episodes for every agent, so results are
directly comparable: episode ``i`` uses ``reset(seed=seed + i)`` on a
randomized-start env with the opponent type sampled uniformly.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .env import RoadsterPOMDPEnv
from .models import Observation
from .Policies import ADVERSARY_TYPES, Policy
from .sac_env import action_to_acceleration, flatten_observation


class SB3Agent:
    """Wrap a stable-baselines3 model (SAC, PPO, ...) trained on SACRoadsterEnv."""

    def __init__(self, model, name: str = "sb3"):
        self.model = model
        self.name = name
        self.config = None

    def reset(self, env: RoadsterPOMDPEnv, observation: Observation, info: dict) -> None:
        self.config = env.simulator.config

    def act(self, observation: Observation) -> np.ndarray:
        action, _ = self.model.predict(flatten_observation(observation, self.config), deterministic=True)
        return action_to_acceleration(action, self.config)


class PolicyAgent:
    """Wrap a scripted ``Policy`` (e.g. SwerveWhenClosePolicy)."""

    def __init__(self, policy: Policy, name: str = "policy"):
        self.policy = policy
        self.name = name

    def reset(self, env: RoadsterPOMDPEnv, observation: Observation, info: dict) -> None:
        self.policy.reset()

    def act(self, observation: Observation) -> np.ndarray:
        return np.asarray(self.policy.act(observation).acceleration, dtype=np.float32)


@dataclass
class Episode:
    adversary_type: str
    seed: int
    total_reward: float = 0.0
    collision: bool = False
    out_of_bounds: bool = False
    survived: bool = False
    propellant_used: float = 0.0
    peak_height: float = 0.0
    min_separation: float = float("inf")
    duration: float = 0.0
    reward_terms: dict = field(default_factory=dict)
    # Per-frame records, only filled when record=True.
    worlds: list = field(default_factory=list)
    observed_adversary: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    actor_accelerations: list = field(default_factory=list)
    adversary_accelerations: list = field(default_factory=list)
    type_beliefs: list = field(default_factory=list)


def run_episode(
    agent,
    seed: int,
    adversary_types: Sequence[str] = ADVERSARY_TYPES,
    randomize_reset: bool = True,
    record: bool = False,
) -> Episode:
    env = RoadsterPOMDPEnv(adversary_types=adversary_types, randomize_reset=randomize_reset)
    observation, info = env.reset(seed=seed)
    agent.reset(env, observation, info)
    episode = Episode(adversary_type=info["adversary_type"], seed=seed)
    start_fuel = env.world.ego.fuel
    belief = getattr(agent, "type_belief", None)
    if record:
        episode.worlds.append(info["true_state"])
        episode.observed_adversary.append(info["observed_adversary_position"])
        if belief:
            episode.type_beliefs.append(belief())
    while True:
        observation, reward, terminated, truncated, info = env.step(agent.act(observation))
        episode.total_reward += reward
        for key, value in info["reward_terms"].items():
            episode.reward_terms[key] = episode.reward_terms.get(key, 0.0) + value
        episode.peak_height = max(episode.peak_height, float(info["true_state"].ego.position[2]))
        episode.min_separation = min(episode.min_separation, info["min_distance"])
        if record:
            episode.worlds.append(info["true_state"])
            episode.observed_adversary.append(info["observed_adversary_position"])
            episode.rewards.append(reward)
            episode.actor_accelerations.append(info["actor_acceleration"])
            episode.adversary_accelerations.append(info["adversary_acceleration"])
            if belief:
                episode.type_beliefs.append(belief())
        if terminated or truncated:
            break
    if hasattr(agent, "observe_final"):
        agent.observe_final(observation)
    episode.collision = bool(info["collision"])
    episode.out_of_bounds = bool(info["out_of_bounds"])
    episode.survived = bool(info["success"])
    episode.propellant_used = start_fuel - info["fuel"]
    episode.duration = env.simulator.time
    return episode


def evaluate(
    agent,
    n_episodes: int = 150,
    seed: int = 1000,
    adversary_types: Sequence[str] = ADVERSARY_TYPES,
) -> dict:
    """Score an agent on ``n_episodes`` seeded random-start episodes."""
    episodes = [run_episode(agent, seed + i, adversary_types) for i in range(n_episodes)]
    rewards = np.array([e.total_reward for e in episodes])
    summary = {
        "agent": getattr(agent, "name", type(agent).__name__),
        "episodes": n_episodes,
        "mean_reward": float(rewards.mean()),
        "median_reward": float(np.median(rewards)),
        "collisions": sum(e.collision for e in episodes),
        "out_of_bounds": sum(e.out_of_bounds for e in episodes),
        "survived": sum(e.survived for e in episodes),
        "propellant_per_episode": float(np.mean([e.propellant_used for e in episodes])),
        "jump_episodes": sum(e.peak_height > 0.05 for e in episodes),
        "collisions_by_type": {
            t: sum(e.collision for e in episodes if e.adversary_type == t) for t in adversary_types
        },
        "mean_reward_terms": {
            k: float(np.mean([e.reward_terms.get(k, 0.0) for e in episodes]))
            for k in episodes[0].reward_terms
        },
    }
    return summary


def format_summary(summary: dict) -> str:
    by_type = ", ".join(f"{t} {c}" for t, c in summary["collisions_by_type"].items())
    return (
        f"{summary['agent']:<22} mean R {summary['mean_reward']:8.1f} | median {summary['median_reward']:8.1f} | "
        f"collisions {summary['collisions']:3d} ({by_type}) | oob {summary['out_of_bounds']:3d} | "
        f"propellant/ep {summary['propellant_per_episode']:5.1f} | jumps {summary['jump_episodes']}"
    )


def render_episode(agent, adversary_type: str, seed: int, prefix: str | Path, randomize_reset: bool = False) -> Episode:
    """Run one episode against one opponent type and save GIFs and plots at ``prefix``."""
    from .visualization import (
        animate_trajectory,
        animate_trajectory_3d,
        save_position_components,
        save_trajectory,
    )

    episode = run_episode(agent, seed, (adversary_type,), randomize_reset=randomize_reset, record=True)
    prefix = str(prefix)
    beliefs = episode.type_beliefs or None
    save_trajectory(episode.worlds, f"{prefix}.png")
    save_position_components(episode.worlds, f"{prefix}_positions.png")
    animate_trajectory(episode.worlds, f"{prefix}_topdown.gif", trail_length=35, interval_ms=60,
                       rewards=episode.rewards, observed_adversary=episode.observed_adversary)
    animate_trajectory_3d(episode.worlds, f"{prefix}.gif", trail_length=35, interval_ms=60,
                          actor_actions=episode.actor_accelerations,
                          adversary_actions=episode.adversary_accelerations,
                          rewards=episode.rewards, observed_adversary=episode.observed_adversary,
                          type_beliefs=beliefs)
    return episode
