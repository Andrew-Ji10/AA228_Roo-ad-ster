"""A minimal POMDP-style simulation environment."""

from collections.abc import Sequence
from dataclasses import replace
import math

import numpy as np

from .models import Action, Observation, WorldState
from .observation import ObservationModel
from .Policies import ADVERSARY_TYPES, Policy, StraightPolicy, make_adversary_policy
from .reward import RewardConfig, RewardModel
from .simulator import ContinuousRoadsterSimulator, SimulatorConfig


class RoadsterPOMDPEnv:
    """Two translation-only vehicles approaching in a 3D corridor.

    The full world state is kept internally. The adversary's policy type
    (theta, one of ``ADVERSARY_TYPES``) is hidden state: it is sampled at each
    reset, stored in ``WorldState.adversary_type`` as an index into
    ``ADVERSARY_TYPES``, and never included in the ego's observation.

    Pass ``adversary_policy`` to pin a specific policy instead of sampling a
    type (``adversary_type`` is then -1), or restrict ``adversary_types`` to
    evaluate against one type.

    Episodes have a fixed length: the time the ego's nominal trajectory takes
    to reach the end of the track, (x_max - x_0) / vx_0. Crossing x_max early
    does not end the episode, so rushing cannot cut the per-second deviation
    costs short. The time remaining is part of the observation so the task
    stays Markov. Collision or leaving the corridor still end it early.

    With ``longitudinal_control=False`` (the default) the ego's forward /
    backward acceleration command is ignored, so it always drives at its
    starting speed and can only steer sideways or jump. Learned agents
    otherwise exploited speed changes (rushing, then dawdling) instead of
    avoiding the opponent.
    """

    def __init__(
        self,
        actor_policy: Policy | None = None,
        adversary_policy: Policy | None = None,
        adversary_types: Sequence[str] = ADVERSARY_TYPES,
        adversary_type_probs: Sequence[float] | None = None,
        dt: float = 0.1,
        seed: int | None = None,
        randomize_reset: bool = False,
        simulator_config: SimulatorConfig | None = None,
        reward_config: RewardConfig | None = None,
        longitudinal_control: bool = False,
    ):
        unknown = set(adversary_types) - set(ADVERSARY_TYPES)
        if unknown:
            raise ValueError(f"unknown adversary types {sorted(unknown)}; expected {ADVERSARY_TYPES}")
        self.actor_policy = actor_policy or StraightPolicy()
        self.fixed_adversary_policy = adversary_policy
        self.adversary_policy: Policy | None = adversary_policy
        self.adversary_types = tuple(adversary_types)
        self.adversary_type_probs = adversary_type_probs
        self.randomize_reset = randomize_reset
        self.longitudinal_control = longitudinal_control
        self.observation_model = ObservationModel()
        self.rng = np.random.default_rng(seed)
        config = simulator_config or SimulatorConfig(dt=dt)
        self.simulator = ContinuousRoadsterSimulator(config)
        self.reward_model = RewardModel(reward_config, gravity=config.gravity)

    @property
    def adversary_type_name(self) -> str:
        assert self.world is not None
        if self.world.adversary_type < 0:
            return "custom"
        return ADVERSARY_TYPES[self.world.adversary_type]

    def reset(self, seed: int | None = None) -> tuple[Observation, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        policy_seed = int(self.rng.integers(0, 2**31 - 1))

        if self.fixed_adversary_policy is not None:
            adversary_type = -1
            self.adversary_policy = self.fixed_adversary_policy
        else:
            name = str(self.rng.choice(self.adversary_types, p=self.adversary_type_probs))
            adversary_type = ADVERSARY_TYPES.index(name)
            self.adversary_policy = make_adversary_policy(name, seed=policy_seed)
        self.adversary_policy.reset(policy_seed)
        self.actor_policy.reset(policy_seed)
        self.observation_model.reset(self.rng)

        world = self.simulator.reset(
            rng=self.rng, randomize=self.randomize_reset, adversary_type=adversary_type,
        )
        self.reward_model.reset(world)
        config = self.simulator.config
        travel_time = (config.x_max - float(world.ego.position[0])) / max(float(world.ego.velocity[0]), 1e-3)
        self.horizon_steps = min(math.ceil(travel_time / config.dt - 1e-9), config.max_steps)
        observation = self._observe()
        return observation, {
            "true_state": world,
            "adversary_type": self.adversary_type_name,
            "observed_adversary_position": observation.adversary_position.copy(),
            "horizon": self.horizon_steps * config.dt,
        }

    def step(self, action: Action | np.ndarray | None = None):
        if self.simulator.world is None or self.adversary_policy is None:
            raise RuntimeError("Call reset() before step().")

        if action is None:
            action = self.actor_policy.act(self._observe())
        elif isinstance(action, np.ndarray):
            action = Action(action)
        if not self.longitudinal_control:
            acceleration = np.array(action.acceleration, dtype=np.float32, copy=True)
            acceleration[0] = 0.0
            action = Action(acceleration)
        adversary = self.adversary_policy.act(self._observe_for_adversary())
        result = self.simulator.step(action, adversary)

        collision = result["collision"]
        out_of_bounds = result["out_of_bounds"]
        reached_end = result["reached_end"]
        time_up = self.simulator.steps >= self.horizon_steps
        terminated = collision or out_of_bounds or time_up
        truncated = False
        config = self.simulator.config
        time = self.simulator.time
        reward, reward_terms = self.reward_model(
            self.world,
            result["actor_net_acceleration"],
            time=time,
            dt=config.dt,
            collision=collision,
            out_of_bounds=out_of_bounds,
            landing_speed=result["actor_landing_speed"],
            min_distance=result["min_distance"],
        )
        nominal = self.reward_model.nominal_position(time)

        info = {
            "collision": collision,
            "reached_end": reached_end,
            "success": time_up and not collision and not out_of_bounds,
            "time_up": time_up,
            "out_of_bounds": out_of_bounds,
            "airborne": result["airborne"],
            "landing_speed": result["actor_landing_speed"],
            "distance": result["distance"],
            "min_distance": result["min_distance"],
            "fuel": float(self.world.ego.fuel),
            "nominal_position": nominal,
            "deviation": float(np.linalg.norm(self.world.ego.position - nominal)),
            "reward_terms": reward_terms,
            "adversary_type": self.adversary_type_name,
            "actor_action": result["actor_action"],
            "adversary_action": result["adversary_action"],
            "actor_acceleration": result["actor_net_acceleration"],
            "adversary_acceleration": result["adversary_net_acceleration"],
            "true_state": result["world"],
        }
        observation = self._observe()
        info["observed_adversary_position"] = observation.adversary_position.copy()
        return observation, reward, terminated, truncated, info

    def _observe(self) -> Observation:
        assert self.world is not None
        observation = self.observation_model.observe_actor(self.world, self.rng)
        steps_left = getattr(self, "horizon_steps", 0) - self.simulator.steps
        return replace(observation, time_remaining=max(0.0, steps_left * self.simulator.config.dt))

    def _observe_for_adversary(self) -> Observation:
        assert self.world is not None
        return self.observation_model.observe_adversary(self.world, self.rng)

    @property
    def world(self) -> WorldState | None:
        return self.simulator.world
