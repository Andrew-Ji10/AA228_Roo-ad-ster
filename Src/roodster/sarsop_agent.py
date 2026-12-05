"""SARSOP agent: a discrete POMDP abstraction of the continuous simulator.

Pipeline
--------
1. ``DiscreteAbstraction`` maps the continuous world to a small discrete state
       pre-encounter: (k, e, o, theta, j)
           k     time-to-encounter bin, 1..K  (macro_dt seconds per bin)
           e, o  ego / opponent lateral slot relative to the ego's start lane
                 (``lateral_bin`` meters per slot, -R..R)
           theta hidden opponent type: straight, random_left, random_right,
                 adversarial  (random's dodge direction is part of its type)
           j     1 if the ego is airborne
       post-encounter: (e, j)   (opponent passed; only returning to lane matters)
       terminal                 (crashed or episode over)
   Actions are macro-actions lasting ``macro_dt``: stay, shift left, shift
   right, jump, executed by ``MacroController`` as accelerations.
   Observations are (k, e, j, observed opponent slot); only theta is hidden.
2. ``estimate_model`` runs the real simulator under a random macro policy and
   estimates factored, translation-invariant pieces by counting:
       P(k'|k), P(e',j'|e,j,a), P(o'-o | theta, k, o-e), P(collision | k, o-e, a, j),
       P(observed o - o), and mean rewards. Everything is in spec reward units.
3. ``write_pomdp`` writes a sparse Cassandra-format .pomdp file;
   ``solve`` runs the official SARSOP ``pomdpsol`` binary on it.
4. ``SarsopAgent`` tracks the exact discrete belief (Bayes filter with the
   estimated T and O) and picks the action of the best alpha vector. Its
   ``type_belief()`` gives P(theta), which renders can draw.

pomdp_py's own SARSOP wrapper calls the same ``pomdpsol`` binary, but its
file writer loops over every (s, a, s') triple in Python, which does not
scale to the ~10^4 states here, so the file is written directly.
"""

from __future__ import annotations

import math
import pickle
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

from .env import RoadsterPOMDPEnv
from .models import Observation
from .Policies import ADVERSARY_TYPES

THETAS = ("straight", "random_left", "random_right", "adversarial")
# The env draws straight / random / adversarial uniformly; random then picks a side.
THETA_PRIOR = np.array([1 / 3, 1 / 6, 1 / 6, 1 / 3])
ACTIONS = ("stay", "left", "right", "jump")  # default action set (one shift size)
STAY = 0  # always action 0; jump actions always come last
REL_CLIP = 3  # opponent / collision models condition on clip(o - e) in slots


@dataclass(frozen=True)
class AbstractionConfig:
    lateral_bin: float = 4.0       # meters per lateral slot (4 = one lane)
    lateral_range: float = 10.0    # slots cover +-lateral_range around the ego's start
    macro_dt: float = 1.0          # seconds per discrete decision
    max_ttc_bins: int = 8          # time-to-encounter bins (K)
    shift: float | None = None     # meters per shift action; default max(lateral_bin, 2)
    shifts: tuple[float, ...] | None = None  # several shift sizes, e.g. (1, 2, 4): adds a left/right pair each
    jump_burn: float = 0.5         # seconds of full upward thrust in a jump
    jump_burns: tuple[float, ...] | None = None  # several jump sizes, e.g. (0.25, 0.35, 0.5, 0.7)
    post_end_prob: float = 0.15    # per-macro chance the episode ends after the encounter
    discount: float = 0.98         # per macro step

    @property
    def R(self) -> int:
        return max(1, int(round(self.lateral_range / self.lateral_bin)))

    @property
    def shift_m(self) -> float:
        return self.shift if self.shift is not None else max(self.lateral_bin, 2.0)

    @property
    def shift_sizes(self) -> tuple[float, ...]:
        return tuple(self.shifts) if self.shifts else (self.shift_m,)

    @property
    def burn_sizes(self) -> tuple[float, ...]:
        """Jump burn durations (s); peak height ~ g * burn^2 (0.5 s -> 2.45 m)."""
        return tuple(self.jump_burns) if self.jump_burns else (self.jump_burn,)

    @property
    def action_names(self) -> tuple[str, ...]:
        """stay, then left/right per shift size, then one jump per burn size."""
        if len(self.shift_sizes) == 1:
            pairs = ["left", "right"]
        else:
            pairs = [name for d in self.shift_sizes for name in (f"left{d:g}", f"right{d:g}")]
        jumps = ["jump"] if len(self.burn_sizes) == 1 else [f"jump{b:g}" for b in self.burn_sizes]
        return ("stay", *pairs, *jumps)

    @property
    def lateral_offsets(self) -> tuple[float, ...]:
        """Target offset (m) for each action; 0 for stay and jumps."""
        pairs = [o for d in self.shift_sizes for o in (d, -d)]
        return (0.0, *pairs, *([0.0] * len(self.burn_sizes)))

    @property
    def n_actions(self) -> int:
        return len(self.action_names)

    @property
    def n_shift_actions(self) -> int:
        return 2 * len(self.shift_sizes)

    def burn_for(self, action: int) -> float | None:
        """Burn duration if ``action`` is a jump, else None."""
        first_jump = 1 + self.n_shift_actions
        return self.burn_sizes[action - first_jump] if action >= first_jump else None


class DiscreteAbstraction:
    def __init__(self, config: AbstractionConfig):
        self.c = config
        self.slots = list(range(-config.R, config.R + 1))
        self.n_slots = len(self.slots)
        K, S = config.max_ttc_bins, self.n_slots
        self.n_pre = K * S * S * len(THETAS) * 2
        self.n_post = S * 2
        self.terminal = self.n_pre + self.n_post
        self.n_states = self.terminal + 1
        self.n_obs_pre = K * S * 2 * S
        self.end_obs = self.n_obs_pre + self.n_post
        self.n_obs = self.end_obs + 1

    # --- indexing -----------------------------------------------------------------
    def slot(self, dy: float) -> int:
        return int(np.clip(round(dy / self.c.lateral_bin), -self.c.R, self.c.R))

    def pre_index(self, k: int, e: int, o: int, theta: int, j: int) -> int:
        S = self.n_slots
        return ((((k - 1) * S + (e + self.c.R)) * S + (o + self.c.R)) * len(THETAS) + theta) * 2 + j

    def post_index(self, e: int, j: int) -> int:
        return self.n_pre + (e + self.c.R) * 2 + j

    def pre_obs_index(self, k: int, e: int, j: int, o_obs: int) -> int:
        S = self.n_slots
        return (((k - 1) * S + (e + self.c.R)) * 2 + j) * S + (o_obs + self.c.R)

    def post_obs_index(self, e: int, j: int) -> int:
        return self.n_obs_pre + (e + self.c.R) * 2 + j

    # --- continuous -> discrete ------------------------------------------------------
    def ttc_bin(self, ego_x, ego_vx, opp_x, opp_vx) -> int:
        """0 once the opponent has been passed, else 1..K."""
        gap = opp_x - ego_x
        if gap <= 0.0:
            return 0
        closing = max(ego_vx - opp_vx, 1e-3)
        return int(np.clip(math.ceil(gap / closing / self.c.macro_dt), 1, self.c.max_ttc_bins))

    def observe(self, observation: Observation, y0: float) -> int:
        """Discrete observation index from the ego's (noisy) observation."""
        e = self.slot(observation.ego_position[1] - y0)
        j = int(observation.ego_position[2] > 0.05)
        k = self.ttc_bin(observation.ego_position[0], observation.ego_velocity[0],
                         observation.adversary_position[0], observation.adversary_velocity[0])
        if k == 0:
            return self.post_obs_index(e, j)
        return self.pre_obs_index(k, e, j, self.slot(observation.adversary_position[1] - y0))

    def true_components(self, world, y0: float) -> tuple[int, int, int, int]:
        ego, opp = world.ego, world.adversary
        k = self.ttc_bin(ego.position[0], ego.velocity[0], opp.position[0], opp.velocity[0])
        return k, self.slot(ego.position[1] - y0), self.slot(opp.position[1] - y0), int(ego.position[2] > 0.05)


class MacroController:
    """Turns a discrete macro-action into per-step accelerations."""

    def __init__(self, abstraction: DiscreteAbstraction, gravity: float = 9.81, dt: float = 0.1):
        self.a = abstraction
        self.g = gravity
        self.dt = dt
        self.steps_per_macro = int(round(abstraction.c.macro_dt / dt))

    def start(self, action: int, observation: Observation, y0: float) -> None:
        c = self.a.c
        e = self.a.slot(observation.ego_position[1] - y0)
        self.airborne_at_start = observation.ego_position[2] > 0.05
        self.action = STAY if self.airborne_at_start else action
        self.burn = c.burn_for(self.action)
        self.jumping = self.burn is not None
        offset = c.lateral_offsets[self.action]
        target = y0 + e * c.lateral_bin + offset
        limit = y0 + c.R * c.lateral_bin
        self.target_y = float(np.clip(target, 2 * y0 - limit, limit))
        self.step_in_macro = 0

    def start_params(self, target_offset: float, burn: float | None, observation: Observation, y0: float) -> None:
        """Continuous maneuver: steer to y0 + target_offset, or jump with ``burn`` seconds of thrust."""
        self.airborne_at_start = observation.ego_position[2] > 0.05
        self.action = STAY
        self.burn = None if self.airborne_at_start else burn
        self.jumping = self.burn is not None
        self.target_y = float(y0 + target_offset)
        self.step_in_macro = 0

    def acceleration(self, observation: Observation) -> np.ndarray:
        y, vy = observation.ego_position[1], observation.ego_velocity[1]
        z = observation.ego_position[2]
        t = self.step_in_macro * self.dt
        self.step_in_macro += 1
        if self.jumping and t < self.burn:
            return np.array([0.0, 0.0, self.g], dtype=np.float32)
        if z > 0.05 or self.jumping:
            # Airborne: coast (free fall, no lateral thrust: it would burn propellant).
            return np.array([0.0, 0.0, -self.g], dtype=np.float32)
        ay = float(np.clip(6.0 * (self.target_y - y) - 4.5 * vy, -self.g, self.g))
        return np.array([0.0, ay, 0.0], dtype=np.float32)


# --- model estimation --------------------------------------------------------------

@dataclass
class EstimatedModel:
    config: AbstractionConfig
    k_counts: dict          # k -> {k': n}
    ego_counts: dict        # (e, j, a) -> {(e', j'): n}
    ego_dev: dict           # (e, j, a) -> [sum deviation reward, n]
    ego_other: dict         # (j, a) -> [sum other non-collision reward, n]
    opp_counts: dict        # (theta, k, rel) -> {do: n}
    coll_counts: dict       # (k, rel, a, j) -> [n_collision, n]
    obs_counts: dict        # {o_obs - o: n}
    start_counts: dict      # (k, o) -> n   (ego always starts at e=0, j=0)
    n_transitions: int = 0
    clear_sums: dict | None = None  # (k, rel, a, j) -> [sum near-miss clearance reward, n]

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str | Path) -> "EstimatedModel":
        with open(path, "rb") as fh:
            return pickle.load(fh)


def _theta_index(env: RoadsterPOMDPEnv) -> int:
    name = env.adversary_type_name
    if name == "random":
        return THETAS.index("random_left" if env.adversary_policy.direction > 0 else "random_right")
    return THETAS.index(name)


def estimate_model(
    config: AbstractionConfig,
    n_episodes: int = 6000,
    seed: int = 0,
    action_probs=None,
    progress: bool = True,
) -> EstimatedModel:
    """Estimate the factored discrete model by running random macro-actions in the simulator.

    Default exploration: stay 40%, shifts share 50%, jumps share 10% (20% when
    there are several jump sizes, so each still gets enough samples).
    """
    n_actions = config.n_actions
    if action_probs is None:
        n_shifts, n_jumps = config.n_shift_actions, len(config.burn_sizes)
        jump_share = 0.1 if n_jumps == 1 else 0.2
        action_probs = [0.4] + [(0.6 - jump_share) / n_shifts] * n_shifts + [jump_share / n_jumps] * n_jumps
    ab = DiscreteAbstraction(config)
    ctrl = MacroController(ab)
    rng = np.random.default_rng(seed)
    dd = lambda: defaultdict(int)  # noqa: E731
    k_counts, ego_counts, opp_counts = defaultdict(dd), defaultdict(dd), defaultdict(dd)
    ego_dev, ego_other, coll_counts = defaultdict(lambda: [0.0, 0]), defaultdict(lambda: [0.0, 0]), defaultdict(lambda: [0, 0])
    clear_sums = defaultdict(lambda: [0.0, 0])
    obs_counts, start_counts = defaultdict(int), defaultdict(int)
    n_transitions = 0
    for episode in range(n_episodes):
        env = RoadsterPOMDPEnv(adversary_types=ADVERSARY_TYPES, randomize_reset=True)
        observation, info = env.reset(seed=seed + episode)
        y0 = float(env.world.ego.position[1])
        theta = _theta_index(env)
        k, e, o, j = ab.true_components(env.world, y0)
        if k >= 1:
            start_counts[(k, o)] += 1
        done = False
        while not done:
            if k >= 1:
                obs_counts[ab.slot(observation.adversary_position[1] - y0) - o] += 1
            action = int(rng.choice(n_actions, p=action_probs))
            ctrl.start(action, observation, y0)
            a_eff = ctrl.action
            dev = other = clear = 0.0
            collision = False
            for _ in range(ctrl.steps_per_macro):
                observation, reward, terminated, truncated, info = env.step(ctrl.acceleration(observation))
                terms = info["reward_terms"]
                dev += terms["lateral_deviation"]
                other += terms["smoothness"] + terms["propellant"] + terms["landing"] + terms["speed_deviation"]
                clear += terms.get("clearance", 0.0)
                collision = collision or info["collision"]
                if terminated or truncated:
                    done = True
                    break
            k2, e2, o2, j2 = ab.true_components(env.world, y0)
            ego_dev[(e, j, a_eff)][0] += dev
            ego_dev[(e, j, a_eff)][1] += 1
            ego_other[(j, a_eff)][0] += other
            ego_other[(j, a_eff)][1] += 1
            if k >= 1:
                rel = int(np.clip(o - e, -REL_CLIP, REL_CLIP))
                coll_counts[(k, rel, a_eff, j)][0] += int(collision)
                coll_counts[(k, rel, a_eff, j)][1] += 1
                if not collision:
                    clear_sums[(k, rel, a_eff, j)][0] += clear
                    clear_sums[(k, rel, a_eff, j)][1] += 1
                if not collision:
                    k_counts[k][k2] += 1
                    if k2 >= 1:
                        opp_counts[(theta, k, rel)][o2 - o] += 1
            if not collision and not info["out_of_bounds"]:
                ego_counts[(e, j, a_eff)][(e2, j2)] += 1
            n_transitions += 1
            k, e, o, j = k2, e2, o2, j2
        if progress and (episode + 1) % 1000 == 0:
            print(f"  estimated from {episode + 1}/{n_episodes} episodes ({n_transitions} macro transitions)", flush=True)
    to_dict = lambda d: {key: dict(value) if isinstance(value, defaultdict) else value for key, value in d.items()}  # noqa: E731
    return EstimatedModel(config, to_dict(k_counts), to_dict(ego_counts), dict(ego_dev), dict(ego_other),
                          to_dict(opp_counts), dict(coll_counts), dict(obs_counts), dict(start_counts), n_transitions,
                          dict(clear_sums))


# --- discrete POMDP assembly ----------------------------------------------------------

def _normalize(counts: dict) -> dict:
    total = sum(counts.values())
    return {key: n / total for key, n in counts.items()} if total else {}


class DiscretePOMDP:
    """Explicit sparse T, O, R built from an EstimatedModel."""

    def __init__(self, model: EstimatedModel, min_prob: float = 1e-4):
        self.model = model
        self.ab = ab = DiscreteAbstraction(model.config)
        c, R = model.config, model.config.R
        self.min_prob = min_prob

        # Pooled fallbacks for rarely visited keys.
        ego_rel = defaultdict(lambda: defaultdict(int))
        for (e, j, a), outcomes in model.ego_counts.items():
            for (e2, j2), n in outcomes.items():
                ego_rel[(j, a)][(e2 - e, j2)] += n
        self._ego_rel = {key: _normalize(v) for key, v in ego_rel.items()}
        opp_theta = defaultdict(lambda: defaultdict(int))
        for (theta, k, rel), outcomes in model.opp_counts.items():
            for do, n in outcomes.items():
                opp_theta[(theta, rel)][do] += n
        self._opp_theta_rel = {key: _normalize(v) for key, v in opp_theta.items()}
        self.obs_noise = _normalize(model.obs_counts) or {0: 1.0}

        def ego_next(e, j, a):
            counts = model.ego_counts.get((e, j, a))
            if counts and sum(counts.values()) >= 20:
                return _normalize(counts)
            rel = self._ego_rel.get((j, a)) or {(0, 0): 1.0}
            out = defaultdict(float)
            for (de, j2), p in rel.items():
                out[(int(np.clip(e + de, -R, R)), j2)] += p
            return dict(out)

        def ego_reward(e, j, a):
            dev = model.ego_dev.get((e, j, a))
            dev_mean = dev[0] / dev[1] if dev and dev[1] >= 10 else -0.5 * (e * c.lateral_bin) ** 2 * c.macro_dt
            other = model.ego_other.get((j, a))
            return dev_mean + (other[0] / other[1] if other and other[1] else 0.0)

        def opp_next(theta, k, o, rel):
            counts = model.opp_counts.get((theta, k, rel))
            dist = _normalize(counts) if counts and sum(counts.values()) >= 15 else (
                self._opp_theta_rel.get((theta, rel)) or {0: 1.0})
            out = defaultdict(float)
            for do, p in dist.items():
                out[int(np.clip(o + do, -R, R))] += p
            return dict(out)

        coll_pooled = defaultdict(lambda: [0, 0])  # (k, rel, j) pooled over actions
        for (k2, rel2, _a, j2), (cc, nn) in model.coll_counts.items():
            coll_pooled[(k2, rel2, j2)][0] += cc
            coll_pooled[(k2, rel2, j2)][1] += nn

        clear_sums = model.clear_sums or {}

        def clearance_reward(k, rel, a, j):
            """Expected near-miss cost of this macro (0 for models estimated before it existed)."""
            cs = clear_sums.get((k, rel, a, j))
            return cs[0] / cs[1] if cs and cs[1] >= 10 else 0.0

        def coll_prob(k, rel, a, j):
            nc = model.coll_counts.get((k, rel, a, j))
            if nc and nc[1] >= 10:
                return nc[0] / nc[1]
            n_coll, n = coll_pooled.get((k, rel, j), (0, 0))
            return n_coll / n if n else 0.0

        k_next = {k: _normalize(v) for k, v in model.k_counts.items()}
        self.n_actions = n_actions = c.n_actions
        rows, cols, vals = ([[] for _ in range(n_actions)] for _ in range(3))
        rewards = np.zeros((n_actions, ab.n_states))
        ego_cache = {}
        for a in range(n_actions):
            for e in ab.slots:
                for j in (0, 1):
                    a_eff = STAY if j else a
                    ego_cache[(e, j, a)] = (ego_next(e, j, a_eff), ego_reward(e, j, a_eff), a_eff)

        def add(a, s, s2, p):
            rows[a].append(s)
            cols[a].append(s2)
            vals[a].append(p)

        for a in range(n_actions):
            # Pre-encounter states.
            for k in range(1, c.max_ttc_bins + 1):
                kn = k_next.get(k) or {max(k - 1, 0): 1.0}
                for e in ab.slots:
                    for j in (0, 1):
                        en, r_ego, a_eff = ego_cache[(e, j, a)]
                        for o in ab.slots:
                            rel = int(np.clip(o - e, -REL_CLIP, REL_CLIP))
                            pc = coll_prob(k, rel, a_eff, j)
                            for theta in range(len(THETAS)):
                                s = ab.pre_index(k, e, o, theta, j)
                                rewards[a, s] = r_ego + (1 - pc) * clearance_reward(k, rel, a_eff, j) - 1000.0 * pc
                                if pc > 0:
                                    add(a, s, ab.terminal, pc)
                                on = opp_next(theta, k, o, rel)
                                for k2, pk in kn.items():
                                    for (e2, j2), pe in en.items():
                                        if k2 == 0:
                                            add(a, s, ab.post_index(e2, j2), (1 - pc) * pk * pe)
                                            continue
                                        for o2, po in on.items():
                                            add(a, s, ab.pre_index(k2, e2, o2, theta, j2), (1 - pc) * pk * pe * po)
            # Post-encounter states.
            for e in ab.slots:
                for j in (0, 1):
                    en, r_ego, _ = ego_cache[(e, j, a)]
                    s = ab.post_index(e, j)
                    rewards[a, s] = r_ego
                    add(a, s, ab.terminal, c.post_end_prob)
                    for (e2, j2), pe in en.items():
                        add(a, s, ab.post_index(e2, j2), (1 - c.post_end_prob) * pe)
            add(a, ab.terminal, ab.terminal, 1.0)

        self.T = []
        for a in range(n_actions):
            m = sparse.coo_matrix((vals[a], (rows[a], cols[a])), shape=(ab.n_states, ab.n_states)).tocsr()
            m.data[m.data < min_prob] = 0.0
            m.eliminate_zeros()
            m = sparse.diags(1.0 / np.asarray(m.sum(axis=1)).ravel()) @ m  # renormalize rows
            self.T.append(m.tocsr())
        self.R = rewards

        # Observation matrix (same for every action): states x observations.
        o_rows, o_cols, o_vals = [], [], []
        for k in range(1, c.max_ttc_bins + 1):
            for e in ab.slots:
                for o in ab.slots:
                    for theta in range(len(THETAS)):
                        for j in (0, 1):
                            s = ab.pre_index(k, e, o, theta, j)
                            dist = defaultdict(float)
                            for d, p in self.obs_noise.items():
                                dist[int(np.clip(o + d, -R, R))] += p
                            for o_obs, p in dist.items():
                                if p >= min_prob:
                                    o_rows.append(s)
                                    o_cols.append(ab.pre_obs_index(k, e, j, o_obs))
                                    o_vals.append(p)
        for e in ab.slots:
            for j in (0, 1):
                o_rows.append(ab.post_index(e, j))
                o_cols.append(ab.post_obs_index(e, j))
                o_vals.append(1.0)
        o_rows.append(ab.terminal)
        o_cols.append(ab.end_obs)
        o_vals.append(1.0)
        O = sparse.coo_matrix((o_vals, (o_rows, o_cols)), shape=(ab.n_states, ab.n_obs)).tocsr()
        self.O = (sparse.diags(1.0 / np.asarray(O.sum(axis=1)).ravel()) @ O).tocsr()

        # Start distribution: empirical (k, o) at reset, e = 0, j = 0, theta ~ prior.
        self.start = np.zeros(ab.n_states)
        start = _normalize(model.start_counts)
        for (k, o), p in start.items():
            for theta in range(len(THETAS)):
                self.start[ab.pre_index(k, 0, o, theta, 0)] += p * THETA_PRIOR[theta]

    def write_pomdp(self, path: str | Path) -> None:
        """Write a sparse Cassandra-format .pomdp file for pomdpsol."""
        ab = self.ab
        with open(path, "w") as fh:
            fh.write(f"discount: {self.model.config.discount}\nvalues: reward\n")
            # Cassandra-format identifiers can't contain '.', e.g. jump0.25 -> jump0p25.
            names = [name.replace(".", "p") for name in self.model.config.action_names]
            fh.write(f"states: {ab.n_states}\nactions: {' '.join(names)}\nobservations: {ab.n_obs}\n")
            fh.write("start: " + " ".join(f"{p:.6g}" for p in self.start) + "\n\n")
            for a, name in enumerate(names):
                T = self.T[a].tocoo()
                for s, s2, p in zip(T.row, T.col, T.data):
                    fh.write(f"T: {name} : {s} : {s2} {p:.6g}\n")
            O = self.O.tocoo()
            for s2, o, p in zip(O.row, O.col, O.data):
                fh.write(f"O: * : {s2} : {o} {p:.6g}\n")
            for a, name in enumerate(names):
                for s in np.nonzero(self.R[a])[0]:
                    fh.write(f"R: {name} : {s} : * : * {self.R[a, s]:.6g}\n")


def solve(pomdp_path: str | Path, policy_path: str | Path, pomdpsol: str | Path,
          timeout: float = 300.0, precision: float = 1.0, memory_mb: int = 4000) -> str:
    """Run SARSOP's pomdpsol; returns its log."""
    cmd = [str(pomdpsol), str(pomdp_path), "--timeout", str(timeout), "--precision", str(precision),
           "--memory", str(memory_mb), "-o", str(policy_path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not Path(policy_path).exists():
        raise RuntimeError(f"pomdpsol failed ({result.returncode}):\n{result.stdout}\n{result.stderr}")
    return result.stdout


def load_alpha_vectors(policy_path: str | Path, n_states: int) -> tuple[np.ndarray, np.ndarray]:
    """Parse a SARSOP .policy file into (alphas [n_vectors x n_states], actions [n_vectors])."""
    root = ET.parse(policy_path).getroot()
    alphas, actions = [], []
    for vector in root.iter():
        if vector.tag == "Vector":
            values = np.array(vector.text.split(), dtype=float)
        elif vector.tag == "SparseVector":
            values = np.zeros(n_states)
            for entry in vector.iter("Entry"):
                index, value = entry.text.split()
                values[int(index)] = float(value)
        else:
            continue
        alphas.append(values)
        actions.append(int(vector.attrib["action"]))
    return np.array(alphas), np.array(actions)


class SarsopAgent:
    """Belief-tracking agent that executes a SARSOP policy in the continuous env."""

    def __init__(self, pomdp: DiscretePOMDP, alphas: np.ndarray, alpha_actions: np.ndarray, name: str = "sarsop"):
        self.pomdp = pomdp
        self.ab = pomdp.ab
        self.alphas = alphas
        self.alpha_actions = alpha_actions
        self.name = name
        self.controller = MacroController(self.ab)
        self.T_transposed = [t.T.tocsr() for t in pomdp.T]
        self.O_columns = pomdp.O.tocsc()

    def reset(self, env: RoadsterPOMDPEnv, observation: Observation, info: dict) -> None:
        self.y0 = float(observation.ego_position[1])
        self.steps_left = 0
        self.belief = self._initial_belief(self.ab.observe(observation, self.y0))
        self.last_action = None

    def _initial_belief(self, obs_index: int) -> np.ndarray:
        likelihood = self.O_columns[:, obs_index].toarray().ravel()
        # Any pre-encounter state, theta ~ prior; the observation pins k, e, j and o.
        prior = np.zeros(self.ab.n_states)
        theta_of_state = (np.arange(self.ab.n_pre) // 2) % len(THETAS)
        prior[: self.ab.n_pre] = THETA_PRIOR[theta_of_state]
        belief = prior * likelihood
        if belief.sum() == 0:
            belief = likelihood
        return belief / belief.sum()

    def _update(self, action: int, obs_index: int) -> None:
        predicted = self.T_transposed[action] @ self.belief
        belief = predicted * self.O_columns[:, obs_index].toarray().ravel()
        total = belief.sum()
        # An observation the model thought impossible: restart from the observation alone.
        self.belief = belief / total if total > 1e-12 else self._initial_belief(obs_index)

    def act(self, observation: Observation) -> np.ndarray:
        if self.steps_left == 0:
            obs_index = self.ab.observe(observation, self.y0)
            if self.last_action is not None:
                self._update(self.last_action, obs_index)
            action = int(self.alpha_actions[np.argmax(self.alphas @ self.belief)])
            self.controller.start(action, observation, self.y0)
            self.last_action = action
            self.steps_left = self.controller.steps_per_macro
        self.steps_left -= 1
        return self.controller.acceleration(observation)

    def type_belief(self) -> dict[str, float]:
        """Marginal P(opponent type), merging random_left/right into 'random'."""
        b = self.belief[: self.ab.n_pre].reshape(-1, len(THETAS), 2).sum(axis=(0, 2))
        total = b.sum()
        if total <= 0:  # encounter over: the type no longer matters for the policy
            return getattr(self, "_last_type_belief", {t: 1 / 3 for t in ADVERSARY_TYPES})
        b = b / total
        self._last_type_belief = {"straight": b[0], "random": b[1] + b[2], "adversarial": b[3]}
        return self._last_type_belief


def qmdp_alpha_vectors(pomdp: DiscretePOMDP, tolerance: float = 1e-3, max_iterations: int = 5000):
    """QMDP baseline: one alpha vector per action, Q(s, a) of the fully observable MDP.

    Same (alphas, actions) format as ``load_alpha_vectors``, so ``SarsopAgent``
    runs it unchanged. QMDP assumes the state becomes fully known after one
    step, so it never takes actions purely to gather information, which makes
    it a useful contrast with SARSOP.
    """
    gamma = pomdp.model.config.discount
    value = np.zeros(pomdp.ab.n_states)
    for _ in range(max_iterations):
        q = np.stack([pomdp.R[a] + gamma * (pomdp.T[a] @ value) for a in range(pomdp.n_actions)])
        new_value = q.max(axis=0)
        if np.max(np.abs(new_value - value)) < tolerance:
            value = new_value
            break
        value = new_value
    q = np.stack([pomdp.R[a] + gamma * (pomdp.T[a] @ value) for a in range(pomdp.n_actions)])
    return q, np.arange(pomdp.n_actions)
