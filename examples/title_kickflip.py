"""Title-slide GIF: the actor kickflips over a straight-driving opponent.

    python examples/title_kickflip.py [--out results/v2/title_kickflip.gif]

Runs in the real simulator (standard head-on start, straight opponent): the actor
fires a 0.7 s full-power jump timed to peak as the cars pass, free-falls, and
fires a short cushioning burn before touchdown, so positions, propellant, reward
and the gauges are all genuine. While airborne it also fires a 0.4G attitude burn
from one side only (left while rising, right while falling), so plumes show
throughout the flip and its propellant use is real too. Two things are choreographed on top for show:
a 360-degree roll about the car's long axis while airborne, and an uneven split
of the (simulated) thrust between the left and right thrusters, left side
harder during takeoff (spinning up), right side harder during the cushion burn
(spinning down). Rendered with the same 3D renderer as every other GIF.
"""

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roodster.env import RoadsterPOMDPEnv  # noqa: E402
from roodster.visualization import animate_trajectory_3d  # noqa: E402

G = 9.81
BURN_STEPS = 7          # 0.7 s at 1G net upward (2G of thrust)
CUSHION_HEIGHT = 2.5    # m: start the landing burn below this while descending
CUSHION_NET = 0.35 * G  # net upward acceleration during the landing burn
ATTITUDE_NET = -0.6 * G  # while flipping: 0.4G of thrust from one side only (net still falling)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "v2" / "title_kickflip.gif")
    args = parser.parse_args()

    env = RoadsterPOMDPEnv(adversary_types=("straight",), randomize_reset=False)
    observation, info = env.reset(seed=0)
    # Cars close at 30 m/s from 160 m apart: they pass at t = 5.33 s. A 0.7 s burn
    # then 0.7 s of coasting peaks 1.4 s after takeoff, so take off at t = 3.93 s.
    takeoff_step = round((160.0 / 30.0 - 1.4) / 0.1)
    worlds, accels, rewards, observed = [info["true_state"]], [], [], [info["observed_adversary_position"]]
    phases = []  # per step: "burn", "coast", "cushion" or "ground"
    step = 0
    while True:
        z, vz = float(env.world.ego.position[2]), float(env.world.ego.velocity[2])
        if takeoff_step <= step < takeoff_step + BURN_STEPS:
            command, phase = np.array([0.0, 0.0, G]), "burn"
        elif z > 0 and vz < 0 and z < CUSHION_HEIGHT:
            command, phase = np.array([0.0, 0.0, CUSHION_NET]), "cushion"
        elif z > 0:
            # Attitude burn during the flip: left side while rising (spin up),
            # right side while falling (spin down).
            command, phase = np.array([0.0, 0.0, ATTITUDE_NET]), ("spin_up" if vz > 0 else "spin_down")
        else:
            command, phase = np.zeros(3), "ground"
        observation, reward, terminated, truncated, info = env.step(command)
        worlds.append(info["true_state"]); accels.append(info["actor_acceleration"])
        rewards.append(reward); observed.append(info["observed_adversary_position"]); phases.append(phase)
        step += 1
        if terminated or truncated:
            break

    airborne = [i for i, w in enumerate(worlds) if w.ego.position[2] > 0.01]
    t_up, t_down = airborne[0], airborne[-1] + 1   # frame indices of takeoff and touchdown
    # Roll: 360 degrees, smooth start and stop, over the airborne frames.
    roll = np.zeros(len(worlds))
    for i in range(len(worlds)):
        u = np.clip((i - t_up) / (t_down - t_up), 0.0, 1.0)
        roll[i] = 2 * np.pi * (u - np.sin(2 * np.pi * u) / (2 * np.pi))
    # Thruster balance (left, right): left harder while spinning up, right harder while spinning down;
    # during the attitude burns only one side fires, so each of its two nozzles carries double.
    side = {"burn": (1.0, 0.35), "spin_up": (2.0, 0.0), "spin_down": (0.0, 2.0), "cushion": (0.35, 1.0)}
    weights = [side.get(p, (1.0, 1.0)) for p in phases]

    animate_trajectory_3d(worlds, args.out, trail_length=35, interval_ms=60,
                          actor_actions=accels, rewards=rewards, observed_adversary=observed,
                          actor_roll=list(roll), actor_side_weights=weights)
    peak = max(w.ego.position[2] for w in worlds)
    gap = min(np.linalg.norm(w.ego.position - w.adversary.position) for w in worlds)
    print(f"saved {args.out}: {len(worlds)} frames, takeoff {t_up / 10:.1f} s, landing {t_down / 10:.1f} s, "
          f"peak {peak:.2f} m, closest approach {gap:.2f} m, collision {info['collision']}, "
          f"propellant left {env.world.ego.fuel:.1f}, return {sum(rewards):.1f}")


if __name__ == "__main__":
    main()
