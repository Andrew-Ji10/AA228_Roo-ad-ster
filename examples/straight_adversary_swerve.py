"""Demo: swerve right when a straight-line adversary gets close, then return."""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roodster import animate_trajectory, animate_trajectory_3d, RoadsterPOMDPEnv, save_trajectory  # noqa: E402
from roodster.Policies import StraightPolicy, SwerveWhenClosePolicy  # noqa: E402


def main() -> None:
    actor_policy = SwerveWhenClosePolicy(
        trigger_distance=60.0,
        dodge_offset=-5.0,
    )
    adversary_policy = StraightPolicy()
    env = RoadsterPOMDPEnv(
        actor_policy=actor_policy,
        adversary_policy=adversary_policy,
        seed=7,
    )

    observation, info = env.reset()
    worlds = [info["true_state"]]

    for step in range(env.simulator.config.max_steps):
        observation, reward, terminated, truncated, info = env.step()
        worlds.append(info["true_state"])
        if terminated or truncated:
            break

    output_path = ROOT / "swerve_demo.png"
    save_trajectory(worlds, output_path)
    animation_path = ROOT / "swerve_demo.gif"
    animate_trajectory(worlds, animation_path, trail_length=35, interval_ms=60)
    animation_3d_path = ROOT / "swerve_demo_3d.gif"
    animate_trajectory_3d(worlds, animation_3d_path, trail_length=35, interval_ms=60)
    print(f"steps: {step + 1}")
    print(f"collision: {info['collision']}")
    print(f"reached end: {info['reached_end']}")
    print(f"final distance: {info['distance']:.2f} m")
    print(f"saved: {output_path}")
    print(f"saved animation: {animation_path}")
    print(f"saved 3D animation: {animation_3d_path}")


if __name__ == "__main__":
    main()
