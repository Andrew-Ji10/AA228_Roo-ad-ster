"""Small local SAC smoke test and visualization run."""

from pathlib import Path
import sys

import numpy as np
from stable_baselines3 import SAC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roodster.sac_env import SACRoadsterEnv  # noqa: E402
from roodster.visualization import (  # noqa: E402
    animate_trajectory,
    animate_trajectory_3d,
    save_position_components,
    save_trajectory,
)


OUTPUT = Path(__file__).resolve().parent / "500k_fixed_horizon"
TRAINING_STEPS = 500_000


def evaluate(model, adversary_name: str, seed: int):
    env = SACRoadsterEnv(
        adversary_types=(adversary_name,),
        seed=seed,
        randomize_reset=False,
    )
    observation, info = env.reset(seed=seed)
    worlds = [info["true_state"]]
    observed = [info["observed_adversary_position"]]
    rewards = []
    actor_actions = []
    adversary_actions = []
    total_reward = 0.0
    deviations = [0.0]
    min_distance = float(np.linalg.norm(
        info["true_state"].ego.position - info["true_state"].adversary.position
    ))

    for _ in range(env.base_env.simulator.config.max_steps):
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(action)
        worlds.append(info["true_state"])
        observed.append(info["observed_adversary_position"])
        rewards.append(info["raw_reward"])
        actor_actions.append(info["actor_acceleration"])
        adversary_actions.append(info["adversary_acceleration"])
        deviations.append(float(info["deviation"]))
        min_distance = min(min_distance, float(info["distance"]))
        total_reward += info["raw_reward"]
        if terminated or truncated:
            break

    prefix = OUTPUT / f"{adversary_name}_seed_{seed}"
    save_trajectory(worlds, f"{prefix}.png")
    save_position_components(worlds, f"{prefix}_positions.png", dt=env.base_env.simulator.config.dt)
    animate_trajectory(worlds, f"{prefix}_topdown.gif", trail_length=35, interval_ms=60,
                       rewards=rewards, observed_adversary=observed)
    animate_trajectory_3d(
        worlds,
        f"{prefix}.gif",
        trail_length=35,
        interval_ms=60,
        actor_actions=actor_actions,
        adversary_actions=adversary_actions,
        rewards=rewards,
        observed_adversary=observed,
    )
    env.close()
    return {
        "adversary": adversary_name,
        "seed": seed,
        "steps": len(worlds) - 1,
        "reward": total_reward,
        "max_deviation": max(deviations),
        "final_deviation": deviations[-1],
        "min_separation": min_distance,
        "fuel_left": info["fuel"],
        "collision": info["collision"],
        "survived": info["success"],
        "reached_end": info["reached_end"],
        "out_of_bounds": info["out_of_bounds"],
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    train_env = SACRoadsterEnv(
        seed=0,
        randomize_reset=True,
    )
    model = SAC(
        "MlpPolicy",
        train_env,
        seed=0,
        verbose=1,
        learning_starts=500,
        batch_size=64,
        tensorboard_log=str(OUTPUT / "tensorboard"),
    )
    model.learn(total_timesteps=TRAINING_STEPS)
    model.save(OUTPUT / "sac_small_scale_all_types")
    train_env.close()

    results = [
        evaluate(model, adversary_name, seed)
        for adversary_name, seed in [
            ("straight", 0),
            ("random", 1),
            ("adversarial", 2),
        ]
    ]
    with open(OUTPUT / "results.txt", "w", encoding="utf-8") as file:
        for result in results:
            file.write(f"{result}\n")
    print("\nEvaluation results:")
    for result in results:
        print(result)


if __name__ == "__main__":
    main()
