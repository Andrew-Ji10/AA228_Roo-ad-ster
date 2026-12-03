"""Small local SAC smoke test and visualization run."""

from pathlib import Path
import sys

import numpy as np
from stable_baselines3 import SAC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roodster.Policies import AggressivePolicy, RandomPolicy, StraightPolicy  # noqa: E402
from roodster.sac_env import SACRoadsterEnv  # noqa: E402
from roodster.visualization import animate_trajectory_3d, save_position_components, save_trajectory  # noqa: E402


OUTPUT = Path(__file__).resolve().parent / "10k_goal_distance"
TRAINING_STEPS = 10_000


def make_factory(name):
    if name == "straight":
        return lambda seed: StraightPolicy()
    if name == "random":
        return lambda seed: RandomPolicy(seed=seed)
    if name == "aggressive":
        return lambda seed: AggressivePolicy()
    raise ValueError(name)


def evaluate(model, adversary_name: str, seed: int):
    env = SACRoadsterEnv(
        adversary_policy_factory=make_factory(adversary_name),
        seed=seed,
        randomize_reset=False,
    )
    observation, info = env.reset(seed=seed)
    worlds = [info["true_state"]]
    actor_actions = []
    adversary_actions = []
    total_reward = 0.0
    goal_distances = [float(np.linalg.norm(
        info["true_state"].ego.position - env.base_env.simulator.goal_position
    ))]

    for _ in range(env.base_env.simulator.config.max_steps):
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(action)
        worlds.append(info["true_state"])
        actor_actions.append(info["actor_action"])
        adversary_actions.append(info["adversary_action"])
        goal_distances.append(float(info["goal_distance"]))
        total_reward += reward
        if terminated or truncated:
            break

    prefix = OUTPUT / f"{adversary_name}_seed_{seed}"
    save_trajectory(worlds, f"{prefix}.png")
    save_position_components(worlds, f"{prefix}_positions.png", dt=env.base_env.simulator.config.dt)
    animate_trajectory_3d(
        worlds,
        f"{prefix}.gif",
        trail_length=35,
        interval_ms=60,
        actor_actions=actor_actions,
        adversary_actions=adversary_actions,
    )
    env.close()
    return {
        "adversary": adversary_name,
        "seed": seed,
        "steps": len(worlds) - 1,
        "reward": total_reward,
        "initial_goal_distance": goal_distances[0],
        "minimum_goal_distance": min(goal_distances),
        "final_goal_distance": goal_distances[-1],
        "collision": info["collision"],
        "reached_goal": info["reached_goal"],
        "out_of_bounds": info["out_of_bounds"],
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    train_env = SACRoadsterEnv(
        adversary_policy_factory=make_factory("random"),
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
    model.save(OUTPUT / "sac_small_scale_random")
    train_env.close()

    results = [
        evaluate(model, adversary_name, seed)
        for adversary_name, seed in [
            ("straight", 0),
            ("random", 1),
            ("aggressive", 2),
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
