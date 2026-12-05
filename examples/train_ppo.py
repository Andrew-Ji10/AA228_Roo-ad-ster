"""Train PPO on the same environment as SAC, then evaluate and render.

Usage:
    python examples/train_ppo.py --steps 1000000            # all opponent types
    python examples/train_ppo.py --steps 1000000 --envs 8 --out results/ppo_1m

PPO is on-policy, so it needs more environment steps than SAC; it runs
``--envs`` environments in parallel processes to collect them quickly.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from roodster.evaluation import SB3Agent, evaluate, format_summary, render_episode  # noqa: E402
from roodster.Policies import ADVERSARY_TYPES  # noqa: E402
from roodster.sac_env import SACRoadsterEnv  # noqa: E402
from roodster.training import TimeLimit  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adversary", choices=["all", *ADVERSARY_TYPES], default="all")
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "ppo")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=30.0, help="wall-clock training cap")
    args = parser.parse_args()

    adversary_types = ADVERSARY_TYPES if args.adversary == "all" else (args.adversary,)
    args.out.mkdir(parents=True, exist_ok=True)
    env = make_vec_env(
        SACRoadsterEnv, n_envs=args.envs, seed=args.seed, vec_env_cls=SubprocVecEnv,
        env_kwargs={"adversary_types": adversary_types},
    )
    model = PPO(
        "MlpPolicy", env, seed=args.seed, verbose=0,
        n_steps=1024, batch_size=256, n_epochs=10, gamma=0.99, gae_lambda=0.95,
        learning_rate=3e-4, clip_range=0.2, tensorboard_log=str(args.out / "tensorboard"),
    )
    model.learn(total_timesteps=args.steps, callback=TimeLimit(args.max_minutes))
    model.save(args.out / "ppo_model")
    env.close()

    agent = SB3Agent(model, name=f"PPO {model.num_timesteps // 1000}k")
    summary = evaluate(agent)
    print(format_summary(summary))
    with open(args.out / "evaluation.txt", "w") as fh:
        fh.write(format_summary(summary) + "\n" + repr(summary) + "\n")
    if not args.no_render:
        for name, seed in [("straight", 0), ("random", 1), ("adversarial", 2)]:
            render_episode(agent, name, seed, args.out / f"{name}_seed_{seed}")
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
