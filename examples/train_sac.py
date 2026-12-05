"""Train SAC against the hidden-type adversary mix, or a single type, then
evaluate on the shared 150 episodes and render.

Usage:
    python examples/train_sac.py --steps 500000                   # theta ~ uniform over all types
    python examples/train_sac.py --adversary adversarial --steps 500000 --out results/sac_adv
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3 import SAC  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from roodster.evaluation import SB3Agent, evaluate, format_summary, render_episode  # noqa: E402
from roodster.Policies import ADVERSARY_TYPES  # noqa: E402
from roodster.training import TimeLimit  # noqa: E402
from roodster.sac_env import SACRoadsterEnv  # noqa: E402


class RoadsterMetricsCallback(BaseCallback):
    """Forward simulator outcome metrics to SB3/W&B logging."""

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            for key in ("collision", "reached_end", "out_of_bounds", "success", "deviation", "fuel", "airborne"):
                if key in info:
                    self.logger.record(f"roadster/{key}", float(info[key]))
            for key, value in info.get("reward_terms", {}).items():
                self.logger.record(f"reward/{key}", float(value))
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adversary", choices=["all", *ADVERSARY_TYPES], default="all")
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--project", default="roodster-sac")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "sac")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=30.0, help="wall-clock training cap")
    args = parser.parse_args()

    adversary_types = ADVERSARY_TYPES if args.adversary == "all" else (args.adversary,)
    env = SACRoadsterEnv(adversary_types=adversary_types, seed=args.seed)
    callback = RoadsterMetricsCallback()
    run = None
    wandb_callback = None
    args.out.mkdir(parents=True, exist_ok=True)
    tensorboard_log = str(args.out / "tensorboard")

    if args.wandb:
        import wandb
        from wandb.integration.sb3 import WandbCallback

        run = wandb.init(
            project=args.project,
            config={
                "algorithm": "SAC",
                "adversary": args.adversary,
                "total_timesteps": args.steps,
                "seed": args.seed,
            },
            sync_tensorboard=True,
            save_code=True,
        )
        tensorboard_log = f"runs/{run.id}"
        wandb_callback = WandbCallback(
            model_save_path=f"models/{run.id}",
            verbose=2,
        )

    model = SAC("MlpPolicy", env, verbose=1, seed=args.seed, tensorboard_log=tensorboard_log)
    callbacks = [callback, TimeLimit(args.max_minutes)] + ([wandb_callback] if wandb_callback is not None else [])
    model.learn(total_timesteps=args.steps, callback=callbacks)
    model.save(args.out / "sac_model")
    env.close()
    if run is not None:
        run.finish()

    agent = SB3Agent(model, name=f"SAC {model.num_timesteps // 1000}k")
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
