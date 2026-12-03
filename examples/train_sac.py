"""Train SAC against a selected adversary policy.

Usage:
    python examples/train_sac.py --adversary random --steps 10000
    python examples/train_sac.py --adversary aggressive --steps 10000
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3 import SAC  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from roodster.Policies import AggressivePolicy, RandomPolicy  # noqa: E402
from roodster.sac_env import SACRoadsterEnv  # noqa: E402


class RoadsterMetricsCallback(BaseCallback):
    """Forward simulator outcome metrics to SB3/W&B logging."""

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            for key in ("collision", "reached_goal", "out_of_bounds", "success", "goal_distance", "goal_potential"):
                if key in info:
                    self.logger.record(f"roadster/{key}", float(info[key]))
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adversary", choices=["random", "aggressive"], default="random")
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--project", default="roodster-sac")
    args = parser.parse_args()

    if args.adversary == "random":
        factory = lambda seed: RandomPolicy(seed=seed)
    else:
        factory = lambda seed: AggressivePolicy()

    env = SACRoadsterEnv(adversary_policy_factory=factory, seed=args.seed)
    callback = RoadsterMetricsCallback()
    run = None
    wandb_callback = None
    tensorboard_log = None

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
    callbacks = [callback] + ([wandb_callback] if wandb_callback is not None else [])
    model.learn(total_timesteps=args.steps, callback=callbacks)
    output = ROOT / f"sac_{args.adversary}"
    model.save(output)
    env.close()
    if run is not None:
        run.finish()
    print(f"saved model: {output}")


if __name__ == "__main__":
    main()
