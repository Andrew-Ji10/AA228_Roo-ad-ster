"""Train PPO or SAC on the four 1-second maneuvers that QMDP / SARSOP use.

Usage:
    python examples/train_macro.py --algo sac --steps 1000000 --eval-every 25000 --patience 6
    python examples/train_macro.py --algo ppo --steps 3000000 --eval-every 100000
    (--steps is a cap on maneuver decisions, 1 s each; training usually stops earlier)
    python examples/train_macro.py --algo sac --continuous   # continuous maneuver parameters:
        # every 1 s choose a target lateral position (-6..6 m from the start lane) and a jump burn (0..0.7 s)

Same continuous observation as regular SAC/PPO, same maneuvers and controller
as SARSOP (2 m shifts), same discount per decision (0.98), evaluated on the
shared 150 episodes.

Training runs until convergence or --steps: every --eval-every decisions the
policy is scored on 150 *validation* episodes (seeds 5000+, disjoint from the
150 test episodes at seeds 1000+), the best checkpoint is kept, and training
stops after --patience checks without at least --min-delta improvement. The
best checkpoint is then scored on the test episodes.

Larger batches: SAC updates every 4 decisions on 1024-sample batches (4x fewer,
larger updates than the default 1-per-step on 256); PPO collects 8x1024
decisions per rollout and trains on 1024-sample minibatches.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3 import PPO, SAC  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from roodster.evaluation import evaluate, format_summary, render_episode  # noqa: E402
from roodster.training import TimeLimit  # noqa: E402
from roodster.macro_env import (  # noqa: E402
    ContinuousManeuverAgent,
    ContinuousManeuverEnv,
    MacroActionEnv,
    MacroSB3Agent,
)


class PlateauStop(BaseCallback):
    """Validate periodically, keep the best model, stop when validation plateaus."""

    def __init__(self, out: Path, eval_every: int, patience: int, min_delta: float, n_val: int = 150,
                 agent_cls=MacroSB3Agent):
        super().__init__()
        self.agent_cls = agent_cls
        self.out, self.eval_every, self.patience, self.min_delta, self.n_val = out, eval_every, patience, min_delta, n_val
        self.next_eval = eval_every
        self.best = -float("inf")
        self.stale = 0
        self.history = []

    def _on_step(self) -> bool:
        if self.num_timesteps < self.next_eval:
            return True
        self.next_eval += self.eval_every
        # 150 episodes: with 50, a single -1000 collision moves the mean by 20, so the
        # "best" checkpoint was partly picking lucky validation draws.
        score = evaluate(self.agent_cls(self.model), n_episodes=self.n_val, seed=5000)["mean_reward"]
        self.history.append((self.num_timesteps, score))
        self.logger.record("validation/mean_reward", score)
        improved = score > self.best + self.min_delta
        if score > self.best:
            self.best = score
            self.model.save(self.out / "best_model")
        self.stale = 0 if improved else self.stale + 1
        print(f"  {self.num_timesteps:>8} decisions: validation {score:7.1f} (best {self.best:7.1f}, "
              f"{self.stale}/{self.patience} without improvement)", flush=True)
        return self.stale < self.patience


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["ppo", "sac"], default="ppo")
    parser.add_argument("--steps", type=int, default=2_000_000, help="maximum maneuver decisions (1 s each)")
    parser.add_argument("--eval-every", type=int, default=25_000)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=2.0, help="validation improvement that resets patience")
    parser.add_argument("--envs", type=int, default=8, help="parallel envs (PPO only)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=30.0, help="wall-clock training cap")
    parser.add_argument("--continuous", action="store_true",
                        help="continuous maneuver parameters (target offset, jump burn) instead of 4 discrete maneuvers")
    args = parser.parse_args()

    kind = "continuous_maneuvers" if args.continuous else "maneuvers"
    out = args.out or ROOT / "results" / f"{args.algo}_{kind}"
    out.mkdir(parents=True, exist_ok=True)
    env_cls = ContinuousManeuverEnv if args.continuous else MacroActionEnv
    agent_cls = ContinuousManeuverAgent if args.continuous else MacroSB3Agent
    if args.algo == "ppo":
        env = make_vec_env(env_cls, n_envs=args.envs, seed=args.seed, vec_env_cls=SubprocVecEnv)
        model = PPO("MlpPolicy", env, seed=args.seed, verbose=0, gamma=0.98,
                    n_steps=1024, batch_size=1024, n_epochs=10, tensorboard_log=str(out / "tensorboard"))
    else:
        env = ContinuousManeuverEnv(seed=args.seed) if args.continuous else MacroActionEnv(seed=args.seed, continuous_scores=True)
        model = SAC("MlpPolicy", env, seed=args.seed, verbose=0, gamma=0.98, learning_starts=1000,
                    batch_size=1024, train_freq=4, gradient_steps=1, tensorboard_log=str(out / "tensorboard"))
    stopper = PlateauStop(out, args.eval_every, args.patience, args.min_delta, agent_cls=agent_cls)
    model.learn(total_timesteps=args.steps, callback=[stopper, TimeLimit(args.max_minutes)])
    model.save(out / f"{args.algo}_{kind}_model")
    env.close()
    trained = model.num_timesteps
    if (out / "best_model.zip").exists():
        model = (PPO if args.algo == "ppo" else SAC).load(out / "best_model")
    best_at = max(stopper.history, key=lambda h: h[1])[0] if stopper.history else trained
    with open(out / "validation.txt", "w") as fh:
        fh.writelines(f"{step}\t{score:.2f}\n" for step, score in stopper.history)
    print(f"trained {trained} decisions; best validation at {best_at}")

    label = "cont. maneuvers" if args.continuous else "maneuvers"
    agent = agent_cls(model, name=f"{args.algo.upper()} {label} (best @{best_at // 1000}k)")
    summary = evaluate(agent)
    print(format_summary(summary))
    with open(out / "evaluation.txt", "w") as fh:
        fh.write(format_summary(summary) + "\n" + repr(summary) + "\n")
    if not args.no_render:
        for name, seed in [("straight", 0), ("random", 1), ("adversarial", 2)]:
            render_episode(agent, name, seed, out / f"{name}_seed_{seed}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
