"""Build a discrete POMDP from the simulator, solve it with SARSOP, evaluate it.

Usage (needs the compiled solver: `cd tools/sarsop/src && make pomdpsol`):
    python examples/solve_sarsop.py --bin 4          # lane-level (4 m slots)
    python examples/solve_sarsop.py --bin 2
    python examples/solve_sarsop.py --bin 1 --timeout 900
    python examples/solve_sarsop.py --bin 2 --solver qmdp   # QMDP baseline, no binary needed
    python examples/solve_sarsop.py --bin 2 --shifts 1 2 4  # 8 actions: stay, +-1/2/4 m, jump
    python examples/solve_sarsop.py --bin 2 --jumps 0.25 0.35 0.5 0.7  # 4 jump sizes (burn seconds)

Outputs go to results/sarsop_bin<W>/: the estimated model (model.pkl, reused
on reruns unless --re-estimate), the .pomdp file, SARSOP's .policy file and
log, evaluation.txt, and renders that include the belief over opponent type.
"""

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roodster.evaluation import evaluate, format_summary, render_episode  # noqa: E402
from roodster.sarsop_agent import (  # noqa: E402
    AbstractionConfig,
    DiscretePOMDP,
    EstimatedModel,
    SarsopAgent,
    estimate_model,
    load_alpha_vectors,
    qmdp_alpha_vectors,
    solve,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", type=float, default=4.0, help="lateral slot width in meters (4 = one lane)")
    parser.add_argument("--episodes", type=int, default=6000, help="simulator episodes for model estimation")
    parser.add_argument("--timeout", type=float, default=1800.0, help="SARSOP time limit in seconds (max 30 min)")
    parser.add_argument("--precision", type=float, default=1.0)
    parser.add_argument("--pomdpsol", type=Path, default=ROOT / "tools" / "sarsop" / "src" / "pomdpsol")
    parser.add_argument("--solver", choices=["sarsop", "qmdp"], default="sarsop")
    parser.add_argument("--shifts", type=float, nargs="+", default=None,
                        help="shift sizes in meters; each adds a left/right action pair")
    parser.add_argument("--jumps", type=float, nargs="+", default=None,
                        help="jump burn durations in seconds; each adds a jump action (0.5 s ~ 2.45 m peak)")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--re-estimate", action="store_true")
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()

    shifts = tuple(args.shifts) if args.shifts else None
    jumps = tuple(args.jumps) if args.jumps else None
    suffix = ("_shifts" + "-".join(f"{d:g}" for d in shifts) if shifts else "") + \
             ("_jumps" + "-".join(f"{b:g}" for b in jumps) if jumps else "")
    out = args.out or ROOT / "results" / f"{args.solver}_bin{args.bin:g}{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    config = AbstractionConfig(lateral_bin=args.bin, shifts=shifts, jump_burns=jumps)

    model_path = out / "model.pkl"
    if model_path.exists() and not args.re_estimate:
        model = EstimatedModel.load(model_path)
        print(f"loaded estimated model ({model.n_transitions} transitions)")
    else:
        t = time.time()
        model = estimate_model(config, n_episodes=args.episodes)
        model.save(model_path)
        print(f"estimated model from {args.episodes} episodes in {time.time() - t:.0f}s")

    t = time.time()
    pomdp = DiscretePOMDP(model)
    pomdp_path = out / "roadster.pomdp"
    pomdp.write_pomdp(pomdp_path)
    print(f"{pomdp.ab.n_states} states, {pomdp.ab.n_obs} observations; wrote {pomdp_path} in {time.time() - t:.0f}s")

    t = time.time()
    if args.solver == "qmdp":
        alphas, actions = qmdp_alpha_vectors(pomdp)
        print(f"QMDP solved in {time.time() - t:.0f}s")
    else:
        policy_path = out / "roadster.policy"
        log = solve(pomdp_path, policy_path, args.pomdpsol, timeout=args.timeout, precision=args.precision)
        (out / "sarsop.log").write_text(log)
        alphas, actions = load_alpha_vectors(policy_path, pomdp.ab.n_states)
        print(f"SARSOP finished in {time.time() - t:.0f}s: {len(alphas)} alpha vectors")
        print("\n".join(log.strip().splitlines()[-6:]))

    agent = SarsopAgent(pomdp, alphas, actions,
                        name=f"{args.solver.upper()} {args.bin:g} m" + (f", {config.n_actions} actions" if shifts or jumps else ""))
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
