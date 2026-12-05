#!/bin/zsh
# Run the full experiment suite in parallel; results go to results/<tag>/ (default tag v2).
# Every training run and SARSOP solve is capped at 30 minutes of wall-clock time.
#
#   zsh examples/run_all.sh            # everything
#   TAG=v3 zsh examples/run_all.sh     # a fresh results/v3/
#   ONLY=rl zsh examples/run_all.sh    # only the RL agents (or ONLY=planners)
#
# Discrete planners: each grid's model is estimated once, then QMDP and SARSOP
# solve it in parallel. RL agents train in parallel with validation-based
# stopping where applicable. Each job logs to <folder>/run.log.

cd "$(dirname "$0")/.."
export MPLBACKEND=Agg PYTHONPATH=Src
TAG=${TAG:-v2}
OUT=results/$TAG
mkdir -p $OUT

planner() {  # planner <bin m> <sarsop timeout s> <episodes> [--jumps ...]
  local w=$1 timeout=$2 episodes=$3; shift 3
  local suffix=""; [[ $# -gt 0 ]] && suffix="_jumps0.25-0.35-0.5-0.7"
  local q=$OUT/qmdp_bin${w}${suffix} s=$OUT/sarsop_bin${w}${suffix}
  mkdir -p $q $s
  python3 -c "
from roodster.sarsop_agent import AbstractionConfig, estimate_model
jumps = (0.25, 0.35, 0.5, 0.7) if '$suffix' else None
m = estimate_model(AbstractionConfig(lateral_bin=$w, jump_burns=jumps), n_episodes=$episodes, progress=False)
m.save('$q/model.pkl'); m.save('$s/model.pkl')
" > $q/estimate.log 2>&1
  python3 examples/solve_sarsop.py --bin $w "$@" --solver qmdp --out $q > $q/run.log 2>&1 &
  python3 examples/solve_sarsop.py --bin $w "$@" --timeout $timeout --out $s > $s/run.log 2>&1 &
  wait
}

rl() {  # rl <folder> <command...>
  local d=$OUT/$1; shift
  mkdir -p $d
  "$@" --out $d > $d/run.log 2>&1
}

ONLY=${ONLY:-all}
if [[ $ONLY != rl ]]; then
# Swerve baseline (evaluation only).
mkdir -p $OUT/swerve_baseline
python3 -c "
from roodster.evaluation import PolicyAgent, evaluate, format_summary, render_episode
from roodster.Policies import SwerveWhenClosePolicy
agent = PolicyAgent(SwerveWhenClosePolicy(), name='swerve baseline')
s = evaluate(agent)
open('$OUT/swerve_baseline/evaluation.txt', 'w').write(format_summary(s) + '\n' + repr(s) + '\n')
for name, seed in [('straight', 0), ('random', 1), ('adversarial', 2)]:
    render_episode(agent, name, seed, '$OUT/swerve_baseline/' + name + '_seed_' + str(seed))
" > $OUT/swerve_baseline/run.log 2>&1 &

# Discrete planners.
planner 4 300 6000 &
planner 2 900 6000 &
planner 1 1800 6000 &
planner 2 900 12000 --jumps 0.25 0.35 0.5 0.7 &
planner 1 1800 12000 --jumps 0.25 0.35 0.5 0.7 &
fi

# RL: continuous control (no forward/backward), maneuvers, continuous maneuvers.
if [[ $ONLY != planners ]]; then
rl sac_continuous python3 examples/train_sac.py --steps 500000 &
rl ppo_continuous python3 examples/train_ppo.py --steps 1000000 --envs 4 &
rl sac_maneuvers python3 examples/train_macro.py --algo sac --steps 1000000 --eval-every 25000 --patience 6 &
rl ppo_maneuvers python3 examples/train_macro.py --algo ppo --steps 3000000 --eval-every 100000 --patience 5 --envs 4 &
rl sac_continuous_maneuvers python3 examples/train_macro.py --algo sac --continuous --steps 1000000 --eval-every 25000 --patience 6 &
rl ppo_continuous_maneuvers python3 examples/train_macro.py --algo ppo --continuous --steps 3000000 --eval-every 100000 --patience 5 --envs 4 &
fi

wait
echo "all experiments finished: $OUT"
