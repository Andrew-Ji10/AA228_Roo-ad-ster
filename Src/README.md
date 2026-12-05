# Roadster POMDP skeleton

## Environment setup

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Run a quick import check:

```bash
python -c "import numpy, pomdp_py; from roodster import RoadsterPOMDPEnv; print('setup ok')"
```

Run tests with:

```bash
pytest
```

## SAC training

Install the RL extras:

```bash
python -m pip install -e ".[dev,rl]"
```

Install experiment tracking when needed:

```bash
python -m pip install -e ".[tracking]"
wandb login
```

Train against random or aggressive adversaries:

```bash
python examples/train_sac.py --adversary random --steps 100000
python examples/train_sac.py --adversary aggressive --steps 100000

# With Weights & Biases monitoring
python examples/train_sac.py --adversary random --steps 100000 --wandb
```

The SAC wrapper uses continuous normalized actions in `[-1, 1]^3`, which it
rescales to simulator accelerations. It exposes the actor's noisy observation
as a 14-dimensional vector. At each reset the hidden adversary type
(`straight`, `random`, `adversarial`) is sampled uniformly and never observed;
pass `adversary_types=("adversarial",)` to train or evaluate against one type.

All current and future training/planning adapters should follow the same
Gymnasium-style contract: `reset()` returns `(observation, info)` and `step()`
returns `(observation, reward, terminated, truncated, info)`. Continuous SAC
uses `Box` action/observation spaces; future value-iteration and SARSOP
adapters can use discrete spaces while retaining this same lifecycle.

## Visualize a rollout

```bash
python - <<'PY'
import numpy as np
from roodster import Action, ContinuousRoadsterSimulator, save_trajectory

simulator = ContinuousRoadsterSimulator()
simulator.reset()
worlds = [simulator.world]

for _ in range(100):
    result = simulator.step(Action(np.array([0.0, 0.0, 0.0])),
                            Action(np.array([0.0, 0.0, 0.0])))
    worlds.append(result["world"])
    if result["terminated"] or result["truncated"]:
        break

save_trajectory(worlds, "trajectory.png")
print("saved trajectory.png")
PY
```

Run the threshold-swerve demo from the repository root:

```bash
source .venv/bin/activate
MPLBACKEND=Agg python examples/straight_adversary_swerve.py
```

This uses a straight-line adversary and an actor that switches into the right
lane when the observed separation is below its configured threshold. It saves
the static result to `swerve_demo.png` and the animated result to
`swerve_demo.gif`. The animation keeps a tail of the previous 35 time steps.

This is intentionally a small working baseline. The simulator loop exists so
you can run experiments immediately; the items below are the pieces to fill in
as you turn it into the final POMDP.

## What is already implemented

- NumPy vehicle state and action containers.
- Translation-only dynamics in a 200 x 25 x 25 m corridor: 1G cap on the
  commanded net acceleration (gravity excluded), gravity and a ground plane,
  and rocket propellant spent on liftoff and while airborne (`dynamics.py`).
- Ego and adversary vehicles moving toward one another.
- Noisy observations of the adversary.
- Hidden adversary type sampled per episode: straight, random dodge (commits
  to one direction), and adversarial (follows your lateral position with a
  0.5 s reaction delay).
- Spec reward in `reward.py`: ride smoothness, landing impact, propellant used, cross-track
  deviation from the starting trajectory, speed deviation, collision and
  out-of-bounds penalties.
- Fixed-length episodes: each lasts the nominal travel time to the end of the
  track (x = 100), ending early only on a collision or leaving the corridor.
  Time remaining is part of the observation.

## What to implement next

### 1. Make scenarios configurable

Edit `RoadsterPOMDPEnv.reset()` so it accepts or samples:

- initial positions and velocities;
- starting lanes;
- fuel levels;
- the adversary policy type.

Do not hard-code every experiment in `reset()` once you begin evaluation.

### 2. Complete the adversary model

In `policies.py`, implement meaningful policies for:

- continuing straight;
- braking;
- moving left;
- moving right;
- randomly selecting a maneuver.

The adversary type should remain in `WorldState` but should not appear in
`Observation`.

### 3. Improve the reward model

The reward lives in `reward.py` (`RewardConfig` holds the weights). Possible
additions: a minimum-clearance cost and the lawful-lane reward.

### 4. Add tests before adding a planner

Test that:

- zero acceleration preserves the intended motion;
- acceleration respects bounds;
- fuel never becomes negative;
- a known head-on trajectory eventually collides;
- a sufficient lateral maneuver avoids collision;
- observations differ from true state when noise is enabled;
- the hidden adversary type is not exposed in the observation.

### 5. Add the POMDP abstraction

After the simulator is stable, create `pomdp.py` with the corresponding
`pomdp_py` classes:

```text
State              -> WorldState
Action             -> Action
Observation        -> Observation
TransitionModel    -> dynamics.py
ObservationModel   -> env._observe()
RewardModel        -> reward.py
PolicyModel        -> available ego actions
```

The simulator is the ground-truth generative model. The `pomdp_py` classes
should call into it rather than duplicate the physics.

### 6. Add evaluation policies

Implement these in `policies.py` or a new `ego_policies.py`:

1. Continue straight.
2. Fixed-direction dodge.
3. Brake-first heuristic.
4. Belief-aware POMCP/MCTS policy.

Compare collision rate, minimum separation, fuel use, speed loss, and lateral
deviation over many random seeds.

Run a first episode from the repository root with:

```bash
PYTHONPATH=src python - <<'PY'
import numpy as np
from roodster import RoadsterPOMDPEnv

env = RoadsterPOMDPEnv(seed=0)
observation, info = env.reset()

for _ in range(5):
    observation, reward, terminated, truncated, info = env.step(np.zeros(3))
    print(info["distance"], reward)
    if terminated or truncated:
        break
PY
```

Next steps are to add randomized adversary types, configurable scenarios,
explicit action/observation spaces, and a `pomdp_py` wrapper.
