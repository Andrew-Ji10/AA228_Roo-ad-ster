"""Re-render the three showcase episodes for every saved agent under results/.

Usage:
    python examples/rerender_all.py                 # all result folders, in parallel
    python examples/rerender_all.py sarsop_bin2 ... # only these folders

Detects the agent type from the files in each folder:
    roadster.policy + model.pkl      -> SARSOP (belief bars in the GIF)
    qmdp_* with model.pkl            -> QMDP
    *_continuous_maneuvers/best_model.zip -> continuous-maneuver SAC/PPO
    *maneuvers*/best_model.zip or *_maneuvers_model.zip -> discrete-maneuver SAC/PPO
    sac_model.zip / ppo_model.zip    -> continuous SAC/PPO (2-D actions only)
    swerve*                          -> the scripted swerve baseline
Folders can be nested, e.g. ``v2/sarsop_bin1``.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
EPISODES = [("straight", 0), ("random", 1), ("adversarial", 2)]


def load_agent(folder: Path):
    from stable_baselines3 import PPO, SAC
    from roodster.evaluation import SB3Agent
    from roodster.macro_env import ContinuousManeuverAgent, MacroSB3Agent
    from roodster.sarsop_agent import (DiscretePOMDP, EstimatedModel, SarsopAgent,
                                       load_alpha_vectors, qmdp_alpha_vectors)

    name = folder.name
    if name.startswith("swerve"):
        from roodster.evaluation import PolicyAgent
        from roodster.Policies import SwerveWhenClosePolicy
        return PolicyAgent(SwerveWhenClosePolicy(), name=name)
    algo = PPO if name.startswith("ppo") else SAC
    if (folder / "model.pkl").exists():
        pomdp = DiscretePOMDP(EstimatedModel.load(folder / "model.pkl"))
        if (folder / "roadster.policy").exists():
            alphas, actions = load_alpha_vectors(folder / "roadster.policy", pomdp.ab.n_states)
            return SarsopAgent(pomdp, alphas, actions, name=name)
        if name.startswith("qmdp"):
            alphas, actions = qmdp_alpha_vectors(pomdp)
            return SarsopAgent(pomdp, alphas, actions, name=name)
        return None  # model estimated but not solved yet
    if "continuous_maneuvers" in name and (folder / "best_model.zip").exists():
        return ContinuousManeuverAgent(algo.load(folder / "best_model.zip"), name=name)
    if "maneuvers" in name:
        for candidate in ("best_model.zip", f"{name.split('_')[0]}_maneuvers_model.zip"):
            if (folder / candidate).exists():
                return MacroSB3Agent(algo.load(folder / candidate), name=name)
    for candidate in ("sac_model.zip", "ppo_model.zip"):
        if (folder / candidate).exists():
            model = algo.load(folder / candidate)
            if model.action_space.shape == (2,):  # 3-D models were trained with speed control
                return SB3Agent(model, name=name)
    return None


def render_folder(folder: str) -> str:
    os.environ.setdefault("MPLBACKEND", "Agg")
    import warnings
    warnings.filterwarnings("ignore")
    from roodster.evaluation import render_episode

    path = ROOT / "results" / folder
    agent = load_agent(path)
    if agent is None:
        return f"skipped {folder} (no compatible agent)"
    for adversary, seed in EPISODES:
        render_episode(agent, adversary, seed, path / f"{adversary}_seed_{seed}")
    return f"rendered {folder}"


def main():
    folders = sys.argv[1:] or sorted(p.name for p in (ROOT / "results").iterdir() if p.is_dir())
    with ProcessPoolExecutor(max_workers=min(8, len(folders))) as pool:
        for message in pool.map(render_folder, folders):
            print(message, flush=True)


if __name__ == "__main__":
    main()
