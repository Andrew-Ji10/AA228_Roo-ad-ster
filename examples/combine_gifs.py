"""Combine an agent's straight / random / adversarial episode GIFs into one GIF.

Usage:
    python examples/combine_gifs.py v2/sac_continuous_maneuvers v2/sarsop_bin1 ...
    python examples/combine_gifs.py --layout stacked v2/sarsop_bin1    # three rows in sync

Default layout "sequence": the episodes one after another (straight, random,
adversarial), holding each episode's last frame briefly. A header bar over every
frame names the agent, the opponent type and the episode (1/3, 2/3, 3/3).
Writes results/<tag>/combined/<agent>_3d.gif and <agent>_topdown.gif.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageSequence

ROOT = Path(__file__).resolve().parents[1]
EPISODES = [("straight", 0), ("random", 1), ("adversarial", 2)]
SURFACE, INK, INK2 = (252, 252, 251), (11, 11, 11), (82, 81, 78)
HOLD_MS, LABEL_H = 800, 34
LABELS = {
    "sac_continuous_maneuvers": "SAC · continuous maneuvers",
    "ppo_continuous_maneuvers": "PPO · continuous maneuvers",
    "sac_maneuvers": "SAC · discrete maneuvers",
    "ppo_maneuvers": "PPO · discrete maneuvers",
    "sac_continuous": "SAC · continuous control",
    "ppo_continuous": "PPO · continuous control",
    "swerve_baseline": "Swerve baseline",
}


def label_for(name: str) -> str:
    if name in LABELS:
        return LABELS[name]
    for algo in ("sarsop", "qmdp"):
        if name.startswith(algo):
            grid = name.split("_bin")[1].split("_")[0]
            extra = ", 7 actions" if "jumps" in name else ""
            return f"{algo.upper()} · {grid} m grid{extra}"
    return name


def font(size: int):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except OSError:
        return ImageFont.load_default()


def frames_of(path: Path, width: int) -> tuple[list[Image.Image], int]:
    gif = Image.open(path)
    duration = gif.info.get("duration", 60)
    frames = [f.convert("RGB") for f in ImageSequence.Iterator(gif)]
    frames = [f.resize((width, round(f.height * width / f.width)), Image.LANCZOS) for f in frames]
    return frames, duration


def with_header(frame: Image.Image, agent: str, opponent: str, index: int) -> Image.Image:
    """The episode frame under a header bar naming the agent and the opponent type."""
    out = Image.new("RGB", (frame.width, frame.height + LABEL_H), SURFACE)
    draw = ImageDraw.Draw(out)
    draw.text((12, 6), agent, fill=INK, font=font(22))
    right = f"vs {opponent} opponent  \u00b7  {index}/3"
    tw = draw.textbbox((0, 0), right, font=font(22))[2]
    draw.text((frame.width - tw - 12, 6), right, fill=INK, font=font(22))
    draw.line([(0, LABEL_H - 1), (frame.width, LABEL_H - 1)], fill=(228, 227, 223), width=1)
    out.paste(frame, (0, LABEL_H))
    return out


def shared_palette(frames: list[Image.Image]) -> Image.Image:
    """One 256-colour palette sampled from a few frames: consistent colours, small files."""
    picks = sorted({0, len(frames) // 4, len(frames) // 2, (3 * len(frames)) // 4, len(frames) - 1})
    sample = Image.new("RGB", (frames[0].width, frames[0].height * len(picks)))
    for k, i in enumerate(picks):
        sample.paste(frames[i], (0, k * frames[0].height))
    return sample.quantize(colors=256, method=Image.Quantize.MEDIANCUT)


def combine(folder: str, kind: str, layout: str, width: int) -> Path:
    src = ROOT / "results" / folder
    name = Path(folder).name
    suffix = "" if kind == "3d" else "_topdown"
    episodes = [frames_of(src / f"{opp}_seed_{seed}{suffix}.gif", width) for opp, seed in EPISODES]
    agent = label_for(name)
    frames, durations = [], []
    if layout == "sequence":
        for index, ((ep_frames, duration), (opponent, _)) in enumerate(zip(episodes, EPISODES), 1):
            frames += [with_header(f, agent, opponent, index) for f in ep_frames]
            durations += [duration] * len(ep_frames)
            durations[-1] += HOLD_MS
    else:  # stacked: three labelled rows in sync; a shorter episode holds its last frame
        row_h = episodes[0][0][0].height + LABEL_H
        for i in range(max(len(f) for f, _ in episodes)):
            canvas = Image.new("RGB", (width, row_h * 3), SURFACE)
            draw = ImageDraw.Draw(canvas)
            for r, ((ep_frames, _), (opponent, _)) in enumerate(zip(episodes, EPISODES)):
                draw.text((12, r * row_h + 6), f"{agent}  vs  {opponent} opponent", fill=INK, font=font(22))
                canvas.paste(ep_frames[min(i, len(ep_frames) - 1)], (0, r * row_h + LABEL_H))
            frames.append(canvas)
            durations.append(episodes[0][1])
    palette = shared_palette(frames)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    out = ROOT / "results" / Path(folder).parent / "combined" / f"{name}_{kind}.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    return out


def job(args):
    folder, kind, layout = args
    return str(combine(folder, kind, layout, width=1000 if kind == "3d" else 900))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+", help="result folders under results/, e.g. v2/sarsop_bin1")
    parser.add_argument("--layout", choices=["sequence", "stacked"], default="sequence")
    args = parser.parse_args()
    tasks = [(folder, kind, args.layout) for folder in args.folders for kind in ("3d", "topdown")]
    with ProcessPoolExecutor(max_workers=min(8, len(tasks))) as pool:
        for path in pool.map(job, tasks):
            print("wrote", path)
