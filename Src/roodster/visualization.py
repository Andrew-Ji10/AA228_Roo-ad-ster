"""Matplotlib visualization utilities for simulator rollouts."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from .models import WorldState


def world_to_array(world: WorldState) -> np.ndarray:
    """Return [ego_xyz, adversary_xyz] for one world state."""
    return np.stack([world.ego.position, world.adversary.position])


def plot_world(
    world: WorldState,
    ax=None,
    title: str = "Roadster state",
    trail: list[WorldState] | None = None,
):
    """Plot the current world and optionally its previous states."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))

    if trail:
        history = np.stack([world_to_array(previous) for previous in trail] + [world_to_array(world)])
        ax.plot(history[:, 0, 0], history[:, 0, 1], color="tab:blue", alpha=0.45, label="actor trail")
        ax.plot(history[:, 1, 0], history[:, 1, 1], color="tab:red", alpha=0.45, label="adversary trail")

    positions = world_to_array(world)
    ax.scatter(positions[0, 0], positions[0, 1], s=100, label="actor", color="tab:blue")
    ax.scatter(positions[1, 0], positions[1, 1], s=100, label="adversary", color="tab:red")
    ax.plot(positions[:, 0], positions[:, 1], "k--", alpha=0.35)
    ax.set_xlabel("Longitudinal position x")
    ax.set_ylabel("Lateral position y")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    return ax


def plot_trajectory(worlds: list[WorldState], ax=None, title: str = "Roadster trajectories"):
    """Plot actor and adversary trajectories from recorded world states."""
    if not worlds:
        raise ValueError("worlds must contain at least one state")
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))

    positions = np.stack([world_to_array(world) for world in worlds])
    ax.plot(positions[:, 0, 0], positions[:, 0, 1], label="actor", color="tab:blue")
    ax.plot(positions[:, 1, 0], positions[:, 1, 1], label="adversary", color="tab:red")
    ax.scatter(positions[0, :, 0], positions[0, :, 1], marker="o", color=["tab:blue", "tab:red"])
    ax.scatter(positions[-1, :, 0], positions[-1, :, 1], marker="x", color=["tab:blue", "tab:red"])
    ax.set_xlabel("Longitudinal position x")
    ax.set_ylabel("Lateral position y")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    return ax


def save_trajectory(worlds: list[WorldState], path: str | Path) -> None:
    """Save a trajectory plot to a PNG/PDF/etc. based on the file extension."""
    fig, ax = plt.subplots(figsize=(10, 4))
    plot_trajectory(worlds, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def animate_trajectory(
    worlds: list[WorldState],
    path: str | Path | None = None,
    trail_length: int = 30,
    interval_ms: int = 50,
    show: bool = False,
):
    """Animate a rollout with a tail containing previous time steps.

    If ``path`` ends in ``.gif``, Pillow is used to save the animation. The
    returned ``FuncAnimation`` can also be displayed in a notebook.
    """
    if not worlds:
        raise ValueError("worlds must contain at least one state")
    if trail_length < 1:
        raise ValueError("trail_length must be positive")

    positions = np.stack([world_to_array(world) for world in worlds])
    padding = 5.0
    x_min, x_max = positions[:, :, 0].min(), positions[:, :, 0].max()
    y_min, y_max = positions[:, :, 1].min(), positions[:, :, 1].max()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.set_xlim(x_min - padding, x_max + padding)
    ax.set_ylim(y_min - padding, y_max + padding)
    ax.set_xlabel("Longitudinal position x")
    ax.set_ylabel("Lateral position y")
    ax.set_title("Roadster collision-avoidance rollout")
    ax.grid(True, alpha=0.3)

    actor_point, = ax.plot([], [], "o", color="tab:blue", markersize=10, label="actor")
    adversary_point, = ax.plot([], [], "o", color="tab:red", markersize=10, label="adversary")
    actor_tail, = ax.plot([], [], "-", color="tab:blue", alpha=0.5)
    adversary_tail, = ax.plot([], [], "-", color="tab:red", alpha=0.5)
    time_text = ax.text(0.02, 0.95, "", transform=ax.transAxes)
    ax.legend()

    def update(frame: int):
        start = max(0, frame - trail_length + 1)
        actor_history = positions[start:frame + 1, 0]
        adversary_history = positions[start:frame + 1, 1]
        actor_point.set_data([positions[frame, 0, 0]], [positions[frame, 0, 1]])
        adversary_point.set_data([positions[frame, 1, 0]], [positions[frame, 1, 1]])
        actor_tail.set_data(actor_history[:, 0], actor_history[:, 1])
        adversary_tail.set_data(adversary_history[:, 0], adversary_history[:, 1])
        time_text.set_text(f"step: {frame}")
        return actor_point, adversary_point, actor_tail, adversary_tail, time_text

    animation = FuncAnimation(
        fig,
        update,
        frames=len(worlds),
        interval=interval_ms,
        blit=True,
        repeat=False,
    )
    if path is not None:
        path = Path(path)
        if path.suffix.lower() == ".gif":
            animation.save(path, writer=PillowWriter(fps=max(1, int(1000 / interval_ms))))
        else:
            animation.save(path)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return animation


def animate_trajectory_3d(
    worlds: list[WorldState],
    path: str | Path | None = None,
    trail_length: int = 30,
    interval_ms: int = 50,
    show: bool = False,
):
    """Animate a rollout in 3D with x, y, z trails."""
    if not worlds:
        raise ValueError("worlds must contain at least one state")
    if trail_length < 1:
        raise ValueError("trail_length must be positive")

    positions = np.stack([world_to_array(world) for world in worlds])
    padding = 5.0
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlim(positions[:, :, 0].min() - padding, positions[:, :, 0].max() + padding)
    ax.set_ylim(positions[:, :, 1].min() - padding, positions[:, :, 1].max() + padding)
    ax.set_zlim(positions[:, :, 2].min() - padding, positions[:, :, 2].max() + padding)
    ax.set_xlabel("x: longitudinal")
    ax.set_ylabel("y: lateral")
    ax.set_zlabel("z: vertical")
    ax.set_title("3D Roadster collision-avoidance rollout")

    actor_point, = ax.plot([], [], [], "o", color="tab:blue", markersize=8, label="actor")
    adversary_point, = ax.plot([], [], [], "o", color="tab:red", markersize=8, label="adversary")
    actor_tail, = ax.plot([], [], [], "-", color="tab:blue", alpha=0.5)
    adversary_tail, = ax.plot([], [], [], "-", color="tab:red", alpha=0.5)
    time_text = ax.text2D(0.02, 0.95, "", transform=ax.transAxes)
    ax.legend()

    def update(frame: int):
        start = max(0, frame - trail_length + 1)
        actor_history = positions[start:frame + 1, 0]
        adversary_history = positions[start:frame + 1, 1]
        actor = positions[frame, 0]
        adversary = positions[frame, 1]
        actor_point.set_data_3d([actor[0]], [actor[1]], [actor[2]])
        adversary_point.set_data_3d([adversary[0]], [adversary[1]], [adversary[2]])
        actor_tail.set_data_3d(actor_history[:, 0], actor_history[:, 1], actor_history[:, 2])
        adversary_tail.set_data_3d(adversary_history[:, 0], adversary_history[:, 1], adversary_history[:, 2])
        time_text.set_text(f"step: {frame}")
        return actor_point, adversary_point, actor_tail, adversary_tail, time_text

    animation = FuncAnimation(
        fig, update, frames=len(worlds), interval=interval_ms,
        blit=False, repeat=False,
    )
    if path is not None:
        path = Path(path)
        if path.suffix.lower() == ".gif":
            animation.save(path, writer=PillowWriter(fps=max(1, int(1000 / interval_ms))))
        else:
            animation.save(path)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return animation

