"""Matplotlib visualization utilities for simulator rollouts."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch, Polygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .models import WorldState
from .simulator import SimulatorConfig

_ROAD = SimulatorConfig()
LANE_CENTERS = (-4.0, 0.0, 4.0)
LANE_WIDTH = 4.0
# Draw order: road below everything, then markings, then goal, trails, cars.
Z_ROAD, Z_MARKING, Z_GOAL, Z_TRAIL, Z_CAR, Z_ARROW = 0, 1, 3, 4, 5, 6
# 3D arrow lengths in box units (the x axis is 4 units long).
ACCEL_ARROW = 0.35  # at 1G
VEL_ARROW = 0.6     # at max speed


def draw_road_2d(
    ax,
    y_min: float = _ROAD.y_min,
    y_max: float = _ROAD.y_max,
    lane_centers: tuple[float, ...] = LANE_CENTERS,
    lane_width: float = LANE_WIDTH,
) -> None:
    """Draw the top-down road: shoulders, lanes, dividers and corridor edges."""
    lane_lo = min(lane_centers) - lane_width / 2
    lane_hi = max(lane_centers) + lane_width / 2
    ax.axhspan(y_min, y_max, color="0.88", zorder=Z_ROAD, linewidth=0)
    ax.axhspan(lane_lo, lane_hi, color="0.62", zorder=Z_ROAD, linewidth=0)
    for y in (c + lane_width / 2 for c in lane_centers[:-1]):
        ax.axhline(y, color="gold", linestyle=(0, (6, 6)), linewidth=1.2, zorder=Z_MARKING)
    for y in (lane_lo, lane_hi):
        ax.axhline(y, color="white", linewidth=1.5, zorder=Z_MARKING)
    for y in (y_min, y_max):
        ax.axhline(y, color="0.3", linestyle=":", linewidth=1.0, zorder=Z_MARKING)


def draw_road_3d(
    ax,
    x_range: tuple[float, float],
    y_min: float = _ROAD.y_min,
    y_max: float = _ROAD.y_max,
    lane_centers: tuple[float, ...] = LANE_CENTERS,
    lane_width: float = LANE_WIDTH,
) -> None:
    """Draw the ground plane at z=0 with lane markings and corridor edges."""
    x0, x1 = x_range
    xx, yy = np.meshgrid([x0, x1], [y_min, y_max])
    ax.plot_surface(xx, yy, np.zeros_like(xx), color="0.55", alpha=0.25, shade=False, zorder=Z_ROAD)
    # Paved lanes, a little darker than the shoulder.
    lane_lo = min(lane_centers) - lane_width / 2
    lane_hi = max(lane_centers) + lane_width / 2
    xx, yy = np.meshgrid([x0, x1], [lane_lo, lane_hi])
    ax.plot_surface(xx, yy, np.zeros_like(xx), color="0.3", alpha=0.35, shade=False, zorder=Z_ROAD)
    dividers = [c + lane_width / 2 for c in lane_centers[:-1]]
    for y in dividers:
        ax.plot([x0, x1], [y, y], [0, 0], color="gold", linestyle=(0, (6, 6)), linewidth=1.2, zorder=Z_MARKING)
    for y in (lane_lo, lane_hi):
        ax.plot([x0, x1], [y, y], [0, 0], color="white", linewidth=1.5, zorder=Z_MARKING)
    for y in (y_min, y_max):
        ax.plot([x0, x1], [y, y], [0, 0], color="0.2", linestyle=":", linewidth=1.0, zorder=Z_MARKING)


# --- low-poly two-seat roadster ---------------------------------------------------------
# Body coordinates: x forward, y left, z up; overall length 1. An original generic
# sports-car shape (no logos). Cars are drawn with *equal on-screen proportions*
# (the plot axes are scaled very differently) and sized so the drawn width matches
# CAR_WIDTH_M along y, which keeps sideways clearances honest; length along x is
# therefore exaggerated relative to the real ~4.2 m.
CAR_WIDTH_M = 1.9
_CAR_HALF_WIDTH = 0.23  # in body units (length 1)
# Wedge-shaped roadster. Each station is a six-sided cross-section:
#   (x, rocker half-width, shoulder half-width, roof half-width, z_rocker, z_shoulder, z_roof)
# Profile proportions follow a measured 2028 Roadster surface model: long low nose,
# roof peak just behind the middle, fastback sloping to a tall rounded tail.
_STATIONS = [
    (-0.50, 0.16, 0.19, 0.12, 0.07, 0.15, 0.19),
    (-0.43, 0.20, 0.23, 0.14, 0.05, 0.15, 0.22),
    (-0.26, 0.20, 0.23, 0.14, 0.04, 0.14, 0.25),
    (-0.06, 0.20, 0.23, 0.14, 0.04, 0.13, 0.267),
    (0.04, 0.20, 0.23, 0.15, 0.04, 0.13, 0.245),   # windshield top edge
    (0.14, 0.20, 0.23, 0.16, 0.04, 0.13, 0.22),
    (0.24, 0.195, 0.22, 0.165, 0.04, 0.125, 0.185),  # windshield base / cowl
    (0.31, 0.19, 0.21, 0.17, 0.04, 0.12, 0.16),
    (0.44, 0.15, 0.17, 0.13, 0.05, 0.10, 0.12),
    (0.50, 0.09, 0.11, 0.07, 0.06, 0.08, 0.085),
]
_WINDOW_X = (-0.26, 0.24)      # side windows: from the B-pillar forward to meet the windshield
_WINDSHIELD_X = (0.04, 0.24)  # windshield: from just ahead of the roof peak down to the cowl
_BELT = (0.35, 0.3)  # window bottom: fraction of the way from shoulder to roof (height, inset)
_TOP_OUTLINE = (
    [(x, -w) for x, _, w, *_ in _STATIONS] + [(x, w) for x, _, w, *_ in reversed(_STATIONS)]
)
_TOP_CABIN = (  # windshield seen from above
    [(x, -t) for x, _, _, t, *_ in _STATIONS if _WINDSHIELD_X[0] <= x <= _WINDSHIELD_X[1]]
    + [(x, t) for x, _, _, t, *_ in reversed(_STATIONS) if _WINDSHIELD_X[0] <= x <= _WINDSHIELD_X[1]]
)


def _ring(x, w_rocker, w_shoulder, w_roof, z_rocker, z_shoulder, z_roof):
    """Eight points around a cross-section, bottom left, over the roof, to bottom right.

    Bands between consecutive points: 0 lower side, 1 upper side below the window,
    2 side window, 3 roof, 4 side window, 5 below window, 6 lower side, 7 underside.
    """
    w_belt = w_shoulder - _BELT[1] * (w_shoulder - w_roof)
    z_belt = z_shoulder + _BELT[0] * (z_roof - z_shoulder)
    return [(x, -w_rocker, z_rocker), (x, -w_shoulder, z_shoulder), (x, -w_belt, z_belt), (x, -w_roof, z_roof),
            (x, w_roof, z_roof), (x, w_belt, z_belt), (x, w_shoulder, z_shoulder), (x, w_rocker, z_rocker)]


def _roadster_faces():
    """[(triangle, kind)] in body units; kind is 'body', 'glass' or 'wheel'."""
    rings = [_ring(*st) for st in _STATIONS]
    faces = []
    for (st_a, a), (st_b, b) in zip(zip(_STATIONS, rings), zip(_STATIONS[1:], rings[1:])):
        x_mid = (st_a[0] + st_b[0]) / 2
        side_window = _WINDOW_X[0] <= x_mid <= _WINDOW_X[1]
        windshield = _WINDSHIELD_X[0] <= x_mid <= _WINDSHIELD_X[1]
        n = len(a)
        for i in range(n):
            j = (i + 1) % n
            glass = (side_window and i in (2, 4)) or (windshield and i == 3)
            kind = "glass" if glass else "body"
            faces += [([a[i], a[j], b[j]], kind), ([a[i], b[j], b[i]], kind)]
    for ring in (rings[0], rings[-1]):  # tail and nose caps as triangle fans
        center = np.mean(ring, axis=0)
        faces += [([ring[i], ring[(i + 1) % len(ring)], center], "body") for i in range(len(ring))]
    angles = np.linspace(0, 2 * np.pi, 9)[:-1]
    for x in (-0.31, 0.31):  # round (octagonal) wheels
        for y in (-0.20, 0.20):
            outer = [(x + 0.075 * np.cos(a), y + np.sign(y) * 0.02, 0.075 + 0.075 * np.sin(a)) for a in angles]
            inner = [(px, py - np.sign(y) * 0.04, pz) for px, py, pz in outer]
            for i in range(8):
                k = (i + 1) % 8
                faces += [([outer[i], outer[k], inner[k]], "wheel"), ([outer[i], inner[k], inner[i]], "wheel")]
            faces.append((outer, "wheel"))
    return [(np.array(f, dtype=float), kind) for f, kind in faces]


_ROADSTER = _roadster_faces()
_LIGHT = np.array([0.3, -0.4, 0.87]) / np.linalg.norm([0.3, -0.4, 0.87])
_CAR_COLORS = {"glass": np.array([0.12, 0.14, 0.18]), "wheel": np.array([0.05, 0.05, 0.05])}


# Four downward cold-gas thruster nozzles under the car's corners (body units).
_NOZZLES = [(x, y) for x in (-0.33, 0.30) for y in (-0.15, 0.15)]


def _flame_faces(thrust_fraction: float, side_weights: tuple[float, float] = (1.0, 1.0)):
    """Cold-gas exhaust plumes (body units) for the given thrust as a fraction of
    max (2G): a translucent gray outer plume and a denser, shorter core under each
    nozzle (cold gas, so no flame). ``side_weights`` = (left, right) scales the
    left (y > 0) and right nozzles, e.g. to show a roll torque."""
    faces = []
    angles = np.linspace(0, 2 * np.pi, 9)
    for nx, ny in _NOZZLES:
        fraction = thrust_fraction * (side_weights[0] if ny > 0 else side_weights[1])
        if fraction <= 0.02:
            continue
        for radius, length, color in ((0.07, 0.14 + 0.46 * fraction, (0.86, 0.88, 0.91, 0.75)),
                                      (0.04, 0.08 + 0.26 * fraction, (0.98, 0.98, 1.00, 0.95))):
            apex = np.array([nx, ny, 0.04 - length])
            ring = [np.array([nx + radius * np.cos(a), ny + radius * np.sin(a), 0.04]) for a in angles]
            faces += [(np.array([ring[i], ring[i + 1], apex]), color) for i in range(8)]
    return faces


def _car_3d(position, velocity, color, meters_per_box, thrust: float = 0.0, max_thrust: float = 2 * _ROAD.gravity,
            roll: float = 0.0, side_weights: tuple[float, float] = (1.0, 1.0)):
    """Face vertices (data coords) and colors for a roadster at ``position``.

    Yaw follows the on-screen direction of travel; the car is otherwise level
    unless ``roll`` (radians about its long axis, through its middle) is given.
    When the cold-gas thrusters fire (``thrust`` > 0, in m/s^2), four gray exhaust
    plumes are drawn whose length scales with thrust (per side: ``side_weights``).
    """
    box_velocity = np.asarray(velocity, dtype=float) / meters_per_box
    yaw = np.arctan2(box_velocity[1], box_velocity[0]) if np.hypot(*box_velocity[:2]) > 1e-9 else 0.0
    length_box = CAR_WIDTH_M / meters_per_box[1] / (2 * _CAR_HALF_WIDTH)
    c, s_ = np.cos(yaw), np.sin(yaw)
    cr, sr = np.cos(roll), np.sin(roll)
    rot = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    pivot = np.array([0.0, 0.0, 0.13])  # roll about the body's middle, not its wheels
    body_color = np.array(to_rgb(color))
    origin = np.asarray(position, dtype=float) + pivot * length_box * meters_per_box
    verts, colors = [], []
    for face, kind in _ROADSTER:
        box = ((face - pivot) * length_box) @ rot.T
        normal = np.cross(box[1] - box[0], box[2] - box[0])
        n = np.linalg.norm(normal)
        shade = 0.55 + 0.45 * abs(normal @ _LIGHT) / n if n > 0 else 0.8
        base = body_color if kind == "body" else _CAR_COLORS[kind]
        verts.append(origin + box * meters_per_box)
        colors.append((*np.clip(base * shade, 0, 1), 1.0))
    if thrust > 0.05:
        for face, rgba in _flame_faces(min(thrust / max_thrust, 1.0), side_weights):
            verts.append(origin + (((face - pivot) * length_box) @ rot.T) * meters_per_box)
            colors.append(rgba)
    return verts, colors


def rocket_thrust(position, acceleration, gravity: float = _ROAD.gravity) -> float:
    """Upward rocket thrust (m/s^2) implied by a realized net acceleration: the
    rockets fire whenever the car is airborne or lifting off; thrust = a_z + g."""
    if position[2] <= 0.01 and acceleration[2] <= 0:
        return 0.0  # on the road: the ground, not the rockets, holds it up
    return max(0.0, float(acceleration[2]) + gravity)


def _car_2d(position, velocity, meters_per_pixel):
    """Top-view outline and cabin polygons (data coords) for a car at ``position``."""
    px_velocity = np.asarray(velocity[:2], dtype=float) / meters_per_pixel
    yaw = np.arctan2(px_velocity[1], px_velocity[0]) if np.hypot(*px_velocity) > 1e-9 else 0.0
    length_px = CAR_WIDTH_M / meters_per_pixel[1] / (2 * _CAR_HALF_WIDTH)
    c, s_ = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s_], [s_, c]])

    def place(outline):
        return np.asarray(position[:2], dtype=float) + (np.array(outline) * length_px) @ rot.T * meters_per_pixel
    return place(_TOP_OUTLINE), place(_TOP_CABIN)


def _per_frame_extras(worlds, rewards, observed_adversary):
    """Validate optional per-step data; return cumulative return per frame
    (frame 0 = 0) and observed opponent positions per frame (or None)."""
    returns = None
    if rewards is not None:
        if len(rewards) != len(worlds) - 1:
            raise ValueError("rewards must contain one reward per transition")
        returns = np.concatenate([[0.0], np.cumsum(rewards)])
    observed = None
    if observed_adversary is not None:
        if len(observed_adversary) != len(worlds):
            raise ValueError("observed_adversary must contain one position per state")
        observed = np.asarray(observed_adversary, dtype=float)
    return returns, observed


def world_to_array(world: WorldState) -> np.ndarray:
    """Return [ego_xyz, adversary_xyz] for one world state."""
    return np.stack([world.ego.position, world.adversary.position])


def plot_world(
    world: WorldState,
    ax=None,
    title: str = "Roadster state",
    trail: list[WorldState] | None = None,
    goal_x: float = 100.0,
    goal_y: float | None = None,
):
    """Plot the current world and optionally its previous states."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    draw_road_2d(ax)

    if trail:
        history = np.stack([world_to_array(previous) for previous in trail] + [world_to_array(world)])
        ax.plot(history[:, 0, 0], history[:, 0, 1], color="tab:blue", alpha=0.6, label="actor trail", zorder=Z_TRAIL)
        ax.plot(history[:, 1, 0], history[:, 1, 1], color="tab:red", alpha=0.6, label="adversary trail", zorder=Z_TRAIL)

    positions = world_to_array(world)
    if goal_y is None:
        goal_y = float(world.ego.position[1])
    ax.axvline(goal_x, color="tab:green", linestyle=":", linewidth=2, label=f"track end x={goal_x:g}", zorder=Z_GOAL)
    ax.scatter(goal_x, goal_y, color="tab:green", marker="*", s=180, label="nominal end", zorder=Z_GOAL)
    ax.scatter(positions[0, 0], positions[0, 1], s=100, label="actor", color="tab:blue", zorder=Z_CAR)
    ax.scatter(positions[1, 0], positions[1, 1], s=100, label="adversary", color="tab:red", zorder=Z_CAR)
    ax.plot(positions[:, 0], positions[:, 1], "k--", alpha=0.35, zorder=Z_TRAIL)
    ax.set_xlabel("Longitudinal position x")
    ax.set_ylabel("Lateral position y")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    return ax


def plot_trajectory(
    worlds: list[WorldState],
    ax=None,
    title: str = "Roadster trajectories",
    goal_x: float = 100.0,
    goal_y: float | None = None,
):
    """Plot actor and adversary trajectories from recorded world states."""
    if not worlds:
        raise ValueError("worlds must contain at least one state")
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    draw_road_2d(ax)

    positions = np.stack([world_to_array(world) for world in worlds])
    if goal_y is None:
        goal_y = float(worlds[0].ego.position[1])
    ax.axvline(goal_x, color="tab:green", linestyle=":", linewidth=2, label=f"track end x={goal_x:g}", zorder=Z_GOAL)
    ax.scatter(goal_x, goal_y, color="tab:green", marker="*", s=180, label="nominal end", zorder=Z_GOAL)
    ax.plot(positions[:, 0, 0], positions[:, 0, 1], label="actor", color="tab:blue", zorder=Z_TRAIL)
    ax.plot(positions[:, 1, 0], positions[:, 1, 1], label="adversary", color="tab:red", zorder=Z_TRAIL)
    ax.scatter(positions[0, :, 0], positions[0, :, 1], marker="o", color=["tab:blue", "tab:red"], zorder=Z_CAR)
    ax.scatter(positions[-1, :, 0], positions[-1, :, 1], marker="x", color=["tab:blue", "tab:red"], zorder=Z_CAR)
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


def save_position_components(
    worlds: list[WorldState],
    path: str | Path,
    dt: float = 0.1,
    goal_x: float = 100.0,
) -> None:
    """Save x(t), y(t), and z(t) plots for a rollout."""
    if not worlds:
        raise ValueError("worlds must contain at least one state")

    positions = np.stack([world_to_array(world) for world in worlds])
    times = np.arange(len(worlds)) * dt
    goal_y = float(worlds[0].ego.position[1])
    goal_z = float(worlds[0].ego.position[2])
    goals = [goal_x, goal_y, goal_z]
    labels = ["x: longitudinal", "y: lateral", "z: vertical"]

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for index, (ax, label, goal) in enumerate(zip(axes, labels, goals)):
        ax.plot(times, positions[:, 0, index], color="tab:blue", label="actor")
        ax.plot(times, positions[:, 1, index], color="tab:red", label="adversary")
        ax.axhline(goal, color="tab:green", linestyle=":", label=f"goal {goal:g}")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Roadster position components")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def animate_trajectory(
    worlds: list[WorldState],
    path: str | Path | None = None,
    trail_length: int = 30,
    interval_ms: int = 50,
    show: bool = False,
    rewards: list[float] | None = None,
    observed_adversary: list[np.ndarray] | None = None,
):
    """Animate a top-down rollout with a tail containing previous time steps.

    ``rewards`` (one per transition) adds a cumulative-return readout.
    ``observed_adversary`` (one per state) draws the actor's noisy observation
    of the opponent as a small grey dot. If ``path`` ends in ``.gif``, Pillow
    is used to save the animation.
    """
    if not worlds:
        raise ValueError("worlds must contain at least one state")
    if trail_length < 1:
        raise ValueError("trail_length must be positive")

    returns, observed = _per_frame_extras(worlds, rewards, observed_adversary)
    positions = np.stack([world_to_array(world) for world in worlds])
    padding = 5.0
    x_min, x_max = positions[:, :, 0].min(), positions[:, :, 0].max()
    y_min = min(positions[:, :, 1].min(), _ROAD.y_min) - 1.0
    y_max = max(positions[:, :, 1].max(), _ROAD.y_max) + 1.0
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.set_xlim(x_min - padding, x_max + padding)
    ax.set_ylim(y_min, y_max)
    draw_road_2d(ax)
    ax.set_xlabel("Longitudinal position x")
    ax.set_ylabel("Lateral position y")
    ax.set_title("Roadster collision-avoidance rollout")
    ax.grid(True, alpha=0.3)
    goal_y = float(worlds[0].ego.position[1])
    ax.axvline(100.0, color="tab:green", linestyle=":", linewidth=2, label="track end x=100", zorder=Z_GOAL)
    ax.scatter(100.0, goal_y, color="tab:green", marker="*", s=180, label="nominal end", zorder=Z_GOAL)

    velocities = np.stack([np.stack([w.ego.velocity, w.adversary.velocity]) for w in worlds])
    actor_tail, = ax.plot([], [], "-", color="tab:blue", alpha=0.7, zorder=Z_TRAIL)
    adversary_tail, = ax.plot([], [], "-", color="tab:red", alpha=0.7, zorder=Z_TRAIL)
    observed_point, = ax.plot([], [], "o", color="0.45", markersize=4, label="observed adversary",
                              zorder=Z_CAR + 1)
    time_text = ax.text(0.02, 0.93, "", transform=ax.transAxes, zorder=Z_ARROW)
    cars = []
    for color in ("tab:blue", "tab:red"):
        body = ax.add_patch(Polygon(np.zeros((3, 2)), closed=True, facecolor=color, edgecolor="black",
                                    linewidth=0.6, zorder=Z_CAR))
        cabin = ax.add_patch(Polygon(np.zeros((3, 2)), closed=True, facecolor="0.15", zorder=Z_CAR + 0.5))
        cars.append((body, cabin))
    handles, _ = ax.get_legend_handles_labels()
    handles += [Patch(color="tab:blue", label="actor"), Patch(color="tab:red", label="adversary")]
    ax.legend(handles=handles, loc="upper right", fontsize=8, ncol=3)
    fig.canvas.draw()  # finalize layout so pixel sizes are known
    extent = ax.get_window_extent()
    meters_per_pixel = np.array([np.diff(ax.get_xlim())[0] / extent.width,
                                 np.diff(ax.get_ylim())[0] / extent.height])

    def update(frame: int):
        start = max(0, frame - trail_length + 1)
        actor_history = positions[start:frame + 1, 0]
        adversary_history = positions[start:frame + 1, 1]
        for index, (body, cabin) in enumerate(cars):
            outline, cockpit = _car_2d(positions[frame, index], velocities[frame, index], meters_per_pixel)
            body.set_xy(outline)
            cabin.set_xy(cockpit)
        # Seen from above, the higher car (e.g. one jumping over the other) is on top.
        for rank, index in enumerate(np.argsort(positions[frame, :, 2], kind="stable")):
            body, cabin = cars[index]
            body.set_zorder(Z_CAR + 0.2 * rank)
            cabin.set_zorder(Z_CAR + 0.2 * rank + 0.1)
        actor_tail.set_data(actor_history[:, 0], actor_history[:, 1])
        adversary_tail.set_data(adversary_history[:, 0], adversary_history[:, 1])
        text = f"step: {frame}"
        if returns is not None:
            text += f"   return: {returns[frame]:.1f}"
        time_text.set_text(text)
        if observed is not None:
            observed_point.set_data([observed[frame, 0]], [observed[frame, 1]])
        artists = [actor_tail, adversary_tail, time_text, observed_point, *[p for car in cars for p in car]]
        # Blitting draws artists in the order returned (ignoring zorder), so sort them.
        return tuple(sorted(artists, key=lambda artist: artist.get_zorder()))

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
    actor_actions: list[np.ndarray] | None = None,
    adversary_actions: list[np.ndarray] | None = None,
    max_fuel: float = _ROAD.initial_fuel,
    max_speed: float = _ROAD.max_speed,
    rewards: list[float] | None = None,
    observed_adversary: list[np.ndarray] | None = None,
    type_beliefs: list[dict[str, float]] | None = None,
    actor_roll: list[float] | None = None,
    actor_side_weights: list[tuple[float, float]] | None = None,
):
    """Animate a rollout in 3D with trails, arrows and gauges over the road.

    ``actor_actions`` / ``adversary_actions`` are one acceleration per
    transition (m/s^2). Pass the *realized* acceleration
    (``info["actor_acceleration"]``), not the command: commanded downward
    acceleration on the road is cancelled by the ground and would draw arrows
    pointing into it. Velocity arrows are always drawn from the states.
    ``rewards`` (one per transition) adds a cumulative-return readout, and
    ``observed_adversary`` (one per state) draws the actor's noisy observation
    of the opponent as a small grey dot. ``type_beliefs`` (one dict of
    opponent-type probabilities per state, from belief-tracking agents such
    as SARSOP) adds a bar chart of the agent's belief.

    The axes are scaled very differently (x spans ~200 m, z only ~8 m), so
    arrows are drawn in box space: their on-screen direction matches the true
    3D direction and their length is proportional to magnitude
    (1G of acceleration ~ ``ACCEL_ARROW`` box units, max speed ~ ``VEL_ARROW``).
    """
    if not worlds:
        raise ValueError("worlds must contain at least one state")
    if trail_length < 1:
        raise ValueError("trail_length must be positive")
    if actor_actions is not None and len(actor_actions) != len(worlds) - 1:
        raise ValueError("actor_actions must contain one action per transition")
    if adversary_actions is not None and len(adversary_actions) != len(worlds) - 1:
        raise ValueError("adversary_actions must contain one action per transition")

    returns, observed = _per_frame_extras(worlds, rewards, observed_adversary)
    positions = np.stack([world_to_array(world) for world in worlds])
    velocities = np.stack([np.stack([w.ego.velocity, w.adversary.velocity]) for w in worlds])
    fuels = np.array([w.ego.fuel for w in worlds])
    padding = 5.0
    box_aspect = np.array([4.0, 1.3, 1.0])
    fig = plt.figure(figsize=(12, 5.5))
    ax = fig.add_subplot(111, projection="3d")
    # Matplotlib sorts 3D objects by average depth, which puts the road (z=0)
    # in front of cars driving on it. Use explicit zorder instead; nothing is
    # ever below the road, so it is always correct to draw it first.
    ax.computed_zorder = False
    # Enlarge the axes region itself rather than using set_box_aspect(zoom=...):
    # zoom scales the drawing but not the clip box, so data gets cut off.
    ax.set_position([-0.17, -0.22, 1.34, 1.44])
    x_range = (positions[:, :, 0].min() - padding, positions[:, :, 0].max() + padding)
    y_lo = min(positions[:, :, 1].min(), _ROAD.y_min) - 1.0
    y_hi = max(positions[:, :, 1].max(), _ROAD.y_max) + 1.0
    z_hi = max(positions[:, :, 2].max() + padding, 8.0)
    ax.set_xlim(*x_range)
    ax.set_ylim(y_lo, y_hi)
    ax.set_zlim(0.0, z_hi)
    ax.set_proj_type("ortho")
    ax.set_box_aspect(tuple(box_aspect))
    ax.view_init(elev=22, azim=-65)
    draw_road_3d(ax, x_range)
    ax.set_xlabel("x: longitudinal")
    ax.set_ylabel("y: lateral")
    ax.set_zlabel("z: vertical")
    fig.suptitle("3D Roadster collision-avoidance rollout", y=0.97)
    goal_y = float(worlds[0].ego.position[1])
    goal_z = float(worlds[0].ego.position[2])
    ax.plot(
        [100.0, 100.0],
        [_ROAD.y_min, _ROAD.y_max],
        [goal_z, goal_z],
        color="tab:green", linestyle=":", linewidth=2, label="track end x=100", zorder=Z_GOAL,
    )
    ax.scatter([100.0], [goal_y], [goal_z], color="tab:green", marker="*", s=180, label="nominal end",
               depthshade=False, zorder=Z_GOAL)

    # Meters of data per unit of box length on each axis, for isotropic arrows.
    meters_per_box = np.array([x_range[1] - x_range[0], y_hi - y_lo, z_hi]) / box_aspect

    def box_arrow(vector: np.ndarray, reference: float, box_length: float) -> np.ndarray:
        return np.asarray(vector, dtype=float) / reference * box_length * meters_per_box

    car_meshes = []
    for color in ("tab:blue", "tab:red"):
        mesh = Poly3DCollection([np.zeros((3, 3))], zorder=Z_CAR, linewidths=0.2, edgecolors=(0, 0, 0, 0.35))
        ax.add_collection3d(mesh)
        car_meshes.append((mesh, color))
    actor_tail, = ax.plot([], [], [], "-", color="tab:blue", alpha=0.7, zorder=Z_TRAIL)
    adversary_tail, = ax.plot([], [], [], "-", color="tab:red", alpha=0.7, zorder=Z_TRAIL)
    observed_point, = ax.plot([], [], [], "o", color="0.45", markersize=4, label="observed adversary",
                              zorder=Z_CAR + 1)
    ax.plot([], [], [], "-", color="0.25", linewidth=2.2, label="acceleration")
    ax.plot([], [], [], "-", color="0.25", linewidth=0.9, alpha=0.8, label="velocity")
    time_text = ax.text2D(0.03, 0.90, "", transform=fig.transFigure)
    accel_text = ax.text2D(0.03, 0.86, "", transform=fig.transFigure, fontsize=9)
    handles, _ = ax.get_legend_handles_labels()
    handles += [Patch(color="tab:blue", label="actor"), Patch(color="tab:red", label="adversary")]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.93), ncol=3, fontsize=9,
              bbox_transform=fig.transFigure)

    # Gauges for the actor (bottom-left, figure coordinates).
    def make_gauge(bottom: float, color: str, limit: float):
        gauge = fig.add_axes([0.05, bottom, 0.2, 0.025])
        gauge.set_xlim(0, limit)
        gauge.set_yticks([])
        gauge.tick_params(axis="x", labelsize=7, length=2, pad=1)
        gauge.barh([0], [limit], color="0.9", height=1.0)
        bar = gauge.barh([0], [0.0], color=color, height=1.0)[0]
        label = fig.text(0.05, bottom + 0.032, "", fontsize=9)
        return bar, label

    return_text = fig.text(0.05, 0.25, "", fontsize=10, fontweight="bold")
    belief_bars = None
    if type_beliefs is not None:
        if len(type_beliefs) != len(worlds):
            raise ValueError("type_beliefs must contain one belief per state")
        names = list(type_beliefs[0])
        belief_ax = fig.add_axes([0.075, 0.47, 0.085, 0.15])
        belief_ax.set_xlim(0, 1)
        belief_ax.set_title("belief: opponent type", fontsize=9)
        belief_ax.tick_params(labelsize=8)
        belief_bars = belief_ax.barh(names, [0.0] * len(names), color="tab:purple")
        belief_ax.invert_yaxis()

    speed_bar, speed_label = make_gauge(0.16, "tab:blue", max_speed)
    fuel_bar, fuel_label = make_gauge(0.07, "tab:orange", max_fuel)
    quivers: list = []

    def update(frame: int):
        start = max(0, frame - trail_length + 1)
        actor_history = positions[start:frame + 1, 0]
        adversary_history = positions[start:frame + 1, 1]
        actor = positions[frame, 0]
        adversary = positions[frame, 1]
        for index, (mesh, color) in enumerate(car_meshes):
            accelerations = actor_actions if index == 0 else adversary_actions
            thrust = 0.0
            if accelerations is not None and frame < len(accelerations):
                thrust = rocket_thrust(positions[frame, index], accelerations[frame])
            roll = actor_roll[frame] if index == 0 and actor_roll is not None else 0.0
            weights = (1.0, 1.0)
            if index == 0 and actor_side_weights is not None and frame < len(actor_side_weights):
                weights = actor_side_weights[frame]
            verts, colors = _car_3d(positions[frame, index], velocities[frame, index], color, meters_per_box, thrust,
                                    roll=roll, side_weights=weights)
            mesh.set_verts(verts)
            mesh.set_facecolor(colors)
        # Matplotlib draws whole collections in zorder, not by depth: put the car
        # nearer the camera on top (recomputed every frame, so it also follows the
        # view if the plot is rotated interactively).
        elev, azim = np.radians(ax.elev), np.radians(ax.azim)
        eye = np.array([np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)])
        lows = np.array([x_range[0], y_lo, 0.0])
        spans = np.array([x_range[1] - x_range[0], y_hi - y_lo, z_hi])
        depth = [((positions[frame, i] - lows) / spans * box_aspect) @ eye for i in range(2)]
        for rank, index in enumerate(np.argsort(depth)):
            car_meshes[index][0].set_zorder(Z_CAR + 0.1 * (rank + 1))
        actor_tail.set_data_3d(actor_history[:, 0], actor_history[:, 1], actor_history[:, 2])
        adversary_tail.set_data_3d(adversary_history[:, 0], adversary_history[:, 1], adversary_history[:, 2])
        time_text.set_text(f"step: {frame}")
        if returns is not None:
            return_text.set_text(f"cumulative reward: {returns[frame]:.1f}")
        if observed is not None:
            observed_point.set_data_3d([observed[frame, 0]], [observed[frame, 1]], [observed[frame, 2]])

        if belief_bars is not None:
            for bar, name in zip(belief_bars, names):
                bar.set_width(float(type_beliefs[frame][name]))

        speed = float(np.linalg.norm(velocities[frame, 0]))
        speed_bar.set_width(min(speed, max_speed))
        speed_label.set_text(f"actor speed {speed:5.1f} m/s  (vx {velocities[frame, 0, 0]:+.1f})")
        fuel_bar.set_width(max(0.0, fuels[frame]))
        fuel_label.set_text(f"propellant {fuels[frame]:4.1f} / {max_fuel:g}")

        for quiver in quivers:
            quiver.remove()
        quivers.clear()
        for position, velocity, color in ((actor, velocities[frame, 0], "tab:blue"),
                                          (adversary, velocities[frame, 1], "tab:red")):
            v = box_arrow(velocity, max_speed, VEL_ARROW)
            quivers.append(ax.quiver(*position, *v, color=color, linewidth=0.9, alpha=0.8,
                                     arrow_length_ratio=0.15, zorder=Z_ARROW))
        if actor_actions is not None and frame < len(actor_actions):
            a = np.asarray(actor_actions[frame])
            accel_text.set_text(f"actor acceleration (m/s^2): [{a[0]:+.1f}, {a[1]:+.1f}, {a[2]:+.1f}]")
            quivers.append(ax.quiver(*actor, *box_arrow(a, _ROAD.gravity, ACCEL_ARROW), color="tab:blue",
                                     linewidth=2.2, arrow_length_ratio=0.25, zorder=Z_ARROW))
        if adversary_actions is not None and frame < len(adversary_actions):
            a = np.asarray(adversary_actions[frame])
            quivers.append(ax.quiver(*adversary, *box_arrow(a, _ROAD.gravity, ACCEL_ARROW), color="tab:red",
                                     linewidth=2.2, arrow_length_ratio=0.25, zorder=Z_ARROW))
        return (*[mesh for mesh, _ in car_meshes], actor_tail, adversary_tail, time_text, accel_text,
                speed_bar, fuel_bar, speed_label, fuel_label, return_text, observed_point, *quivers,
                *(belief_bars or []))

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

