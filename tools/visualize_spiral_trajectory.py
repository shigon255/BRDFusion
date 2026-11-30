#!/usr/bin/env python3
"""Visualize eval.py spiral camera trajectories in camera-local coordinates."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _normalize(vec: np.ndarray) -> np.ndarray:
    return vec / (np.linalg.norm(vec) + 1e-8)


def _load_anchor_c2w(path: str | None) -> np.ndarray:
    if path is None:
        return np.eye(4, dtype=np.float64)
    anchor_path = Path(path)
    if anchor_path.suffix == ".npy":
        c2w = np.load(anchor_path)
    else:
        c2w = np.loadtxt(anchor_path)
    c2w = np.asarray(c2w, dtype=np.float64)
    if c2w.shape != (4, 4):
        raise ValueError(f"Expected a 4x4 camera-to-world matrix, got {c2w.shape} from {anchor_path}.")
    return c2w


def _canonical_trajectory_mode(mode: str) -> str:
    aliases = {"top_circle": "circle", "legacy_oval": "spiral"}
    mode = aliases.get(mode, mode)
    if mode not in {"circle", "spiral"}:
        raise ValueError(f"Unknown trajectory mode: {mode}")
    return mode


_CIRCLE_START_SIDE_TO_XY = {
    "top": (0.0, -1.0),
    "top_right": (1.0, -1.0),
    "right": (1.0, 0.0),
    "bottom_right": (1.0, 1.0),
    "bottom": (0.0, 1.0),
    "bottom_left": (-1.0, 1.0),
    "left": (-1.0, 0.0),
    "top_left": (-1.0, -1.0),
}


def _circle_start_xy(start_side: str) -> tuple[float, float]:
    try:
        return _CIRCLE_START_SIDE_TO_XY[start_side]
    except KeyError as exc:
        valid = ", ".join(_CIRCLE_START_SIDE_TO_XY)
        raise ValueError(f"--circle_start_side must be one of [{valid}], got {start_side!r}.") from exc


def _look_at_forward(anchor_c2w: np.ndarray, position: np.ndarray, target: np.ndarray) -> np.ndarray:
    del anchor_c2w
    return _normalize(target - position)


def _trajectory(
    anchor_c2w: np.ndarray,
    trajectory_mode: str,
    frames: int,
    loops: float,
    radius_m: float,
    vertical_amplitude_m: float,
    down_bias_m: float,
    pitch_mode: str,
    circle_start_side: str,
    circle_radius_right_m: float | None,
    circle_radius_down_m: float | None,
    target_distance_m: float,
) -> dict[str, np.ndarray]:
    trajectory_mode = _canonical_trajectory_mode(trajectory_mode)
    right = anchor_c2w[:3, 0]
    down = anchor_c2w[:3, 1]
    forward = anchor_c2w[:3, 2]
    position = anchor_c2w[:3, 3]
    human_up = -down
    circle_radius_right_m = radius_m if circle_radius_right_m is None else circle_radius_right_m
    circle_radius_down_m = radius_m if circle_radius_down_m is None else circle_radius_down_m

    positions = []
    targets = []
    forwards = []
    for frame_idx in range(frames):
        if frame_idx == 0 or frame_idx == frames - 1:
            camera_pos = position.copy()
            target = position + target_distance_m * forward
            view_forward = forward.copy()
        else:
            s = frame_idx / float(frames - 1)
            theta = 2.0 * np.pi * loops * s
            envelope = np.sin(np.pi * s)

            if trajectory_mode == "circle":
                start_x, start_y = _circle_start_xy(circle_start_side)
                phi = np.arctan2(start_y, start_x) + theta
                current_x = circle_radius_right_m * np.cos(phi)
                current_y = circle_radius_down_m * np.sin(phi)
                start_offset = start_x * circle_radius_right_m * right + start_y * circle_radius_down_m * down
                current_offset = current_x * right + current_y * down
                camera_pos = position + current_offset - start_offset
                vertical_offset = (current_y - start_y * circle_radius_down_m) * down
                target = position + vertical_offset + target_distance_m * forward
            elif trajectory_mode == "spiral":
                offset = envelope * (
                    radius_m * np.cos(theta) * right
                    + vertical_amplitude_m * np.sin(theta) * down
                )
                down_bias = down_bias_m * envelope * down
                camera_pos = position + offset + down_bias
                target = position + target_distance_m * forward + down_bias
                if pitch_mode == "no_up":
                    height_delta = np.dot(target - camera_pos, human_up)
                    target = target - max(height_delta, 0.0) * human_up
            else:
                raise ValueError(f"Unknown trajectory mode: {trajectory_mode}")
            view_forward = _look_at_forward(anchor_c2w, camera_pos, target)

        positions.append(camera_pos)
        targets.append(target)
        forwards.append(view_forward)

    return {
        "positions": np.stack(positions, axis=0),
        "targets": np.stack(targets, axis=0),
        "forwards": np.stack(forwards, axis=0),
    }


def _axis_range(points: np.ndarray, pad_ratio: float = 0.2) -> tuple[list[float], list[float], list[float]]:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    center = 0.5 * (mins + maxs)
    radius = max(0.5 * (maxs - mins).max(), 1e-3) * (1.0 + pad_ratio)
    return (
        [float(center[0] - radius), float(center[0] + radius)],
        [float(center[1] - radius), float(center[1] + radius)],
        [float(center[2] - radius), float(center[2] + radius)],
    )


def _set_equal_3d(ax, points: np.ndarray) -> None:
    range_x, range_y, range_z = _axis_range(points, pad_ratio=0.0)
    ax.set_xlim(*range_x)
    ax.set_ylim(*range_y)
    ax.set_zlim(*range_z)


def _line_trace(name: str, start: np.ndarray, end: np.ndarray, color: str, width: int = 8):
    import plotly.graph_objects as go

    return go.Scatter3d(
        x=[start[0], end[0]],
        y=[start[1], end[1]],
        z=[start[2], end[2]],
        mode="lines+text",
        line=dict(color=color, width=width),
        text=["", name],
        textposition="top center",
        name=name,
    )


def _plot_html(args: argparse.Namespace) -> None:
    import plotly.graph_objects as go

    anchor_c2w = _load_anchor_c2w(args.anchor_c2w)
    modes = ["circle", "spiral"] if args.trajectory_mode == "all" else [args.trajectory_mode]
    colors = {"circle": "#1f77b4", "spiral": "#ff7f0e"}
    right = anchor_c2w[:3, 0]
    down = anchor_c2w[:3, 1]
    forward = anchor_c2w[:3, 2]
    anchor_pos = anchor_c2w[:3, 3]
    axis_len = args.axis_length

    traces = []
    camera_points = [anchor_pos[None, :]]
    for mode in modes:
        data = _trajectory(
            anchor_c2w=anchor_c2w,
            trajectory_mode=mode,
            frames=args.frames,
            loops=args.loops,
            radius_m=args.radius_m,
            vertical_amplitude_m=args.vertical_amplitude_m,
            down_bias_m=args.down_bias_m,
            pitch_mode=args.pitch_mode,
            circle_start_side=args.circle_start_side,
            circle_radius_right_m=args.circle_radius_right_m,
            circle_radius_down_m=args.circle_radius_down_m,
            target_distance_m=args.target_distance_m,
        )
        positions = data["positions"]
        targets = data["targets"]
        forwards = data["forwards"]
        color = colors[mode]
        camera_points.append(positions)
        traces.append(
            go.Scatter3d(
                x=positions[:, 0],
                y=positions[:, 1],
                z=positions[:, 2],
                mode="lines",
                line=dict(color=color, width=9),
                name=f"{mode} camera path",
                hovertemplate=f"{mode}<br>frame=%{{text}}<br>x=%{{x:.3f}}<br>y=%{{y:.3f}}<br>z=%{{z:.3f}}<extra></extra>",
                text=np.arange(args.frames),
            )
        )
        traces.append(
            go.Scatter3d(
                x=[positions[0, 0]], y=[positions[0, 1]], z=[positions[0, 2]],
                mode="markers+text", marker=dict(color="#2ca02c", size=8),
                text=["start / original camera"], textposition="top center", name=f"{mode} start",
            )
        )
        traces.append(
            go.Scatter3d(
                x=[positions[-1, 0]], y=[positions[-1, 1]], z=[positions[-1, 2]],
                mode="markers+text", marker=dict(color="#d62728", size=7, symbol="x"),
                text=["end"], textposition="bottom center", name=f"{mode} end",
            )
        )
        if args.show_targets:
            traces.append(
                go.Scatter3d(
                    x=targets[:, 0], y=targets[:, 1], z=targets[:, 2], mode="lines",
                    line=dict(color=color, width=4, dash="dash"), opacity=0.45, name=f"{mode} look target",
                )
            )
        if args.show_viewdirs:
            stride = max(1, args.quiver_stride)
            qpos = positions[::stride]
            qdir = forwards[::stride]
            traces.append(
                go.Cone(
                    x=qpos[:, 0], y=qpos[:, 1], z=qpos[:, 2],
                    u=qdir[:, 0], v=qdir[:, 1], w=qdir[:, 2],
                    sizemode="absolute", sizeref=args.quiver_length, anchor="tail",
                    colorscale=[[0, color], [1, color]], showscale=False,
                    name=f"{mode} view dirs", opacity=0.75,
                )
            )

    traces.append(
        go.Scatter3d(
            x=[anchor_pos[0]], y=[anchor_pos[1]], z=[anchor_pos[2]],
            mode="markers+text", marker=dict(color="black", size=10, symbol="diamond"),
            text=["original camera position"], textposition="top center", name="original camera position",
        )
    )
    traces.extend([
        _line_trace("original right", anchor_pos, anchor_pos + axis_len * right, "#d62728"),
        _line_trace("original down", anchor_pos, anchor_pos + axis_len * down, "#2ca02c"),
        _line_trace("original forward", anchor_pos, anchor_pos + axis_len * forward, "#1f77b4", width=12),
    ])
    traces.append(
        go.Cone(
            x=[anchor_pos[0]], y=[anchor_pos[1]], z=[anchor_pos[2]],
            u=[forward[0]], v=[forward[1]], w=[forward[2]],
            sizemode="absolute", sizeref=axis_len * 0.35, anchor="tail",
            colorscale=[[0, "#1f77b4"], [1, "#1f77b4"]], showscale=False,
            name="original forward arrow",
        )
    )

    range_x, range_y, range_z = _axis_range(np.concatenate(camera_points, axis=0), pad_ratio=args.pad_ratio)
    fig = go.Figure(data=traces)
    fig.update_layout(
        title="Interactive Spiral Camera Trajectory",
        width=args.html_width,
        height=args.html_height,
        scene=dict(
            xaxis=dict(title="world x", range=range_x),
            yaxis=dict(title="world y", range=range_y),
            zaxis=dict(title="world z", range=range_z),
            aspectmode="cube",
        ),
        legend=dict(x=0.01, y=0.99),
        margin=dict(l=0, r=0, t=45, b=0),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output, include_plotlyjs=True, full_html=True)
    print(f"Saved interactive trajectory visualization to {output}")


def _plot(args: argparse.Namespace) -> None:
    if Path(args.output).suffix.lower() == ".html":
        _plot_html(args)
        return
    if not args.show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    anchor_c2w = _load_anchor_c2w(args.anchor_c2w)
    modes = ["circle", "spiral"] if args.trajectory_mode == "all" else [args.trajectory_mode]
    colors = {"circle": "tab:blue", "spiral": "tab:orange"}
    fig = plt.figure(figsize=(args.fig_width, args.fig_height))
    ax3d = fig.add_subplot(1, 1, 1, projection="3d")
    all_points = []
    right = anchor_c2w[:3, 0]
    down = anchor_c2w[:3, 1]
    forward = anchor_c2w[:3, 2]
    anchor_pos = anchor_c2w[:3, 3]
    start_plotted = False
    end_plotted = False

    for mode in modes:
        data = _trajectory(
            anchor_c2w=anchor_c2w,
            trajectory_mode=mode,
            frames=args.frames,
            loops=args.loops,
            radius_m=args.radius_m,
            vertical_amplitude_m=args.vertical_amplitude_m,
            down_bias_m=args.down_bias_m,
            pitch_mode=args.pitch_mode,
            circle_start_side=args.circle_start_side,
            circle_radius_right_m=args.circle_radius_right_m,
            circle_radius_down_m=args.circle_radius_down_m,
            target_distance_m=args.target_distance_m,
        )
        positions = data["positions"]
        targets = data["targets"]
        forwards = data["forwards"]
        all_points.extend([positions, targets])
        color = colors[mode]
        ax3d.plot(positions[:, 0], positions[:, 1], positions[:, 2], color=color, linewidth=3.0, label=f"{mode} camera")
        if args.show_targets:
            ax3d.plot(targets[:, 0], targets[:, 1], targets[:, 2], color=color, linestyle="--", linewidth=1.5, alpha=0.45, label=f"{mode} target")
        ax3d.scatter(*positions[0], color="green", s=120, marker="o", label="start" if not start_plotted else None)
        start_plotted = True
        ax3d.scatter(*positions[-1], color="red", s=120, marker="x", label="end" if not end_plotted else None)
        end_plotted = True
        if args.show_viewdirs:
            stride = max(1, args.quiver_stride)
            qpos = positions[::stride]
            qdir = forwards[::stride]
            ax3d.quiver(qpos[:, 0], qpos[:, 1], qpos[:, 2], qdir[:, 0], qdir[:, 1], qdir[:, 2], length=args.quiver_length, normalize=True, color=color, alpha=0.65, linewidth=1.2)

    axis_len = args.axis_length
    ax3d.quiver(*anchor_pos, *right, length=axis_len, color="r", normalize=True, linewidth=2.0)
    ax3d.quiver(*anchor_pos, *down, length=axis_len, color="g", normalize=True, linewidth=2.0)
    ax3d.quiver(*anchor_pos, *forward, length=axis_len, color="b", normalize=True, linewidth=2.0)
    ax3d.text(*(anchor_pos + axis_len * right), "right", color="r")
    ax3d.text(*(anchor_pos + axis_len * down), "down", color="g")
    ax3d.text(*(anchor_pos + axis_len * forward), "forward", color="b")
    ax3d.set_xlabel("world x")
    ax3d.set_ylabel("world y")
    ax3d.set_zlabel("world z")
    ax3d.set_title("Spiral Camera Trajectory")
    ax3d.view_init(elev=args.elev, azim=args.azim)
    ax3d.legend(loc="upper left", fontsize=10)
    ax3d.grid(True, alpha=0.25)
    _set_equal_3d(ax3d, np.concatenate(all_points, axis=0))
    fig.tight_layout()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=args.dpi)
    print(f"Saved trajectory visualization to {output}")
    if args.show:
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory_mode", default="all", help="trajectory mode: circle or spiral")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--loops", type=float, default=1.0)
    parser.add_argument("--radius_m", type=float, default=1.0)
    parser.add_argument("--vertical_amplitude_m", type=float, default=0.3)
    parser.add_argument("--down_bias_m", type=float, default=0.0)
    parser.add_argument("--pitch_mode", choices=["look_at", "no_up"], default="look_at")
    parser.add_argument("--circle_start_side", type=str, default="top")
    parser.add_argument("--circle_radius_right_m", type=float, default=None)
    parser.add_argument("--circle_radius_down_m", type=float, default=None)
    parser.add_argument("--target_distance_m", type=float, default=10.0)
    parser.add_argument("--anchor_c2w", type=str, default=None, help="optional .npy or text 4x4 camera-to-world matrix")
    parser.add_argument("--output", type=str, default="outputs/spiral_trajectory.png")
    parser.add_argument("--show", action="store_true", help="open an interactive matplotlib window")
    parser.add_argument("--dpi", type=int, default=160)
    parser.add_argument("--fig_width", type=float, default=10.0)
    parser.add_argument("--fig_height", type=float, default=10.0)
    parser.add_argument("--elev", type=float, default=25.0, help="matplotlib 3D elevation angle")
    parser.add_argument("--azim", type=float, default=-55.0, help="matplotlib 3D azimuth angle")
    parser.add_argument("--show_targets", action="store_true", help="draw the look-target path")
    parser.add_argument("--show_viewdirs", action="store_true", help="draw view direction arrows")
    parser.add_argument("--quiver_stride", type=int, default=10)
    parser.add_argument("--quiver_length", type=float, default=0.25)
    parser.add_argument("--axis_length", type=float, default=0.5)
    parser.add_argument("--html_width", type=int, default=1200)
    parser.add_argument("--html_height", type=int, default=900)
    parser.add_argument("--pad_ratio", type=float, default=0.35, help="extra HTML axis padding around camera trajectory")
    args = parser.parse_args()

    if args.frames < 2:
        raise ValueError("--frames must be >= 2")
    if args.loops <= 0:
        raise ValueError("--loops must be > 0")
    if args.trajectory_mode != "all":
        args.trajectory_mode = _canonical_trajectory_mode(args.trajectory_mode)
    _circle_start_xy(args.circle_start_side)
    args.circle_radius_right_m = args.radius_m if args.circle_radius_right_m is None else args.circle_radius_right_m
    args.circle_radius_down_m = args.radius_m if args.circle_radius_down_m is None else args.circle_radius_down_m
    if args.circle_radius_right_m <= 0:
        raise ValueError("--circle_radius_right_m must be > 0")
    if args.circle_radius_down_m <= 0:
        raise ValueError("--circle_radius_down_m must be > 0")
    if args.trajectory_mode == "circle" and abs(args.loops - round(args.loops)) > 1e-6:
        raise ValueError("--loops must be an integer for --trajectory_mode circle")
    if args.target_distance_m <= 0:
        raise ValueError("--target_distance_m must be > 0")
    if args.down_bias_m < 0:
        raise ValueError("--down_bias_m must be >= 0")

    _plot(args)


if __name__ == "__main__":
    main()
