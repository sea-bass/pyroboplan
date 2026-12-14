"""Compare exact stops and blended motion around a circle with the Panda arm."""

import matplotlib.pyplot as plt
import numpy as np
import pinocchio
from scipy.spatial.transform import Rotation

from pyroboplan.core.utils import extract_cartesian_pose
from pyroboplan.ik.differential_ik import DifferentialIk, DifferentialIkOptions
from pyroboplan.models.panda import add_self_collisions, load_models
from pyroboplan.planning.cartesian_planner import (
    CartesianPlanner,
    CartesianPlannerOptions,
)

model, collision_model, _ = load_models()
add_self_collisions(model, collision_model)
frame = "panda_hand"
q_start = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.0, 0.0])
start = extract_cartesian_pose(model, frame, q_start)
ik = DifferentialIk(
    model, collision_model=collision_model, options=DifferentialIkOptions(max_retries=0)
)

# Tilt the wrist as the hand traces a circle of radius 10 cm.
waypoints = []
for angle in np.linspace(0, 2 * np.pi, 13):
    x, y = 1 - np.cos(angle), np.sin(angle)
    offset = 0.1 * np.array([x, y, 0.0])
    tilt = Rotation.from_euler("xy", [0.12 * y, 0.12 * x])
    waypoints.append(start * pinocchio.SE3(tilt.as_matrix(), offset))

fig, (path, speed) = plt.subplots(1, 2, figsize=(10, 3.6), width_ratios=[1, 2])
corner = path.inset_axes([0.17, 0.36, 0.66, 0.3])
for radius, label, color in [(0.0, "Exact stops", "0.5"), (0.02, "2 cm blend", "teal")]:
    options = CartesianPlannerOptions(
        max_linear_velocity=0.15,
        max_linear_acceleration=0.6,
        max_angular_velocity=1.0,
        max_angular_acceleration=2.0,
        blend_radius=radius,
    )
    planner = CartesianPlanner(model, frame, waypoints, ik, options)
    success, times, _ = planner.generate(q_start, dt=0.01)
    if not success:
        raise RuntimeError(f"IK failed for {label}")

    # Compare the Cartesian references before IK tracking error.
    points = np.array([start.actInv(p).translation for p in planner.generated_tforms])
    velocities = np.linalg.norm(np.diff(points, axis=0), axis=1) / np.diff(times)
    for ax in (path, corner):
        ax.plot(points[:, 0], points[:, 1], color=color, linewidth=2)
    speed.plot(
        (times[:-1] + times[1:]) / 2,
        velocities,
        color=color,
        linewidth=2,
        label=f"{label} ({times[-1]:.2f} s)",
    )

via = np.array([start.actInv(p).translation for p in waypoints])
for ax in (path, corner):
    ax.scatter(via[:, 0], via[:, 1], s=14, color="black", zorder=3)
    ax.set(aspect="equal")
    ax.set_axis_off()
path.set_title("Hand path")
corner.set(xlim=(0.076, 0.124), ylim=(0.088, 0.106))
corner.set_title("One corner, enlarged", fontsize=10)
speed.set(
    xlabel="Time (s)", ylabel="Speed (m/s)", title="Planned hand speed", ylim=(0, 0.19)
)
speed.set_yticks([0.0, 0.05, 0.1, 0.15])
speed.spines[["right", "top"]].set_visible(False)
speed.legend(loc="upper center", frameon=False, ncols=2)
fig.tight_layout()
plt.show()
