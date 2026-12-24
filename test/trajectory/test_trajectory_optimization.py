import numpy as np
import pinocchio
import pytest
from pydrake.autodiffutils import ExtractGradient, ExtractValue, InitializeAutoDiff

from pyroboplan.core.utils import get_collision_pair_indices_from_bodies
from pyroboplan.models.panda import (
    load_models,
    add_self_collisions,
    add_object_collisions,
)
from pyroboplan.trajectory.trajectory_optimization import (
    CubicTrajectoryOptimization,
    CubicTrajectoryOptimizationOptions,
)

# Use a fixed seed for random number generation in tests.
np.random.seed(1234)


def test_bad_traj_opt_options():
    # Insufficient waypoints
    with pytest.raises(ValueError):
        CubicTrajectoryOptimizationOptions(num_waypoints=1)

    # Non-positive min segment time
    with pytest.raises(ValueError):
        CubicTrajectoryOptimizationOptions(min_segment_time=-0.1)

    # Acceleration continuity is enabled by default
    assert CubicTrajectoryOptimizationOptions().enforce_accel_continuity is True


def test_start_goal_traj_opt():
    model, collision_model, _ = load_models()

    # Define the start and goal configurations
    q_start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    q_goal = np.array([0.785, 1.57, 0.0, 0.0, 1.57, 1.57, 0.0, 0.0, 0.0])

    # Perform trajectory optimization
    options = CubicTrajectoryOptimizationOptions(
        num_waypoints=3,
        samples_per_segment=11,
        min_segment_time=0.01,
        max_segment_time=10.0,
        min_vel=-1.5,
        max_vel=1.5,
        min_accel=-0.75,
        max_accel=0.75,
        min_jerk=-1.0,
        max_jerk=1.0,
    )
    planner = CubicTrajectoryOptimization(model, collision_model, options)
    traj = planner.plan([q_start, q_goal])

    assert traj is not None
    assert traj.num_dims == 9
    assert len(traj.coeffs[0]) == options.num_waypoints - 1

    q, qd, _, _ = traj.evaluate(0.0)
    assert q == pytest.approx(q_start)
    assert qd == pytest.approx(np.zeros_like(qd))

    q, qd, _, _ = traj.evaluate(traj.segment_times[-1][-1])
    assert q == pytest.approx(q_goal)
    assert qd == pytest.approx(np.zeros_like(qd))

    waypoint_times = [seg_times[0] for seg_times in traj.segment_times[1:]]
    for t in waypoint_times:
        q, qd, qdd, qddd = traj.evaluate(t)
        assert np.all(q >= model.lowerPositionLimit)
        assert np.all(q <= model.upperPositionLimit)
        assert np.all(qd >= options.min_vel)
        assert np.all(qd <= options.max_vel)
        assert np.all(qdd >= options.min_accel)
        assert np.all(qdd <= options.max_accel)
        assert np.all(qddd >= options.min_jerk)
        assert np.all(qddd <= options.max_jerk)


def test_full_path_traj_opt():
    model, collision_model, _ = load_models()

    # Define a multi-configuration path
    q_path = [
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.00, 1.57, 0.0, 0.0, 1.57, 1.57, 0.0, 0.0, 0.0]),
        np.array([0.785, 1.57, 0.0, 0.0, 1.57, 1.57, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ]

    # Perform trajectory optimization
    options = CubicTrajectoryOptimizationOptions(
        num_waypoints=len(q_path),
        samples_per_segment=11,
        min_segment_time=0.01,
        max_segment_time=10.0,
        min_vel=-1.5,
        max_vel=1.5,
        min_accel=-0.75,
        max_accel=0.75,
        min_jerk=-1.0,
        max_jerk=1.0,
    )
    planner = CubicTrajectoryOptimization(model, collision_model, options)
    traj = planner.plan(q_path)

    assert traj is not None
    assert traj.num_dims == 9
    assert len(traj.coeffs[0]) == options.num_waypoints - 1

    t_final = traj.segment_times[-1][-1]
    q, qd, _, _ = traj.evaluate(0.0)
    assert q == pytest.approx(q_path[0])
    assert qd == pytest.approx(np.zeros_like(qd))

    q, qd, _, _ = traj.evaluate(t_final)
    assert q == pytest.approx(q_path[-1])
    assert qd == pytest.approx(np.zeros_like(qd))

    waypoint_times = [seg_times[0] for seg_times in traj.segment_times[1:]]
    for idx, t in enumerate(waypoint_times):
        q, qd, qdd, qddd = traj.evaluate(t)
        assert q == pytest.approx(q_path[idx + 1])
        assert np.all(q >= model.lowerPositionLimit)
        assert np.all(q <= model.upperPositionLimit)
        assert np.all(qd >= options.min_vel)
        assert np.all(qd <= options.max_vel)
        assert np.all(qdd >= options.min_accel)
        assert np.all(qdd <= options.max_accel)
        assert np.all(qddd >= options.min_jerk)
        assert np.all(qddd <= options.max_jerk)


def test_traj_opt_unreachable_goal():
    model, collision_model, _ = load_models()

    # Define the start and goal configurations
    q_start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    q_goal = np.pi * np.ones_like(q_start)  # Unreachable configuration

    # Perform trajectory optimization
    options = CubicTrajectoryOptimizationOptions(num_waypoints=3)
    planner = CubicTrajectoryOptimization(model, collision_model, options)
    assert planner.plan([q_start, q_goal]) is None


def test_traj_opt_bad_limits():
    model, collision_model, _ = load_models()

    # Define a multi-configuration path
    q_path = [
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.00, 1.57, 0.0, 0.0, 1.57, 1.57, 0.0, 0.0, 0.0]),
        np.array([0.785, 1.57, 0.0, 0.0, 1.57, 1.57, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ]

    # Perform trajectory optimization
    options = CubicTrajectoryOptimizationOptions(
        num_waypoints=len(q_path),
        max_vel=np.ones(6),  # Offending limits
    )
    planner = CubicTrajectoryOptimization(model, collision_model, options)
    with pytest.raises(ValueError):
        planner.plan(q_path)


def test_traj_opt_empty_path():
    model, collision_model, _ = load_models()

    # Define an empty path
    q_path = []

    # Perform trajectory optimization
    options = CubicTrajectoryOptimizationOptions(
        num_waypoints=3,
    )
    planner = CubicTrajectoryOptimization(model, collision_model, options)
    with pytest.warns(UserWarning):
        assert planner.plan(q_path) is None


def test_traj_opt_bad_num_waypoints():
    model, collision_model, _ = load_models()

    # Define a multi-configuration path
    q_path = [
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.00, 1.57, 0.0, 0.0, 1.57, 1.57, 0.0, 0.0, 0.0]),
        np.array([0.785, 1.57, 0.0, 0.0, 1.57, 1.57, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ]

    # Perform trajectory optimization
    options = CubicTrajectoryOptimizationOptions(
        num_waypoints=3,  # This should be the same number of waypoints as the path
    )
    planner = CubicTrajectoryOptimization(model, collision_model, options)
    with pytest.raises(ValueError):
        planner.plan(q_path)


def _assert_boundary_conditions(
    traj, q_start, q_goal, init_accel, final_accel, init_vel=0.0, final_vel=0.0
):
    """Checks endpoint position, velocity, and acceleration boundary conditions."""
    num_dofs = len(q_start)
    init_vel = np.broadcast_to(np.asarray(init_vel, dtype=float), (num_dofs,))
    final_vel = np.broadcast_to(np.asarray(final_vel, dtype=float), (num_dofs,))
    init_accel = np.broadcast_to(np.asarray(init_accel, dtype=float), (num_dofs,))
    final_accel = np.broadcast_to(np.asarray(final_accel, dtype=float), (num_dofs,))
    t_final = traj.segment_times[-1][-1]
    eps = 1e-5

    q, qd, qdd, _ = traj.evaluate(0.0)
    assert q == pytest.approx(q_start)
    assert qd == pytest.approx(init_vel)
    assert qdd == pytest.approx(init_accel, abs=1e-4)
    # Cross-check the analytic acceleration with a finite difference of velocity.
    _, qd_next, _, _ = traj.evaluate(eps)
    assert (qd_next - qd) / eps == pytest.approx(init_accel, abs=1e-3)

    q, qd, qdd, _ = traj.evaluate(t_final)
    assert q == pytest.approx(q_goal)
    assert qd == pytest.approx(final_vel)
    assert qdd == pytest.approx(final_accel, abs=1e-4)
    _, qd_prev, _, _ = traj.evaluate(t_final - eps)
    assert (qd - qd_prev) / eps == pytest.approx(final_accel, abs=1e-3)


def _assert_accel_continuity(traj, waypoint_indices, abs_tol=1e-4, eps=1e-6):
    """Checks that acceleration is continuous at the given internal waypoint indices."""
    for waypoint_idx in waypoint_indices:
        waypoint_time = traj.segment_times[waypoint_idx][0]
        _, _, qdd_before, _ = traj.evaluate(waypoint_time - eps)
        _, _, qdd_after, _ = traj.evaluate(waypoint_time + eps)
        assert np.max(np.abs(qdd_after - qdd_before)) <= abs_tol


@pytest.mark.parametrize(
    "init_accel, final_accel",
    [
        (0.0, 0.0),
        (
            np.array([0.05, -0.05, 0.0, 0.02, -0.02, 0.01, 0.0, 0.0, 0.0]),
            np.array([-0.05, 0.05, 0.0, -0.02, 0.02, -0.01, 0.0, 0.0, 0.0]),
        ),
    ],
)
def test_start_goal_traj_opt_accel_boundaries(init_accel, final_accel):
    model, collision_model, _ = load_models()

    q_start = np.zeros(9)
    q_goal = np.array([0.3, 0.5, 0.0, 0.0, 0.4, 1.2, 0.0, 0.0, 0.0])

    options = CubicTrajectoryOptimizationOptions(
        num_waypoints=7,
        samples_per_segment=11,
        min_segment_time=0.01,
        max_segment_time=10.0,
        min_vel=-1.5,
        max_vel=1.5,
        min_accel=-0.75,
        max_accel=0.75,
        min_jerk=-1.0,
        max_jerk=1.0,
        init_accel=init_accel,
        final_accel=final_accel,
    )
    planner = CubicTrajectoryOptimization(model, collision_model, options)
    traj = planner.plan([q_start, q_goal])

    assert traj is not None
    assert len(traj.coeffs[0]) == options.num_waypoints - 1
    _assert_boundary_conditions(traj, q_start, q_goal, init_accel, final_accel)
    # Free interior waypoint positions keep acceleration continuous everywhere.
    _assert_accel_continuity(traj, range(1, options.num_waypoints - 1))


@pytest.mark.parametrize(
    "init_accel, final_accel",
    [
        (0.0, 0.0),
        (
            np.array([0.05, -0.05, 0.0, 0.02, -0.02, 0.01, 0.0, 0.0, 0.0]),
            np.array([-0.05, 0.05, 0.0, -0.02, 0.02, -0.01, 0.0, 0.0, 0.0]),
        ),
    ],
)
def test_full_path_traj_opt_accel_boundaries(init_accel, final_accel):
    model, collision_model, _ = load_models()

    q_path = [
        np.zeros(9),
        np.array([0.0, 0.3, 0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0]),
        np.array([0.3, 0.5, 0.0, 0.0, 0.4, 1.2, 0.0, 0.0, 0.0]),
        np.array([0.5, 0.2, 0.0, 0.0, 0.1, 0.8, 0.0, 0.0, 0.0]),
        np.array([0.3, -0.3, 0.0, 0.0, -0.2, 1.5, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0]),
        np.zeros(9),
    ]

    options = CubicTrajectoryOptimizationOptions(
        num_waypoints=len(q_path),
        samples_per_segment=11,
        min_segment_time=0.01,
        max_segment_time=10.0,
        min_vel=-1.5,
        max_vel=1.5,
        min_accel=-0.75,
        max_accel=0.75,
        min_jerk=-1.0,
        max_jerk=1.0,
        init_accel=init_accel,
        final_accel=final_accel,
    )
    planner = CubicTrajectoryOptimization(model, collision_model, options)
    traj = planner.plan(q_path)

    assert traj is not None
    assert len(traj.coeffs[0]) == options.num_waypoints - 1
    _assert_boundary_conditions(traj, q_path[0], q_path[-1], init_accel, final_accel)

    waypoint_times = [seg_times[0] for seg_times in traj.segment_times[1:]]
    for idx, t in enumerate(waypoint_times):
        q, _, _, _ = traj.evaluate(t)
        assert q == pytest.approx(q_path[idx + 1])

    # Only the continuity constraints adjacent to the prescribed endpoint accelerations
    # are relaxed (j = 0 and j = N - 3); the remaining interior waypoints stay C2 continuous.
    # Constraint index j links waypoint j and j + 1, so j = 1..3 is waypoints 2..4.
    _assert_accel_continuity(traj, [2, 3, 4])


def test_full_path_traj_opt_velocity_and_accel_boundaries():
    model, collision_model, _ = load_models()

    q_path = [
        np.zeros(9),
        np.array([0.0, 0.3, 0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0]),
        np.array([0.3, 0.5, 0.0, 0.0, 0.4, 1.2, 0.0, 0.0, 0.0]),
        np.array([0.5, 0.2, 0.0, 0.0, 0.1, 0.8, 0.0, 0.0, 0.0]),
        np.array([0.3, -0.3, 0.0, 0.0, -0.2, 1.5, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0]),
        np.zeros(9),
    ]
    init_vel = np.array([0.1, 0.2, 0.0, 0.0, 0.1, 0.1, 0.0, 0.0, 0.0])
    final_vel = np.array([-0.1, 0.1, 0.0, 0.0, -0.1, 0.0, 0.0, 0.0, 0.0])
    init_accel = np.array([0.05, -0.05, 0.0, 0.02, -0.02, 0.01, 0.0, 0.0, 0.0])
    final_accel = np.array([-0.05, 0.05, 0.0, -0.02, 0.02, -0.01, 0.0, 0.0, 0.0])

    options = CubicTrajectoryOptimizationOptions(
        num_waypoints=len(q_path),
        samples_per_segment=11,
        min_segment_time=0.01,
        max_segment_time=10.0,
        min_vel=-1.5,
        max_vel=1.5,
        min_accel=-0.75,
        max_accel=0.75,
        min_jerk=-1.0,
        max_jerk=1.0,
        init_vel=init_vel,
        final_vel=final_vel,
        init_accel=init_accel,
        final_accel=final_accel,
    )
    planner = CubicTrajectoryOptimization(model, collision_model, options)
    traj = planner.plan(q_path)

    assert traj is not None
    _assert_boundary_conditions(
        traj, q_path[0], q_path[-1], init_accel, final_accel, init_vel, final_vel
    )
    _assert_accel_continuity(traj, [2, 3, 4])


def test_full_path_traj_opt_accel_boundaries_continuity_disabled():
    model, collision_model, _ = load_models()

    q_path = [
        np.zeros(9),
        np.array([0.0, 0.3, 0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0]),
        np.array([0.3, 0.5, 0.0, 0.0, 0.4, 1.2, 0.0, 0.0, 0.0]),
        np.array([0.5, 0.2, 0.0, 0.0, 0.1, 0.8, 0.0, 0.0, 0.0]),
        np.array([0.3, -0.3, 0.0, 0.0, -0.2, 1.5, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0]),
        np.zeros(9),
    ]

    options = CubicTrajectoryOptimizationOptions(
        num_waypoints=len(q_path),
        samples_per_segment=11,
        min_segment_time=0.01,
        max_segment_time=10.0,
        min_vel=-1.5,
        max_vel=1.5,
        min_accel=-0.75,
        max_accel=0.75,
        min_jerk=-1.0,
        max_jerk=1.0,
        init_accel=0.0,
        final_accel=0.0,
        enforce_accel_continuity=False,
    )
    planner = CubicTrajectoryOptimization(model, collision_model, options)
    traj = planner.plan(q_path)

    assert traj is not None
    _assert_boundary_conditions(traj, q_path[0], q_path[-1], 0.0, 0.0)


def test_full_path_traj_opt_continuity_disabled_without_accel_boundaries():
    model, collision_model, _ = load_models()

    q_path = [
        np.zeros(9),
        np.array([0.00, 1.57, 0.0, 0.0, 1.57, 1.57, 0.0, 0.0, 0.0]),
        np.array([0.785, 1.57, 0.0, 0.0, 1.57, 1.57, 0.0, 0.0, 0.0]),
        np.zeros(9),
    ]

    options = CubicTrajectoryOptimizationOptions(
        num_waypoints=len(q_path),
        samples_per_segment=11,
        min_segment_time=0.01,
        max_segment_time=10.0,
        min_vel=-1.5,
        max_vel=1.5,
        min_accel=-0.75,
        max_accel=0.75,
        min_jerk=-1.0,
        max_jerk=1.0,
        enforce_accel_continuity=False,
    )
    planner = CubicTrajectoryOptimization(model, collision_model, options)
    traj = planner.plan(q_path)

    assert traj is not None


def test_start_goal_traj_opt_scalar_boundaries():
    model, collision_model, _ = load_models()

    q_start = np.zeros(9)
    q_goal = np.array([0.3, 0.5, 0.0, 0.0, 0.4, 1.2, 0.0, 0.0, 0.0])
    init_vel = 0.02
    final_vel = -0.02
    init_accel = 0.01
    final_accel = -0.01

    options = CubicTrajectoryOptimizationOptions(
        num_waypoints=7,
        samples_per_segment=11,
        min_segment_time=0.01,
        max_segment_time=10.0,
        min_vel=-1.5,
        max_vel=1.5,
        min_accel=-0.75,
        max_accel=0.75,
        min_jerk=-1.0,
        max_jerk=1.0,
        init_vel=init_vel,
        final_vel=final_vel,
        init_accel=init_accel,
        final_accel=final_accel,
    )
    planner = CubicTrajectoryOptimization(model, collision_model, options)
    traj = planner.plan([q_start, q_goal])

    assert traj is not None
    _assert_boundary_conditions(
        traj, q_start, q_goal, init_accel, final_accel, init_vel, final_vel
    )
    _assert_accel_continuity(traj, range(1, options.num_waypoints - 1))


def test_start_goal_traj_opt_velocity_and_accel_boundaries():
    model, collision_model, _ = load_models()

    q_start = np.zeros(9)
    q_goal = np.array([0.3, 0.5, 0.0, 0.0, 0.4, 1.2, 0.0, 0.0, 0.0])
    init_vel = np.array([0.1, 0.2, 0.0, 0.0, 0.1, 0.1, 0.0, 0.0, 0.0])
    final_vel = np.array([-0.1, 0.1, 0.0, 0.0, -0.1, 0.0, 0.0, 0.0, 0.0])
    init_accel = np.array([0.05, -0.05, 0.0, 0.02, -0.02, 0.01, 0.0, 0.0, 0.0])
    final_accel = np.array([-0.05, 0.05, 0.0, -0.02, 0.02, -0.01, 0.0, 0.0, 0.0])

    options = CubicTrajectoryOptimizationOptions(
        num_waypoints=7,
        samples_per_segment=11,
        min_segment_time=0.01,
        max_segment_time=10.0,
        min_vel=-1.5,
        max_vel=1.5,
        min_accel=-0.75,
        max_accel=0.75,
        min_jerk=-1.0,
        max_jerk=1.0,
        init_vel=init_vel,
        final_vel=final_vel,
        init_accel=init_accel,
        final_accel=final_accel,
    )
    planner = CubicTrajectoryOptimization(model, collision_model, options)
    traj = planner.plan([q_start, q_goal])

    assert traj is not None
    _assert_boundary_conditions(
        traj, q_start, q_goal, init_accel, final_accel, init_vel, final_vel
    )
    _assert_accel_continuity(traj, range(1, options.num_waypoints - 1))


def test_start_goal_traj_opt_velocity_boundaries():
    model, collision_model, _ = load_models()

    q_start = np.zeros(9)
    q_goal = np.array([0.3, 0.5, 0.0, 0.0, 0.4, 1.2, 0.0, 0.0, 0.0])
    init_vel = np.array([0.1, 0.2, 0.0, 0.0, 0.1, 0.1, 0.0, 0.0, 0.0])
    final_vel = np.array([-0.1, 0.1, 0.0, 0.0, -0.1, 0.0, 0.0, 0.0, 0.0])

    options = CubicTrajectoryOptimizationOptions(
        num_waypoints=7,
        samples_per_segment=11,
        min_segment_time=0.01,
        max_segment_time=10.0,
        min_vel=-1.5,
        max_vel=1.5,
        init_vel=init_vel,
        final_vel=final_vel,
    )
    planner = CubicTrajectoryOptimization(model, collision_model, options)
    traj = planner.plan([q_start, q_goal])

    assert traj is not None
    t_final = traj.segment_times[-1][-1]
    q, qd, _, _ = traj.evaluate(0.0)
    assert q == pytest.approx(q_start)
    assert qd == pytest.approx(init_vel)
    q, qd, _, _ = traj.evaluate(t_final)
    assert q == pytest.approx(q_goal)
    assert qd == pytest.approx(final_vel)


def test_traj_opt_overconstrained_accel_boundaries():
    model, collision_model, _ = load_models()

    q_start = np.zeros(9)
    q_mid = np.array([0.0, 0.3, 0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0])
    q_goal = np.array([0.3, 0.5, 0.0, 0.0, 0.4, 1.2, 0.0, 0.0, 0.0])

    # A 2-waypoint path with 3 waypoints and both endpoint accelerations prescribed
    # has too few free interior positions and velocities for a 9-DOF robot.
    options = CubicTrajectoryOptimizationOptions(
        num_waypoints=3,
        init_accel=0.0,
        final_accel=0.0,
    )
    planner = CubicTrajectoryOptimization(model, collision_model, options)
    with pytest.raises(ValueError, match="Over-constrained"):
        planner.plan([q_start, q_goal])

    # A fully specified 3-waypoint path with both endpoint accelerations prescribed
    # has only one interior velocity node per degree of freedom.
    q_path = [q_start, q_mid, q_goal]
    options = CubicTrajectoryOptimizationOptions(
        num_waypoints=len(q_path),
        init_accel=0.0,
        final_accel=0.0,
    )
    planner = CubicTrajectoryOptimization(model, collision_model, options)
    with pytest.raises(ValueError, match="Over-constrained"):
        planner.plan(q_path)

    # A 2-waypoint path with 2 waypoints cannot satisfy both endpoint accelerations either.
    options = CubicTrajectoryOptimizationOptions(
        num_waypoints=2,
        init_accel=0.0,
        final_accel=0.0,
    )
    planner = CubicTrajectoryOptimization(model, collision_model, options)
    with pytest.raises(ValueError, match="Over-constrained"):
        planner.plan([q_start, q_goal])


def test_traj_opt_bad_boundary_dimensions():
    model, collision_model, _ = load_models()

    q_path = [
        np.zeros(9),
        np.array([0.3, 0.5, 0.0, 0.0, 0.4, 1.2, 0.0, 0.0, 0.0]),
    ]

    for option_name in ["init_vel", "final_vel", "init_accel", "final_accel"]:
        options = CubicTrajectoryOptimizationOptions(
            num_waypoints=3,
            **{option_name: np.zeros(model.nq - 1)},
        )
        planner = CubicTrajectoryOptimization(model, collision_model, options)
        with pytest.raises(ValueError):
            planner.plan(q_path)


def test_traj_opt_collision_avoidance():
    model, collision_model, _ = load_models()
    add_self_collisions(model, collision_model)

    # Define a multi-configuration path
    q_path = [
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.00, 1.57, 0.0, 0.0, 1.57, 1.57, 0.0, 0.0, 0.0]),
        np.array([0.785, 1.57, 0.0, 0.0, 1.57, 1.57, 0.0, 0.0, 0.0]),
    ]

    # Perform trajectory optimization
    options = CubicTrajectoryOptimizationOptions(
        num_waypoints=len(q_path),
        samples_per_segment=7,
        min_segment_time=0.01,
        max_segment_time=10.0,
        min_vel=-1.5,
        max_vel=1.5,
        min_accel=-0.75,
        max_accel=0.75,
        min_jerk=-1.0,
        max_jerk=1.0,
        check_collisions=True,
        min_collision_dist=0.001,
        collision_influence_dist=0.05,
        collision_avoidance_cost_weight=0.0,
        collision_link_list=[
            "panda_link0",
            "panda_link1",
            "panda_link2",
            "panda_link3",
            "panda_link4",
            "panda_link5",
            "panda_link6",
            "panda_link7",
            "panda_link8",
            "panda_hand",
            "panda_leftfinger",
            "panda_rightfinger",
        ],
    )
    planner = CubicTrajectoryOptimization(model, collision_model, options)
    traj = planner.plan([q_path[0], q_path[-1]], init_path=q_path)

    assert traj is not None


def test_traj_opt_collision_constraint_gradient():
    model, collision_model, visual_model = load_models(use_sphere_collisions=True)
    add_self_collisions(model, collision_model)
    add_object_collisions(model, collision_model, visual_model)
    collision_pairs = get_collision_pair_indices_from_bodies(
        model,
        collision_model,
        ["obstacle_box_1", "obstacle_box_2", "obstacle_sphere_1", "panda_hand"],
    )
    planner = CubicTrajectoryOptimization(model, collision_model)
    num_dofs = model.nq
    steps = [0.0, 0.3, 0.6, 1.0]

    def constraint(vars):
        return planner._collision_constraint(
            vars,
            num_dofs=num_dofs,
            steps=steps,
            collision_pairs=collision_pairs,
            min_allowable_dist=0.001,
            influence_dist=0.3,
        )

    num_active_rows = 0
    for _ in range(3):
        # Segment variables are [x[k], x_d[k], x_d[k+1], xc_d[k], h[k]].
        vars = np.concatenate(
            [
                pinocchio.randomConfiguration(model),
                0.3 * np.random.randn(3 * num_dofs),
                [np.random.uniform(0.5, 2.0)],
            ]
        )
        result = constraint(InitializeAutoDiff(vars))
        values = ExtractValue(result).flatten()
        gradient = ExtractGradient(result)
        num_active_rows += np.sum(values > 0.0)

        # Evaluating with floats should give the same values.
        assert np.allclose(constraint(vars), values)

        # Compare against central finite differences.
        eps = 1e-6
        fd_gradient = np.array(
            [
                (constraint(vars + dv) - constraint(vars - dv)) / (2.0 * eps)
                for dv in eps * np.eye(len(vars))
            ]
        ).T
        assert np.allclose(gradient, fd_gradient, rtol=1e-4, atol=1e-6)

    # Make sure the test actually exercised some active constraints.
    assert num_active_rows > 0
