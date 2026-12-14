import numpy as np
import pinocchio
import pytest
from scipy.spatial.transform import Rotation, Slerp

from pyroboplan.core.utils import extract_cartesian_pose
from pyroboplan.ik.differential_ik import DifferentialIk, DifferentialIkOptions
from pyroboplan.models.panda import load_models, add_self_collisions
from pyroboplan.planning.cartesian_planner import (
    CartesianPlanner,
    CartesianPlannerOptions,
)


@pytest.mark.parametrize(
    "max_vals",
    [
        (0.0, 1.0, 1.0, 1.0),
        (1.0, 0.0, 1.0, 1.0),
        (1.0, 1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0, 0.0),
    ],
)
def test_invalid_cartesian_planner_options(max_vals):
    with pytest.raises(ValueError):
        CartesianPlannerOptions(
            max_linear_velocity=max_vals[0],
            max_linear_acceleration=max_vals[1],
            max_angular_velocity=max_vals[2],
            max_angular_acceleration=max_vals[3],
        )


@pytest.mark.parametrize(
    "use_trapezoidal_scaling, blend_radius", [(True, 0.0), (False, 0.0), (True, 0.05)]
)
def test_cartesian_planner(use_trapezoidal_scaling, blend_radius):
    model, collision_model, _ = load_models()
    add_self_collisions(model, collision_model)
    data = model.createData()

    # Define the Cartesian path from a start joint configuration
    target_frame = "panda_hand"
    q_start = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.0, 0.0])
    init = extract_cartesian_pose(model, target_frame, q_start, data=data)
    rot = Rotation.from_euler("z", 60, degrees=True).as_matrix()
    tforms = [
        init,
        init * pinocchio.SE3(rot, np.array([0.0, 0.0, 0.2])),
        init * pinocchio.SE3(np.eye(3), np.array([0.0, 0.2, 0.2])),
    ]

    # Define the IK solve to use.
    ik = DifferentialIk(
        model,
        data=data,
        collision_model=collision_model,
    )

    # Perform Cartesian planning.
    dt = 0.05
    options = CartesianPlannerOptions(
        use_trapezoidal_scaling=use_trapezoidal_scaling,
        blend_radius=blend_radius,
    )
    planner = CartesianPlanner(model, target_frame, tforms, ik, options=options)
    success, t_vec, q_vec = planner.generate(q_start, dt)

    assert success
    assert q_vec.shape[0] == model.nq
    assert q_vec.shape[1] == len(t_vec)
    for target, state in zip(planner.generated_tforms, q_vec.T):
        actual = extract_cartesian_pose(model, target_frame, state, data=data)
        assert_pose_close(target, actual)


def test_cartesian_planner_failure():
    model, collision_model, _ = load_models()
    add_self_collisions(model, collision_model)
    data = model.createData()

    # Define the Cartesian path from a start joint configuration.
    # This pose is intentionally too far to be reachable, so we expect planning to fail.
    target_frame = "panda_hand"
    q_start = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.0, 0.0])
    init = extract_cartesian_pose(model, target_frame, q_start, data=data)
    tforms = [
        init,
        init * pinocchio.SE3(np.eye(3), np.array([10.0, 10.0, 10.0])),
    ]

    # Define the IK solve to use.
    ik = DifferentialIk(
        model,
        data=data,
        collision_model=collision_model,
    )

    # Perform Cartesian planning.
    dt = 0.05
    planner = CartesianPlanner(model, target_frame, tforms, ik)
    success, _, _ = planner.generate(q_start, dt)

    assert not success


def model_and_data():
    model = pinocchio.Model()
    first = model.addJoint(
        0, pinocchio.JointModelRZ(), pinocchio.SE3.Identity(), "first"
    )
    second = model.addJoint(
        first,
        pinocchio.JointModelRY(),
        pinocchio.SE3(np.eye(3), np.array([1.0, 0.0, 0.0])),
        "second",
    )
    model.addFrame(
        pinocchio.Frame(
            "tip",
            second,
            0,
            pinocchio.SE3(np.eye(3), np.array([1.0, 0.0, 0.0])),
            pinocchio.FrameType.OP_FRAME,
        )
    )
    model.lowerPositionLimit[:] = -np.pi
    model.upperPositionLimit[:] = np.pi
    return model, model.createData()


def pose(model, data, q):
    pinocchio.framesForwardKinematics(model, data, np.array(q))
    return pinocchio.SE3(data.oMf[model.getFrameId("tip")])


def solver(model, data, **kwargs):
    return DifferentialIk(
        model,
        data=data,
        options=DifferentialIkOptions(max_retries=0, rng_seed=1, **kwargs),
    )


def assert_pose_close(expected, actual):
    error = pinocchio.log(expected.actInv(actual)).vector
    assert np.linalg.norm(error[:3]) < 1e-3
    assert np.linalg.norm(error[3:]) < 1e-3


def test_borrowed_target_is_snapshotted_before_forward_kinematics():
    model, data = model_and_data()
    expected = pose(model, data, [0.4, 0.2])
    borrowed = data.oMf[model.getFrameId("tip")]
    result = solver(model, data).solve("tip", borrowed, init_state=np.array([0.1, 0.1]))
    assert result is not None
    # The scratch Data view may change; the desired pose must not drift with it.
    assert_pose_close(expected, pose(model, model.createData(), result))


@pytest.mark.parametrize("kind", ["array", "readonly", "list"])
def test_ik_does_not_modify_initial_state(kind):
    model, data = model_and_data()
    target = pose(model, data, [0.4, 0.2])
    initial = np.array([0.1, 0.1])
    if kind == "readonly":
        initial.flags.writeable = False
    elif kind == "list":
        initial = initial.tolist()
    result = solver(model, data).solve("tip", target, init_state=initial)
    assert result is not None
    np.testing.assert_array_equal(initial, [0.1, 0.1])
    assert_pose_close(target, pose(model, model.createData(), result))


def test_ignored_joint_stays_fixed_without_restarts():
    model, data = model_and_data()
    target = pose(model, data, [0.4, 0.2])
    initial = np.array([0.1, 0.2])
    result = solver(model, data, ignore_joint_indices=[1]).solve(
        "tip", target, init_state=initial
    )
    assert result is not None
    np.testing.assert_allclose(result[1], initial[1], rtol=0, atol=1e-14)
    np.testing.assert_array_equal(initial, [0.1, 0.2])
    assert_pose_close(target, pose(model, model.createData(), result))


def test_planner_owns_waypoint_snapshots():
    model, data = model_and_data()
    start = pose(model, data, [0.1, 0.1])
    borrowed = data.oMf[model.getFrameId("tip")]
    end = pose(model, model.createData(), [0.2, 0.15])
    waypoints = [borrowed, end]
    planner = CartesianPlanner(model, "tip", waypoints, solver(model, data))
    pose(model, data, [0.6, 0.5])
    end.translation[:] = 99.0
    waypoints.clear()
    np.testing.assert_array_equal(planner.tforms[0].homogeneous, start.homogeneous)
    assert len(planner.tforms) == 2
    assert np.linalg.norm(planner.tforms[1].translation) < 3.0


@pytest.mark.parametrize("trapezoidal", [True, False])
@pytest.mark.parametrize("seed_kind", ["array", "readonly", "list"])
def test_real_multi_waypoint_plan_tracks_targets_and_repeats(trapezoidal, seed_kind):
    model, data = model_and_data()
    initial = np.array([0.1, 0.2])
    waypoints = [pose(model, data, q) for q in ([0.1, 0.2], [0.15, 0.2], [0.2, 0.2])]
    # Borrow the first waypoint from the same scratch Data used by IK.
    pose(model, data, initial)
    waypoints[0] = data.oMf[model.getFrameId("tip")]
    original = [p.homogeneous.copy() for p in waypoints]
    if seed_kind == "readonly":
        initial.flags.writeable = False
    elif seed_kind == "list":
        initial = initial.tolist()
    ik = solver(model, data, ignore_joint_indices=[1])
    planner = CartesianPlanner(
        model,
        "tip",
        waypoints,
        ik,
        CartesianPlannerOptions(use_trapezoidal_scaling=trapezoidal),
    )
    success, times, states = planner.generate(initial, 0.02)
    assert success
    assert states.shape == (2, len(times))
    assert np.ptp(states[0]) > 0.08
    np.testing.assert_allclose(states[1], 0.2, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(initial, [0.1, 0.2])
    for expected, q in zip(planner.generated_tforms, states.T):
        assert_pose_close(expected, pose(model, model.createData(), q))
    again, times2, states2 = planner.generate(initial, 0.02)
    assert again
    np.testing.assert_array_equal(times, times2)
    np.testing.assert_array_equal(states, states2)
    # The caller's borrowed scratch view can move; owned planner snapshots cannot.
    for current, expected in zip(planner.tforms, original):
        np.testing.assert_array_equal(current.homogeneous, expected)
    for current, expected in zip(waypoints[1:], original[1:]):
        np.testing.assert_array_equal(current.homogeneous, expected)


def test_planner_advances_returned_solution_without_solver_side_effects():
    model, data = model_and_data()
    waypoints = [pose(model, data, q) for q in ([0.1, 0.2], [0.2, 0.2], [0.3, 0.2])]
    initial = np.array([0.1, 0.2])

    class RecordingSolver:
        def __init__(self):
            self.seeds = []
            self.results = []

        def solve(self, frame, target, init_state):
            self.seeds.append(np.array(init_state, copy=True))
            result = np.array(init_state, copy=True) + [0.01, 0.0]
            self.results.append(result.copy())
            return result

    ik = RecordingSolver()
    planner = CartesianPlanner(model, "tip", waypoints, ik)
    success, _, _ = planner.generate(initial, 0.05)
    assert success
    assert len(ik.seeds) > 2
    for seed, previous in zip(ik.seeds[1:], ik.results[:-1]):
        np.testing.assert_array_equal(seed, previous)
    np.testing.assert_array_equal(initial, [0.1, 0.2])


def test_failure_preserves_caller_state_and_return_shape():
    model, data = model_and_data()
    initial = np.array([0.1, 0.2])
    start = pose(model, data, initial)
    unreachable = pinocchio.SE3(np.eye(3), np.array([10.0, 0.0, 0.0]))
    planner = CartesianPlanner(
        model, "tip", [start, unreachable], solver(model, data, max_iters=2)
    )
    success, times, states = planner.generate(initial, 0.5)
    assert not success
    assert states.shape == (2, len(times))
    assert len(planner.generated_tforms) <= len(times)
    np.testing.assert_array_equal(initial, [0.1, 0.2])


def plan_poses(waypoints, dt=0.01, **options):
    """Solve the test paths with three translation axes and a spherical wrist."""
    model = pinocchio.Model()
    identity = pinocchio.SE3.Identity()
    base = model.addJoint(0, pinocchio.JointModelTranslation(), identity, "xyz")
    wrist = model.addJoint(base, pinocchio.JointModelSphericalZYX(), identity, "tip")
    model.addJointFrame(wrist)
    data = model.createData()
    ik = solver(model, data, max_translation_error=1e-4, max_rotation_error=1e-4)
    planner = CartesianPlanner(
        model, "tip", waypoints, ik, CartesianPlannerOptions(**options)
    )
    success, times, states = planner.generate(np.zeros(model.nq), dt)
    assert success
    for target, state in zip(planner.generated_tforms, states.T, strict=True):
        assert_pose_close(target, pose(model, data, state))
    return times, planner.generated_tforms


@pytest.mark.parametrize("blend_radius", [0.0, 0.1])
def test_half_turn_follows_slerp(blend_radius):
    # Both directions reach the same endpoint. Check the midpoint as well.
    start = Rotation.from_euler("z", 90, degrees=True)
    end = Rotation.from_euler("z", 180, degrees=True) * start
    waypoints = [pinocchio.SE3(r.as_matrix(), np.zeros(3)) for r in (start, end)]
    times, poses = plan_poses(
        waypoints,
        dt=1.0,
        max_angular_velocity=np.pi,
        max_angular_acceleration=np.pi,
        blend_radius=blend_radius,
    )
    np.testing.assert_allclose(times, [0, 1, 2])
    rotations = Rotation.from_matrix([p.rotation for p in waypoints])
    expected = Slerp([0, 2], rotations)(1).as_matrix()
    np.testing.assert_allclose(poses[1].rotation, expected, atol=1e-12)


def test_blend_right_angle():
    waypoints = [
        pinocchio.SE3(np.eye(3), np.array(p, dtype=float))
        for p in [(0, 0, 0), (1, 0, 0), (1, 1, 0)]
    ]
    stop_times, _ = plan_poses(waypoints, max_linear_velocity=0.5)
    times, poses = plan_poses(waypoints, blend_radius=0.2, max_linear_velocity=0.5)
    positions = np.array([pose.translation for pose in poses])

    # At 0.5 m/s, accelerating over the first 0.125 m takes 0.5 s.
    # Reach the blend at 1.85 s and spend 0.8 s turning through 90 degrees.
    assert stop_times[-1] == pytest.approx(5.0)
    assert times[-1] == pytest.approx(4.5)
    np.testing.assert_allclose(
        positions[[0, 185, 225, 265, -1]],
        [[0, 0, 0], [0.8, 0, 0], [0.95, 0.05, 0], [1, 0.2, 0], [1, 1, 0]],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        (positions[226] - positions[224]) / 0.02, [0.25, 0.25, 0]
    )
    distances = np.linalg.norm(positions[185:266] - waypoints[1].translation, axis=1)
    assert distances.max() <= 0.2 + 1e-12


@pytest.mark.parametrize("radius", [-0.01, np.inf, np.nan])
def test_invalid_blend_radius(radius):
    with pytest.raises(ValueError, match="Blend radius"):
        CartesianPlannerOptions(blend_radius=radius)


def test_blending_requires_trapezoidal_scaling():
    with pytest.raises(ValueError, match="trapezoidal"):
        CartesianPlannerOptions(use_trapezoidal_scaling=False, blend_radius=0.1)


@pytest.mark.parametrize("last_position", [[0.5, 0.5, 0.0], [1.0, 0.0, 0.0]])
def test_blend_changing_rotation_axis(last_position):
    # A change of rotation axis needs a blend even on a straight path.
    start = Rotation.from_euler("z", 0.7)
    mid = Rotation.from_euler("x", 2.0) * start
    end = Rotation.from_euler("y", -2.0) * mid
    waypoints = [
        pinocchio.SE3(start.as_matrix(), np.zeros(3)),
        pinocchio.SE3(mid.as_matrix(), np.array([0.5, 0.0, 0.0])),
        pinocchio.SE3(end.as_matrix(), np.array(last_position)),
    ]
    times, poses = plan_poses(
        waypoints,
        dt=0.005,
        blend_radius=0.25,
        max_angular_velocity=1.5,
        max_angular_acceleration=1.5,
    )
    # Recover spatial velocities from the planned poses, including both joins.
    rotations = Rotation.from_matrix([p.rotation for p in poses])
    dt = np.diff(times)[:, None]
    omega = (rotations[1:] * rotations[:-1].inv()).as_rotvec() / dt
    accel = np.diff(omega, axis=0) / ((dt[:-1] + dt[1:]) / 2)
    assert np.max(np.linalg.norm(omega, axis=1)) == pytest.approx(1.5, abs=1e-6)
    assert np.max(np.linalg.norm(accel, axis=1)) == pytest.approx(1.5, abs=1e-5)
    np.testing.assert_allclose(
        poses[0].homogeneous, waypoints[0].homogeneous, atol=1e-12
    )
    np.testing.assert_allclose(
        poses[-1].homogeneous, waypoints[-1].homogeneous, atol=1e-12
    )


def test_adjacent_blends_on_a_short_leg():
    # The blends touch halfway along the 2 cm leg. The sharper second
    # turn also limits how fast the arm can exit the first one.
    waypoints = [
        pinocchio.SE3(np.eye(3), np.array([x, y, 0.0]))
        for x, y in [(0, 0), (0.5, 0), (0.5, 0.02), (0.55, -0.03)]
    ]
    times, poses = plan_poses(waypoints, dt=0.001, blend_radius=0.1)
    positions = np.array([p.translation for p in poses])
    dt = np.diff(times)[:, None]
    v = np.diff(positions, axis=0) / dt
    accel = np.diff(v, axis=0) / ((dt[:-1] + dt[1:]) / 2)
    assert np.max(np.linalg.norm(accel, axis=1)) <= 1.0 + 1e-6
    join = np.argmin(np.linalg.norm(positions - [0.5, 0.01, 0], axis=1))
    # A 135 degree turn changes the velocity by 2*v*sin(135/2) over 0.02/v seconds.
    expected = np.sqrt(0.02 / (2 * np.sin(np.deg2rad(135 / 2))))
    assert v[join, 1] == pytest.approx(expected, abs=0.002)
    np.testing.assert_allclose(positions[-1], waypoints[-1].translation, atol=1e-12)


def test_blending_keeps_reversals_and_in_place_rotations():
    turn = Rotation.from_euler("z", 1.0).as_matrix()
    waypoints = [
        pinocchio.SE3(np.eye(3), np.zeros(3)),
        pinocchio.SE3(np.eye(3), np.array([1.0, 0.0, 0.0])),
        pinocchio.SE3(np.eye(3), np.zeros(3)),
        pinocchio.SE3(turn, np.zeros(3)),
        pinocchio.SE3(turn, np.array([0.0, 1.0, 0.0])),
    ]
    times, poses = plan_poses(waypoints, dt=2.0, blend_radius=0.2)
    np.testing.assert_allclose(times, [0, 2, 4, 6, 8])
    for expected, actual in zip(waypoints, poses):
        np.testing.assert_allclose(actual.homogeneous, expected.homogeneous, atol=1e-12)


def test_blending_stops_at_in_place_rotations_with_rounding_error():
    # Computing poses through a tool offset can move the tip by about 1e-16 m.
    first = Rotation.from_euler("x", 60, degrees=True)
    second = Rotation.from_euler("y", 60, degrees=True) * first
    waypoints = [
        pinocchio.SE3(np.eye(3), np.zeros(3)),
        pinocchio.SE3(first.as_matrix(), np.array([1e-16, 0.0, 0.0])),
        pinocchio.SE3(second.as_matrix(), np.array([1e-16, 1e-16, 0.0])),
    ]
    # Each turn takes 1.5 s, so the second sample should land on the middle pose.
    times, poses = plan_poses(
        waypoints,
        dt=1.5,
        max_angular_velocity=np.pi / 3,
        max_angular_acceleration=2 * np.pi / 3,
        blend_radius=0.02,
    )
    np.testing.assert_allclose(times, [0, 1.5, 3])
    for expected, actual in zip(waypoints, poses, strict=True):
        np.testing.assert_allclose(actual.homogeneous, expected.homogeneous, atol=1e-12)


def test_linear_and_angular_limits_use_their_own_distance():
    # Move 1 m while turning 2 rad. Translation limits the speed to half of
    # the move per second, and rotation limits the acceleration to one move
    # per second squared. That gives two 0.5 s ramps and a 1.5 s cruise.
    turn = Rotation.from_euler("z", 2.0).as_matrix()
    waypoints = [
        pinocchio.SE3(np.eye(3), np.zeros(3)),
        pinocchio.SE3(turn, np.array([1.0, 0.0, 0.0])),
    ]
    times, poses = plan_poses(
        waypoints,
        dt=0.25,
        max_linear_velocity=0.5,
        max_linear_acceleration=10.0,
        max_angular_velocity=5.0,
        max_angular_acceleration=2.0,
    )
    assert times[-1] == pytest.approx(2.5)
    # After the first ramp the hand has covered an eighth of both distances.
    np.testing.assert_allclose(poses[2].translation, [0.125, 0, 0], atol=1e-12)
    angle = Rotation.from_matrix(poses[2].rotation).magnitude()
    assert angle == pytest.approx(0.25)


def test_blending_subdivided_straight_line():
    waypoints = [
        pinocchio.SE3(np.eye(3), np.array([x, 0.0, 0.0]))
        for x in np.linspace(0, 1, 151)
    ]
    # Subdividing a straight move should leave its acceleration ramps intact.
    times, poses = plan_poses(waypoints, blend_radius=0.05)
    direct_times, direct = plan_poses([waypoints[0], waypoints[-1]])
    np.testing.assert_allclose(times, direct_times)
    np.testing.assert_allclose(
        [p.translation for p in poses], [p.translation for p in direct], atol=1e-12
    )


@pytest.mark.parametrize("count", [0, 1, 2])
def test_blending_needs_motion(count):
    rotation = Rotation.from_euler("xyz", [0.1, 0.2, 0.3]).as_matrix()
    waypoint = pinocchio.SE3(rotation, np.ones(3))
    with pytest.raises(ValueError, match="distinct"):
        plan_poses([waypoint] * count, blend_radius=0.1)
