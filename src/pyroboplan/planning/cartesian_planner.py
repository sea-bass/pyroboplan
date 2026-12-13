"""Utilities for Cartesian (or task space) motion planning."""

import numpy as np
import pinocchio
from scipy.spatial.transform import Rotation


class CartesianPlannerOptions:
    """Options for Cartesian planning."""

    def __init__(
        self,
        use_trapezoidal_scaling=True,
        max_linear_velocity=1.0,
        max_linear_acceleration=1.0,
        max_angular_velocity=1.0,
        max_angular_acceleration=1.0,
        blend_radius=0.0,
    ):
        """
        Initializes a set of Cartesian planning options.

        Parameters
        ----------
            use_trapezoidal_scaling : bool
                If True, uses trapezoidal velocity time scaling.
                Otherwise, uses linear time scaling.
            max_linear_velocity : float
                The maximum linear velocity magnitude, in meters per second.
            max_linear_acceleration : float
                The maximum linear acceleration magnitude, in meters per second squared.
            max_angular_velocity : float
                The maximum angular velocity magnitude, in radians per second.
            max_angular_acceleration : float
                The maximum angular acceleration magnitude, in radians per second squared.
            blend_radius : float
                Distance in meters before and after each intermediate waypoint
                over which to blend position and orientation. Limited to half
                the length of either neighboring move. A positive radius
                requires trapezoidal scaling and can bypass intermediate poses.
                The default of zero keeps the original waypoint interpolation.
        """
        self.use_trapezoidal_scaling = use_trapezoidal_scaling

        if max_linear_velocity <= 0:
            raise ValueError("Max linear velocity must be positive.")
        self.max_linear_velocity = max_linear_velocity
        if max_linear_acceleration <= 0:
            raise ValueError("Max linear acceleration must be positive.")
        self.max_linear_acceleration = max_linear_acceleration
        if max_angular_velocity <= 0:
            raise ValueError("Max angular velocity must be positive.")
        self.max_angular_velocity = max_angular_velocity
        if max_angular_acceleration <= 0:
            raise ValueError("Max angular acceleration must be positive.")
        self.max_angular_acceleration = max_angular_acceleration
        if not np.isfinite(blend_radius) or blend_radius < 0:
            raise ValueError("Blend radius must be finite and nonnegative.")
        if blend_radius > 0 and not use_trapezoidal_scaling:
            raise ValueError("Blending requires trapezoidal scaling.")
        self.blend_radius = blend_radius


class CartesianPlanner:
    """
    Cartesian (or task space) motion planner.

    This tool will plan a Cartesian trajectory through a set of poses,
    and then use an inverse kinematics solver to incrementally solve for valid
    robot joint configurations to achieve this task-space trajectory.

    Some good resources:
      * Slides: https://www.diag.uniroma1.it/~deluca/rob1_en/14_TrajectoryPlanningCartesian.pdf
      * PickNik blog: https://picknik.ai/cartesian%20planners/moveit/motion%20planning/2021/01/07/guide-to-cartesian-planners-in-moveit.html
    """

    def __init__(
        self, model, target_frame, tforms, ik_solver, options=CartesianPlannerOptions()
    ):
        """
        Initializes a Cartesian motion planner instance.

        Parameters
        ----------
            model : `pinocchio.Model`
                The model to use for motion planning.
            target_frame : str
                The name of the target frame in the model defining the Cartesian motion.
            tforms : list[`pinocchio.SE3`]
                A list of pose waypoints, in SE3, for the target frame to move through.
            ik_solver : any
                Any valid inverse kinematics solver from this library.
            options : `pyroboplan.planning.cartesian_planner.CartesianPlannerOptions`, optional
                A set of Cartesian planning options.
                If not set, a default set of options will be used.
        """
        self.model = model
        self.target_frame = target_frame
        # Own the waypoints: callers may pass views into mutable Pinocchio Data.
        self.tforms = [pinocchio.SE3(tform) for tform in tforms]
        self.ik_solver = ik_solver
        self.options = options
        self.segments = self.create_segments()

    def create_segments(self):
        """
        Split the path into acceleration, cruise, braking and turning intervals.

        A stop is a waypoint with zero speed. A blend connects two moves
        at the same speed, changing the direction of travel.

        Returns
        -------
            list of tuples
                Each segment contains the start and end times in seconds,
                the starting pose, and the initial and final Cartesian
                velocities in the world frame.
        """
        options = self.options
        n = max(0, len(self.tforms) - 1)

        # Each direction gives the translation and rotation per meter
        # of travel in the world frame. Multiplying it by the speed gives
        # both velocities. For a rotation in place, use radians instead.
        directions = []
        lengths = np.zeros(n)
        max_speed = np.zeros(n)
        acceleration = np.zeros(n)
        for i, (start, end) in enumerate(zip(self.tforms, self.tforms[1:])):
            delta = end.translation - start.translation
            rotation = np.zeros(3)
            if not np.array_equal(start.rotation, end.rotation):
                # Follow Slerp's choice of axis even for a half turn, then
                # express the relative rotation in the world frame.
                first, last = Rotation.from_matrix([start.rotation, end.rotation])
                rotation = first.apply((first.inv() * last).as_rotvec())
            distance = np.linalg.norm(delta)
            angle = np.linalg.norm(rotation)
            lengths[i] = distance if distance > 0 else angle
            if lengths[i] == 0:
                directions.append(pinocchio.Motion.Zero())
                continue
            directions.append(pinocchio.Motion(delta, rotation) / lengths[i])

            # The slower of translation and rotation sets the pace.
            max_speed[i] = lengths[i] / max(
                distance / options.max_linear_velocity,
                angle / options.max_angular_velocity,
            )
            acceleration[i] = lengths[i] / max(
                distance / options.max_linear_acceleration,
                angle / options.max_angular_acceleration,
            )

        # Trapezoidal moves start and end at rest. Without blending,
        # keep the speed at each intermediate waypoint at zero as well.
        radii = np.zeros(n + 1)
        speed_sq = np.zeros(n + 1)
        direction_tolerance = 1e-12
        for i in range(1, n):
            incoming, outgoing = directions[i - 1 : i + 1]
            r = min(options.blend_radius, lengths[i - 1] / 2, lengths[i] / 2)
            if (
                r == 0
                or not incoming.linear.any()
                or not outgoing.linear.any()
                or np.linalg.norm(incoming.linear + outgoing.linear)
                < direction_tolerance
            ):
                # Reach a reversal or an in-place rotation at rest.
                continue

            # At speed v it takes 2*r/v seconds to change direction.
            # Linear acceleration is v² times the direction change / (2*r).
            a, b = incoming.angular, outgoing.angular
            turn = np.linalg.norm(outgoing.linear - incoming.linear)
            spin_change = np.linalg.norm(b - a)
            speed_sq[i] = min(max_speed[i - 1], max_speed[i]) ** 2
            if turn < direction_tolerance and spin_change < direction_tolerance:
                # An extra point along a straight move needs no blend.
                continue

            radii[i] = r
            if turn:
                speed_sq[i] = min(
                    speed_sq[i], 2 * r * options.max_linear_acceleration / turn
                )

            # At fraction u of the turn the angular velocity is
            # v*((1-u)*a + u*b), where a rotates about b. Differentiating
            # gives two perpendicular terms, (b-a)/(2*r) and u*(1-u)*(b x a),
            # both scaled by v². Their combined magnitude peaks at u=1/2.
            cross = np.linalg.norm(np.cross(b, a))
            angular_accel_per_v2 = np.hypot(spin_change / (2 * r), cross / 4)
            if angular_accel_per_v2:
                speed_sq[i] = min(
                    speed_sq[i], options.max_angular_acceleration / angular_accel_per_v2
                )

        # Leave room to accelerate from the previous turn and brake for
        # the next. Apply v1² <= v0² + 2*a*d in both directions.
        straight_lengths = lengths - radii[:-1] - radii[1:]
        max_change = 2 * acceleration * straight_lengths
        for i in range(n):
            speed_sq[i + 1] = min(speed_sq[i + 1], speed_sq[i] + max_change[i])
        for i in reversed(range(n)):
            speed_sq[i] = min(speed_sq[i], speed_sq[i + 1] + max_change[i])
        speeds = np.sqrt(speed_sq)

        segments = []
        time = 0.0
        for i, length in enumerate(straight_lengths):
            direction = directions[i]
            v0, v1 = speeds[i : i + 2]
            phases = []
            if length > 0 and options.use_trapezoidal_scaling:
                # Without a cruise phase, the two ramps must cover the
                # entire distance: (peak² - v0²)/(2*a) + (peak² - v1²)/(2*a).
                accel = acceleration[i]
                peak = min(max_speed[i], np.sqrt(accel * length + (v0**2 + v1**2) / 2))
                up = (peak - v0) / accel
                down = (peak - v1) / accel
                ramp_distance = (v0 + peak) * up / 2 + (v1 + peak) * down / 2
                cruise = direction * peak
                phases = [
                    (up, direction * v0, cruise),
                    ((length - ramp_distance) / peak, cruise, cruise),
                    (down, cruise, direction * v1),
                ]
            elif length > 0:
                velocity = direction * max_speed[i]
                phases = [(length / max_speed[i], velocity, velocity)]

            # A turn is another ramp, this time between different directions.
            if radii[i + 1] > 0:
                turn_time = 2 * radii[i + 1] / v1
                phases.append((turn_time, direction * v1, directions[i + 1] * v1))

            # Anchor each straight move to its waypoint, skipping the part
            # covered by the previous turn.
            pose = self.tforms[i]
            if radii[i] > 0:
                offset = direction * radii[i]
                pose = pinocchio.SE3(
                    Rotation.from_rotvec(offset.angular).as_matrix() @ pose.rotation,
                    pose.translation + offset.linear,
                )
            for duration, velocity_in, velocity_out in phases:
                end_time = time + duration
                if end_time > time:
                    segment = (time, end_time, pose, velocity_in, velocity_out)
                    segments.append(segment)
                    pose = self.interpolate_pose(segment, end_time)
                    time = end_time

        if not segments:
            raise ValueError("Cartesian planning requires at least two distinct poses.")
        return segments

    @staticmethod
    def interpolate_pose(segment, t):
        """
        Evaluate the position and orientation at time t within a segment.

        At elapsed time s in an interval of duration T, the two velocities
        have weights 1 - s/T and s/T. Equal velocities give a cruise.
        A zero velocity at one end gives an acceleration or braking ramp.
        Different directions give a turn.

        Parameters
        ----------
            segment : tuple
                One interval returned by create_segments.
            t : float
                Time in seconds from the start of the plan.

        Returns
        -------
            pinocchio.SE3
                The target pose in the world frame.
        """
        start_time, end_time, start, velocity_in, velocity_out = segment
        elapsed = t - start_time
        # Integrate the weights to get the time spent in each direction.
        outgoing_time = elapsed**2 / (2 * (end_time - start_time))
        incoming_time = elapsed - outgoing_time

        incoming = velocity_in * incoming_time
        outgoing = velocity_out * outgoing_time
        position = start.translation + incoming.linear + outgoing.linear
        # Compose rotations in the world frame. Adding rotation vectors
        # would give the wrong endpoint velocities when the axes differ.
        rotation_in = Rotation.from_rotvec(incoming.angular)
        rotation_out = Rotation.from_rotvec(outgoing.angular)
        rotation = (rotation_out * rotation_in).as_matrix() @ start.rotation
        return pinocchio.SE3(rotation, position)

    def generate(self, q_init, dt):
        """
        Generates a set of joint trajectories from the Cartesian plan at a specified sample time.

        Parameters
        ----------
            q_init : array-like
                The starting joint configuration for the robot.
                This is used as the initial condition for solving inverse kinematics.
            dt : float
                The sample time to use for trajectory generation, in seconds.

        Returns
        -------
            tuple(bool, array-like, array-like)
                The tuple of (success, t_vec, q_vec) corresponding to a success metric,
                the vector of times, and vector of joint positions, respectively.
        """
        self.generated_tforms = []

        t_start = 0
        t_final = self.segments[-1][1]
        t_vec = np.arange(t_start, t_final, dt)
        # Rounding can leave the last sample a few floating-point steps
        # short of the endpoint. Include the exact final time only once.
        time_tolerance = len(self.segments) * np.spacing(t_final)
        if t_final - t_vec[-1] <= time_tolerance:
            t_vec[-1] = t_final
        else:
            t_vec = np.append(t_vec, t_final)
        num_pts = len(t_vec)

        q = np.zeros([self.model.nq, num_pts])
        q[:, 0] = q_init

        q_cur = np.array(q_init, dtype=float, copy=True)
        segment_idx = 0

        for idx, t in enumerate(t_vec):
            while t > self.segments[segment_idx][1]:
                segment_idx += 1
            tform = self.interpolate_pose(self.segments[segment_idx], t)
            self.generated_tforms.append(tform)
            q_sol = self.ik_solver.solve(self.target_frame, tform, init_state=q_cur)
            if q_sol is None:
                print(f"Failed to solve on point {idx + 1} out of {num_pts}")
                return False, t_vec, q
            q[:, idx] = q_sol
            # Warm-start from the accepted solution, independently of
            # whether the solver modifies or replaces its initial state.
            q_cur = np.array(q_sol, dtype=float, copy=True)

        return True, t_vec, q
