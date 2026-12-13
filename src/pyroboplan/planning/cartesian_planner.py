"""Utilities for Cartesian (or task space) motion planning."""

import numpy as np
import pinocchio
from scipy.spatial.transform import Rotation, Slerp

from pyroboplan.trajectory.trapezoidal_velocity import TrapezoidalVelocityTrajectory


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

        self._blending = options.blend_radius > 0
        if self._blending:
            self._plan_blends()
            return

        # Generate the segments
        cur_time = 0.0
        self.segments = []
        for idx in range(1, len(self.tforms)):
            tform_start = self.tforms[idx - 1]
            tform_end = self.tforms[idx]

            # Figure out a time scaling.
            tform_diff = tform_end.actInv(tform_start)
            linear_distance = np.linalg.norm(tform_diff.translation)
            angular_distance = Rotation.from_matrix(tform_diff.rotation).magnitude()

            if options.use_trapezoidal_scaling:
                # Use trapezoidal scaling limited by both the linear and angular velocities and accelerations.
                if linear_distance > 0:
                    normalized_linear_accel = (
                        options.max_linear_acceleration / linear_distance
                    )
                    normalized_linear_vel = (
                        options.max_linear_velocity / linear_distance
                    )
                else:
                    normalized_linear_accel = normalized_linear_vel = np.inf

                if angular_distance > 0:
                    normalized_angular_accel = (
                        options.max_angular_acceleration / angular_distance
                    )
                    normalized_angular_vel = (
                        options.max_angular_velocity / angular_distance
                    )
                else:
                    normalized_angular_accel = normalized_angular_vel = np.inf

                max_normalized_accel = min(
                    normalized_linear_accel, normalized_angular_accel
                )
                max_normalized_vel = min(normalized_linear_vel, normalized_angular_vel)

                traj = TrapezoidalVelocityTrajectory(
                    np.array([0.0, 1.0]), max_normalized_vel, max_normalized_accel
                )
                final_time = cur_time + traj.segment_times[-1]
                self.segments.append((traj, final_time))
            else:
                # Use constant velocity at the specified max
                constant_vel_time = max(
                    linear_distance / options.max_linear_velocity,
                    angular_distance / options.max_angular_velocity,
                )
                final_time = cur_time + constant_vel_time
                self.segments.append((None, final_time))

            cur_time = final_time

    def _plan_blends(self):
        """Plan a straight move and a parabolic turn for each pair of waypoints."""
        options = self.options
        # Move i goes from waypoint i to i+1. With n moves there are
        # n+1 speed limits, including a stop at each end of the path.
        n = max(0, len(self.tforms) - 1)

        # Express each move in the world frame. The direction and rotation
        # vector give the translation and rotation per meter of travel.
        # For an in-place rotation we measure progress in radians instead.
        self.directions = np.zeros((n, 3))
        self.rotation_rates = np.zeros((n, 3))
        lengths = np.zeros(n)
        max_speed = np.full(n, options.max_linear_velocity, dtype=float)
        self.accelerations = np.full(n, options.max_linear_acceleration, dtype=float)
        for i in range(n):
            start, end = self.tforms[i : i + 2]
            delta = end.translation - start.translation
            rotation = Rotation.from_matrix(end.rotation @ start.rotation.T).as_rotvec()
            distance = np.linalg.norm(delta)
            angle = np.linalg.norm(rotation)
            lengths[i] = distance if distance > 0 else angle
            if lengths[i] == 0:
                continue
            self.directions[i] = delta / lengths[i]
            self.rotation_rates[i] = rotation / lengths[i]
            if not distance:
                max_speed[i] = options.max_angular_velocity
                self.accelerations[i] = options.max_angular_acceleration
            elif angle:
                max_speed[i] = min(
                    max_speed[i], options.max_angular_velocity * distance / angle
                )
                self.accelerations[i] = min(
                    self.accelerations[i],
                    options.max_angular_acceleration * distance / angle,
                )

        # Enter and leave each turn at the same speed v. We have 2*r/v
        # seconds to change direction, so the acceleration scales with v².
        self.radii = np.zeros(n + 1)
        speed_sq = np.zeros(n + 1)
        for i in range(1, n):
            incoming, outgoing = self.directions[i - 1 : i + 1]
            if (
                not incoming.any()
                or not outgoing.any()
                or np.linalg.norm(incoming + outgoing) < 1e-12
            ):
                # Reach a reversal or an in-place rotation at rest.
                continue
            a, b = self.rotation_rates[i - 1 : i + 1]
            turn = np.linalg.norm(outgoing - incoming)
            spin_change = np.linalg.norm(b - a)
            speed_sq[i] = min(max_speed[i - 1], max_speed[i]) ** 2
            if turn < 1e-12 and spin_change < 1e-12:
                # An extra point along a straight move needs no blend.
                continue

            r = min(options.blend_radius, lengths[i - 1] / 2, lengths[i] / 2)
            self.radii[i] = r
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

        # How fast can we reach the next turn? How much room do we need
        # to slow down for it? Apply v1² <= v0² + 2*a*d in both directions.
        self.straight_lengths = lengths - self.radii[:-1] - self.radii[1:]
        max_change = 2 * self.accelerations * self.straight_lengths
        for i in range(n):
            speed_sq[i + 1] = min(speed_sq[i + 1], speed_sq[i] + max_change[i])
        for i in reversed(range(n)):
            speed_sq[i] = min(speed_sq[i], speed_sq[i + 1] + max_change[i])

        # A segment covers the trimmed straight move and the turn at its
        # end. If two blends touch, the straight part has zero length.
        self.blend_speeds = np.sqrt(speed_sq)
        self.peak_speeds = np.zeros(n)
        self.turn_times = np.zeros(n)
        self.segments = []
        end_time = 0.0
        for i, length in enumerate(self.straight_lengths):
            v0, v1 = self.blend_speeds[i : i + 2]
            if length > 0:
                # The area under the speed trapezoid must equal length.
                # Without a cruise phase the two ramps cover
                # (peak² - v0²)/(2*a) + (peak² - v1²)/(2*a).
                accel = self.accelerations[i]
                peak = min(max_speed[i], np.sqrt(accel * length + (v0**2 + v1**2) / 2))
                self.peak_speeds[i] = peak
                up, down = (peak - v0) / accel, (peak - v1) / accel
                end_time += (length + accel * (up**2 + down**2) / 2) / peak
            if self.radii[i + 1] > 0:
                self.turn_times[i] = 2 * self.radii[i + 1] / v1
                end_time += self.turn_times[i]
            if length > 0 or self.turn_times[i] > 0:
                self.segments.append((i, end_time))
        if not self.segments:
            raise ValueError("Blending requires at least two distinct poses.")

    def _interpolate_blended_pose(self, segment_idx, t):
        """Evaluate the straight part or the turn of a blended segment at time t."""
        i, end_time = self.segments[segment_idx]
        remaining = end_time - t
        direction = self.directions[i]
        rate = self.rotation_rates[i]
        if self.turn_times[i] and remaining <= self.turn_times[i]:
            # At u=0 we are r before the waypoint. At u=1 we are r past
            # it. The incoming speed falls from v to zero as the outgoing
            # speed rises from zero to v.
            via = self.tforms[i + 1]
            u = 1 - remaining / self.turn_times[i]
            r = self.radii[i + 1]
            before = -r * (1 - u) ** 2
            after = r * u**2
            p = via.translation + before * direction + after * self.directions[i + 1]
            # Compose the two rotations. Adding rotation vectors would give
            # the wrong endpoint velocities when the axes differ.
            R_in = Rotation.from_rotvec(before * rate)
            R_out = Rotation.from_rotvec(after * self.rotation_rates[i + 1])
            R = (R_out * R_in).as_matrix() @ via.rotation
        else:
            # Accelerate, cruise, then brake to the entry speed of the turn.
            start = self.tforms[i]
            start_time = self.segments[segment_idx - 1][1] if segment_idx else 0.0
            elapsed = t - start_time
            remaining -= self.turn_times[i]
            accel = self.accelerations[i]
            v0, v1 = self.blend_speeds[i : i + 2]
            peak = self.peak_speeds[i]
            up = (peak - v0) / accel
            down = (peak - v1) / accel
            if elapsed < up:
                s = v0 * elapsed + accel * elapsed**2 / 2
            elif remaining < down:
                s = self.straight_lengths[i] - v1 * remaining - accel * remaining**2 / 2
            else:
                s = peak * elapsed - accel * up**2 / 2
            s += self.radii[i]
            p = start.translation + s * direction
            R = Rotation.from_rotvec(s * rate).as_matrix() @ start.rotation
        return pinocchio.SE3(R, p)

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
        # Adding the blend durations can leave the last sample a few
        # floating-point steps short of the endpoint.
        if self._blending and np.isclose(t_vec[-1], t_final, rtol=1e-12, atol=0):
            t_vec[-1] = t_final
        elif t_vec[-1] != t_final:
            t_vec = np.append(t_vec, t_final)
        num_pts = len(t_vec)

        q = np.zeros([self.model.nq, num_pts])
        q[:, 0] = q_init

        q_cur = np.array(q_init, dtype=float, copy=True)
        segment_idx = 0
        t_prev = 0

        for idx, t in enumerate(t_vec):
            while t > self.segments[segment_idx][1]:
                t_prev = self.segments[segment_idx][1]
                segment_idx += 1

            if self._blending:
                tform = self._interpolate_blended_pose(segment_idx, t)
            else:
                # Without blending each segment interpolates two waypoints.
                traj, end_time = self.segments[segment_idx]
                elapsed = t - t_prev
                start, end = self.tforms[segment_idx : segment_idx + 2]
                if traj is None:
                    alpha = elapsed / (end_time - t_prev)
                else:
                    alpha, _, _ = traj.evaluate(min(elapsed, traj.segment_times[-1]))
                p = alpha * end.translation + (1.0 - alpha) * start.translation
                rotations = Rotation.from_matrix([start.rotation, end.rotation])
                R = Slerp([0.0, 1.0], rotations)(alpha).as_matrix()
                tform = pinocchio.SE3(R, p)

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
