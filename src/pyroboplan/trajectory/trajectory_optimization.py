"""Utilities for trajectory optimization based planning."""

from functools import partial
import numpy as np
import time
import warnings

import pinocchio
from pydrake.autodiffutils import InitializeAutoDiff, ExtractGradient, ExtractValue
from pydrake.solvers import (
    MathematicalProgram,
    QuadraticConstraint,
    Solve,
    SolverOptions,
    SnoptSolver,
)

from pyroboplan.core.utils import (
    calculate_collision_vector_and_jacobians,
    get_collision_pair_indices_from_bodies,
)
from pyroboplan.trajectory.polynomial import CubicPolynomialTrajectory


class CubicTrajectoryOptimizationOptions:
    """Options for cubic polynomial trajectory optimization."""

    def __init__(
        self,
        num_waypoints=3,
        samples_per_segment=11,
        min_segment_time=0.01,
        max_segment_time=10.0,
        min_vel=-np.inf,
        max_vel=np.inf,
        min_accel=-np.inf,
        max_accel=np.inf,
        min_jerk=-np.inf,
        max_jerk=np.inf,
        max_planning_time=30.0,
        check_collisions=False,
        collision_link_list=[],
        min_collision_dist=0.0,
        collision_influence_dist=0.1,
        collision_avoidance_cost_weight=0.0,
        max_collision_refinements=10,
        collision_check_resolution=0.005,
        init_vel=None,
        final_vel=None,
        init_accel=None,
        final_accel=None,
        enforce_accel_continuity=True,
    ):
        """
        Initializes a set of options for cubic polynomial trajectory optimization.

        Parameters
        ----------
            num_waypoints : int
                The number of waypoints in the trajectory. Must be greater than or equal to 2.
            samples_per_segment : int
                The number of samples to take along each trajectory segment for setting kinematic and collision constraints.
            min_segment_time : float
                The minimum duration of a trajectory segment, in seconds.
            max_segment_time : float
                The maximum duration of a trajectory segment, in seconds.
            min_vel : float, or array-like
                The minimum velocity along the trajectory.
                If scalar, applies to all degrees of freedom; otherwise allows for different limits per degree of freedom.
            max_vel : float or array-like
                The maximum velocity along the trajectory.
                If scalar, applies to all degrees of freedom; otherwise allows for different limits per degree of freedom.
            min_accel : float, or array-like
                The minimum acceleration along the trajectory.
                If scalar, applies to all degrees of freedom; otherwise allows for different limits per degree of freedom.
            max_accel : float or array-like
                The maximum acceleration along the trajectory.
                If scalar, applies to all degrees of freedom; otherwise allows for different limits per degree of freedom.
            min_jerk : float, or array-like
                The minimum jerk along the trajectory.
                If scalar, applies to all degrees of freedom; otherwise allows for different limits per degree of freedom.
            max_jerk : float or array-like
                The maximum jerk along the trajectory.
                If scalar, applies to all degrees of freedom; otherwise allows for different limits per degree of freedom.
            max_planning_time : float
                The maximum planning time, in seconds.
            check_collisions : bool
                If true, adds collision constraints to trajectory optimization.
            collision_link_list : list[str]
                A list of collision objects over which to check minimum distance constraints.
            min_collision_dist : float
                The minimum allowable collision distance, in meters.
            collision_influence_dist : float
                The distance for collision/distance checks, in meters, above which to ignore results.
            collision_avoidance_cost_weight : float
                Weight for a cost function that penalizes the minimum distance from collision.
                If this is set to zero, the cost function is not added to the mathematical program.
            max_collision_refinements : int
                Collision constraints are only enforced at samples, so after solving, the trajectory is checked densely.
                If it comes closer than `min_collision_dist` to a collision anywhere, constraint samples are added at
                those locations, the sample density of the affected segments is doubled, and the problem is re-solved
                starting from the previous solution.
                This is the maximum number of such re-solves before giving up.
            collision_check_resolution : float
                The maximum joint motion, in radians (or meters for prismatic joints), between dense collision checks.
            init_vel : float, or array-like, optional
                The initial velocity of the trajectory.
                If scalar, applies to all degrees of freedom; otherwise allows for different values per degree of freedom.
                If not specified, the initial velocity is zero.
            final_vel : float, or array-like, optional
                The final velocity of the trajectory.
                If scalar, applies to all degrees of freedom; otherwise allows for different values per degree of freedom.
                If not specified, the final velocity is zero.
            init_accel : float, or array-like, optional
                The initial acceleration of the trajectory.
                If scalar, applies to all degrees of freedom; otherwise allows for different values per degree of freedom.
                If not specified, the initial acceleration is unconstrained.
            final_accel : float, or array-like, optional
                The final acceleration of the trajectory.
                If scalar, applies to all degrees of freedom; otherwise allows for different values per degree of freedom.
                If not specified, the final acceleration is unconstrained.
            enforce_accel_continuity : bool, optional
                If true, constrains the acceleration to be continuous at intermediate waypoints.
                Defaults to true.

                The cubic Hermite segments share only the segment durations, so for each degree
                of freedom a path with N fixed waypoint positions has N velocity nodes. The two
                endpoint velocities are fixed by `init_vel` and `final_vel`, leaving N - 2 free
                interior velocities and N - 1 shared segment durations. Acceleration continuity
                adds N - 2 equalities per degree of freedom, and each prescribed endpoint
                acceleration adds one more. This matters for the following cases:

                * A path with only start and goal positions (a 2-waypoint path) has free
                  interior waypoint positions, so all intermediate waypoints remain C2
                  continuous by default. If the equality constraints still exceed the free
                  variables (for example, fewer than 4 waypoints with both endpoint
                  accelerations prescribed on a multi-DOF robot), a `ValueError` is raised
                  before solving.
                * A fully specified path (all N waypoint positions given) with prescribed
                  endpoint accelerations is generally over-constrained if every continuity
                  constraint is kept. To keep it feasible with the smallest possible relaxation,
                  the continuity constraint at the first interior waypoint (j = 0) is omitted
                  only when `init_accel` is set, and the continuity constraint at the last
                  interior waypoint (j = N - 3) is omitted only when `final_accel` is set. All
                  other interior waypoints (1 <= j <= N - 4) stay C2 continuous. With both
                  endpoint accelerations prescribed, a fully specified path needs at least 4
                  waypoints; a 3-waypoint path has only one interior velocity node per degree
                  of freedom (D + 2 free variables) against 2 * D endpoint acceleration
                  equations, so it is over-constrained for D > 2 and raises `ValueError`.

                If false, all intermediate acceleration continuity constraints are omitted and
                only the prescribed endpoint acceleration conditions are enforced.
        """
        if num_waypoints < 2:
            raise ValueError(
                "The number of waypoints must be greater than or equal to 2."
            )
        if min_segment_time <= 0:
            raise ValueError("The minimum segment time must be positive.")

        self.num_waypoints = num_waypoints
        self.samples_per_segment = samples_per_segment
        self.min_segment_time = min_segment_time
        self.max_segment_time = max_segment_time
        self.min_vel = min_vel
        self.max_vel = max_vel
        self.min_accel = min_accel
        self.max_accel = max_accel
        self.min_jerk = min_jerk
        self.max_jerk = max_jerk

        self.max_planning_time = max_planning_time

        self.check_collisions = check_collisions
        self.collision_link_list = collision_link_list
        self.min_collision_dist = min_collision_dist
        self.collision_influence_dist = collision_influence_dist
        self.collision_avoidance_cost_weight = collision_avoidance_cost_weight
        self.max_collision_refinements = max_collision_refinements
        self.collision_check_resolution = collision_check_resolution
        self.init_vel = init_vel
        self.final_vel = final_vel
        self.init_accel = init_accel
        self.final_accel = final_accel
        self.enforce_accel_continuity = enforce_accel_continuity


class CubicTrajectoryOptimization:
    """
    Trajectory optimization based planner.

    This uses the direct collocation approach to optimize over waypoint and collocation point placements that describe a multi-segment cubic polynomial trajectory.

    Some good resources include:
        * Matthew Kelly's tutorials: https://www.matthewpeterkelly.com/tutorials/trajectoryOptimization/index.html
        * Russ Tedrake's manipulation course book: https://underactuated.mit.edu/trajopt.html
    """

    def __init__(
        self, model, collision_model, options=CubicTrajectoryOptimizationOptions()
    ):
        """
        Creates an instance of a cubic trajectory optimization planner.

        Parameters
        ----------
            model : `pinocchio.Model`
                The model to use for this solver.
            collision_model : `pinocchio.GeometryModel`
                The model to use for collision checking.
            options : `CubicTrajectoryOptimizationOptions`, optional
                The options to use for planning. If not specified, default options are used.
        """
        self.model = model
        self.collision_model = collision_model
        self.data = self.model.createData()
        self.collision_data = self.collision_model.createData()
        self.options = options

    def _process_limits(self, limits, num_dofs, name):
        """
        Helper function to process kinematics limits options.

          * If the input limits are scalar, reshape them to the number of degrees of freedom.
          * Whether the input limits are scalar, a list, or a numpy array, always return a numpy array.
          * If the input limits are not scalar, but the wrong size, this will raise an Exception.

        Parameters
        ----------
            limits : None, float, or array-like
                The input limits in various formats.
            num_dofs : int
                The number of degrees of freedom.
            name : str
                The name of the input limits, to generate a descriptive error.

        Return
        ------
            numpy.ndarray
                The processed limits, for compatibility with trajectory optimization.
        """
        limits = np.array(limits)
        if len(limits.shape) == 0 or limits.shape[0] == 1:
            limits = limits * np.ones(num_dofs)
        elif limits.shape != (num_dofs,):
            raise ValueError(f"{name} vector must have shape ({num_dofs},)")
        return limits

    def _eval_position(self, x, x_d, xc_d, h, k, n, step):
        """
        Helper function to symbolically evaluate a trajectory position.

        This directly relates to equation 4.13 in https://epubs.siam.org/doi/10.1137/16M1062569.

        This follows the author's correction to equation 4.13, appended to that paper.
        See also equation 17 in "Collocation Methods for Second Order Systems" (RSS 2022).

        Parameters
        ----------
            x : pydrake.autodiffutils.AutoDiffXd
                The waypoint position points.
            x_d : pydrake.autodiffutils.AutoDiffXd
                The waypoint velocity points.
            xc_d : pydrake.autodiffutils.AutoDiffXd
                The collocation velocity points.
            h : pydrake.autodiffutils.AutoDiffXd
                The time segment durations.
            k : int
                The trajectory segment index.
            n : int | slice
                The degree of freedom index, or a slice to evaluate several at once.
            step : float
                The normalized distance, between 0 and 1, along that segment.

        Return
        ------
            pydrake.autodiffutils.AutodiffXd
                The position along the specified segment evaluated at the specified step.
        """
        return (
            x[k, n]
            + x_d[k, n] * (step * h[k])
            + 0.5
            * (-3.0 * x_d[k, n] + 4.0 * xc_d[k, n] - x_d[k + 1, n])
            * (step * h[k]) ** 2
            / h[k]
            + (2.0 / 3.0)
            * (x_d[k, n] - 2.0 * xc_d[k, n] + x_d[k + 1, n])
            * (step * h[k]) ** 3
            / h[k] ** 2
        )

    def _eval_velocity(self, x_d, xc_d, h, k, n, step):
        """
        Helper function to symbolically evaluate a trajectory velocity.

        This is the first derivative of equation 4.13 in https://epubs.siam.org/doi/10.1137/16M1062569.

        Parameters
        ----------
            x_d : pydrake.autodiffutils.AutoDiffXd
                The waypoint velocity points.
            xc_d : pydrake.autodiffutils.AutoDiffXd
                The collocation velocity points.
            h : pydrake.autodiffutils.AutoDiffXd
                The time segment durations.
            k : int
                The trajectory segment index.
            n : int
                The degree of freedom index.
            step : float
                The normalized distance, between 0 and 1, along that segment.

        Return
        ------
            pydrake.autodiffutils.AutoDiffXd
                The velocity along the specified segment evaluated at the specified step.
        """
        return (
            x_d[k, n]
            + (-3.0 * x_d[k, n] + 4.0 * xc_d[k, n] - x_d[k + 1, n])
            * (step * h[k])
            / h[k]
            + 2.0
            * (x_d[k, n] - 2.0 * xc_d[k, n] + x_d[k + 1, n])
            * (step * h[k]) ** 2
            / h[k] ** 2
        )

    def _eval_acceleration(self, x_d, xc_d, h, k, n, step):
        """
        Helper function to symbolically evaluate a trajectory acceleration.

        This is the second derivative of equation 4.13 in https://epubs.siam.org/doi/10.1137/16M1062569.

        Parameters
        ----------
            x_d : pydrake.autodiffutils.AutoDiffXd
                The waypoint velocity points.
            xc_d : pydrake.autodiffutils.AutoDiffXd
                The collocation velocity points.
            h : pydrake.autodiffutils.AutoDiffXd
                The time segment durations.
            k : int
                The trajectory segment index.
            n : int
                The degree of freedom index.
            step : float
                The normalized distance, between 0 and 1, along that segment.

        Return
        ------
            pydrake.autodiffutils.AutoDiffXd
                The acceleration along the specified segment evaluated at the specified step.
        """
        return (-3.0 * x_d[k, n] + 4.0 * xc_d[k, n] - x_d[k + 1, n]) / h[k] + 4.0 * (
            x_d[k, n] - 2.0 * xc_d[k, n] + x_d[k + 1, n]
        ) * (step * h[k]) / h[k] ** 2

    def _eval_jerk(self, x_d, xc_d, h, k, n, step):
        """
        Helper function to symbolically evaluate a trajectory jerk.

        This is the third derivative of equation 4.13 in https://epubs.siam.org/doi/10.1137/16M1062569.

        Parameters
        ----------
            x_d : pydrake.autodiffutils.AutoDiffXd
                The waypoint velocity points.
            xc_d : pydrake.autodiffutils.AutoDiffXd
                The collocation velocity points.
            h : pydrake.autodiffutils.AutoDiffXd
                The time segment durations.
            k : int
                The trajectory segment index.
            n : int
                The degree of freedom index.
            step : float
                The normalized distance, between 0 and 1, along that segment.

        Return
        ------
            pydrake.autodiffutils.AutoDiffXd
                The jerk along the specified segment evaluated at the specified step.
        """
        return 8.0 * (x_d[k, n] - 2.0 * xc_d[k, n] + x_d[k + 1, n]) / h[k] ** 2

    def _total_time_cost(self, h, weight=1.0):
        """
        Helper function that sets a quadratic cost on the total trajectory time.

        Parameters
        ----------
            h : pydrake.autodiffutils.AutoDiffXd
                The time segment durations.
            weight : float, optional
                A weight to scale the cost function.

        Return
        ------
            pydrake.autodiffutils.AutoDiffXd
                Quadratic cost on the total trajectory time.
        """
        total_time = 0.0
        for step in h:
            total_time += step
        return weight * total_time**2

    def _collision_constraint(
        self,
        vars,
        num_dofs,
        steps,
        collision_pairs,
        min_allowable_dist,
        influence_dist,
    ):
        """
        Helper function to evaluate the collision constraint along one trajectory segment, and its gradients.

        These calculations are based off the following resources:
          * https://typeset.io/pdf/a-collision-free-mpc-for-whole-body-dynamic-locomotion-and-1l6itpfk.pdf
          * https://laas.hal.science/hal-04425002

        Parameters
        ----------
            vars : array-like of pydrake.autodiffutils.AutoDiffXd or float
                The decision variables of trajectory segment k, flattened as
                [x[k], x_d[k], x_d[k+1], xc_d[k], h[k]].
            num_dofs : int
                The number of degrees of freedom.
            steps : array-like
                The normalized distances, between 0 and 1, along the segment at which to evaluate collisions.
            collision_pairs : list[int]
                A list containing the indices of collision model pairs to check.
            min_allowable_dist : float
                The minimum allowable collision distance, in meters, for the constraint to be satisfied.
                Positive is out of collision and negative is in collision.
            influence_dist : float
                The distance over which the collision distance has an effect on the constraint gradient.
                This value should be larger than `min_allowable_dist`.

        Return
        ------
            array-like of pydrake.autodiffutils.AutoDiffXd or float
                The smoothed constraint value for every sample and collision pair, which is at most 1.0
                when the constraint is satisfied, with its gradient if the input was an AutoDiffXd array.
        """
        # Drake may evaluate this constraint with plain floats (e.g., to check infeasibility),
        # in which case only the values should be returned.
        is_autodiff = vars.dtype == object
        if is_autodiff:
            values = ExtractValue(vars).flatten()
        else:
            values = np.asarray(vars, dtype=float).flatten()
        D = num_dofs
        x_k = values[:D]
        x_d_k = values[D : 2 * D]
        x_d_k1 = values[2 * D : 3 * D]
        xc_d_k = values[3 * D : 4 * D]
        h_k = values[4 * D]

        num_pairs = len(collision_pairs)
        constraint = np.zeros(len(steps) * num_pairs)
        gradient = np.zeros((len(steps) * num_pairs, 4 * D + 1))
        # Minimum distances are smoothed using a squared hinge loss to have better gradients.
        # The hinge is 1.0 at the minimum allowable distance and 0.0 at the influence distance.
        scale = 1.0 / (min_allowable_dist - influence_dist)

        for step_idx, step in enumerate(steps):
            # The position along the segment (see `_eval_position`) can be written as
            #   q(s) = x[k] + h[k] * (b0(s) * x_d[k] + bc(s) * xc_d[k] + b1(s) * x_d[k+1])
            b0 = step - 1.5 * step**2 + (2.0 / 3.0) * step**3
            bc = 2.0 * step**2 - (4.0 / 3.0) * step**3
            b1 = -0.5 * step**2 + (2.0 / 3.0) * step**3
            q = x_k + h_k * (b0 * x_d_k + bc * xc_d_k + b1 * x_d_k1)
            dq_dh = (q - x_k) / h_k

            pinocchio.framesForwardKinematics(self.model, self.data, q)
            pinocchio.computeDistances(
                self.model, self.data, self.collision_model, self.collision_data, q
            )

            for pair_idx, pair in enumerate(collision_pairs):
                row = step_idx * num_pairs + pair_idx
                dist = self.collision_data.distanceResults[pair].min_distance
                hinge = max(0.0, 1.0 + (dist - min_allowable_dist) * scale)
                constraint[row] = hinge**2
                if hinge == 0.0 or not is_autodiff:
                    continue

                # The derivative of the signed distance w.r.t. q is the unit normal (from object 1
                # to object 2) projected onto the relative Jacobian of the two nearest points.
                _, Jcoll1, Jcoll2 = calculate_collision_vector_and_jacobians(
                    self.model,
                    self.collision_model,
                    self.data,
                    self.collision_data,
                    pair,
                    q,
                )
                normal = self.collision_data.distanceResults[pair].normal
                grad_q = 2.0 * hinge * scale * (normal @ (Jcoll2 - Jcoll1))

                # Chain rule through the cubic segment:
                # dq/dx[k] = I, dq/dx_d[k] = h*b0*I, dq/dx_d[k+1] = h*b1*I,
                # dq/dxc_d[k] = h*bc*I, and dq/dh[k] = (q - x[k]) / h[k].
                gradient[row, :D] = grad_q
                gradient[row, D : 2 * D] = h_k * b0 * grad_q
                gradient[row, 2 * D : 3 * D] = h_k * b1 * grad_q
                gradient[row, 3 * D : 4 * D] = h_k * bc * grad_q
                gradient[row, 4 * D] = grad_q @ dq_dh

        if not is_autodiff:
            return constraint
        return InitializeAutoDiff(constraint, gradient @ ExtractGradient(vars))

    def _find_collision_violations(self, x, x_d, xc_d, h, collision_pairs):
        """
        Helper function to densely check a solved trajectory for violations of the minimum collision distance.

        Since collision constraints are only enforced at discrete samples, the trajectory can still
        come too close to obstacles between them. This finds where that happens.

        Parameters
        ----------
            x : array-like
                The solved waypoint positions.
            x_d : array-like
                The solved waypoint velocities.
            xc_d : array-like
                The solved collocation velocities.
            h : array-like
                The solved time segment durations.
            collision_pairs : list[int]
                A list containing the indices of collision model pairs to check.

        Return
        ------
            dict[int, list[float]]
                For each segment index with violations, the normalized distances along that segment
                at the local minima of the violating collision distance. Empty if there are no violations.
        """
        # The solver only satisfies the constraints to within a tolerance. Since the collision constraint
        # is normalized by the width of the influence band, allow a small fraction of that width so that
        # samples sitting right at the minimum distance are not flagged as violations.
        min_dist = self.options.min_collision_dist
        influence_width = self.options.collision_influence_dist - min_dist
        threshold = min_dist - 1e-3 * influence_width
        resolution = self.options.collision_check_resolution
        violations = {}

        for k in range(len(h)):
            # Choose the check density so no joint moves more than the resolution between checks.
            coarse = np.array(
                [
                    self._eval_position(x, x_d, xc_d, h, k, slice(None), step)
                    for step in np.linspace(0.0, 1.0, 51)
                ]
            )
            motion = np.sum(np.max(np.abs(np.diff(coarse, axis=0)), axis=1))
            num_checks = int(np.clip(np.ceil(motion / resolution) + 1, 2, 2000))
            steps = np.linspace(0.0, 1.0, num_checks)

            dists = np.zeros(num_checks)
            for idx, step in enumerate(steps):
                q = self._eval_position(x, x_d, xc_d, h, k, slice(None), step)
                pinocchio.computeDistances(
                    self.model, self.data, self.collision_model, self.collision_data, q
                )
                dists[idx] = min(
                    self.collision_data.distanceResults[pair].min_distance
                    for pair in collision_pairs
                )

            # Add a sample at each local minimum of the distance that violates the threshold.
            padded = np.concatenate([[np.inf], dists, [np.inf]])
            is_local_min = (padded[1:-1] <= padded[:-2]) & (padded[1:-1] <= padded[2:])
            new_steps = steps[is_local_min & (dists < threshold)]
            if len(new_steps) > 0:
                violations[k] = list(new_steps)

        return violations

    def plan(self, q_path, init_path=None):
        """
        Plans a trajectory from a start to a goal configuration, or along an entire trajectory.

        If the input list has 2 elements, then this is assumed to be the start and goal configurations.
        The intermediate waypoints will be determined automatically.

        If the input list has more than 2 elements, then these are the actual waypoints that must be achieved.

        Parameters
        ----------
            q_path : list[array-like]
                A list of joint configurations describing the desired motion.
            init_path : list[array-like], optional
                If set, defines the initial guess for the path waypoints.

        Return
        ------
            Optional[pyroboplan.trajectory.polynomial.CubicPolynomialTrajectory]
                The resulting trajectory, or None if optimization failed
        """
        if len(q_path) == 0:
            warnings.warn("Cannot optimize over an empty path.")
            return None
        num_waypoints = self.options.num_waypoints
        num_dofs = len(q_path[0])

        if len(q_path) == num_waypoints:
            fully_specified_path = True
        elif len(q_path) == 2:
            fully_specified_path = False
        else:
            raise ValueError("Path must either be length 2 or equal to num_waypoints.")

        # Preprocess the kinematic limits.
        min_vel = self._process_limits(self.options.min_vel, num_dofs, "min_vel")
        max_vel = self._process_limits(self.options.max_vel, num_dofs, "max_vel")
        min_accel = self._process_limits(self.options.min_accel, num_dofs, "min_accel")
        max_accel = self._process_limits(self.options.max_accel, num_dofs, "max_accel")
        min_jerk = self._process_limits(self.options.min_jerk, num_dofs, "min_jerk")
        max_jerk = self._process_limits(self.options.max_jerk, num_dofs, "max_jerk")

        # Preprocess the start and end boundary conditions.
        init_vel = (
            np.zeros(num_dofs)
            if self.options.init_vel is None
            else self._process_limits(self.options.init_vel, num_dofs, "init_vel")
        )
        final_vel = (
            np.zeros(num_dofs)
            if self.options.final_vel is None
            else self._process_limits(self.options.final_vel, num_dofs, "final_vel")
        )
        init_accel = (
            None
            if self.options.init_accel is None
            else self._process_limits(self.options.init_accel, num_dofs, "init_accel")
        )
        final_accel = (
            None
            if self.options.final_accel is None
            else self._process_limits(self.options.final_accel, num_dofs, "final_accel")
        )
        enforce_accel_continuity = self.options.enforce_accel_continuity
        if enforce_accel_continuity is None:
            enforce_accel_continuity = True

        # Determine which inter-segment acceleration continuity constraints to enforce.
        # The constraint with index j links the end of segment j to the start of segment j + 1,
        # which is the intermediate waypoint j + 1.
        continuity_indices = []
        if enforce_accel_continuity:
            for j in range(num_waypoints - 2):
                # For a fully specified path, the fixed waypoint positions leave only one
                # interior velocity node per segment boundary. Relax only the continuity
                # constraints adjacent to prescribed endpoint accelerations.
                if fully_specified_path:
                    if j == 0 and init_accel is not None:
                        continue
                    if j == num_waypoints - 3 and final_accel is not None:
                        continue
                continuity_indices.append(j)

        # Validate that the equality constraints are not structurally over-constrained.
        num_free_variables = (num_waypoints - 2) * (
            1 if fully_specified_path else 2
        ) * num_dofs + (num_waypoints - 1)
        num_accel_boundary_constraints = int(init_accel is not None) + int(
            final_accel is not None
        )
        num_equality_constraints = (
            len(continuity_indices) + num_accel_boundary_constraints
        ) * num_dofs
        if num_equality_constraints > num_free_variables:
            raise ValueError(
                "Over-constrained acceleration boundary conditions: "
                f"{num_equality_constraints} equality constraints for "
                f"{num_free_variables} free variables (num_waypoints={num_waypoints}, "
                f"num_dofs={num_dofs}, fully_specified_path={fully_specified_path}). "
                "Use at least 4 waypoints or explicitly relax the boundary conditions by "
                "prescribing fewer endpoint acceleration conditions."
            )

        # Initialize the basic program and its variables.
        prog = MathematicalProgram()
        x = prog.NewContinuousVariables(num_waypoints, num_dofs)
        x_d = prog.NewContinuousVariables(num_waypoints, num_dofs)
        xc = prog.NewContinuousVariables(num_waypoints - 1, num_dofs)
        xc_d = prog.NewContinuousVariables(num_waypoints - 1, num_dofs)
        h = prog.NewContinuousVariables(num_waypoints - 1)

        # Initial, final, and intermediate waypoint conditions.
        if fully_specified_path:
            for idx in range(num_waypoints):
                prog.AddBoundingBoxConstraint(q_path[idx], q_path[idx], x[idx, :])
        else:
            prog.AddBoundingBoxConstraint(q_path[0], q_path[0], x[0, :])
            prog.AddBoundingBoxConstraint(q_path[-1], q_path[-1], x[-1, :])
        # Fix the initial and final velocities.
        prog.AddBoundingBoxConstraint(init_vel, init_vel, x_d[0, :])
        prog.AddBoundingBoxConstraint(final_vel, final_vel, x_d[num_waypoints - 1, :])

        for n in range(num_dofs):
            # Collocation point constraints.
            # Specifically, this constrains the position and velocities of the collocation points to be
            # expressed in terms of the waypoint positions and velocities, assuming cubic splines.
            # This is described in the "Direct Collocation" section here:
            # https://underactuated.mit.edu/trajopt.html
            for k in range(num_waypoints - 1):
                prog.AddQuadraticConstraint(
                    0.5 * (x[k, n] + x[k + 1, n])
                    + (h[k] / 8.0) * (x_d[k, n] - x_d[k + 1, n])
                    - xc[k, n],
                    0.0,
                    0.0,
                    QuadraticConstraint.HessianType.kIndefinite,
                )
                prog.AddConstraint(
                    xc_d[k, n]
                    == -(1.5 / h[k]) * (x[k, n] - x[k + 1, n])
                    - 0.25 * (x_d[k, n] + x_d[k + 1, n])
                )

                # Sample points along each segment to evaluate the position and velocity constraints, since
                # they are cubic and quadratic (respectively) and could overshoot the waypoints and collocation points.
                for step in np.linspace(0.0, 1.0, self.options.samples_per_segment):
                    pos = self._eval_position(x, x_d, xc_d, h, k, n, step)
                    prog.AddConstraint(pos <= self.model.upperPositionLimit[n])
                    prog.AddConstraint(pos >= self.model.lowerPositionLimit[n])

                    vel = self._eval_velocity(x_d, xc_d, h, k, n, step)
                    prog.AddConstraint(vel >= min_vel[n])
                    prog.AddConstraint(vel <= max_vel[n])

                # The acceleration and jerk are linear and piecewise constant (respectively),
                # so these can be constrained simply by checking each endpoint.
                for step in [0.0, 1.0]:
                    accel = self._eval_acceleration(x_d, xc_d, h, k, n, step)
                    prog.AddConstraint(accel >= min_accel[n])
                    prog.AddConstraint(accel <= max_accel[n])

                    jerk = self._eval_jerk(x_d, xc_d, h, k, n, step)
                    prog.AddConstraint(jerk >= min_jerk[n])
                    prog.AddConstraint(jerk <= max_jerk[n])

            # Enforce acceleration continuity between segments.
            # That is, the final acceleration of the kth waypoint must equal the initial acceleration of the (k+1)th waypoint.
            for k in continuity_indices:
                prog.AddConstraint(
                    self._eval_acceleration(x_d, xc_d, h, k, n, 1.0)
                    == self._eval_acceleration(x_d, xc_d, h, k + 1, n, 0.0)
                )

        # Enforce any prescribed initial and final accelerations.
        for n in range(num_dofs):
            if init_accel is not None:
                prog.AddConstraint(
                    self._eval_acceleration(x_d, xc_d, h, 0, n, 0.0) == init_accel[n]
                )
            if final_accel is not None:
                prog.AddConstraint(
                    self._eval_acceleration(x_d, xc_d, h, num_waypoints - 2, n, 1.0)
                    == final_accel[n]
                )

        # Cost and bounds on trajectory times.
        prog.AddBoundingBoxConstraint(
            self.options.min_segment_time, self.options.max_segment_time, h
        )
        prog.AddCost(self._total_time_cost, h)

        # Collision checking by sampling points along each trajectory segment.
        # Each segment gets its own constraints, which only depend on that segment's variables,
        # so the solver can exploit the sparsity of the problem.
        link_list = self.options.collision_link_list
        check_collisions = self.options.check_collisions and len(link_list) > 0
        if check_collisions:
            collision_pairs = get_collision_pair_indices_from_bodies(
                self.model, self.collision_model, link_list
            )
            segment_vars = [
                np.concatenate([x[k], x_d[k], x_d[k + 1], xc_d[k], [h[k]]])
                for k in range(num_waypoints - 1)
            ]

            def segment_collision_expr(steps):
                return partial(
                    self._collision_constraint,
                    num_dofs=num_dofs,
                    steps=steps,
                    collision_pairs=collision_pairs,
                    min_allowable_dist=self.options.min_collision_dist,
                    influence_dist=self.options.collision_influence_dist,
                )

            def add_collision_constraint(k, steps):
                # The minimum distance values are smoothed in the constraint such that
                # a value of 1.0 or lower satisfies the constraint.
                num_rows = len(steps) * len(collision_pairs)
                prog.AddConstraint(
                    segment_collision_expr(steps),
                    -np.inf * np.ones(num_rows),
                    np.ones(num_rows),
                    segment_vars[k],
                )

            base_steps = list(np.linspace(0.0, 1.0, self.options.samples_per_segment))
            for k in range(num_waypoints - 1):
                add_collision_constraint(k, base_steps)
            # Tracks the number of uniformly spaced collision samples per segment, for refinement.
            num_segment_samples = [len(base_steps)] * (num_waypoints - 1)

            # Optionally add a cost for collision avoidance.
            # Since the smoothed minimum distance is 1.0 at the constraint limit and
            # increases further into collision, we want to minimize this value.
            coll_cost_weight = self.options.collision_avoidance_cost_weight
            if coll_cost_weight > 0.0:
                for k in range(num_waypoints - 1):
                    expr = segment_collision_expr(base_steps)
                    prog.AddCost(
                        lambda var, expr=expr: coll_cost_weight
                        * max(expr(var).flatten()),
                        segment_vars[k],
                    )

        # Set initial conditions to help search.
        if init_path or fully_specified_path:
            # Set initial guess assuming collocation points are exactly between the waypoints.
            if init_path:
                q_path = init_path
            prog.SetInitialGuess(x, np.array(q_path))
            init_collocation_points = []
            for k in range(num_waypoints - 1):
                init_collocation_points.append(0.5 * (q_path[k] + q_path[k + 1]))
            prog.SetInitialGuess(xc, np.array(init_collocation_points))
        else:
            # Set initial guess assuming linear trajectory from start to end.
            init_points = np.linspace(q_path[0], q_path[-1], 2 * num_waypoints - 1)
            prog.SetInitialGuess(x, init_points[::2])
            prog.SetInitialGuess(xc, init_points[1::2])

        h_init = 0.5 * (self.options.min_segment_time + self.options.max_segment_time)
        prog.SetInitialGuess(h, h_init * np.ones(num_waypoints - 1))
        prog.SetInitialGuess(x_d, np.zeros((num_waypoints, num_dofs)))
        prog.SetInitialGuess(xc_d, np.zeros((num_waypoints - 1, num_dofs)))

        # Solve the program. If collisions are checked, densely check the solution and
        # re-solve with additional collision samples wherever the minimum distance is violated.
        start_time = time.monotonic()
        num_refinements = 0
        while True:
            remaining_time = self.options.max_planning_time - (
                time.monotonic() - start_time
            )
            if remaining_time <= 0.0:
                print("Trajectory optimization failed: ran out of planning time.")
                return None
            solver_options = SolverOptions()
            solver_options.SetOption(SnoptSolver.id(), "Time limit", remaining_time)
            solver_options.SetOption(SnoptSolver.id(), "Timing level", 3)
            result = Solve(prog, solver_options=solver_options)
            if not result.is_success():
                print("Trajectory optimization failed.")
                return None
            if not check_collisions:
                break

            violations = self._find_collision_violations(
                result.GetSolution(x),
                result.GetSolution(x_d),
                result.GetSolution(xc_d),
                result.GetSolution(h),
                collision_pairs,
            )
            if not violations:
                break
            if num_refinements >= self.options.max_collision_refinements:
                print(
                    "Trajectory optimization failed: trajectory still violates the minimum "
                    f"collision distance after {num_refinements} refinements."
                )
                return None
            num_refinements += 1
            # For each violating segment, add samples at the violations themselves, and also double
            # the uniform sample density. Adding only the violating points can chase a violation that
            # moves slightly with every re-solve, whereas densifying guarantees it is eventually caught.
            for k, steps in violations.items():
                num_samples = 2 * num_segment_samples[k] - 1
                midpoints = list(np.linspace(0.0, 1.0, num_samples)[1::2])
                num_segment_samples[k] = num_samples
                add_collision_constraint(k, steps + midpoints)
            prog.SetInitialGuessForAllVariables(result.get_x_val())

        # Unpack the values.
        h_opt = result.GetSolution(h)
        x_opt = result.GetSolution(x)
        x_d_opt = result.GetSolution(x_d)

        # Generate the cubic trajectory and return it.
        t_opt = [0] + list(np.cumsum(h_opt))
        self.latest_trajectory = CubicPolynomialTrajectory(
            np.array(t_opt),
            np.array(x_opt.T),
            np.array(x_d_opt.T),
        )
        return self.latest_trajectory
