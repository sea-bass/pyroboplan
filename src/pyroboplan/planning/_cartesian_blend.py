"""Parabolic blends between straight Cartesian moves."""

import numpy as np
import pinocchio
from scipy.spatial.transform import Rotation


class _Leg:
    """A straight move with a fixed rotation axis, expressed in the world frame."""

    def __init__(self, start, end, options):
        self.start = start
        delta = end.translation - start.translation
        rotation = Rotation.from_matrix(end.rotation @ start.rotation.T).as_rotvec()
        self.distance = np.linalg.norm(delta)
        angle = np.linalg.norm(rotation)

        # Measure progress in meters, or radians for an in-place rotation.
        # Spin is the world-frame rotation vector per unit of progress.
        # Reuse the same vector on both sides of a join, even at pi.
        self.length = self.distance or angle
        self.direction = delta / self.length if self.length else delta
        self.spin = rotation / self.length if self.length else rotation
        self.speed = options.max_linear_velocity
        self.accel = options.max_linear_acceleration
        if not self.distance:
            self.speed = options.max_angular_velocity
            self.accel = options.max_angular_acceleration
        elif angle:
            self.speed = min(
                self.speed, options.max_angular_velocity * self.length / angle
            )
            self.accel = min(
                self.accel, options.max_angular_acceleration * self.length / angle
            )

    def straight(self, offset, length, v0, v1):
        """Trapezoidal timing between two possibly nonzero endpoint speeds."""
        a = self.accel
        # The two ramps cover (2 * peak**2 - v0**2 - v1**2) / (2 * a).
        peak = min(self.speed, np.sqrt(a * length + (v0**2 + v1**2) / 2))
        up = (peak - v0) / a
        down = (peak - v1) / a
        duration = (length + a * (up**2 + down**2) / 2) / peak

        def pose(t):
            remaining = duration - t
            if t < up:
                s = v0 * t + a * t**2 / 2
            elif remaining < down:
                s = length - v1 * remaining - a * remaining**2 / 2
            else:
                s = peak * t - a * up**2 / 2
            s += offset
            p = self.start.translation + s * self.direction
            R = Rotation.from_rotvec(s * self.spin).as_matrix() @ self.start.rotation
            return pinocchio.SE3(R, p)

        return pose, duration


def _corner(incoming, outgoing, options):
    """Return the trim distance and the squared speed at both ends of a blend."""
    if not incoming.distance or not outgoing.distance:
        return 0.0, 0.0
    if np.linalg.norm(incoming.direction + outgoing.direction) < 1e-12:
        # A reversal must reach the waypoint before turning back.
        return 0.0, 0.0

    turn = np.linalg.norm(outgoing.direction - incoming.direction)
    spin_change = np.linalg.norm(outgoing.spin - incoming.spin)
    speed_sq = min(incoming.speed, outgoing.speed) ** 2
    if turn < 1e-12 and spin_change < 1e-12:
        # A waypoint on an unchanged line need not interrupt acceleration.
        return 0.0, speed_sq

    r = min(options.blend_radius, incoming.distance / 2, outgoing.distance / 2)
    if turn:
        speed_sq = min(speed_sq, 2 * r * options.max_linear_acceleration / turn)

    # Let a be the incoming spin rotated by the outgoing motion, and b the
    # outgoing spin. Angular velocity is v * ((1-u)*a + u*b). Its derivative
    # divided by v² is (b-a)/(2*r) + u*(1-u)*(b × a). These terms are
    # orthogonal. Rotating a about b preserves both norms, so the maximum
    # is at u=1/2.
    cross = np.linalg.norm(np.cross(outgoing.spin, incoming.spin))
    angular_accel_per_speed_sq = np.hypot(spin_change / (2 * r), cross / 4)
    if angular_accel_per_speed_sq:
        speed_sq = min(
            speed_sq, options.max_angular_acceleration / angular_accel_per_speed_sq
        )
    return r, speed_sq


def _blend(incoming, outgoing, radius, speed):
    """Ramp down the incoming velocity while ramping up the outgoing one."""
    via = outgoing.start
    duration = 2 * radius / speed

    def pose(t):
        u = t / duration
        before = -radius * (1 - u) ** 2
        after = radius * u**2
        p = via.translation + before * incoming.direction + after * outgoing.direction
        # Compose the two partial rotations. Adding rotation vectors would
        # give the wrong endpoint velocities when the axes differ.
        R_in = Rotation.from_rotvec(before * incoming.spin)
        R_out = Rotation.from_rotvec(after * outgoing.spin)
        R = (R_out * R_in).as_matrix() @ via.rotation
        return pinocchio.SE3(R, p)

    return pose, duration


def blended_segments(waypoints, options):
    """Build (pose function, end time) pairs for an entire blended path."""
    legs = [_Leg(a, b, options) for a, b in zip(waypoints, waypoints[1:])]
    radii = np.zeros(len(waypoints))
    speed_sq = np.zeros(len(waypoints))
    for i in range(1, len(legs)):
        radii[i], speed_sq[i] = _corner(legs[i - 1], legs[i], options)

    # Limit each corner to speeds reachable from both neighbors. If two
    # blends meet, the intervening distance is zero and their speeds agree.
    lengths = [leg.length - radii[i] - radii[i + 1] for i, leg in enumerate(legs)]
    for i, leg in enumerate(legs):
        speed_sq[i + 1] = min(speed_sq[i + 1], speed_sq[i] + 2 * leg.accel * lengths[i])
    for i in reversed(range(len(legs))):
        speed_sq[i] = min(speed_sq[i], speed_sq[i + 1] + 2 * legs[i].accel * lengths[i])

    speeds = np.sqrt(speed_sq)
    segments = []
    end_time = 0.0
    for i, leg in enumerate(legs):
        if lengths[i] > 0:
            pose, duration = leg.straight(
                radii[i], lengths[i], speeds[i], speeds[i + 1]
            )
            end_time += duration
            segments.append((pose, end_time))
        if radii[i + 1] > 0:
            pose, duration = _blend(leg, legs[i + 1], radii[i + 1], speeds[i + 1])
            end_time += duration
            segments.append((pose, end_time))
    return segments
