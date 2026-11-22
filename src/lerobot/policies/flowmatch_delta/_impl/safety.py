"""Jointly constrained nominal tool-axis and dynamic command guard.

This module has no transport or hardware imports. A successful candidate must be
acknowledged before history advances. Physical tracking is not guaranteed by FK.
"""

import time
from dataclasses import asdict, dataclass

import numpy as np

from .kinematics import JOINT_MAX, JOINT_MIN, axis_tilt, fk, position_velocity_limits, validate_pose


class ControlledStop(RuntimeError):
    """Caller must stop/hold through its existing controlled-stop path, not send a raw fallback."""


@dataclass
class GuardConfig:
    threshold_deg: float = 10.0
    tool_axis: tuple = (0.0, 0.0, 1.0)
    downward: tuple = (0.0, 0.0, -1.0)
    flange_to_ee: tuple | None = None
    tool_axis_confirmed: bool = False
    base_direction_confirmed: bool = False
    nuc_version_confirmed: bool = False
    controller_parameters_confirmed: bool = False
    calibration_source: str = ""
    joint_envelope_rad: float = 0.1
    max_velocity: tuple = (0.3,) * 7
    max_acceleration: tuple = (1.0,) * 7
    max_jerk: tuple = (10.0,) * 7
    mechanical_margin_rad: float = 0.001
    max_command_age_s: float = 0.25
    max_tick_gap_s: float = 0.1
    nominal_dt: float = 1 / 30
    solver_budget_s: float = 0.005
    max_solver_iterations: int = 20
    path_validation_hz: float = 1000.0
    position_gain_per_s: float = 3.0

    def __post_init__(self):
        for name in (
            "threshold_deg",
            "joint_envelope_rad",
            "max_command_age_s",
            "max_tick_gap_s",
            "nominal_dt",
            "solver_budget_s",
            "path_validation_hz",
            "position_gain_per_s",
        ):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"Invalid guard parameter {name}")
        if self.threshold_deg >= 90 or self.max_solver_iterations < 1:
            raise ValueError("Invalid cone/solver configuration")
        for name in ("max_velocity", "max_acceleration", "max_jerk"):
            values = np.asarray(getattr(self, name), dtype=float)
            if values.shape != (7,) or not np.isfinite(values).all() or (values <= 0).any():
                raise ValueError(f"Expected seven positive finite {name}")
        for name in ("tool_axis", "downward"):
            v = np.asarray(getattr(self, name), dtype=float)
            if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-8:
                raise ValueError(f"Invalid {name}")
        if self.flange_to_ee is not None:
            value = np.asarray(self.flange_to_ee)
            if not np.allclose(validate_pose(value), value):
                raise ValueError("Configuration transform must be explicitly row-major")
        if not 0 <= self.mechanical_margin_rad < 0.1:
            raise ValueError("Invalid mechanical margin")
        if np.any(np.asarray(self.max_velocity) > [2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26]):
            raise ValueError("Configured velocity exceeds official FR3 upper bounds")
        if np.any(np.asarray(self.max_acceleration) > 10) or np.any(np.asarray(self.max_jerk) > 5000):
            raise ValueError("Configured derivatives exceed official FR3 upper bounds")

    def require_live_calibration(self):
        if not all(
            (
                self.tool_axis_confirmed is True,
                self.base_direction_confirmed is True,
                self.nuc_version_confirmed is True,
                self.controller_parameters_confirmed is True,
                self.flange_to_ee is not None,
                bool(self.calibration_source.strip()),
            )
        ):
            raise ControlledStop("Live admission requires actual tool/base/NUC/controller confirmation")
        if self.max_command_age_s > 0.25:
            raise ControlledStop("Initial live profile cannot relax the 0.25s command deadline")


class CommandGuard:
    def __init__(self, config=None, *, live=False):
        self.config = config or GuardConfig()
        if live:
            self.config.require_live_calibration()
        # Load the solver before accepting control ticks, never during a timed send cycle.
        from scipy.optimize import minimize

        self._minimize = minimize
        self.reset()

    def reset(self):
        self.last_q = self.last_time = self.pending = None
        self.velocity = np.zeros(7)
        self.acceleration = np.zeros(7)
        self.last_diagnostic = None

    def _cone(self, q, previous=None, dt=None, *, gradient=False):
        cfg = self.config
        alpha = (
            np.linspace(0, 1, max(2, int(np.ceil(dt * cfg.path_validation_hz)) + 1))
            if previous is not None
            else np.ones(1)
        )
        points = previous + alpha[:, None] * (q - previous) if previous is not None else q[None]
        pose, derivative = fk(points, cfg.flange_to_ee, jacobian=True)
        axis = np.asarray(cfg.tool_axis) / np.linalg.norm(cfg.tool_axis)
        down = np.asarray(cfg.downward) / np.linalg.norm(cfg.downward)
        cosine = (pose[:, :3, :3] @ axis) @ down - np.cos(np.radians(cfg.threshold_deg))
        if not gradient:
            return cosine
        jac = np.einsum("nkij,j,i->nk", derivative[:, :, :3, :3], axis, down)
        return cosine, jac * alpha[:, None]

    def prepare(self, target, measured_q, *, now, captured_at):
        self.pending = None
        cfg = self.config
        target, measured_q = np.asarray(target, float), np.asarray(measured_q, float)
        if (
            target.shape != (8,)
            or measured_q.shape != (7,)
            or not np.isfinite(np.r_[target, measured_q, now, captured_at]).all()
        ):
            raise ControlledStop("Invalid command/state/time")
        if not 0 <= target[7] <= 1:
            raise ControlledStop("Native gripper target must be normalized gPO")
        age = now - captured_at
        if not 0 <= age <= cfg.max_command_age_s:
            raise ControlledStop(f"Expired/future source observation: {age:.6f}s")
        dt = cfg.nominal_dt if self.last_time is None else now - self.last_time
        if not 0 < dt <= cfg.max_tick_gap_s:
            raise ControlledStop(f"Invalid/long command interval: {dt:.6f}s")
        previous = measured_q.copy() if self.last_q is None else self.last_q
        if self._cone(measured_q).min() < -1e-7:
            raise ControlledStop(
                "Measured pose is outside the configured cone; no automatic snap recovery"
            )
        velocity, acceleration = self.velocity, self.acceleration
        vmax, amax, jmax = map(np.asarray, (cfg.max_velocity, cfg.max_acceleration, cfg.max_jerk))
        vlo = np.maximum.reduce(
            (-vmax, velocity - amax * dt, velocity + (acceleration - jmax * dt) * dt)
        )
        vhi = np.minimum.reduce((vmax, velocity + amax * dt, velocity + (acceleration + jmax * dt) * dt))
        position_lower, position_upper = position_velocity_limits(np.stack((previous, measured_q)))
        vlo = np.maximum(vlo, position_lower.max(axis=0))
        vhi = np.minimum(vhi, position_upper.min(axis=0))
        lower = np.maximum.reduce(
            (
                JOINT_MIN + cfg.mechanical_margin_rad,
                measured_q - cfg.joint_envelope_rad,
                previous + vlo * dt,
            )
        )
        upper = np.minimum.reduce(
            (
                JOINT_MAX - cfg.mechanical_margin_rad,
                measured_q + cfg.joint_envelope_rad,
                previous + vhi * dt,
            )
        )
        if (lower > upper + 1e-12).any():
            raise ControlledStop("Dynamic, mechanical and measured envelopes are infeasible")
        # Roundoff at intersecting dynamic endpoints must not create a spurious empty interval.
        upper = np.maximum(upper, lower)
        # Damped position reference begins braking before a static goal; greedy
        # position clipping can otherwise reach the goal with positive velocity.
        reference = previous + (1 - np.exp(-cfg.position_gain_per_s * dt)) * (target[:7] - previous)
        candidate = np.clip(reference, lower, upper)
        used_solver = False
        started = time.perf_counter()
        if self._cone(candidate, previous, dt).min() < -1e-8:
            started = time.perf_counter()

            def check_budget():
                if time.perf_counter() - started > cfg.solver_budget_s:
                    raise ControlledStop("Orientation constraint solver exceeded its time budget")

            def fun(q):
                check_budget()
                return self._cone(q, previous, dt)

            def jac(q):
                check_budget()
                return self._cone(q, previous, dt, gradient=True)[1]

            solved = self._minimize(
                lambda q: float(np.square(q - reference).sum()),
                candidate,
                jac=lambda q: 2 * (q - reference),
                bounds=list(zip(lower, upper)),
                constraints=[{"type": "ineq", "fun": fun, "jac": jac}],
                method="SLSQP",
                options={"maxiter": cfg.max_solver_iterations, "ftol": 1e-12},
            )
            check_budget()
            if not solved.success:
                raise ControlledStop("No feasible constrained command: " + solved.message)
            candidate, used_solver = solved.x, True
        vnew = (candidate - previous) / dt
        anew = (vnew - velocity) / dt
        jnew = (anew - acceleration) / dt
        endpoint_lower, endpoint_upper = position_velocity_limits(candidate)
        if (
            np.any(candidate < lower - 1e-9)
            or np.any(candidate > upper + 1e-9)
            or self._cone(candidate, previous, dt).min() < -1e-7
            or np.any(np.abs(vnew) > vmax + 1e-7)
            or np.any(np.abs(anew) > amax + 1e-7)
            or np.any(np.abs(jnew) > jmax + 1e-7)
            or np.any(vnew < endpoint_lower - 1e-7)
            or np.any(vnew > endpoint_upper + 1e-7)
        ):
            raise ControlledStop("Final command/transition verification failed")
        result = np.r_[candidate, target[7]]
        self.pending = (result.copy(), vnew, anew, float(now))
        self.last_diagnostic = {
            "raw_target": target.tolist(),
            "constrained_target": result.tolist(),
            "damped_reference_q": reference.tolist(),
            "measured_q": measured_q.tolist(),
            "dt_s": dt,
            "source_age_s": age,
            "velocity": vnew.tolist(),
            "acceleration": anew.tolist(),
            "jerk": jnew.tolist(),
            "nominal_tilt_deg": float(
                axis_tilt(fk(candidate, cfg.flange_to_ee), cfg.tool_axis, cfg.downward)
            ),
            "solver_used": used_solver,
            "solver_s": time.perf_counter() - started,
            "nominal_EE_target_shift_mm": float(
                1000
                * np.linalg.norm(
                    fk(candidate, cfg.flange_to_ee)[:3, 3] - fk(target[:7], cfg.flange_to_ee)[:3, 3]
                )
            ),
            "physical_tracking_verified": False,
        }
        return result

    def acknowledge(self, accepted, *, sent_at=None):
        if self.pending is None:
            raise ControlledStop("No staged command to acknowledge")
        target, velocity, acceleration, stamp = self.pending
        accepted = np.asarray(accepted, dtype=float)
        if (
            accepted.shape != (8,)
            or not np.isfinite(accepted).all()
            or not np.allclose(accepted[:7], target[:7], atol=1e-7, rtol=0)
            or abs(accepted[7] - target[7]) > 1 / 255 + 1e-7
        ):
            self.pending = None
            raise ControlledStop("Send feedback differs from the staged command")
        if sent_at is not None:
            if not np.isfinite(sent_at) or sent_at < stamp:
                self.pending = None
                raise ControlledStop("Actual local send timestamp precedes selection or is invalid")
            dt = self.config.nominal_dt if self.last_time is None else sent_at - self.last_time
            if not 0 < dt <= self.config.max_tick_gap_s:
                self.pending = None
                raise ControlledStop("Actual local send interval exceeded its admitted range")
            if self.last_q is not None:
                velocity = (target[:7] - self.last_q) / dt
                acceleration = (velocity - self.velocity) / dt
                jerk = (acceleration - self.acceleration) / dt
                if (
                    np.any(np.abs(velocity) > np.asarray(self.config.max_velocity) + 1e-7)
                    or np.any(np.abs(acceleration) > np.asarray(self.config.max_acceleration) + 1e-7)
                    or np.any(np.abs(jerk) > np.asarray(self.config.max_jerk) + 1e-7)
                ):
                    self.pending = None
                    raise ControlledStop("Actual local send timing invalidated derivative bounds")
            stamp = float(sent_at)
        self.last_q, self.velocity, self.acceleration = target[:7].copy(), velocity, acceleration
        self.last_time, self.pending = stamp, None

    def reject(self):
        self.pending = None

    def metadata(self):
        return asdict(self.config)
