"""Latest-observation background inference and timestamped absolute action queue.

No networking/hardware imports. tick never waits for inference. Original source
timestamps and frame IDs are preserved; stale plans cannot be retimestamped.
"""

import hashlib
import os
import socket
import threading
import time
from dataclasses import dataclass

import numpy as np

from .preprocessing import rgb_uint8
from .safety import CommandGuard, ControlledStop
from .semantics import CAMERAS


def clock_domain():
    return hashlib.sha256(f"{socket.gethostname()}:{os.getpid()}".encode()).hexdigest()[:20]


@dataclass(frozen=True)
class Observation:
    state: np.ndarray
    rgb: dict
    captured_at: float
    frame_id: int
    episode_id: str = "offline"
    task_id: int = 0
    seed: int = 101
    domain: str = ""
    measured_pose: np.ndarray | None = None
    measured_dq: np.ndarray | None = None
    source_metadata: dict | None = None

    def __post_init__(self):
        state = np.array(self.state, dtype=np.float64, copy=True)
        if state.shape != (8,) or not np.isfinite(state).all() or not 0 <= state[7] <= 1:
            raise ValueError("Expected measured state q[7]+gPO/255")
        if not np.isfinite(self.captured_at) or type(self.frame_id) is not int or self.frame_id < 0:
            raise ValueError("Invalid source frame/time")
        state.flags.writeable = False
        rgb = {name: rgb_uint8(self.rgb[name]).copy() for name in CAMERAS}
        for image in rgb.values():
            if image.shape != (480, 640, 3):
                raise ValueError("Expected raw 480x640 RGB views")
            image.flags.writeable = False
        object.__setattr__(self, "state", state)
        object.__setattr__(self, "rgb", rgb)
        object.__setattr__(self, "domain", self.domain or clock_domain())
        if self.measured_pose is not None:
            from .kinematics import validate_pose

            pose = validate_pose(self.measured_pose).copy()
            if pose.shape != (4, 4):
                raise ValueError("Expected one measured O_T_EE")
            pose.flags.writeable = False
            object.__setattr__(self, "measured_pose", pose)
        if self.measured_dq is not None:
            dq = np.array(self.measured_dq, dtype=float, copy=True)
            if dq.shape != (7,) or not np.isfinite(dq).all():
                raise ValueError("Expected seven finite measured joint velocities")
            dq.flags.writeable = False
            object.__setattr__(self, "measured_dq", dq)
        if self.source_metadata is not None:
            from copy import deepcopy

            object.__setattr__(self, "source_metadata", deepcopy(self.source_metadata))


@dataclass(frozen=True)
class Plan:
    observation: Observation
    targets: np.ndarray
    finished_at: float
    generation: int

    @property
    def times(self):
        return self.observation.captured_at + np.arange(len(self.targets)) / 30.0


class AsyncEngine:
    def __init__(
        self,
        predictor,
        *,
        guard=None,
        trace=None,
        clock=time.monotonic,
        max_visual_age=0.2,
        max_command_age=0.25,
        refill_remaining=8,
    ):
        self.predictor, self.guard, self.trace = predictor, guard or CommandGuard(), trace
        self.clock, self.max_visual_age, self.max_command_age = clock, max_visual_age, max_command_age
        self.refill_remaining = refill_remaining
        self.condition = threading.Condition()
        self.closed = False
        self.generation = 0
        self.active = self.replacement = self.latest = self.pending = self.failure = None
        self.last_requested = None
        self.locked_until = -np.inf
        self.latency = 0.1
        self.sent_any = False
        self.consumed = {}
        self.thread = threading.Thread(target=self._run, name="fr3delta-planner", daemon=True)
        self.thread.start()

    def _emit(self, kind, **values):
        if self.trace:
            self.trace.emit(kind, **values)

    def _prefix(self, observation, now):
        if self.active is None:
            return None
        old = self.active
        times = observation.captured_at + np.arange(16) / 30.0
        native = np.zeros((16, 8))
        weights = np.zeros(16)
        locked = now + self.latency + 1 / 30
        for i, stamp in enumerate(times):
            k = int(np.argmin(np.abs(old.times - stamp)))
            if abs(old.times[k] - stamp) <= 1 / 60 + 1e-6:
                native[i] = old.targets[k]
                weights[i] = 1.0 if stamp <= locked else max(0.0, 1 - (stamp - locked) / (0.1))
        self.locked_until = locked
        return (native, weights) if weights.any() else None

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(self._work_available, timeout=0.1)
                if self.closed:
                    return
                if not self._work_available():
                    continue
                observation = self.latest
                token = (observation.episode_id, observation.frame_id, self.generation)
                generation = self.generation
                self.last_requested = token
                prefix = self._prefix(observation, self.clock())
            started = self.clock()
            try:
                age = started - observation.captured_at
                if not 0 <= age <= self.max_visual_age:
                    raise ControlledStop("Latest source image is stale/future before inference")
                targets = np.asarray(self.predictor(observation, prefix), dtype=np.float64)
                finished = self.clock()
                if targets.shape != (16, 8) or not np.isfinite(targets).all():
                    raise ControlledStop("Invalid generated action block")
                if not 0 <= finished - observation.captured_at <= self.max_command_age:
                    raise ControlledStop("New action block missed its actual source deadline")
                plan = Plan(observation, targets.copy(), finished, generation)
                diagnostics = getattr(self.predictor, "last_diagnostic", {})
                arrays = {f"rgb_{name}": image for name, image in observation.rgb.items()}
                arrays.update(
                    state=observation.state,
                    absolute_native_chunk=targets,
                    noise=np.asarray(diagnostics.get("noise", [])),
                )
                self._emit(
                    "action_block",
                    episode_id=observation.episode_id,
                    frame_id=observation.frame_id,
                    source_monotonic_s=observation.captured_at,
                    started_s=started,
                    finished_s=finished,
                    timing={k: v for k, v in diagnostics.items() if k.endswith("_s")},
                    arrays={**arrays, "raw_chunk": np.asarray(diagnostics.get("raw_chunk", []))},
                )
                with self.condition:
                    if generation != self.generation:
                        continue
                    self.latency = max(0.001, 0.8 * self.latency + 0.2 * (finished - started))
                    if self.active is None:
                        self.active = plan
                    else:
                        self.replacement = plan
            except BaseException as exc:
                with self.condition:
                    if generation == self.generation:
                        self.failure = ControlledStop(f"Background inference failed: {exc}")
                        self._emit("planner_failure", message=str(exc), generation=generation)

    def _work_available(self):
        if self.closed:
            return True
        if self.latest is None or self.failure is not None:
            return False
        token = (self.latest.episode_id, self.latest.frame_id, self.generation)
        if token == self.last_requested:
            return False
        if self.active is None:
            return True
        # A 16-frame block spans .53s, but its source expires after .25s.
        # Count only the still-admissible suffix, otherwise refill starts AFTER expiry.
        deadline = self.active.observation.captured_at + self.max_command_age
        remaining = int(((self.active.times >= self.clock()) & (self.active.times <= deadline)).sum())
        return self.replacement is None and remaining <= self.refill_remaining

    def tick(self, observation):
        try:
            return self._tick(observation)
        except ControlledStop as exc:
            with self.condition:
                self.failure = exc
            self._emit(
                "controlled_stop",
                frame_id=observation.frame_id,
                source_monotonic_s=observation.captured_at,
                reason=str(exc),
            )
            raise

    def _tick(self, observation):
        started = self.clock()
        with self.condition:
            if self.closed:
                raise ControlledStop("Planner is closed")
            if self.pending is not None:
                raise ControlledStop("Previous command has no transport acknowledgement")
            if observation.domain != clock_domain():
                raise ControlledStop("Unestablished cross-process/host clock domain")
            if not 0 <= started - observation.captured_at <= self.max_visual_age:
                raise ControlledStop("Current observation is stale/future")
            if self.latest and observation.episode_id != self.latest.episode_id:
                raise ControlledStop("Episode changed without an explicit reset")
            if self.latest and observation.frame_id < self.latest.frame_id:
                raise ControlledStop("Out-of-order source frame")
            if (
                self.latest
                and observation.frame_id == self.latest.frame_id
                and observation.captured_at != self.latest.captured_at
            ):
                raise ControlledStop("A repeated source frame was retimestamped")
            self.latest = observation
            self._emit(
                "observation_tick",
                frame_id=observation.frame_id,
                source_monotonic_s=observation.captured_at,
                received_by_policy_s=started,
                state=observation.state,
                measured_dq=observation.measured_dq,
                measured_O_T_EE=observation.measured_pose,
                source_metadata=observation.source_metadata,
            )
            self.condition.notify_all()
            if self.failure:
                raise self.failure
            if self.replacement and started >= self.locked_until:
                self.active, self.replacement = self.replacement, None
            plan = self.active
            if plan is None:
                return None  # Bootstrap: no command, never a random/untrained fallback.
            age = started - plan.observation.captured_at
            index = int(np.searchsorted(plan.times, started, side="left"))
            if age > self.max_command_age or index >= len(plan.targets):
                raise ControlledStop("Plan starvation/expiry: no stale target is resent")
            identity = (plan.observation.episode_id, plan.observation.frame_id)
            if index <= self.consumed.get(identity, -1):
                return None
            target = plan.targets[index].copy()
            if observation.measured_pose is not None:
                from .kinematics import axis_tilt

                if (
                    axis_tilt(
                        observation.measured_pose,
                        self.guard.config.tool_axis,
                        self.guard.config.downward,
                    )
                    > self.guard.config.threshold_deg + 1e-5
                ):
                    raise ControlledStop("Actual recorded tool-axis observation exceeded the cone")
            selected = self.guard.prepare(
                target, observation.state[:7], now=started, captured_at=plan.observation.captured_at
            )
            self.pending = (plan, index, selected.copy(), started)
            self._emit(
                "command_selection",
                frame_id=plan.observation.frame_id,
                block_index=index,
                source_monotonic_s=plan.observation.captured_at,
                scheduled_target_s=float(plan.times[index]),
                selected_at_s=started,
                measured_state=observation.state,
                mapped_target=target,
                final_target=selected,
                guard=self.guard.last_diagnostic,
                selection_s=self.clock() - started,
            )
            return selected.copy()

    def acknowledge(self, accepted, *, success=True, sent_at=None):
        with self.condition:
            if self.pending is None:
                raise ControlledStop("No pending action to acknowledge")
            plan, index, command, selected_at = self.pending
            actual_stamp = self.clock() if sent_at is None else sent_at
            try:
                if success:
                    self.guard.acknowledge(accepted, sent_at=actual_stamp)
                    self.sent_any = True
                    self.consumed[(plan.observation.episode_id, plan.observation.frame_id)] = index
                else:
                    self.guard.reject()
                    self.failure = ControlledStop("Local transport rejected the command")
            except ControlledStop as exc:
                self.failure = exc
                self._emit("send_timing_failure", reason=str(exc), sent_at_s=actual_stamp)
                raise
            finally:
                self.pending = None
            self._emit(
                "transport_ack",
                frame_id=plan.observation.frame_id,
                block_index=index,
                success=success,
                accepted=np.asarray(accepted),
                selected_at_s=selected_at,
                sent_at_s=actual_stamp,
                physical_arrival_confirmed=False,
            )

    def reset(self):
        with self.condition:
            self.generation += 1
            self.active = self.replacement = self.latest = self.pending = self.failure = None
            self.last_requested, self.locked_until = None, -np.inf
            self.sent_any = False
            self.consumed.clear()
            self.guard.reset()
            self._emit("reset", generation=self.generation)
            self.condition.notify_all()

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self.thread.join(3)
        if self.thread.is_alive() and self.trace:
            self.trace.error = "Planner did not stop before trace shutdown"
        if hasattr(self.predictor, "close"):
            self.predictor.close()
        if self.trace:
            self.trace.close()
