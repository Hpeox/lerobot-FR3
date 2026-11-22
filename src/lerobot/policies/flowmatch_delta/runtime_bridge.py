"""Explicit process-local bridge for the instrumented FR3 runtime; no eager hardware I/O."""


def attach_sync_engine(engine, metadata_provider=None, transport_provider=None):
    """Bind the new policy's ACK without changing any installed source file.

    metadata_provider returns the EXISTING aligned SHM SnapshotMetadata dict.
    publish time is named as publication, never relabelled as exposure time.
    """
    if getattr(engine._policy, "name", None) != "flowmatch_delta":
        return engine
    if getattr(engine, "_fr3delta_attached", False):
        return engine
    original_get_action = engine.get_action
    original_stop = getattr(engine, "stop", None)

    def get_action(frame):
        import numpy as np

        if metadata_provider is None:
            raise RuntimeError("Live FR3 delta engine needs actual aligned observation metadata")
        metadata = metadata_provider()
        if not metadata or not metadata.get("publish_monotonic_ns") or "sequence" not in metadata:
            raise RuntimeError("Aligned snapshot publication timestamp/sequence are unavailable")
        enriched = dict(frame)
        enriched["observation.capture_monotonic_s"] = np.array(
            metadata["publish_monotonic_ns"] / 1000000000.0, dtype=np.float64
        )
        enriched["observation.frame_id"] = np.array(metadata["sequence"], dtype=np.int64)
        engine._policy._bridge_metadata = metadata
        result = original_get_action(enriched)
        if result is None or not hasattr(engine._policy, "_engine"):
            return result
        import torch
        from lerobot.policies.utils import make_robot_action

        from ._impl.safety import ControlledStop

        live_engine = engine._policy._engine
        if live_engine is None or live_engine.pending is None:
            raise ControlledStop("Engine returned an action with no staged guarded command")
        command = torch.from_numpy(live_engine.pending[2].copy())
        action = make_robot_action(command, engine._dataset_features)
        exact = torch.tensor([action[key] for key in engine._ordered_action_keys], dtype=torch.float64)
        if not torch.allclose(torch.as_tensor(result).double(), exact, atol=2e-07, rtol=0):
            raise ControlledStop("External action processing changed the guarded native target")
        return exact

    def acknowledge(action, observation=None):
        if transport_provider is None:
            engine._policy.notify_action_executed(action, observation)
            return
        feedback = transport_provider()
        if not feedback or feedback.get("accepted") is not True:
            raise RuntimeError("Actual local transport acknowledgement is unavailable")
        stamp_ns = feedback.get("accepted_monotonic_ns")
        if not stamp_ns:
            raise RuntimeError("Actual local transport acceptance timestamp is unavailable")
        import numpy as np

        accepted = np.r_[
            np.asarray(feedback["joint_targets"], dtype=np.float64),
            float(feedback["gripper_gPO"]) / 255.0,
        ]
        engine._policy.notify_action_executed(
            accepted, observation, sent_at=stamp_ns / 1000000000.0, transport_metadata=feedback
        )

    engine.get_action = get_action
    engine.notify_action_executed = acknowledge

    def stop():
        try:
            if original_stop:
                original_stop()
        finally:
            engine._policy.close()

    engine.stop = stop
    engine._fr3delta_attached = True
    return engine


def install_field_runtime_bridge():
    """Process-local bridge for the PROVIDED instrumented FR3 source, Linux only.

    Called only by an explicitly admitted live launcher; importing this module is
    harmless. It does not open a socket or instantiate a robot.
    """
    import threading

    import lerobot.rollout.context as context
    from lerobot.robots.fr3.fr3 import FR3

    if getattr(context, "_fr3delta_bridge_installed", False):
        return
    local = threading.local()
    original_observation = FR3.get_observation
    original_send = FR3.send_action
    original_engine = context.create_inference_engine

    def observed(robot, *args, **kwargs):
        result = original_observation(robot, *args, **kwargs)
        local.metadata = getattr(robot, "_flowmatch_last_metadata", None)
        return result

    def create_engine(*args, **kwargs):
        engine = original_engine(*args, **kwargs)
        return attach_sync_engine(
            engine, lambda: getattr(local, "metadata", None), lambda: getattr(local, "transport", None)
        )

    def send(robot, *args, **kwargs):
        local.transport = None
        result = original_send(robot, *args, **kwargs)
        local.transport = getattr(robot, "_flowmatch_last_send", None)
        return result

    FR3.get_observation = observed
    FR3.send_action = send
    context.create_inference_engine = create_engine
    context._fr3delta_bridge_installed = True
