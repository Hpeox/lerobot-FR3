"""Nominal FR3 modified Craig DH and analytic transform derivatives.

Official: frankarobotics/franka_description/robots/fr3/kinematics.yaml.
Recorded-EE calibration inferred from q/O_T_EE is NOT a physical tool calibration.
"""

import numpy as np

JOINT_MIN = np.array([-2.9007, -1.8361, -2.9007, -3.0770, -2.8763, 0.4398, -3.0508])
JOINT_MAX = np.array([2.9007, 1.8361, 2.9007, -0.1169, 2.8763, 4.6216, 3.0508])
DH_A = [0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088, 0.0]
DH_D = [0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0, 0.107]
DH_ALPHA = [0.0, -np.pi / 2, np.pi / 2, np.pi / 2, -np.pi / 2, np.pi / 2, np.pi / 2, 0.0]


JOINT_VELOCITY_MAX = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])
VELOCITY_OFFSET = np.array([0.6599, 0.2517, 0.2, 0.3533, 0.5757, 0.4878, 0.4628])
DECELERATION = np.array([6.0, 2.585, 3.5, 4.0, 17.0, 5.5, 17.0])


def position_velocity_limits(q):
    """Official FR3 position AND direction dependent bounds, rad/s."""
    q = np.asarray(q, dtype=float)
    upper = np.minimum(
        JOINT_VELOCITY_MAX,
        np.maximum(0.0, -VELOCITY_OFFSET + np.sqrt(np.maximum(0.0, 2 * DECELERATION * (JOINT_MAX - q)))),
    )
    lower = np.maximum(
        -JOINT_VELOCITY_MAX,
        np.minimum(0.0, VELOCITY_OFFSET - np.sqrt(np.maximum(0.0, 2 * DECELERATION * (q - JOINT_MIN)))),
    )
    return lower, upper


def _links(q):
    q = np.asarray(q, dtype=np.float64)
    if q.shape[-1] != 7 or not np.isfinite(q).all():
        raise ValueError("Expected finite FR3 radians [...,7]")
    batch = q.shape[:-1]
    links, derivatives = [], []
    for j, (a, d, alpha) in enumerate(zip(DH_A, DH_D, DH_ALPHA)):
        theta = q[..., j] if j < 7 else np.zeros(batch)
        c, s, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
        t, dt = np.zeros((*batch, 4, 4)), np.zeros((*batch, 4, 4))
        t[..., 0, 0], t[..., 0, 1], t[..., 0, 3] = c, -s, a
        t[..., 1, 0], t[..., 1, 1] = s * ca, c * ca
        t[..., 1, 2], t[..., 1, 3] = -sa, -d * sa
        t[..., 2, 0], t[..., 2, 1] = s * sa, c * sa
        t[..., 2, 2], t[..., 2, 3], t[..., 3, 3] = ca, d * ca, 1.0
        dt[..., 0, 0], dt[..., 0, 1] = -s, -c
        dt[..., 1, 0], dt[..., 1, 1] = c * ca, -s * ca
        dt[..., 2, 0], dt[..., 2, 1] = c * sa, -s * sa
        links.append(t)
        derivatives.append(dt)
    return links, derivatives


def fk(q, flange_to_ee=None, *, jacobian=False):
    links, derivatives = _links(q)
    identity = np.broadcast_to(np.eye(4), links[0].shape).copy()
    prefix = [identity]
    for link in links:
        prefix.append(prefix[-1] @ link)
    suffix = [identity for _ in range(9)]
    for j in range(7, -1, -1):
        suffix[j] = links[j] @ suffix[j + 1]
    offset = np.eye(4) if flange_to_ee is None else np.asarray(flange_to_ee, dtype=float)
    result = prefix[-1] @ offset
    if not jacobian:
        return result
    derivative = np.stack(
        [prefix[j] @ derivatives[j] @ suffix[j + 1] @ offset for j in range(7)], axis=-3
    )
    return result, derivative


def validate_pose(value):
    value = np.asarray(value, dtype=np.float64)
    if value.shape[-2:] != (4, 4):
        raise ValueError("Expected homogeneous transforms [...,4,4]")
    if not np.allclose(value[..., 3, :], [0, 0, 0, 1], atol=1e-5):
        value = value.swapaxes(-2, -1)
    r = value[..., :3, :3]
    if (
        not np.isfinite(value).all()
        or not np.allclose(value[..., 3, :], [0, 0, 0, 1], atol=1e-5)
        or not np.allclose(r.swapaxes(-2, -1) @ r, np.eye(3), atol=1e-3)
        or not np.allclose(np.linalg.det(r), 1.0, atol=1e-3)
    ):
        raise ValueError("Invalid or ambiguous recorded homogeneous transform")
    return value


def axis_tilt(poses, tool_axis=(0.0, 0.0, 1.0), downward=(0.0, 0.0, -1.0)):
    axis, down = np.asarray(tool_axis, dtype=float), np.asarray(downward, dtype=float)
    if axis.shape != (3,) or down.shape != (3,) or not np.isfinite(np.r_[axis, down]).all():
        raise ValueError("Expected finite direction vectors")
    if np.linalg.norm(axis) < 1e-8 or np.linalg.norm(down) < 1e-8:
        raise ValueError("Direction vectors cannot be zero")
    direction = np.asarray(poses)[..., :3, :3] @ (axis / np.linalg.norm(axis))
    cosine = direction @ (down / np.linalg.norm(down))
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def infer_recorded_offset(q, poses):
    poses = validate_pose(poses)
    nominal = fk(q)
    offset = np.linalg.inv(nominal[0]) @ poses[0]
    predicted = nominal @ offset
    r = predicted[..., :3, :3].swapaxes(-2, -1) @ poses[..., :3, :3]
    errors = np.degrees(np.arccos(np.clip((np.trace(r, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
    if errors.max() > 0.5:
        raise ValueError("q/O_T_EE incompatible with a constant nominal recorded-EE offset")
    return offset, float(errors.max())
