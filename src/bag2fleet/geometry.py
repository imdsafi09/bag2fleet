"""Small rigid-body helpers. A pose is (p, q): metres, and a quaternion x, y, z, w."""

import numpy as np

IDENTITY = (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def quat_to_matrix(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def yaw_of(q):
    """Heading in radians. Works on one quaternion or an array of them."""
    q = np.asarray(q, float)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.arctan2(2 * (w * z + x * y), w * w + x * x - y * y - z * z)


def compose(a, b):
    return a[0] + quat_to_matrix(a[1]) @ b[0], quat_mul(a[1], b[1])


def inverse(a):
    x, y, z, w = a[1]
    q = np.array([-x, -y, -z, w])
    return -(quat_to_matrix(q) @ a[0]), q


def level(pose):
    """Keep position and heading only, so a re-zeroed frame stays level with gravity."""
    yaw = float(yaw_of(pose[1]))
    return np.array(pose[0], float), np.array([0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)])