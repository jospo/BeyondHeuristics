"""Quaternions, rotations and angles."""

import numpy as np


def yaw_from_quaternion(q: np.ndarray) -> np.ndarray:
    """Yaw of quaternions ``(..., 4)`` in the order w, x, y, z."""
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rotation_from_quaternion(q: np.ndarray) -> np.ndarray:
    """Rotation matrices ``(N, 3, 3)`` of quaternions ``(N, 4)`` in the order w, x, y, z."""
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    rows = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    return np.moveaxis(np.array(rows), -1, 0)


def wrap_angle(angle):
    """Wrap angles (array or tensor) to [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi
