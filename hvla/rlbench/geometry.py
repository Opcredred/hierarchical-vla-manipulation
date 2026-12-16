"""Camera geometry for RLBench, identical to PyRep's VisionSensor.pointcloud_from_depth_and_camera_params.

PyRep builds P = K · [Rᵀ | −RᵀC] from the camera pose E = [R | C] ("extrinsics" in RLBench obs.misc) and
the intrinsics K, and maps pixel (u = column, v = row) with depth d to world by inverting
[u·d, v·d, d]ᵀ = P · [X; 1]. We use exactly that matrix in both directions, so a pixel+depth predicted on
the front image lifts to the same 3D point PyRep's own point cloud would give (hvla/tests/test_rlbench_geometry.py).
"""
import numpy as np


def projection_matrix(K: np.ndarray, E: np.ndarray) -> np.ndarray:
    R, C = E[:3, :3], E[:3, 3:4]
    P = K @ np.concatenate([R.T, -R.T @ C], axis=1)          # 3x4
    return np.concatenate([P, [[0, 0, 0, 1]]], axis=0)      # 4x4 homogeneous


def project(points: np.ndarray, K: np.ndarray, E: np.ndarray):
    """World points [...,3] -> (u, v, d): pixel column, row and PyRep depth."""
    P = projection_matrix(K, E)
    ph = np.concatenate([points, np.ones(points.shape[:-1] + (1,))], axis=-1) @ P.T
    d = ph[..., 2]
    return ph[..., 0] / d, ph[..., 1] / d, d


def unproject(u, v, d, K: np.ndarray, E: np.ndarray) -> np.ndarray:
    """(u, v, d) -> world points [...,3] (inverse of `project`, same as PyRep's point cloud)."""
    Pinv = np.linalg.inv(projection_matrix(K, E))
    u, v, d = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float), np.asarray(d, float))
    x = np.stack([u * d, v * d, d, np.ones_like(d)], axis=-1) @ Pinv.T
    return x[..., :3]
