"""The reconstruction's frame, with no Blender in it.

SAM 3D Objects returns a mesh in its own canonical frame and a pose that places it in the
photograph's camera. This module turns that into a Z-up world with the object at the origin
and the source camera where the photograph was taken from, and does the two pieces of
arithmetic the rest of the package leans on: a world point to its image pixel, and an image
pixel to the ray through it. It is shared by `blender_session.py`, which renders, and by the
harness, which must not need `bpy` to run -- so the convention is written once.

The convention, step by step:

    reconstruction   X_cam = R^T (s v) + t           l2c pose; row-vector form (V s) @ R + t
    p3d camera       +X left, +Y up, +Z forward      u = fx(-x)/z + cx,  v = fy(-y)/z + cy
    world            +X right, +Y into scene, +Z up  Blender's convention
    T                [[-1,0,0],[0,0,1],[0,1,0]]      p3d camera -> world, det +1

    mesh in world    w = T R^T (s v)                 the object centered on the origin
    source camera    location -T t, rotation T D     D = diag(-1, 1, -1) flips camera-local axes

So the source view is azimuth 0 / elevation 0, and "up" in a render is "up" in the photograph.
"""

import numpy as np
from scipy.spatial.transform import Rotation

T = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])


class Reconstruction:
    """One `reconstruct.py` output, loaded and placed in the world frame."""

    def __init__(self, npz_path):
        d = np.load(npz_path)
        self.V = d["V"].astype(np.float64)          # native frame, unscaled
        self.F = d["F"].astype(np.int64)
        self.C = d["C"].astype(np.float64) / 255.0  # per-vertex RGBA, 8-bit
        self.H, self.W = int(d["H"]), int(d["W"])

        # MoGe normalizes fx and cx by the width and fy and cy by the height.
        K = d["K"]
        self.fx, self.fy = K[0, 0] * self.W, K[1, 1] * self.H
        self.cx, self.cy = K[0, 2] * self.W, K[1, 2] * self.H

        q = np.ravel(d["rotation"])                 # wxyz, from pytorch3d's matrix_to_quaternion
        self.t = np.ravel(d["translation"]).astype(np.float64)
        self.s = float(np.ravel(d["scale"])[0])
        self.R = Rotation.from_quat(np.roll(q, -1)).as_matrix()

        self.world = (self.V * self.s) @ self.R @ T.T
        self.src_loc = -T @ self.t
        self.extent = float(np.linalg.norm(self.world.max(0) - self.world.min(0)))

    def project_to_image(self, xyz_world):
        """World position -> original-image pixels. None for a point behind the camera.

        The caller must bounds-check: a point can project outside the frame, and a placement
        must fall inside the image.
        """
        cam = T.T @ np.asarray(xyz_world, np.float64) + self.t
        if cam[2] <= 1e-6:
            return None
        return (self.fx * (-cam[0]) / cam[2] + self.cx,
                self.fy * (-cam[1]) / cam[2] + self.cy)

    def ray_through_pixel(self, u, v):
        """Image pixel -> (origin, unit direction) in the world frame, from the source camera.

        The inverse of `project_to_image`, and the first half of a two-step placement: a
        pixel fixes two degrees of freedom, the depth along this ray is the third.
        """
        d_cam = np.array([(self.cx - u) / self.fx, (self.cy - v) / self.fy, 1.0])
        d_cam /= np.linalg.norm(d_cam)
        return self.src_loc.copy(), T @ d_cam
