#
#  BSD 3-Clause License
#
#  Copyright (c) 2026, Honda Research Institute Europe GmbH
#  All rights reserved.
#
#  Redistribution and use in source and binary forms, with or without
#  modification, are permitted provided that the following conditions are met:
#
#  1. Redistributions of source code must retain the above copyright notice, this
#     list of conditions and the following disclaimer.
#
#  2. Redistributions in binary form must reproduce the above copyright notice,
#     this list of conditions and the following disclaimer in the documentation
#     and/or other materials provided with the distribution.
#
#  3. Neither the name of the copyright holder nor the names of its
#     contributors may be used to endorse or promote products derived from
#     this software without specific prior written permission.
#
#  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
#  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
#  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
#  DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
#  FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
#  DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
#  SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
#  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
#  OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
#  OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
#  SPDX-License-Identifier: BSD-3-Clause
#
#
#
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import pyrender  # noqa: E402

logger = logging.getLogger(__name__)


@dataclass
class RenderConfig:
    resolution: int = 512
    background_color: tuple = (1.0, 1.0, 1.0, 1.0)
    viewpoints: list = field(
        default_factory=lambda: [
            (0, 15),
            (90, 15),
            (180, 15),
            (270, 15),
            (45, 35),
            (135, 35),
            (225, 35),
            (315, 35),
        ]
    )
    camera_distance: float = 3.8
    camera_fov_deg: float = 45.0
    ambient_intensity: float = 0.3
    key_intensity: float = 2.0
    fill_intensity: float = 1.0
    back_intensity: float = 0.5
    color: tuple = (0.35, 0.35, 0.38, 1.0)


def camera_pose(azimuth_deg: float, elevation_deg: float, distance: float) -> np.ndarray:
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    cam = distance * np.array(
        [math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)]
    )
    forward = -cam / np.linalg.norm(cam)
    up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, 0] = right
    pose[:3, 1] = np.cross(right, forward)
    pose[:3, 2] = -forward
    pose[:3, 3] = cam
    return pose


def load_mesh(path: Path) -> trimesh.Trimesh | None:
    try:
        loaded = trimesh.load(str(path), force="mesh", process=False)
    except Exception as e:
        logger.error(f"failed to load {path}: {e}")
        return None
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            return None
        loaded = trimesh.util.concatenate(list(loaded.geometry.values()))
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        return None

    mesh = loaded
    mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh)
    v = mesh.vertices
    center = (v.min(axis=0) + v.max(axis=0)) / 2.0
    v[:, 0] -= center[0]
    v[:, 2] -= center[2]
    v[:, 1] -= (v[:, 1].min() + v[:, 1].max()) / 2.0
    scale = np.max(np.linalg.norm(v, axis=1))
    if scale > 0:
        v /= scale
    return mesh


class Renderer:
    def __init__(self, cfg: RenderConfig):
        self.cfg = cfg
        self.r = pyrender.OffscreenRenderer(cfg.resolution, cfg.resolution)

    def view(self, mesh: trimesh.Trimesh, azimuth: float, elevation: float) -> np.ndarray:
        cfg = self.cfg
        pose = camera_pose(azimuth, elevation, cfg.camera_distance)
        scene = pyrender.Scene(
            ambient_light=np.array([cfg.ambient_intensity] * 3),
            bg_color=np.array(cfg.background_color),
        )
        material = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=list(cfg.color),
            metallicFactor=0.0,
            roughnessFactor=0.85,
            alphaMode="OPAQUE",
        )
        render_mesh = pyrender.Mesh.from_trimesh(mesh, smooth=True)
        for prim in render_mesh.primitives:
            prim.material = material
        scene.add(render_mesh)
        lights = [
            (cfg.key_intensity, pose),
            (cfg.fill_intensity, camera_pose(-45, 10, 3.0)),
            (cfg.back_intensity, camera_pose(180, 30, 3.0)),
        ]
        for intensity, light_pose in lights:
            scene.add(
                pyrender.DirectionalLight(color=np.ones(3), intensity=intensity), pose=light_pose
            )
        camera = pyrender.PerspectiveCamera(yfov=math.radians(cfg.camera_fov_deg), aspectRatio=1.0)
        scene.add(camera, pose=pose)
        color, _ = self.r.render(scene)
        return color

    def render(self, mesh_path: Path, out_dir: Path, model_id: str) -> int:
        out_dir.mkdir(parents=True, exist_ok=True)
        paths = [out_dir / f"{model_id}_view{i}.png" for i in range(len(self.cfg.viewpoints))]
        if all(p.exists() for p in paths):
            return len(paths)
        mesh = load_mesh(mesh_path)
        if mesh is None:
            return 0
        for path, (az, el) in zip(paths, self.cfg.viewpoints, strict=True):
            Image.fromarray(self.view(mesh, az, el)).save(path)
        return len(paths)

    def close(self) -> None:
        self.r.delete()
