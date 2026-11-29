"""A camera and an mp4 writer: the RGB of a USD camera through a Replicator render product, piped to ffmpeg.

``Recorder.capture()`` is called once per control tick; it renders and writes a frame whenever the simulated time has
reached the next video frame (``fps``), so the video plays at simulation speed whatever the control rate.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from . import sim as S

# PathTracing the way the room demos were filmed (enclosed interiors need the indirect light)
ROOM_RENDER_SETTINGS = {
    "/rtx/rendermode": "PathTracing",
    "/rtx/domeLight/upperLowerStrategy": 0,
    "/rtx/directLighting/enabled": True,
    "/rtx/indirectDiffuse/enabled": True,
    "/rtx/indirectDiffuse/maxBounces": 4,
    "/rtx/indirectDiffuse/fetchSampleCount": 2,
    "/rtx/indirectDiffuse/scalingFactor": 1.0,
    "/rtx/reflections/enabled": True,
    "/rtx/translucency/enabled": True,
    "/rtx/directLighting/sampledLighting/enabled": True,
    "/rtx/directLighting/sampledLighting/ris/meshLights": True,
    "/rtx/raytracing/fractionalCutoutOpacity": True,
    "/rtx/pathtracing/fractionalCutoutOpacity": True,
    "/rtx/shadows/fractionalCutoutOpacity": True,
    "/rtx/scenedb/skipMostLights": False,
    "/rtx/pathtracing/ris/meshLights": True,
    "/rtx/pathtracing/spp": 16,
    "/rtx/pathtracing/totalSpp": 256,
    "/rtx/pathtracing/clampSpp": 256,
    "/rtx/pathtracing/maxBounces": 8,
    "/rtx/pathtracing/maxSpecularAndTransmissionBounces": 8,
    "/rtx/pathtracing/optixDenoiser/enabled": True,
    "/rtx/pathtracing/fireflyFilter/enabled": False,
}


def apply_render_settings(values: dict):
    import carb.settings

    st = carb.settings.get_settings()
    for key, value in values.items():
        st.set(key, value)


def look_at_quat(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """wxyz of a USD camera (looks along -z, y up) at ``eye`` looking at ``target``."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = eye - target
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return S.mat_to_quat(np.column_stack([x, y, z]))


def add_camera(
    stage,
    path: str,
    pos,
    quat=None,
    target=None,
    focal_length: float = 24.0,
    horizontal_aperture: float = 36.0,
    vertical_aperture: Optional[float] = None,
    clipping=(0.05, 80.0),
    focus_distance: Optional[float] = None,
):
    """A pinhole camera; give ``quat`` (wxyz of the USD camera frame) or a ``target`` point to look at."""
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(float(focal_length))
    cam.CreateHorizontalApertureAttr(float(horizontal_aperture))
    if vertical_aperture is not None:
        cam.CreateVerticalApertureAttr(float(vertical_aperture))
    cam.CreateClippingRangeAttr(Gf.Vec2f(float(clipping[0]), float(clipping[1])))
    if quat is None:
        quat = look_at_quat(pos, target)
    if focus_distance is None and target is not None:
        focus_distance = float(np.linalg.norm(np.asarray(pos, float) - np.asarray(target, float)))
    if focus_distance is not None:
        cam.CreateFocusDistanceAttr(float(focus_distance))
    S.set_pose(cam.GetPrim(), pos, quat)
    return cam.GetPrim()


class Recorder:
    def __init__(
        self,
        sim: "S.Sim",
        camera_path: str,
        out_path,
        resolution: Sequence[int] = (1280, 720),
        fps: int = 30,
        crf: int = 18,
        enabled: bool = True,
        camera_keys=None,
    ):
        self.sim, self.fps, self.enabled = sim, int(fps), bool(enabled)
        self.out_path = Path(out_path)
        self.resolution = (int(resolution[0]), int(resolution[1]))
        self.frames = 0
        self._slot = -1
        self._proc = None
        self.last: Optional[np.ndarray] = None
        self._crf = crf
        self._camera = None
        if not self.enabled:
            return
        import omni.replicator.core as rep

        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._rp = rep.create.render_product(camera_path, self.resolution)
        self._rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self._rgb.attach([self._rp])
        if camera_keys:
            from pxr import UsdGeom
            from .camera_track import CameraTrack
            self._camera = UsdGeom.Camera.Get(sim.stage, camera_path)
            self._camera_track = CameraTrack(camera_keys)
            self._apply_camera(0)

    def _apply_camera(self, frame):
        if self._camera:
            eye, target, focal = self._camera_track.pose(frame)
            S.set_pose(self._camera.GetPrim(), eye, look_at_quat(eye, target))
            self._camera.GetFocalLengthAttr().Set(focal)

    def warmup(self, frames: int = 60):
        """Render without stepping the physics (textures and lights finish loading)."""
        if not self.enabled:
            return
        for _ in range(frames):
            self.sim.render()

    def grab(self) -> Optional[np.ndarray]:
        """Render now and return the RGB frame (H, W, 3) uint8."""
        if not self.enabled:
            return None
        self.sim.render()
        data = self._rgb.get_data()
        if data is None or getattr(data, "size", 0) == 0:
            return None
        frame = np.ascontiguousarray(np.asarray(data)[..., :3], dtype=np.uint8)
        self.last = frame
        return frame

    def capture(self) -> bool:
        """Call once per control tick: writes a frame when the simulated time reached the next video frame."""
        if not self.enabled:
            return False
        slot = math.floor(self.sim.tick * self.sim.control_dt * self.fps + 1e-9)
        if slot == self._slot:
            return False
        self._apply_camera(slot)
        frame = self.grab()
        if frame is None or (self.frames == 0 and float(frame.mean()) < 2.0):
            return False
        self._slot = slot
        if self._proc is None:
            h, w = frame.shape[:2]
            self._proc = subprocess.Popen(
                [
                    "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                    "-r", str(self.fps), "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", str(self._crf), "-movflags", "+faststart", str(self.out_path),
                ],
                stdin=subprocess.PIPE,
            )  # fmt: skip
        self._proc.stdin.write(frame.tobytes())
        self.frames += 1
        return True

    def save_png(self, path, frame: Optional[np.ndarray] = None):
        frame = self.last if frame is None else frame
        if frame is None:
            return
        from PIL import Image

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame).save(str(path))

    def close(self):
        if self._proc is not None:
            self._proc.stdin.close()
            self._proc.wait()
            self._proc = None


def write_report(path, report: dict):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(report, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n"
    )
