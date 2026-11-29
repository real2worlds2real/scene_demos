"""Read shot keyframes in scene coordinates."""
import json

import numpy as np


class CameraTrack:
    def __init__(self, path):
        data = json.loads(path.read_text())
        self.frames = np.asarray([item["frame"] for item in data], float)
        self.eyes = np.asarray([item["eye"] for item in data], float)
        self.targets = np.asarray([item["target"] for item in data], float)
        self.focal = np.asarray([item["focal_mm"] for item in data], float)
        count = len(self.frames)
        if (not count or self.eyes.shape != (count, 3) or self.targets.shape != (count, 3)
                or not np.all(np.diff(self.frames) > 0) or np.any(self.focal <= 0)
                or not all(np.isfinite(a).all() for a in (self.frames, self.eyes, self.targets, self.focal))):
            raise ValueError("Camera keys require increasing frames, XYZ eye and target, and positive focal_mm")

    def pose(self, frame):
        eye = np.array([np.interp(frame, self.frames, v) for v in self.eyes.T])
        target = np.array([np.interp(frame, self.frames, v) for v in self.targets.T])
        return eye, target, float(np.interp(frame, self.frames, self.focal))
