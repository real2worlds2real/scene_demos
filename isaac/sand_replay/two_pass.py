"""Time two measured scraper strokes and reuse a recorded lift for the exit."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

RETIME_FROM = 2.
END_OF_SCRAPE = 15.55
END_OF_LIFT = 18.25
FRAMES = 480

_original = PchipInterpolator([0., 2.7, 7.6, 13.5, 18.2, 20.5],
                             [.82, 5.6, 12.3, 21.8, 29.1, 31.52])
_cut = PchipInterpolator([1.75, 2., 2.45, 3.85, 5.95, 6.55, 7.50, 9.65, 10.95, 13.40, 14.15, 15.55],
                        [float(_original(1.75)), float(_original(2.)), 5.04, 6.28, 8.09, 8.52,
                         12.60, 15.56, 16.16, 17.59, 18.14, 21.75])
_exit = PchipInterpolator([15.55, 16.05, 18.0, 18.25], [30.0, 30.135, 30.98, 31.25])


def scrape_seconds(t):
    return float(_original(t) if t <= RETIME_FROM else _cut(min(t, END_OF_SCRAPE)))


def samples(ticks, track, value):
    i = min(len(ticks) - 2, max(0, int(np.searchsorted(ticks, value) - 1)))
    ratio = np.clip((value - ticks[i]) / (ticks[i+1] - ticks[i]), 0, 1)
    out = (1 - ratio) * track[i] + ratio * track[i+1]
    for j in range(track.shape[1]):
        out[j, :3, :3] = Slerp(ticks[i:i+2], Rotation.from_matrix(track[i:i+2,j,:3,:3]))(value).as_matrix()
    return out


class Lift:
    def __init__(self, ticks, track, names):
        self.ticks = ticks
        parts = [name.rsplit('/', 1)[-1] for name in names]
        order = [f'panda_link{i}' for i in range(8)]
        order += ['panda_hand', 'panda_leftfinger', 'panda_rightfinger', 'scraper_tip']
        parents = {k:order[i-1] for i,k in enumerate(order[:9]) if i}
        parents.update({key:'panda_hand' for key in order[9:]})
        self.chain = [(parts.index(name), parts.index(parents[name]) if name in parents else None)
                      for name in order]
        local = track.astype(float, copy=True)
        for i, parent in self.chain:
            if parent is not None:
                local[:,i] = track[:,i] @ np.linalg.inv(track[:,parent])
        self.local = local
        self.start = samples(ticks, local, float(_exit(END_OF_SCRAPE)) * 60.)
        self.rest = samples(ticks, local, scrape_seconds(END_OF_SCRAPE) * 60.)

    def pose(self, presentation_time):
        raw = float(_exit(np.clip(presentation_time, END_OF_SCRAPE, END_OF_LIFT)))
        observed = samples(self.ticks, self.local, raw * 60.)
        rebased = observed @ np.linalg.inv(self.start) @ self.rest
        for i, parent in self.chain:
            if parent is not None:
                rebased[i] = rebased[i] @ rebased[parent]
        return rebased
