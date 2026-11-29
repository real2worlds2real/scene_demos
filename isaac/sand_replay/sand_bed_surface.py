"""Reconstruct a dry sand sheet from the recorded PBD grain distribution."""
import numpy as np
from scipy.ndimage import gaussian_filter

FLOOR = 1.01
DX = .002
CELLS = 151
ORIGIN = np.array([.38, -.15])
DEPTH = .0085

def column_mass(points):
    """Lump each grain into its four neighboring columns with continuous weights."""
    xy = np.clip((points[:, :2] - ORIGIN) / DX, 0, CELLS - 1.00001)
    lo = np.floor(xy).astype(np.int64)
    fraction = xy - lo
    mass = np.zeros((CELLS, CELLS), np.float64)
    for ix in (0, 1):
        for iy in (0, 1):
            wx = fraction[:, 0] if ix else 1. - fraction[:, 0]
            wy = fraction[:, 1] if iy else 1. - fraction[:, 1]
            weights = wx * wy
            np.add.at(mass, (lo[:, 0] + ix, lo[:, 1] + iy), weights)
    return mass

def density_series(data):
    initial_mass = column_mass(data[0])
    scale = DEPTH / np.median(gaussian_filter(initial_mass, 2.10, mode='reflect')[9:-9,9:-9])
    heights = np.empty((len(data), CELLS, CELLS), np.float32)
    for k, points in enumerate(data):
        assert np.isfinite(points).all(), k
        columns = column_mass(points)
        assert np.isclose(columns.sum(), len(points)), k
        heights[k] = scale * gaussian_filter(columns, 2.10, mode='reflect')
    return heights

def surface(a, b, mix, grain):
    """Blend adjacent measurements. Keep microscale grain separate from surface relief."""
    depth = (1. - mix) * a + mix * b
    # Keep the shallow swept ridges but compress broad relief on the settled bed.
    thickness = np.interp(depth,
        [0., .001, .003, .005, .0085, .012, .018, .030, .060],
        [.0001, .0004, .0018, .0048, .0078, .00865, .0098, .0117, .014])
    coverage = np.clip((depth + grain * .00031 - .00066) / .00325, 0., 1.)
    coverage = coverage * coverage * (3. - 2. * coverage)
    z = FLOOR + np.maximum(.00014, thickness) + grain * .000045 * coverage
    return z, coverage
