"""Knife blade model and batched blade-vs-target section test (Kit-free, torch).

A blade is a thin box in the knife's body frame::

    center        (3,)  box centre
    length_axis   u     along the blade, heel → tip
    normal        n     the thin axis; the cutting plane is (center, n)
    edge_dir      e     spine → cutting edge ("down" while chopping)
    half_extents  (hl, ht, hh) along (u, n, e)

The cutting edge is the segment ``center + hh·e ± hl·u``.

``blade_section`` intersects the blade plane with each target's convex hull
(given as edges in the target frame) for a batch of (knife, target) pairs —
one tensor op per step for every env — and reports, per pair:

- ``hit``      the plane crosses the hull *where the blade is* (|a| ≤ hl),
- ``coverage`` fraction of the section's length the blade spans,
- ``depth``    how far the edge went into the section, 0 (at the top) → 1
               (through the bottom) — the section is measured along e,
- ``clear``    the blade box, grown by ``clear_margin``, is entirely on one
               side of the hull (used to re-arm a target after a cut),
- the cut plane (origin, normal) expressed in the target frame.

Everything is pose-tensor math, so it runs the same on the CPU and GPU
pipelines (no PhysX contact reports / scene queries).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np
import torch


@dataclass(frozen=True)
class BladeSpec:
    center: tuple
    length_axis: tuple
    normal: tuple
    edge_dir: tuple
    half_extents: tuple

    @staticmethod
    def from_mapping(spec: Mapping) -> "BladeSpec":
        """Build from an annotation / yaml mapping; axes are re-orthonormalized.

        ``normal`` and ``edge_dir`` are required; ``length_axis`` defaults to
        ``e × n`` (+x for the canonical knife frame: x heel → tip, y thin
        axis, z up, edge down).
        """
        center = np.asarray(spec.get("center", (0.0, 0.0, 0.0)), dtype=np.float64)
        n = np.asarray(spec["normal"], dtype=np.float64)
        e = np.asarray(spec["edge_dir"], dtype=np.float64)
        n = n / np.linalg.norm(n)
        e = e - n * (e @ n)
        e = e / np.linalg.norm(e)
        if spec.get("length_axis") is not None:
            u = np.asarray(spec["length_axis"], dtype=np.float64)
            u = u - n * (u @ n) - e * (u @ e)
            u = u / np.linalg.norm(u)
        else:
            u = np.cross(e, n)
        half = spec.get("half_extents")
        if half is None:
            size = spec["size"]  # full (length, thickness, height)
            half = [0.5 * float(v) for v in size]
        return BladeSpec(
            center=tuple(float(v) for v in center),
            length_axis=tuple(float(v) for v in u),
            normal=tuple(float(v) for v in n),
            edge_dir=tuple(float(v) for v in e),
            half_extents=tuple(float(v) for v in half),
        )

    def axes(self) -> np.ndarray:
        """``(3, 3)`` with columns ``[u, n, e]`` in the knife frame."""
        return np.stack([self.length_axis, self.normal, self.edge_dir], axis=1)

    def to_dict(self) -> dict:
        return {
            "center": list(self.center),
            "length_axis": list(self.length_axis),
            "normal": list(self.normal),
            "edge_dir": list(self.edge_dir),
            "half_extents": list(self.half_extents),
        }


def quat_to_matrix(quat: torch.Tensor) -> torch.Tensor:
    """``(..., 4)`` wxyz → ``(..., 3, 3)``."""
    q = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def blade_section(
    knife_pos: torch.Tensor,  # (B, 3) world
    knife_quat: torch.Tensor,  # (B, 4) wxyz world
    blade_center: torch.Tensor,  # (B, 3) knife frame
    blade_axes: torch.Tensor,  # (B, 3, 3) knife frame, columns u, n, e
    blade_half: torch.Tensor,  # (B, 3)
    target_pos: torch.Tensor,  # (B, 3) world
    target_quat: torch.Tensor,  # (B, 4) wxyz world
    edge_a: torch.Tensor,  # (B, E, 3) hull edge start, target frame
    edge_b: torch.Tensor,  # (B, E, 3) hull edge end
    edge_mask: Optional[torch.Tensor] = None,  # (B, E) valid edges
    clear_margin: float = 0.005,
) -> dict:
    rk = quat_to_matrix(knife_quat)
    rt = quat_to_matrix(target_quat)
    center_w = knife_pos + (rk @ blade_center.unsqueeze(-1)).squeeze(-1)  # (B,3)
    axes_w = rk @ blade_axes  # (B,3,3) columns u, n, e in world

    def to_blade(p_local):  # (B,E,3) target frame → (B,E,3) blade coords (a, s, b)
        p_world = p_local @ rt.transpose(1, 2) + target_pos.unsqueeze(1)
        return (p_world - center_w.unsqueeze(1)) @ axes_w

    qa, qb = to_blade(edge_a), to_blade(edge_b)
    sa, sb = qa[..., 1], qb[..., 1]
    crossing = ((sa <= 0) & (sb > 0)) | ((sb <= 0) & (sa > 0))
    if edge_mask is not None:
        crossing = crossing & edge_mask
    t = (sa / (sa - sb).where(crossing, torch.ones_like(sa))).clamp(0.0, 1.0)
    point = qa + t.unsqueeze(-1) * (qb - qa)  # (B,E,3) section points
    pa, pb = point[..., 0], point[..., 2]

    inf = torch.full_like(pa, float("inf"))
    a_min = torch.where(crossing, pa, inf).amin(dim=1)
    a_max = torch.where(crossing, pa, -inf).amax(dim=1)
    b_min = torch.where(crossing, pb, inf).amin(dim=1)
    b_max = torch.where(crossing, pb, -inf).amax(dim=1)
    any_cross = crossing.any(dim=1)

    hl, ht, hh = blade_half[:, 0], blade_half[:, 1], blade_half[:, 2]
    # "clear": the blade box grown by clear_margin is entirely beside, above,
    # below or past the hull (hull vertices = edge endpoints). A target cut
    # by a knife re-arms for it only once clear, i.e. after the knife left it.
    ends = torch.cat([qa, qb], dim=1)  # (B, 2E, 3)
    valid = torch.ones(ends.shape[:2], dtype=torch.bool, device=ends.device)
    if edge_mask is not None:
        valid = torch.cat([edge_mask, edge_mask], dim=1)
    big = torch.full_like(ends[..., 0], float("inf"))
    lo = torch.stack(
        [torch.where(valid, ends[..., k], big).amin(dim=1) for k in range(3)], dim=-1
    )
    hi = torch.stack(
        [torch.where(valid, ends[..., k], -big).amax(dim=1) for k in range(3)], dim=-1
    )
    grown = blade_half + clear_margin
    clear = ((lo > grown) | (hi < -grown)).any(dim=-1)
    width = (a_max - a_min).clamp_min(1e-9)
    overlap = (torch.minimum(a_max, hl) - torch.maximum(a_min, -hl)).clamp_min(0.0)
    coverage = torch.where(
        any_cross, (overlap / width).clamp(0.0, 1.0), torch.zeros_like(hl)
    )
    height = (b_max - b_min).clamp_min(1e-9)
    depth = torch.where(
        any_cross, ((hh - b_min) / height).clamp(0.0, 1.0), torch.zeros_like(hh)
    )
    # The blade rectangle (not just its infinite plane) must overlap the
    # section: its length range meets it, the edge is below the section top
    # and the spine above its bottom.
    hit = any_cross & (overlap > 0) & (b_min < hh) & (b_max > -hh)

    plane_origin_t = ((center_w - target_pos).unsqueeze(1) @ rt).squeeze(1)
    plane_normal_t = (axes_w[:, :, 1].unsqueeze(1) @ rt).squeeze(1)
    return {
        "hit": hit,
        "clear": clear,
        "coverage": coverage,
        "depth": torch.where(hit, depth, torch.zeros_like(depth)),
        "a_range": torch.stack([a_min, a_max], dim=-1),
        "b_range": torch.stack([b_min, b_max], dim=-1),
        "plane_origin": plane_origin_t,
        "plane_normal": plane_normal_t,
    }
