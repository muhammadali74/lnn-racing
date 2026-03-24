"""Random closed race tracks + batched projection onto the centerline (PLAN_E2_racing.md §2).

A track is a smooth closed centerline r(theta) = R0 (1 + sum_k a_k cos(k theta + phi_k)), k = 2..5, resampled to
uniform arclength (ds = 5 cm), plus a constant width. Tracks are rejected if the minimum radius of curvature
is below ``min_radius`` (the car must be able to follow the centerline) or the radius function is not
positive. Direction (CW / CCW) is random.

Banks are generated from a seed: training uses seed 0..; evaluation uses a disjoint held-out seed, so test
tracks are never seen in training.

TrackBank stores padded tensors (n_tracks, M_max) of x, y, heading, curvature, s; per-env projection keeps a
centerline index and searches a window around it each step (cheap, no global nearest-neighbour search).
"""

from __future__ import annotations

import math

import numpy as np
import torch

DS = 0.05


def make_track(rng: np.random.Generator, r0_range=(4.0, 9.0), min_radius=1.2, n_modes=(2, 5),
               max_tries: int = 200) -> np.ndarray:
    """Return an (M, 2) array of centerline points with uniform DS spacing (closed: last -> first)."""
    for _ in range(max_tries):
        r0 = rng.uniform(*r0_range)
        ks = np.arange(n_modes[0], n_modes[1] + 1)
        amp = rng.uniform(0.0, 0.22, size=ks.shape) / np.sqrt(ks - 1)
        phase = rng.uniform(0, 2 * np.pi, size=ks.shape)
        th = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
        rad = r0 * (1 + (amp[:, None] * np.cos(ks[:, None] * th[None] + phase[:, None])).sum(0))
        if rad.min() <= 0.3 * r0:
            continue
        x, y = rad * np.cos(th), rad * np.sin(th)
        # curvature on the dense polyline
        dx, dy = np.gradient(x), np.gradient(y)
        ddx, ddy = np.gradient(dx), np.gradient(dy)
        kappa = (dx * ddy - dy * ddx) / np.power(dx * dx + dy * dy, 1.5)
        if (1.0 / np.maximum(np.abs(kappa), 1e-9)).min() < min_radius:
            continue
        # uniform arclength resampling (closed curve)
        seg = np.hypot(np.diff(np.append(x, x[0])), np.diff(np.append(y, y[0])))
        s = np.concatenate([[0.0], np.cumsum(seg)])
        length = s[-1]
        m = int(length // DS)
        sq = np.arange(m) * (length / m)
        xc, yc = np.append(x, x[0]), np.append(y, y[0])
        pts = np.stack([np.interp(sq, s, xc), np.interp(sq, s, yc)], axis=1)
        if rng.random() < 0.5:
            pts = pts[::-1].copy()
        return pts
    raise RuntimeError("track generation failed")


class TrackBank:
    def __init__(self, n_tracks: int, seed: int, device, width_range=(1.4, 2.2), **track_kw) -> None:
        rng = np.random.default_rng(seed)
        tracks = [make_track(rng, **track_kw) for _ in range(n_tracks)]
        self.n_tracks = n_tracks
        self.device = device
        self.n_pts = torch.tensor([len(t) for t in tracks], device=device)
        m_max = int(self.n_pts.max())
        xy = np.zeros((n_tracks, m_max, 2), dtype=np.float32)
        for i, t in enumerate(tracks):
            xy[i, : len(t)] = t
            xy[i, len(t):] = t[-1]
        self.xy = torch.tensor(xy, device=device)
        # tangent heading and curvature with periodic differences (padding is never indexed: indices wrap
        # modulo each track's own n_pts)
        idx = torch.arange(m_max, device=device)[None].expand(n_tracks, -1)
        nxt = torch.remainder(idx + 1, self.n_pts[:, None])
        prv = torch.remainder(idx - 1, self.n_pts[:, None])
        g = lambda i: torch.gather(self.xy, 1, i[..., None].expand(-1, -1, 2))  # noqa: E731
        d = g(nxt) - g(prv)
        self.heading = torch.atan2(d[..., 1], d[..., 0])
        dh = torch.atan2(torch.sin(torch.gather(self.heading, 1, nxt) - torch.gather(self.heading, 1, prv)),
                         torch.cos(torch.gather(self.heading, 1, nxt) - torch.gather(self.heading, 1, prv)))
        self.curvature = dh / (2 * DS)
        self.length = self.n_pts.float() * DS
        self.half_width = torch.tensor(rng.uniform(*width_range, size=n_tracks) / 2, device=device,
                                       dtype=torch.float32)

    # ---------------------------------------------------------------- per-env queries
    def point(self, track: torch.Tensor, idx: torch.Tensor):
        """(x, y, heading, curvature) at integer indices; track (N,), idx (N, ...) any trailing shape."""
        idx = torch.remainder(idx, self.n_pts[track].view(-1, *([1] * (idx.dim() - 1))))
        t = track.view(-1, *([1] * (idx.dim() - 1))).expand_as(idx)
        return self.xy[t, idx, 0], self.xy[t, idx, 1], self.heading[t, idx], self.curvature[t, idx]

    def project(self, track: torch.Tensor, idx: torch.Tensor, x: torch.Tensor, y: torch.Tensor, window: int = 60):
        """Nearest centerline index within +-window of ``idx``. Returns (idx, e_lat, e_head_ref_heading, s_frac)
        where e_lat is the signed lateral offset (left positive) and s_frac the along-track offset from the
        point (for sub-DS progress)."""
        off = torch.arange(-window, window + 1, device=self.device)
        cand = idx[:, None] + off[None]
        cx, cy, _, _ = self.point(track, cand)
        d2 = (cx - x[:, None]) ** 2 + (cy - y[:, None]) ** 2
        best = cand.gather(1, d2.argmin(1, keepdim=True)).squeeze(1)
        best = torch.remainder(best, self.n_pts[track])
        px, py, ph, _ = self.point(track, best)
        dx, dy = x - px, y - py
        e_lat = -torch.sin(ph) * dx + torch.cos(ph) * dy
        s_frac = torch.cos(ph) * dx + torch.sin(ph) * dy
        return best, e_lat, ph, s_frac

    def lookahead_body(self, track, idx, x, y, psi, dists: torch.Tensor):
        """Centerline points at arclength distances ``dists`` (K,) ahead of idx, in the body frame: (N, K, 2)."""
        steps = torch.round(dists / DS).long()
        cand = idx[:, None] + steps[None]
        cx, cy, _, _ = self.point(track, cand)
        dx, dy = cx - x[:, None], cy - y[:, None]
        c, s = torch.cos(psi)[:, None], torch.sin(psi)[:, None]
        return torch.stack([c * dx + s * dy, -s * dx + c * dy], dim=-1)


def wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


__all__ = ["DS", "TrackBank", "make_track", "wrap", "math"]
