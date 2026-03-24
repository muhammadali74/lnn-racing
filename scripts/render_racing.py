"""Render top-down MP4s of racing policies on fixed held-out scenarios (visual comparison only, no metrics).

    python scripts/render_racing.py --runs teacher=<dir> mlp=<dir> mlp_hist=<dir> gru=<dir> --out results/videos

Two scenarios on held-out tracks (bank seed 1000), each a separate single-car env so every policy sees the
identical track, physics, sensor-noise and control-period sequence (until it crashes):
    A  low grip 0.5 + a wet patch (x0.6, shaded blue) + tire wear 0.5%/s
    B  high grip 1.0, no patch
Writes racing_<name>.mp4 per policy (A and B side by side) and racing_compare.mp4 (all cars ghost-racing on
the same tracks). The trail colour of the single-policy videos is speed; a red X marks a crash.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from eval_racing import HELDOUT_TRACK_SEED, load_policy  # noqa: E402
from lnn_robotics.vehicle.env import RacingEnv, RacingEnvCfg  # noqa: E402
from lnn_robotics.vehicle.tracks import DS  # noqa: E402

SCENARIOS = {
    "A: low grip 0.5 + wet patch + wear": {"mu": 0.5, "patch": (0.6, 8.0), "wear": 0.005},
    "B: high grip 1.0": {"mu": 1.0, "patch": None, "wear": 0.0},
}
COLORS = {"teacher": "#8c8c8c", "mlp": "#191919", "mlp_hist": "#00b894", "gru": "#257de0", "cfc": "#f47230"}
SECONDS = 20.0
FPS = 25


def pick_track(bank) -> int:
    """Twistiest of the first 64 held-out tracks (mean |curvature|)."""
    best, score = 0, -1.0
    for i in range(64):
        n = int(bank.n_pts[i])
        s = float(bank.curvature[i, :n].abs().mean())
        if s > score:
            best, score = i, s
    return best


def make_env(track_id: int, sc: dict) -> RacingEnv:
    env = RacingEnv(RacingEnvCfg(num_envs=1, seed=0, track_seed=HELDOUT_TRACK_SEED, n_tracks=64, episode_s=1e9))
    return env


def set_scenario(env: RacingEnv, track_id: int, sc: dict) -> None:
    torch.manual_seed(123)
    env.reset_all()
    nom, p = env.cfg.nominal, env.p
    env.track[:] = track_id
    env.idx[:] = 0
    x, y, h, _ = env.bank.point(env.track, env.idx)
    env.st.x[:], env.st.y[:], env.st.psi[:] = x, y, h
    env.st.vx[:] = 1.0
    for t in (env.st.vy, env.st.r, env.st.delta, env.st.acc, env.st.ax_prev, env.elapsed, env.progress, env.s_frac,
              env.stuck_t):
        t.zero_()
    env.mu_base[:] = sc["mu"]
    env.wear[:] = sc["wear"]
    if sc["patch"]:
        env.patch_factor[:], env.patch_len[:] = sc["patch"][0], sc["patch"][1]
        env.patch_s0[:] = 0.35 * float(env.bank.length[track_id])
    else:
        env.patch_factor[:] = 1.0
    p.tire_b[:], p.tire_c[:], p.mass[:], p.iz[:] = nom.tire_b, nom.tire_c, nom.mass, nom.iz
    p.mu_front_scale[:], p.tau_steer[:], p.tau_motor[:] = 1.0, 0.05, 0.07
    env.delay[:] = 0
    env._project(ids_only=torch.zeros(1, dtype=torch.long, device=env.device))


@torch.inference_mode()
def rollout(env: RacingEnv, policy, track_id: int, sc: dict) -> dict:
    set_scenario(env, track_id, sc)
    torch.manual_seed(7)  # same noise / period sequence for every policy
    obs = env.get_observations()
    policy.reset()
    t, ts, xs, ys, psis, vs, laps = 0.0, [0.0], [float(env.st.x)], [float(env.st.y)], [float(env.st.psi)], [float(env.st.vx)], [0.0]
    L = float(env.bank.length[track_id])
    crash_t = None
    while t < SECONDS:
        prev = (float(env.st.x), float(env.st.y))
        obs, _, dones, extras = env.step(policy(obs))
        t += float(env.period)
        if bool(dones[0]):
            crash_t = t
            xs.append(prev[0]); ys.append(prev[1]); psis.append(psis[-1]); vs.append(0.0); ts.append(t); laps.append(laps[-1])
            break
        ts.append(t); xs.append(float(env.st.x)); ys.append(float(env.st.y)); psis.append(float(env.st.psi))
        vs.append(float(env.st.vx)); laps.append(float(env.progress) / L)
    return {k: np.array(v) for k, v in dict(t=ts, x=xs, y=ys, psi=psis, v=vs, laps=laps).items()} | {"crash_t": crash_t}


def track_geometry(env: RacingEnv, track_id: int, sc: dict):
    n = int(env.bank.n_pts[track_id])
    xy = env.bank.xy[track_id, :n].cpu().numpy()
    h = env.bank.heading[track_id, :n].cpu().numpy()
    hw = float(env.bank.half_width[track_id])
    nrm = np.stack([-np.sin(h), np.cos(h)], 1)
    left, right = xy + hw * nrm, xy - hw * nrm
    patch = None
    if sc["patch"]:
        L = n * DS
        s = np.arange(n) * DS
        m = np.remainder(s - 0.35 * L, L) < sc["patch"][1]
        patch = (left[m], right[m])
    return xy, left, right, patch


def sample(tr: dict, t: float):
    """State at video time t (linear interpolation; frozen after the end / crash)."""
    tt = min(t, tr["t"][-1])
    i = int(np.searchsorted(tr["t"], tt, side="right")) - 1
    i = max(0, min(i, len(tr["t"]) - 2))
    a = (tt - tr["t"][i]) / max(tr["t"][i + 1] - tr["t"][i], 1e-9)
    lerp = lambda k: tr[k][i] + a * (tr[k][i + 1] - tr[k][i])  # noqa: E731
    dpsi = np.arctan2(np.sin(tr["psi"][i + 1] - tr["psi"][i]), np.cos(tr["psi"][i + 1] - tr["psi"][i]))
    return lerp("x"), lerp("y"), tr["psi"][i] + a * dpsi, lerp("v"), lerp("laps"), i


def car_poly(x, y, psi, size=0.45):
    pts = np.array([[size, 0], [-0.6 * size, 0.4 * size], [-0.6 * size, -0.4 * size]])
    c, s = np.cos(psi), np.sin(psi)
    return pts @ np.array([[c, s], [-s, c]]) + np.array([x, y])


def render(path: str, geoms: list, trajs: list[dict], names: list[str], titles: list[str], speed_trail: bool) -> None:
    import imageio_ffmpeg
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Polygon

    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    fig, axs = plt.subplots(1, len(geoms), figsize=(7.2 * len(geoms), 7.4), facecolor="white")
    axs = np.atleast_1d(axs)
    artists = []
    for ax, (xy, left, right, patch), title in zip(axs, geoms, titles):
        ax.set_aspect("equal")
        ax.axis("off")
        ax.fill(np.r_[left[:, 0], right[::-1, 0]], np.r_[left[:, 1], right[::-1, 1]], color="#f2f2f2", zorder=0)
        ax.plot(*np.r_[left, left[:1]].T, color="#999999", lw=1.2)
        ax.plot(*np.r_[right, right[:1]].T, color="#999999", lw=1.2)
        ax.plot(*xy.T, color="#cccccc", lw=0.6, ls=(0, (4, 4)))
        if patch is not None:
            for lp, rp in zip(patch[0], patch[1]):
                ax.plot([lp[0], rp[0]], [lp[1], rp[1]], color="#8fc1ff", lw=2.5, alpha=0.6, zorder=1)
        ax.plot(*xy[0], marker="|", ms=18, color="#191919", mew=2)
        ax.set_title(title, loc="left", fontsize=12, color="#191919")
    per_panel = len(trajs) // len(geoms)
    for k, tr in enumerate(trajs):
        ax = axs[k // per_panel]
        name = names[k % per_panel]
        col = COLORS.get(name, "#257de0")
        if speed_trail:
            trail = LineCollection([], cmap="viridis", norm=plt.Normalize(0, 8), lw=3, zorder=2)
            ax.add_collection(trail)
            if k % per_panel == 0 and k == 0:
                cb = fig.colorbar(trail, cax=fig.add_axes([0.92, 0.25, 0.012, 0.5]))
                cb.set_label("speed, m/s (trail = last 4 s)", color="#666666")
        else:
            trail = ax.plot([], [], color=col, lw=2.0, alpha=0.8, zorder=2, label=name)[0]
        car = Polygon(car_poly(tr["x"][0], tr["y"][0], tr["psi"][0]), closed=True, color=col, zorder=4)
        ax.add_patch(car)
        cross = ax.plot([], [], marker="x", color="#d62728", ms=14, mew=3, zorder=5)[0]
        txt = ax.text(0.01, 0.01 + 0.045 * (k % per_panel), "", transform=ax.transAxes, fontsize=11, color="#191919",
                      family="monospace")
        artists.append((tr, trail, car, cross, txt, name))
    fig.subplots_adjust(left=0.01, right=0.90 if speed_trail else 0.99, top=0.93, bottom=0.01, wspace=0.03)
    if not speed_trail:
        axs[0].legend(loc="upper right", frameon=False, fontsize=11)
    frames = int(SECONDS * FPS)

    def update(f):
        t = f / FPS
        out = []
        for tr, trail, car, cross, txt, name in artists:
            x, y, psi, v, lap, i = sample(tr, t)
            car.set_xy(car_poly(x, y, psi))
            j0 = int(np.searchsorted(tr["t"], max(0.0, min(t, tr["t"][-1]) - 4.0)))
            xs, ys = np.r_[tr["x"][j0: i + 1], x], np.r_[tr["y"][j0: i + 1], y]
            if speed_trail:
                pts = np.c_[xs, ys]
                trail.set_segments(np.stack([pts[:-1], pts[1:]], 1) if len(pts) > 1 else [])
                trail.set_array(np.r_[tr["v"][j0: i + 1]][: max(len(pts) - 1, 0)])
            else:
                trail.set_data(xs, ys)
            crashed = tr["crash_t"] is not None and t >= tr["crash_t"]
            if crashed:
                cross.set_data([x], [y])
            status = "CRASHED" if crashed else f"{v:4.1f} m/s"
            txt.set_text(f"{name:<9s} t={min(t, tr['t'][-1]):5.1f}s  laps={lap:4.2f}  {status}")
            out += [trail, car, cross, txt]
        return out

    anim = animation.FuncAnimation(fig, update, frames=frames, interval=1000 / FPS, blit=False)
    anim.save(path, writer=animation.FFMpegWriter(fps=FPS, bitrate=2400))
    plt.close(fig)
    print("wrote", path, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="name=run_dir")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "videos"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    runs = [r.split("=", 1) for r in args.runs]
    probe = make_env(0, {})
    track_ids = [pick_track(probe.bank), (pick_track(probe.bank) + 1) % 64]
    scen = list(SCENARIOS.items())
    geoms = [track_geometry(probe, tid, sc) for tid, (_, sc) in zip(track_ids, scen)]
    titles = [f"{name}  (held-out track {tid})" for tid, (name, _) in zip(track_ids, scen)]
    all_trajs = {}
    for name, run in runs:
        trajs = []
        for tid, (_, sc) in zip(track_ids, scen):
            env = make_env(tid, sc)
            policy, ck = load_policy(os.path.abspath(run), env)
            trajs.append(rollout(env, policy, tid, sc))
            print(f"[render] {name} {ck} track {tid}: laps={trajs[-1]['laps'][-1]:.2f} crash_t={trajs[-1]['crash_t']}", flush=True)
        all_trajs[name] = trajs
        render(os.path.join(args.out, f"racing_{name}.mp4"), geoms, trajs, [name], titles, speed_trail=True)
    names = [n for n, _ in runs]
    ordered = [all_trajs[n][j] for j in range(len(scen)) for n in names]
    render(os.path.join(args.out, "racing_compare.mp4"), geoms, ordered, names, titles, speed_trail=False)


if __name__ == "__main__":
    main()
