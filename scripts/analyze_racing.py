"""Per-car analysis of a racing policy on held-out tracks (for the racing write-up; no new training).

    python scripts/analyze_racing.py --run <run_dir> [--num_envs 8192]

One 30 s episode per car (training distribution of hidden physics, held-out track bank 1000), deterministic
policy. Saves <run>/analysis_racing.npz with
    per car:  mu_base, patch_factor (1 = no patch), wear, delay, tau_steer, mass_scale, crashed, crash_t,
              crash_in_patch, laps, speed (mean progress speed while alive)
    patch speed profile: mean speed vs signed distance to the patch START (-6..+10 m, 0.5 m bins), separately for
              the first pass (lap 0) and later passes (lap >= 1), cars with a patch only; also the same profile for
              cars WITHOUT a patch measured against a phantom patch position (control).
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

EDGES = np.arange(-6.0, 10.01, 0.5)


@torch.inference_mode()
def analyze(env: RacingEnv, policy) -> dict:
    torch.manual_seed(0)
    obs = env.reset_all()
    env.elapsed.zero_()
    policy.reset()
    n, dev = env.num_envs, env.device
    nom = env.cfg.nominal
    car = {"mu_base": env.mu_base.clone(), "patch_factor": env.patch_factor.clone(), "wear": env.wear.clone(),
           "delay": env.delay.float().clone(), "tau_steer": env.p.tau_steer.clone(),
           "mass_scale": env.p.mass / nom.mass}
    patch_s0, patch_len = env.patch_s0.clone(), env.patch_len.clone()
    L = env.bank.length[env.track].clone()
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    crashed = torch.zeros_like(done)
    crash_t = torch.full((n,), float("nan"), device=dev)
    crash_in_patch = torch.zeros_like(done)
    prog = torch.zeros(n, device=dev)
    alive_t = torch.zeros(n, device=dev)
    nb = len(EDGES) - 1
    sums = torch.zeros(3, nb, device=dev)   # rows: patch lap0, patch lap>=1, no-patch control
    cnts = torch.zeros(3, nb, device=dev)
    has_patch = car["patch_factor"] < 1.0
    edges = torch.tensor(EDGES, device=dev)
    while not done.all():
        before = env.progress.clone()
        s_before = env.idx.float() * DS + env.s_frac
        in_patch_before = torch.remainder(s_before - patch_s0, L) < patch_len
        obs, rew, dones, extras = env.step(policy(obs))
        d = dones.bool()
        alive = ~done
        step_prog = torch.where(d, torch.zeros_like(rew), env.progress - before)
        prog += alive * step_prog
        alive_t += alive * env.period
        newly = d & alive & extras["terminated"]
        crashed |= newly
        crash_t = torch.where(newly, env.elapsed * 0 + alive_t, crash_t)
        crash_in_patch |= newly & in_patch_before & has_patch
        # speed profile vs distance to patch start (only alive, non-reset cars)
        ok = alive & ~d
        s = env.idx.float() * DS + env.s_frac
        rel = torch.remainder(s - patch_s0, L)
        rel = torch.where(rel > L / 2, rel - L, rel)
        lap = torch.floor(prog / L)
        b = torch.bucketize(rel, edges) - 1
        valid = ok & (b >= 0) & (b < nb)
        row = torch.where(has_patch, torch.where(lap >= 1, 1, 0), 2)
        idx = (row * nb + b.clamp(0, nb - 1))[valid]
        sums.view(-1).index_add_(0, idx, env.st.vx[valid])
        cnts.view(-1).index_add_(0, idx, torch.ones_like(env.st.vx[valid]))
        done |= d
        policy.reset(dones)
    out = {k: v.cpu().numpy() for k, v in car.items()}
    out.update({"crashed": crashed.cpu().numpy(), "crash_t": crash_t.cpu().numpy(),
                "crash_in_patch": crash_in_patch.cpu().numpy(), "laps": (prog / L).cpu().numpy(),
                "speed": (prog / alive_t.clamp(min=1e-3)).cpu().numpy(),
                "profile_sum": sums.cpu().numpy(), "profile_cnt": cnts.cpu().numpy(), "profile_edges": EDGES})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--num_envs", type=int, default=8192)
    args = ap.parse_args()
    run = os.path.abspath(args.run)
    env = RacingEnv(RacingEnvCfg(num_envs=args.num_envs, seed=0, track_seed=HELDOUT_TRACK_SEED, n_tracks=256))
    policy, ck = load_policy(run, env)
    res = analyze(env, policy)
    np.savez(os.path.join(run, "analysis_racing.npz"), checkpoint=ck, **res)
    print(f"[analyze_racing] {os.path.basename(run)} {ck}: completion={1 - res['crashed'].mean():.3f} "
          f"crash_in_patch_share={res['crash_in_patch'].sum() / max(res['crashed'].sum(), 1):.2f}", flush=True)


if __name__ == "__main__":
    main()
