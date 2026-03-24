"""Evaluate a racing teacher or student on HELD-OUT tracks (PLAN_E2_racing.md §4).

    python scripts/eval_racing.py --run logs/rsl_rl/racing_gate/<run_dir> [--conditions nominal low_mu dt20]

Every car drives ONE episode of episode_s simulated seconds from a standing-ish start on a track from a
held-out bank (track_seed=1000, never used in training). Deterministic policy (mean action).
Metrics (mean over cars):
    completion  fraction finishing the episode without leaving the track or getting stuck
    laps        laps completed before the episode ended (crashes count the laps done so far)
    speed       mean progress speed while alive, m/s
    lat_err     mean |lateral offset| / half-width while alive
Conditions here are in-distribution diagnostics (gate). The frozen stress spec is separate (eval_racing_stress).
Writes <run>/eval_racing.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from lnn_robotics.vehicle.env import RacingEnv, RacingEnvCfg  # noqa: E402

HELDOUT_TRACK_SEED = 1000
CONDITIONS = {
    "nominal": {},
    "low_mu": {"mu_range": (0.35, 0.55)},
    "high_mu": {"mu_range": (0.85, 1.05)},
    "dt20": {"period_fixed": 0.02},
    "dt80": {"period_fixed": 0.08},
}


def load_policy(run: str, env: RacingEnv):
    with open(os.path.join(run, "params", "agent.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg["multi_gpu"] = None
    if cfg["class_name"] == "DistillationRunner":
        from rsl_rl.runners import DistillationRunner as Runner
    else:
        from rsl_rl.runners import OnPolicyRunner as Runner
    runner = Runner(env, cfg, log_dir=None, device="cuda:0")
    ckpts = sorted((f for f in os.listdir(run) if f.startswith("model_") and f.endswith(".pt")), key=lambda f: int(f[6:-3]))
    runner.load(os.path.join(run, ckpts[-1]))
    return runner.get_inference_policy(device="cuda:0"), ckpts[-1]


@torch.inference_mode()
def evaluate(env: RacingEnv, policy, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    obs = env.reset_all()
    env.elapsed.zero_()
    policy.reset()
    n = env.num_envs
    done = torch.zeros(n, dtype=torch.bool, device=env.device)
    crashed = torch.zeros_like(done)
    laps = torch.zeros(n, device=env.device)
    alive_t = torch.zeros(n, device=env.device)
    prog = torch.zeros(n, device=env.device)
    lat = torch.zeros(n, device=env.device)
    while not done.all():
        length = env.bank.length[env.track].clone()
        before = env.progress.clone()
        obs, rew, dones, extras = env.step(policy(obs))
        dt = env.period
        alive = ~done
        d = dones.bool()
        # progress of the step just taken (the env zeroes its progress buffer for envs it just reset;
        # the final step of a finished episode is dropped, which is < 1 step of progress)
        step_prog = torch.where(d, torch.zeros_like(rew), env.progress - before)
        prog += alive * step_prog
        alive_t += alive * dt
        lat += alive * (env.e_lat.abs() / env.bank.half_width[env.track]) * dt
        crashed |= d & alive & extras["terminated"]
        laps = torch.where(alive, prog / length, laps)
        done |= d
        policy.reset(dones)
    return {"completion": (~crashed).float().mean().item(), "laps": laps.mean().item(),
            "speed": (prog / alive_t.clamp(min=1e-3)).mean().item(),
            "lat_err": (lat / alive_t.clamp(min=1e-3)).mean().item()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    ap.add_argument("--num_envs", type=int, default=4096)
    ap.add_argument("--track_seed", type=int, default=HELDOUT_TRACK_SEED,
                    help="track bank seed (training bank = 0; default = held-out bank)")
    ap.add_argument("--n_tracks", type=int, default=256)
    ap.add_argument("--out_name", default="eval_racing.json")
    args = ap.parse_args()
    run = os.path.abspath(args.run)
    results = {}
    env = RacingEnv(RacingEnvCfg(num_envs=args.num_envs, seed=0, track_seed=args.track_seed, n_tracks=args.n_tracks))
    base = RacingEnvCfg()
    policy, ck = load_policy(run, env)
    name = os.path.basename(run)
    for cond in args.conditions:
        for k in vars(base):
            if k not in ("num_envs", "device", "seed", "track_seed", "n_tracks", "nominal"):
                setattr(env.cfg, k, getattr(base, k))
        for k, v in CONDITIONS[cond].items():
            setattr(env.cfg, k, v)
        r = evaluate(env, policy)
        results[cond] = r
        print(f"[eval_racing] {name} {cond}: completion={r['completion']:.3f} laps={r['laps']:.2f} "
              f"speed={r['speed']:.2f} lat_err={r['lat_err']:.3f}", flush=True)
    with open(os.path.join(run, args.out_name), "w") as f:
        json.dump({"run": run, "checkpoint": ck, "track_seed": args.track_seed, "n_tracks": args.n_tracks,
                   "results": results}, f, indent=1)


if __name__ == "__main__":
    main()
