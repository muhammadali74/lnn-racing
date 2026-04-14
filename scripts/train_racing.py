"""Racing: train the privileged teacher (PPO) or distill a student memory variant.

    python scripts/train_racing.py teacher --seed 0 --iters 1500
    python scripts/train_racing.py student --variant gru --seed 0 --iters 1000 --teacher <teacher_run>/model_1499.pt

Teacher: MLP actor + critic on policy + privileged + timing (sees the hidden physics), PPO.
Student: MemoryModel (the swappable core from the Go2 experiment) on policy + timing only, trained by rsl_rl Distillation:
the STUDENT drives (its own actions step the env, DAgger-style) and regresses the teacher's action at every
visited state. Everything except the memory core is shared across variants.
Logs: logs/rsl_rl/<experiment>/<date>_<run_name>/  (params/ has the env + train configs).
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import os
import sys

import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from lnn_robotics.vehicle.env import RacingEnv, RacingEnvCfg  # noqa: E402

# Memory cores parameter-matched to GRU-128 at the student's input size (34 policy features + Δt = 35):
# target 62,976 params (python -m lnn_robotics.models.param_match --input-size 35 --target-from gru:128).
RACING_MEMORY = {
    "mlp": {"type": "mlp", "k": 1, "hidden_dims": (384, 128)},              # 62,720
    "mlp_hist": {"type": "mlp", "k": 10, "hidden_dims": (184,)},            # 62,744 (10-frame window)
    "gru": {"type": "gru", "hidden_size": 128, "dt_mode": "drop"},         # 62,976 (reference)
    "gru_dt": {"type": "gru", "hidden_size": 128, "dt_mode": "feature"},   # 63,360
    "lstm_dt": {"type": "lstm", "hidden_size": 108, "dt_mode": "feature"},  # 62,640
    "cfc": {"type": "cfc", "units": 91, "dt_mode": "timespan"},            # 63,084
    "ncp_cfc": {"type": "ncp_cfc", "units": 150, "motor_neurons": 32, "dt_mode": "timespan"},  # 62,716
    "cfc_const": {"type": "cfc", "units": 91, "dt_mode": "const"},         # 63,084
}

TEACHER_HIDDEN = [512, 256, 128]
DIST = {"class_name": "GaussianDistribution", "init_std": 0.6, "std_type": "scalar", "std_range": [1e-6, 1e6]}
TEACHER_GROUPS = ["policy", "privileged", "timing"]


def base_cfg(seed: int, iters: int, experiment: str, run_name: str) -> dict:
    return {"seed": seed, "device": "cuda:0", "num_steps_per_env": 32, "max_iterations": iters,
            "save_interval": 100, "experiment_name": experiment, "run_name": run_name, "logger": "tensorboard",
            "check_for_nan": True, "torch_compile_mode": None, "multi_gpu": None}


def teacher_cfg(seed: int, iters: int) -> dict:
    c = base_cfg(seed, iters, "racing_teacher", "teacher")
    c.update({
        "class_name": "OnPolicyRunner",
        "obs_groups": {"actor": TEACHER_GROUPS, "critic": TEACHER_GROUPS},
        "actor": {"class_name": "MLPModel", "hidden_dims": TEACHER_HIDDEN, "activation": "elu",
                  "obs_normalization": True, "distribution_cfg": copy.deepcopy(DIST)},
        "critic": {"class_name": "MLPModel", "hidden_dims": TEACHER_HIDDEN, "activation": "elu",
                   "obs_normalization": True, "distribution_cfg": None},
        "algorithm": {"class_name": "PPO", "num_learning_epochs": 5, "num_mini_batches": 4, "learning_rate": 1e-3,
                      "schedule": "adaptive", "gamma": 0.99, "lam": 0.95, "entropy_coef": 0.005, "desired_kl": 0.01,
                      "max_grad_norm": 1.0, "optimizer": "adam", "value_loss_coef": 1.0,
                      "use_clipped_value_loss": True, "clip_param": 0.2, "normalize_advantage_per_mini_batch": False,
                      "share_cnn_encoders": False, "use_mixed_precision": False, "rnd_cfg": None,
                      "symmetry_cfg": None},
    })
    return c


def student_cfg(variant: str, seed: int, iters: int, experiment: str) -> dict:
    c = base_cfg(seed, iters, experiment, variant)
    c.update({
        "class_name": "DistillationRunner",
        "obs_groups": {"student": ["policy", "timing"], "teacher": TEACHER_GROUPS},
        "student": {"class_name": "lnn_robotics.models.memory_model:MemoryModel", "hidden_dims": [256, 128],
                    "activation": "elu", "obs_normalization": True,
                    "distribution_cfg": dict(DIST, init_std=0.05), "memory": dict(RACING_MEMORY[variant]),
                    "dt_group": "timing"},
        "teacher": {"class_name": "MLPModel", "hidden_dims": TEACHER_HIDDEN, "activation": "elu",
                    "obs_normalization": True, "distribution_cfg": copy.deepcopy(DIST)},
        "algorithm": {"class_name": "Distillation", "num_learning_epochs": 1, "gradient_length": 32,
                      "learning_rate": 1e-3, "max_grad_norm": 1.0, "loss_type": "mse", "optimizer": "adam"},
    })
    return c


def rl_student_cfg(variant: str, seed: int, iters: int, experiment: str) -> dict:
    """One-stage alternative: the student memory actor trained directly with PPO; the critic sees privileged
    obs (asymmetric actor-critic, as in the Go2 experiment and DreamWaQ-style locomotion)."""
    c = teacher_cfg(seed, iters)
    c.update({"experiment_name": experiment, "run_name": variant,
              "obs_groups": {"actor": ["policy", "timing"], "critic": TEACHER_GROUPS}})
    c["actor"] = {"class_name": "lnn_robotics.models.memory_model:MemoryModel", "hidden_dims": [256, 128],
                  "activation": "elu", "obs_normalization": True, "distribution_cfg": copy.deepcopy(DIST),
                  "memory": dict(RACING_MEMORY[variant]), "dt_group": "timing"}
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["teacher", "student", "rl"])
    ap.add_argument("--variant", default="gru", choices=list(RACING_MEMORY))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--num_envs", type=int, default=8192)
    ap.add_argument("--teacher", default=None, help="teacher checkpoint (student mode)")
    ap.add_argument("--experiment", default="racing_gate")
    ap.add_argument("--margin", type=float, default=0.0, help="soft boundary-margin penalty coefficient (env)")
    ap.add_argument("--tag", default="", help="suffix for the run name")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    env_cfg = RacingEnvCfg(num_envs=args.num_envs, seed=args.seed, margin_coef=args.margin)
    env = RacingEnv(env_cfg)
    if args.mode == "teacher":
        cfg = teacher_cfg(args.seed, args.iters)
        from rsl_rl.runners import OnPolicyRunner as Runner
    elif args.mode == "rl":
        cfg = rl_student_cfg(args.variant, args.seed, args.iters, args.experiment)
        from rsl_rl.runners import OnPolicyRunner as Runner
    else:
        if not args.teacher:
            raise SystemExit("--teacher checkpoint required")
        cfg = student_cfg(args.variant, args.seed, args.iters, args.experiment)
        from rsl_rl.runners import DistillationRunner as Runner
    if args.tag:
        cfg["run_name"] += f"_{args.tag}"
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = os.path.join(ROOT, "logs", "rsl_rl", cfg["experiment_name"], f"{stamp}_{cfg['run_name']}")
    os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)
    with open(os.path.join(log_dir, "params", "env.yaml"), "w") as f:
        yaml.safe_dump(json.loads(json.dumps(env_cfg.to_dict(), default=list)), f)
    with open(os.path.join(log_dir, "params", "agent.yaml"), "w") as f:
        yaml.safe_dump(json.loads(json.dumps(cfg, default=list)), f)
    if args.teacher:
        with open(os.path.join(log_dir, "params", "teacher.txt"), "w") as f:
            f.write(os.path.abspath(args.teacher) + "\n")
    runner = Runner(env, cfg, log_dir=log_dir, device="cuda:0")
    if args.mode == "student":
        runner.load(args.teacher)  # loads actor_state_dict into the teacher only
    print(f"[train_racing] {args.mode} {cfg['run_name']} seed={args.seed} -> {log_dir}", flush=True)
    runner.learn(args.iters, init_at_random_ep_len=False)


if __name__ == "__main__":
    main()
