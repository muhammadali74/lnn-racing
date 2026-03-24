# E2 (revised): CfC vs GRU memory in a friction-limit racing controller

> Started 2026-03-13. Replaces the urban CARLA plan (`PLAN_E2_driving.md`, archived): adaptive MPC already
> solves urban path tracking. Background and sources: `reports/E3 novelty and E2 racing pivot.md`.

## 1. Question and why this task

Does a CfC (real Δt in its time gate) beat a GRU, and a fixed-window MLP, as the memory core of a learned
vehicle controller at the handling limit, where the car must infer **hidden** friction, tire, mass and lag
from its own recent motion? No liquid network has been used in racing, drifting, off-road or RL vehicle control.
Memory/history encoders in this area (Stanford NN vehicle models, SPARC Conv1D) are fixed windows; no GRU / LSTM /
CfC comparison exists.

Lessons carried over from E1 (Go2):
1. The task must FORCE memory: the student never sees lateral velocity, slip angles, friction or any parameter.
2. Go/no-go gate (MLP vs history-MLP vs GRU) before any CfC run.
3. Imitation (teacher-student DAgger) is the main training track, where the liquid-network literature wins.
4. Δt spans 10× in training (10–100 ms control period, per car and per step).
5. Equal tuning budget per architecture, on nominal conditions only.

## 2. Simulator (ours, `src/lnn_robotics/vehicle/`)

- `dynamics.py`: batched dynamic single-track model on the GPU. Pacejka (simplified Magic Formula) tires per axle,
  friction circle, longitudinal load transfer, RWD + 60/40 brakes, motor fall-off with speed, steering lag + rate
  limit, motor lag, low-speed kinematic blend. RK2 with a fixed 16 substeps per control step (cost independent of
  the period). Nominal car: 1/10-scale F1TENTH-class (mass/inertia/geometry from the F1TENTH / CommonRoad set);
  tire shape values are generic, so claims are about this simulated car.
  Tests (`tests/test_vehicle.py`): linear steady-state yaw rate vs bicycle theory (3 grip balances), lateral
  acceleration bounded by mu*g, braking without reversing, 10 ms vs 200 ms period invariance, stability at
  randomized extremes.
- `tracks.py`: random smooth closed tracks (26–62 m, min radius 1.2 m, width 1.4–2.2 m, CW/CCW), uniform 5 cm
  arclength, windowed projection. Training bank seed 0; evaluation bank seed 1000 (held out).
- `env.py`: rsl_rl `VecEnv`; ~15 ms per step for 4k–16k cars (kernel-launch bound).
  - Student obs (34 + Δt): wheel speed, yaw rate, IMU ax/ay, measured steer, previous action, lateral offset /
    heading error, half-width, 12 centerline points ahead (body frame). Noise on all sensors.
  - Teacher-only obs: lateral velocity, slip angles, friction now and 1/2/4 m ahead, all physical parameters, delay.
  - Hidden, randomized: friction 0.35–1.05; 50% of episodes a low-grip patch (×0.5–0.85, 3–10 m) so friction
    changes mid-lap; tire wear 0–1%/s; tire B ×0.75–1.25, C 1.3–1.7; mass ×0.85–1.25; yaw inertia ×0.8–1.3;
    front/rear grip balance 0.9–1.1; steering lag 20–80 ms; motor lag 30–120 ms; latency 0–1 step; control
    period log-uniform 10–100 ms per car per step.
  - Reward: metres of centerline progress per step, small action-change penalty; off-track or stuck (<0.3 m/s
    for 2 s) ends the episode with −5. Episodes 30 s.
- Sanity check (scripted pure pursuit with curvature speed limit): knowing the true friction gives 18% failed
  episodes, assuming mu = 1 gives 57%, assuming mu = 0.35 is safe (6%) but slow. Hidden friction matters.

## 3. Training (`scripts/train_racing.py`, rsl-rl-lib 5.5.1)

- Teacher: PPO, MLP 512-256-128 actor and critic on student obs + privileged + Δt; 8192 cars, 32-step
  rollouts, stock PPO values (lr 1e-3 adaptive, γ 0.99, λ 0.95, entropy 0.005, init std 0.6).
- Students: rsl_rl `Distillation` (student drives, regresses the teacher's mean action at every visited state =
  DAgger), 1 epoch, truncated BPTT 32 steps, lr 1e-3, MSE. Student = E1's `MemoryModel` (core + 256-128 head),
  obs normalization on, Δt as the last channel.
- Memory cores matched to GRU-128 at input 35 (62,976 params, ±1%): mlp (384,128), mlp_hist (10 frames, 184),
  gru 128, gru_dt 128, lstm_dt 108, cfc 91, ncp_cfc 150/32, cfc_const 91.

## 4. Evaluation

- `scripts/eval_racing.py`: one 30 s episode per car on held-out tracks, deterministic policy. Metrics:
  completion (no crash / stuck), laps, mean speed, mean |lateral error| / half-width.
  In-distribution diagnostics: nominal, low friction (0.35–0.55), high friction, fixed 20 ms, fixed 80 ms.
- Stress spec (to be written and FROZEN before the main study, after the gate): friction below range, harsher
  patches, faster wear, lag and latency beyond range, unseen control periods (150–200 ms) and jitter patterns,
  sensor noise, mass beyond range. Degradation curves. Never tuned on.

## 5. Gate (one seed)

`scripts/run_racing_gate.sh <teacher_ckpt>`: students mlp, mlp_hist, gru (1000 it each, parallel), then eval.
GO if the GRU beats BOTH MLPs by ≥ 5 points of completion on nominal held-out tracks with lateral error no worse,
AND the teacher clearly beats the MLP student (the hidden state matters). Otherwise: NO-GO / redesign (e.g. widen
hidden variation, remove the lookahead's implicit information, harder tracks).

## 6. After a GO

All 8 variants × 3–5 seeds on the nominal task; equal-budget lr/init sweep for GRU and CfC on nominal; freeze the
stress spec; degradation curves; equal-nominal-performance comparison; optional MPPI anchor (nominal model and
oracle friction); optional transfer test in Project Chrono; optional drifting task with the same car.
