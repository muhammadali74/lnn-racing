# E2: Friction-limit racing, what we ran and what it tells us

*Write-up of the first E2 racing experiments, 2026-03-20. Our own GPU vehicle simulator, one RTX 5090, one seed per run. No CfC has been trained on this task yet: these are the go/no-go "gate" runs (memoryless MLP vs 10-frame-window MLP vs GRU) that decide whether a CfC study makes sense. Figures are in `results/figures/e2_*.png`, videos in `results/videos/racing_gate_*`, raw results in `logs/rsl_rl/racing_*`.*

## Summary

We built a 1/10-scale race car simulator with Pacejka tires on the GPU. Road friction, a slippery patch, tire wear, tire shape, mass, inertia, grip balance, actuator lags, latency and the control period (10–100 ms) are all randomized and **hidden from the driving policy**. A "teacher" policy that sees all of this was trained first. Students that see only normal car sensors were then trained in two ways: by imitating the teacher (distillation with DAgger) and directly with reinforcement learning (PPO with a privileged critic).

- **The teacher drives well on unseen tracks:** 96.9% of 30 s episodes without a crash, 5.6 m/s average, slowing to 4.5 m/s on low grip and speeding to 6.6 m/s on high grip.
- **RL students drive almost as well without seeing the hidden physics:** MLP 91.8%, window MLP 91.9%, GRU 84.2%. The memoryless MLP is best, as in E1. It also adapts its speed to the hidden friction almost exactly like the teacher. It reads grip from the current sensor frame (lateral acceleration and yaw rate against steering), not from memory.
- **Imitation students drive poorly:** 20–43%. They copy the teacher's racing line but cannot hold it without the teacher's information. Under imitation, though, **memory helps a lot**: GRU 43.0% and window MLP 41.2% vs MLP 22.3%, with the edge-margin teacher.
- **The gap a memory could close at best is small.** Teacher minus RL MLP is about 5 points, and most of it comes from the teacher seeing the wet patch before reaching it (anticipation), which memory cannot provide on a first encounter. On later laps the patch is in the same place, so a memory could in principle learn to anticipate it. **No student learned to do this.**

**Gate verdict: not passed.** With RL, the GRU is worst. With imitation, the GRU is best but only 2–6 points ahead of the window MLP, and the whole regime performs poorly.

## 1. Why this task

The original E2 plan put a CfC into an urban self-driving stack. Adaptive MPC already solves urban path tracking well, so we moved to driving at the friction limit. That is where learned controllers have shown wins over MPC (GT Sophy, drone racing, small-car drifting), and where the car must cope with **hidden** state (friction, tire condition, actuator lag). No liquid network has been used in racing, drifting or RL vehicle control, and no paper compares memory architectures there (`reports/E3 novelty and E2 racing pivot.md`).

The design followed the E1 lessons: the student never sees lateral velocity, slip angles, friction or any physical parameter; the control period spans 10× (10–100 ms); an MLP-vs-GRU gate comes before any CfC run; and imitation is tried alongside RL.

## 2. Simulator

Code: `src/lnn_robotics/vehicle/` (`dynamics.py`, `tracks.py`, `env.py`). Tests: `tests/test_vehicle.py`, all 7 passing.

**Car physics.**
- Dynamic single-track (bicycle) model with simplified Magic Formula tires per axle.
- Friction circle: braking or accelerating reduces the available cornering grip.
- Longitudinal load transfer.
- Rear-wheel drive, 60/40 brakes, motor force falling off with speed.
- First-order steering lag with a rate limit, and first-order motor lag.
- Kinematic blend below about 1.5 m/s.
- RK2 integration with 16 substeps per control step, so a 10 ms and a 200 ms step cost the same.

The nominal car is F1TENTH-class (3.74 kg, 0.33 m wheelbase). The tire shape values are generic, so the results describe this simulated car, not a specific real one.

The tests check:
- steady cornering against linear bicycle theory at three grip balances (within 3%);
- lateral acceleration capped at about μg (0.80–1.03 μg);
- braking without reversing;
- the same trajectory from 20 × 10 ms steps as from 1 × 200 ms step (within 2 cm);
- stability at the parameter extremes.

**Speed.** About 15 ms per control step for 4,000–16,000 cars. The cost is GPU kernel launch overhead, so batch size is nearly free.

**Tracks.**
- Random smooth closed loops, 26–62 m long, 1.4–2.2 m wide, minimum radius 1.2 m, clockwise or counter-clockwise.
- Training uses a bank of 1024 (seed 0); evaluation uses 256 different tracks (seed 1000). None are identical to a training track.

![Tracks](../results/figures/e2_tracks.png)

**Hidden variation** (drawn per episode; the control period per car and per step):

| Factor | Range |
|---|---|
| Road friction | 0.35–1.05 |
| Slippery patch (50% of episodes) | friction × 0.5–0.85 over 3–10 m at a random place, **same place every lap** |
| Tire wear | 0–1% grip lost per second |
| Tire stiffness B / shape C | × 0.75–1.25 / 1.3–1.7 |
| Mass / yaw inertia | × 0.85–1.25 / × 0.8–1.3 |
| Front/rear grip balance | 0.9–1.1 |
| Steering lag / motor lag | 20–80 ms / 30–120 ms |
| Action latency | 0–1 control step |
| Control period | 10–100 ms, log-uniform, per car and per step |

**What the student sees** (34 numbers + Δt): wheel speed, yaw rate, IMU longitudinal and lateral acceleration, measured steering angle, previous action, lateral offset and heading error to the centre line, track half-width, and 12 centre-line points 0.5–6 m ahead in the car frame. Sensor noise is applied to all of them.

**What only the teacher sees:** lateral velocity, front and rear slip angles, the friction at the car and 1/2/4 m ahead, all physical parameters, and the latency.

**Reward:** metres of progress along the centre line per step (reward per second = speed along the track), a small penalty on action changes, and −5 for leaving the track or getting stuck (which also ends the episode). Episodes last 30 s.

**Premise check, before any learning.** A scripted pure-pursuit driver with a curvature-based speed limit failed in 17.7% of episodes when given the true friction. Assuming friction 1.0, it failed in 57.1%. Assuming the worst case (0.35), it failed in only 6.4% but drove slowly. Knowing the friction clearly matters to *this* controller. As section 5 shows, a learned policy can get most of that knowledge from its current sensors.

## 3. Training

| | Teacher | Distilled students | RL students |
|---|---|---|---|
| Algorithm | PPO | rsl-rl `Distillation`: the student drives, regresses the teacher's action at every visited state (DAgger) | PPO, critic sees privileged info (asymmetric actor-critic) |
| Actor input | student obs + privileged + Δt | student obs + Δt | student obs + Δt |
| Network | MLP 512-256-128 | memory core + MLP head 256-128 | same as distilled |
| Budget | 1500 it × 8192 cars × 32 steps | 1000 it | 1500 it |

The memory cores are parameter-matched to the GRU-128 at 35 inputs (62,976 parameters, ±1%): MLP (384, 128), window MLP (10 frames, 184 units), GRU 128. CfC (91 units) and the other variants are configured but not yet run.

Two teachers were trained. The second adds a soft penalty for driving within 30% of the track edge (the "edge-margin teacher"), to give students a line they can follow. On unseen tracks it scores 96.8% / 96.3% / 97.2% (training conditions / low grip / high grip), against 96.9% / 96.2% / 97.7% for the first.

## 4. Results

### 4.1 Gate results on unseen tracks

![Gate completion](../results/figures/e2_gate_completion.png)

Completion = share of 4096 cars that finish the 30 s episode without crashing.

| Model | Training cond. | Low grip | High grip | Fixed 20 ms | Fixed 80 ms | Laps | Speed (m/s) |
|---|---|---|---|---|---|---|---|
| Teacher | 0.969 | 0.962 | 0.977 | 0.962 | 0.630 | 3.85 | 5.61 |
| **RL** MLP | **0.918** | **0.935** | **0.923** | **0.949** | **0.742** | 3.60 | 5.39 |
| RL window MLP | 0.919 | 0.921 | 0.921 | 0.861 | 0.648 | 3.59 | 5.37 |
| RL GRU | 0.842 | 0.878 | 0.807 | 0.828 | 0.594 | 3.41 | 5.35 |
| Distilled MLP | 0.204 | 0.286 | 0.176 | 0.232 | 0.145 | 1.51 | 4.98 |
| Distilled window MLP | 0.218 | 0.308 | 0.155 | 0.128 | 0.162 | 1.53 | 5.03 |
| Distilled GRU | 0.204 | 0.295 | 0.151 | 0.105 | 0.174 | 1.54 | 5.08 |
| Distilled (edge-margin) MLP | 0.223 | 0.334 | 0.220 | 0.232 | 0.171 | 1.52 | 4.98 |
| Distilled (edge-margin) window MLP | 0.412 | 0.545 | 0.311 | 0.265 | 0.331 | 2.16 | 5.13 |
| Distilled (edge-margin) GRU | **0.430** | **0.572** | **0.370** | 0.228 | 0.331 | 2.27 | 5.20 |

**Not overfitting:** each policy scores within 0.5 points on training tracks and on unseen tracks. For example, the teacher gets 97.3% vs 96.9% and the RL MLP 92.3% vs 91.8%. Physics is redrawn every episode, so there is little to memorize.

### 4.2 Training curves

![Training crash rate](../results/figures/e2_training_crash_rate.png)

RL students reach a 7–15% crash rate within about 300 iterations and stay there; the GRU plateaus highest. Distilled students improve only slowly, from about 100% to 85–90% crashes in 1000 iterations, even though their imitation loss falls steadily.

### 4.3 What the driving looks like

RL students and teacher on two unseen tracks (left: grip 0.5 with a wet patch and wear; right: grip 1.0). Lines are the last 4 s of each car's path:

![Video still, RL](../results/figures/e2_video_still_rl.png)

Distilled students (first teacher), a few seconds in:

![Video still, distilled](../results/figures/e2_video_still_distill.png)

Videos (identical track, physics, noise and timing for every policy until it crashes):
- `results/videos/racing_gate_rl_s0/`: `racing_compare.mp4` (all four overlaid), plus `racing_teacher.mp4`, `racing_mlp.mp4`, `racing_mlp_hist.mp4` and `racing_gru.mp4` with speed-coloured trails.
- `results/videos/racing_gate_distill_s0/`: the same for the distilled students.

In these two scenarios, all RL students and the teacher lap without crashing. The distilled students follow the teacher's line, which cuts the inside of corners within centimetres of the edge, and clip the inner boundary within 2–6 s, also on the high-grip track.

## 5. Analysis: why memory does not help here

### 5.1 The ceiling is small

![Ceiling](../results/figures/e2_ceiling.png)

The teacher knows every hidden quantity exactly. The gap between the teacher and a student is therefore an upper bound on what any memory could recover. For the RL MLP it is 3–5 points. The GRU starts further behind (8–17 points), and that is not explained by the hidden physics: the MLP shows it can be closed without memory.

### 5.2 Friction is inferred from the current frame

![Friction adaptation](../results/figures/e2_friction_adaptation.png)

Binned by the episode's hidden friction (8192 cars per policy), the MLP's mean speed rises from 4.0 m/s at μ ≈ 0.4 to 6.5 m/s at μ ≈ 1.0. That tracks the teacher (4.2 → 6.8 m/s) and is indistinguishable from the GRU and window MLP. Its completion is flat across friction (0.91–0.93). **A memoryless policy adapts its speed to a friction it is never told.** The likely mechanism: the lateral acceleration and yaw rate the car achieves for a given steering angle reveal how close the tires are to their limit, within one control step. As in E1, "hidden" did not mean "needs memory".

The GRU's completion falls as friction rises (0.88 → 0.79). It loses most where grip is plentiful and speeds are high, a control-precision problem, not a friction-inference one.

### 5.3 The patch: the teacher anticipates, the students react, nobody remembers

![Patch speed profile](../results/figures/e2_patch_speed_profile.png)

Speed around the wet patch, relative to the same policy's speed on tracks without a patch:
- The **teacher** slows 1–3 m *before* the patch, because it sees friction ahead.
- **MLP and GRU** keep full speed until they are on the patch, then brake hard (down to about 70% of their normal speed vs the teacher's 76%).
- On **later laps** (right panel) the patch is at the same place, yet neither the MLP nor the GRU slows down earlier. The GRU did not learn to remember where it slid one lap ago (about 10 s and 250+ control steps earlier, far beyond its 32-step training window).

Per-car breakdown (8192 cars):

| Policy | Completion, no patch | Completion, with patch | Patch penalty |
|---|---|---|---|
| Teacher | 0.982 | 0.948 | −3.4 |
| RL MLP | 0.956 | 0.880 | −7.6 |
| RL window MLP | 0.956 | 0.873 | −8.3 |
| RL GRU | 0.911 | 0.769 | −14.2 |
| Distilled (edge-margin) GRU | 0.486 | 0.361 | −12.5 |

Without a patch, the MLP is within 2.6 points of the teacher. **Most of the remaining teacher advantage is the patch, which the teacher handles by foresight.** The one part of that advantage memory *could* capture, remembering the patch location from the previous lap, needs memory over about 10 s. Our training setup cannot teach that, and no student learned it.

### 5.4 Why imitation failed, and why memory helped there

The distilled students' imitation loss falls, but they crash early. The teacher's actions rely on information the student does not have: exact lateral velocity, slip, friction ahead. Its line also uses the track almost to the edge. A student copying the average teacher action in a given sensor state has no safety margin, so small errors compound until it leaves the track. The edge-margin teacher helped the memory students (from about 20% to about 42%) but not the MLP (20% to 22%).

Under imitation, memory helps (+19–21 points over the MLP). The student must guess an action that depends on hidden state from what it can see, and a history of observations narrows that guess. With RL the student is not asked to copy anyone: it learns a behaviour that suits its own information (more conservative, reactive driving), so memory is not needed. This matches the literature, where liquid-network and memory advantages appear mainly in imitation-trained policies. But imitation students that crash 57–78% of the time are not a credible basis for a comparison.

## 6. Caveats

- **One seed** per run, and only 1000–1500 iterations. The RL GRU's deficit may partly be slower learning (as in E1), and no GRU-specific tuning was done.
- **The tracks are mild:** smooth loops with a 1.2 m minimum radius, no chicanes or hairpins. A harder track generator could raise the value of planning and state estimation.
- **Simplified physics:** planar single-track model, generic tire values, friction-circle approximation, no suspension or tire temperature. Claims are about this simulated car.
- The student observes 12 centre-line points ahead plus lateral and heading error, i.e. it is assumed to be localized. That is realistic for racing, but it means the track ahead is never hidden.
- **No CfC run yet**, deliberately: the gate came first.

## 7. What we understand now

1. In this racing task, as in Go2, the hidden physics shows up in the current sensor frame quickly enough for a feedforward policy to react. Measured directly: the teacher-vs-MLP ceiling is about 5 points, and the MLP's speed-vs-friction curve matches the teacher's.
2. The only information here that is genuinely in the past is **where the patch was on the previous lap.** It requires memory over about 10 s, which our recurrent training (32-step windows) cannot learn.
3. Memory helps under imitation, where the student must guess a better-informed teacher's actions. But imitation students drive too badly to be the main comparison.
4. Before building another task, measure its ceiling: MLP on current observations vs MLP given the true hidden state. That number would have predicted both E1 and E2.

Open questions:
- Would a task where the hidden state does **not** show up immediately (e.g. friction that only matters in rare, high-speed corners; occluded track ahead; GPS or vision dropouts lasting seconds) give a large ceiling?
- Can a GRU or CfC learn lap-scale memory (about 10 s) with longer training windows, and does the CfC's continuous-time state help there?
- Would RL fine-tuning of the distilled students keep their memory advantage while fixing the precision problem?
