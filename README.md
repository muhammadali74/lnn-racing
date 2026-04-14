# Memory at the friction limit: MLP vs GRU in a learned racing controller

A 1/10-scale race car must drive fast on unseen tracks while friction, a wet patch, tire wear, mass and actuator lag are randomized and **hidden** from the policy. Does a memory module (GRU) help it infer the hidden physics? Our own GPU vehicle simulator (Pacejka tires, ~15 ms per step for 16k cars), PyTorch + rsl-rl, seed 0.

![RL students vs teacher](results/videos/racing_compare_rl.gif)

*RL mode: students trained by PPO (privileged critic), with the teacher for reference. Held-out track.*

## Results (4096 cars, 30 s each, held-out tracks)

| Model | Episodes without crash | Low grip | High grip | Speed (m/s) |
|---|---|---|---|---|
| Teacher (sees hidden physics) | 0.97 | 0.96 | 0.98 | 5.6 |
| RL student, MLP | **0.92** | **0.94** | **0.92** | 5.4 |
| RL student, 10-frame window MLP | 0.92 | 0.92 | 0.92 | 5.4 |
| RL student, GRU | 0.84 | 0.88 | 0.81 | 5.4 |
| Distilled student, MLP | 0.22 | 0.33 | 0.22 | 5.0 |
| Distilled student, GRU | 0.43 | 0.57 | 0.37 | 5.2 |

**Memory did not help.**
- With RL, the memoryless MLP is best. It adapts its speed to the hidden friction just like the teacher, reading grip from the current sensor frame.
- With imitation, memory helps (GRU 0.43 vs MLP 0.22), but those students drive poorly.
- The teacher's real edge is anticipating the wet patch. No student learned to remember where the patch was on the previous lap.

![Friction adaptation](results/figures/e2_friction_adaptation.png)
![Patch speed profile](results/figures/e2_patch_speed_profile.png)

## Videos

- RL students: [compare](results/videos/racing_gate_rl_s0/racing_compare.mp4) · [teacher](results/videos/racing_gate_rl_s0/racing_teacher.mp4) · [MLP](results/videos/racing_gate_rl_s0/racing_mlp.mp4) · [window MLP](results/videos/racing_gate_rl_s0/racing_mlp_hist.mp4) · [GRU](results/videos/racing_gate_rl_s0/racing_gru.mp4)
- Distilled students: [compare](results/videos/racing_gate_distill_s0/racing_compare.mp4) · [MLP](results/videos/racing_gate_distill_s0/racing_mlp.mp4) · [window MLP](results/videos/racing_gate_distill_s0/racing_mlp_hist.mp4) · [GRU](results/videos/racing_gate_distill_s0/racing_gru.mp4)

![Distilled students](results/videos/racing_compare_distill.gif)

*Distillation mode: students trained to imitate the teacher (DAgger). Same held-out track.*

Full write-up: [reports/Friction limit racing writeup.md](reports/Friction%20limit%20racing%20writeup.md)

## Run

```bash
pytest -q tests/test_vehicle.py                                   # physics sanity tests
python scripts/train_racing.py teacher --iters 1500               # privileged teacher (PPO)
python scripts/train_racing.py rl --variant gru --iters 1500      # student by RL
python scripts/train_racing.py student --variant gru --teacher <teacher>/model_1499.pt   # student by distillation
python scripts/eval_racing.py --run <run_dir>                     # held-out tracks
python scripts/render_racing.py --runs teacher=<dir> gru=<dir>    # videos
```

## Layout

- `src/lnn_robotics/vehicle/`: dynamics, tracks, batched env
- `src/lnn_robotics/models/`: memory cores
- `scripts/`: train / eval / analyze / render / figures
- `results/`: figures, videos, raw eval JSONs
