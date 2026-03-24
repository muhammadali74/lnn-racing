"""Batched time-trial racing env for rsl_rl (PLAN_E2_racing.md §2-3).

RacingEnv implements rsl_rl's VecEnv directly (no Isaac Lab): N cars, each on its own random closed track,
each with its own hidden physics and its own control period every step.

Observation groups
    policy      what a real car measures (the student sees only this + timing): wheel speed, yaw rate, IMU
                accelerations, measured steering angle, previous action, lateral offset / heading error to the
                centerline (localization), track half-width, 12 centerline points ahead in the body frame.
                NOT lateral velocity, slip angles, friction or any physical parameter.
    privileged  teacher / critic only: lateral velocity, slip angles, current friction at the car and ahead,
                all randomized physical parameters, actuator delay.
    timing      (N, 1) period of the step just taken / nominal period (same convention as E1's Δt group).

Hidden variation (randomized per episode unless noted; ranges in RacingEnvCfg):
    road friction, a low-grip patch on part of the track (friction changes mid-lap), tire wear over the
    episode, tire stiffness / shape, mass, yaw inertia, front/rear grip balance, steering and motor lag,
    action latency (whole steps), control period (per env AND per step, log-uniform).

Reward = metres of progress along the centerline per step (so reward per second = speed along the track),
minus a small action-change penalty; leaving the track or getting stuck ends the episode with a penalty.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
from tensordict import TensorDict

from rsl_rl.env import VecEnv

from lnn_robotics.vehicle.dynamics import VehicleNominal, VehicleParams, VehicleState, command_to_inputs, integrate
from lnn_robotics.vehicle.tracks import DS, TrackBank, wrap


@dataclass
class RacingEnvCfg:
    num_envs: int = 4096
    device: str = "cuda:0"
    seed: int = 0
    n_tracks: int = 1024
    track_seed: int = 0              # held-out evaluation tracks use a different seed (see eval script)
    episode_s: float = 30.0
    n_sub: int = 16
    # control period, seconds: log-uniform per env per step in [lo, hi]; ``period_fixed`` overrides
    period_range: tuple = (0.01, 0.10)
    period_fixed: float | None = None
    nominal_period: float = 0.02
    # hidden physics (multiplicative ranges are relative to VehicleNominal)
    mu_range: tuple = (0.35, 1.05)
    patch_prob: float = 0.5
    patch_factor_range: tuple = (0.5, 0.85)
    patch_len_range: tuple = (3.0, 10.0)   # m
    wear_rate_range: tuple = (0.0, 0.01)   # fraction of grip lost per second
    tire_b_scale: tuple = (0.75, 1.25)
    tire_c_range: tuple = (1.3, 1.7)
    mass_scale: tuple = (0.85, 1.25)
    iz_scale: tuple = (0.8, 1.3)
    mu_front_scale_range: tuple = (0.9, 1.1)
    tau_steer_range: tuple = (0.02, 0.08)
    tau_motor_range: tuple = (0.03, 0.12)
    delay_range: tuple = (0, 1)            # whole control steps, inclusive
    # sensing
    noise_scale: float = 1.0
    lookahead_m: tuple = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)
    # reward / termination
    action_rate_coef: float = 0.01
    offtrack_penalty: float = 5.0
    # soft boundary margin: penalty per second  margin_coef * max(0, |e_lat|/half_width - margin_start)^2 / (1-margin_start)^2
    margin_coef: float = 0.0
    margin_start: float = 0.7
    stuck_speed: float = 0.3
    stuck_s: float = 2.0
    nominal: VehicleNominal = field(default_factory=VehicleNominal)

    def to_dict(self) -> dict:
        return asdict(self)


NOISE = {"vx": 0.05, "r": 0.02, "acc": 0.2, "delta": 0.005, "lat": 0.02, "head": 0.01}


class RacingEnv(VecEnv):
    def __init__(self, cfg: RacingEnvCfg) -> None:
        self.cfg = cfg
        self.num_envs = n = cfg.num_envs
        self.device = dev = torch.device(cfg.device)
        self.num_actions = 2
        torch.manual_seed(cfg.seed)
        self.bank = TrackBank(cfg.n_tracks, cfg.track_seed, dev)
        self.p = VehicleParams(n, dev, cfg.nominal)
        self.st = VehicleState.zeros(n, dev)
        self.look = torch.tensor(cfg.lookahead_m, device=dev)
        z = lambda dtype=torch.float32: torch.zeros(n, device=dev, dtype=dtype)  # noqa: E731
        self.track, self.idx = z(torch.long), z(torch.long)
        self.s_frac, self.e_lat, self.e_head = z(), z(), z()
        self.elapsed, self.stuck_t, self.progress = z(), z(), z()
        self.mu_base, self.wear = z(), z()
        self.patch_s0, self.patch_len, self.patch_factor = z(), z(), torch.ones(n, device=dev)
        self.delay = z(torch.long)
        self.max_delay = 3  # buffer size; stress tests may ask for up to 3 steps
        self.act_hist = torch.zeros(self.max_delay + 1, n, 2, device=dev)
        self.prev_action = torch.zeros(n, 2, device=dev)
        self.period = torch.full((n,), cfg.nominal_period, device=dev)
        self.ax_meas, self.ay_meas = z(), z()
        self.alpha_f, self.alpha_r = z(), z()
        self.episode_length_buf = z(torch.long)
        self.max_episode_length = int(math.ceil(cfg.episode_s / cfg.nominal_period))
        self.ep_stats = {"laps": z(), "offtrack": z(), "speed_sum": z(), "time": z()}
        self.reset_all()
        # desynchronize episode ends (wear clock is per-episode elapsed time, so this also spreads wear)
        self.elapsed = torch.rand(n, device=dev) * cfg.episode_s * 0.9

    # -------------------------------------------------------------------------------------------- resets
    def _u(self, rng, k):
        lo, hi = rng
        return lo + (hi - lo) * torch.rand(k, device=self.device)

    def _reset(self, ids: torch.Tensor) -> None:
        k = len(ids)
        if k == 0:
            return
        c, nom, p = self.cfg, self.cfg.nominal, self.p
        self.track[ids] = torch.randint(0, self.bank.n_tracks, (k,), device=self.device)
        tr = self.track[ids]
        self.idx[ids] = (torch.rand(k, device=self.device) * self.bank.n_pts[tr]).long()
        x, y, h, _ = self.bank.point(tr, self.idx[ids])
        hw = self.bank.half_width[tr]
        off = self._u((-0.3, 0.3), k) * hw
        self.st.x[ids] = x - off * torch.sin(h)
        self.st.y[ids] = y + off * torch.cos(h)
        self.st.psi[ids] = wrap(h + self._u((-0.1, 0.1), k))
        self.st.vx[ids] = self._u((0.5, 3.0), k)
        for t in (self.st.vy, self.st.r, self.st.delta, self.st.acc, self.st.ax_prev, self.ax_meas, self.ay_meas,
                  self.alpha_f, self.alpha_r, self.elapsed, self.stuck_t, self.progress, self.s_frac):
            t[ids] = 0.0
        self.prev_action[ids] = 0.0
        self.act_hist[:, ids] = 0.0
        self.episode_length_buf[ids] = 0
        # hidden physics
        self.mu_base[ids] = self._u(c.mu_range, k)
        self.wear[ids] = self._u(c.wear_rate_range, k)
        has_patch = torch.rand(k, device=self.device) < c.patch_prob
        self.patch_s0[ids] = torch.rand(k, device=self.device) * self.bank.length[tr]
        self.patch_len[ids] = self._u(c.patch_len_range, k)
        self.patch_factor[ids] = torch.where(has_patch, self._u(c.patch_factor_range, k), torch.ones(k, device=self.device))
        p.tire_b[ids] = nom.tire_b * self._u(c.tire_b_scale, k)
        p.tire_c[ids] = self._u(c.tire_c_range, k)
        p.mass[ids] = nom.mass * self._u(c.mass_scale, k)
        p.iz[ids] = nom.iz * self._u(c.iz_scale, k)
        p.mu_front_scale[ids] = self._u(c.mu_front_scale_range, k)
        p.tau_steer[ids] = self._u(c.tau_steer_range, k)
        p.tau_motor[ids] = self._u(c.tau_motor_range, k)
        self.delay[ids] = torch.randint(int(c.delay_range[0]), int(c.delay_range[1]) + 1, (k,), device=self.device)
        self._project(ids_only=ids)

    def reset_all(self) -> TensorDict:
        self._reset(torch.arange(self.num_envs, device=self.device))
        for v in self.ep_stats.values():
            v.zero_()
        return self.get_observations()

    # ------------------------------------------------------------------------------------------- physics
    def friction_at(self, s: torch.Tensor) -> torch.Tensor:
        """Current friction for each env at arclength s (N,) or (N, K)."""
        L = self.bank.length[self.track]
        extra = s.dim() - 1
        sh = lambda t: t.view(-1, *([1] * extra))  # noqa: E731
        in_patch = torch.remainder(s - sh(self.patch_s0), sh(L)) < sh(self.patch_len)
        worn = sh(self.mu_base * torch.clamp(1.0 - self.wear * self.elapsed, min=0.3))
        return torch.where(in_patch, worn * sh(self.patch_factor), worn)

    def _project(self, ids_only: torch.Tensor | None = None) -> torch.Tensor:
        """Update idx / e_lat / e_head; return progress (m) since the last projection (all envs)."""
        old_s = self.idx.float() * DS + self.s_frac
        idx, e_lat, ph, s_frac = self.bank.project(self.track, self.idx, self.st.x, self.st.y)
        if ids_only is not None:
            m = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            m[ids_only] = True
            idx = torch.where(m, idx, self.idx)
            e_lat = torch.where(m, e_lat, self.e_lat)
            s_frac = torch.where(m, s_frac, self.s_frac)
            ph = torch.where(m, ph, self.st.psi - self.e_head)
        self.idx, self.e_lat, self.s_frac = idx, e_lat, s_frac
        self.e_head = wrap(self.st.psi - ph)
        L = self.bank.length[self.track]
        ds = self.idx.float() * DS + self.s_frac - old_s
        return torch.remainder(ds + L / 2, L) - L / 2

    def _sample_period(self) -> torch.Tensor:
        c = self.cfg
        if c.period_fixed is not None:
            return torch.full((self.num_envs,), float(c.period_fixed), device=self.device)
        lo, hi = math.log(c.period_range[0]), math.log(c.period_range[1])
        return torch.exp(lo + (hi - lo) * torch.rand(self.num_envs, device=self.device))

    def step(self, actions: torch.Tensor):
        c = self.cfg
        a = torch.clamp(actions.to(self.device), -1.0, 1.0)
        rate_pen = c.action_rate_coef * ((a - self.prev_action) ** 2).sum(1)
        self.prev_action = a
        self.act_hist = torch.roll(self.act_hist, 1, dims=0)
        self.act_hist[0] = a
        applied = self.act_hist[self.delay, torch.arange(self.num_envs, device=self.device)]
        self.period = self._sample_period()
        mu = self.friction_at(self.idx.float() * DS + self.s_frac)
        u_d, u_a = command_to_inputs(self.p, applied, self.st.vx)
        diag = integrate(self.p, self.st, u_d, u_a, self.period, mu, n_sub=c.n_sub)
        self.ax_meas, self.ay_meas = diag["ax_meas"], diag["ay_meas"]
        self.alpha_f, self.alpha_r = diag["alpha_f"], diag["alpha_r"]
        prog = self._project()
        self.elapsed += self.period
        self.progress += prog
        self.episode_length_buf += 1
        self.stuck_t = torch.where(self.st.vx < c.stuck_speed, self.stuck_t + self.period, torch.zeros_like(self.stuck_t))
        offtrack = self.e_lat.abs() > self.bank.half_width[self.track]
        stuck = self.stuck_t > c.stuck_s
        terminated = offtrack | stuck
        truncated = (self.elapsed >= c.episode_s) & ~terminated
        rew = prog - rate_pen - c.offtrack_penalty * terminated.float()
        if c.margin_coef > 0:
            over = torch.clamp(self.e_lat.abs() / self.bank.half_width[self.track] - c.margin_start, min=0.0)
            rew = rew - c.margin_coef * (over / (1.0 - c.margin_start)) ** 2 * self.period
        # episode bookkeeping
        L = self.bank.length[self.track]
        self.ep_stats["speed_sum"] += prog
        self.ep_stats["time"] += self.period
        done = terminated | truncated
        log = {}
        if done.any():
            d = done.nonzero().squeeze(1)
            log = {"/racing/laps": (self.progress[d] / L[d]).mean(),
                   "/racing/offtrack_or_stuck": terminated[d].float().mean(),
                   "/racing/mean_speed": (self.progress[d] / self.elapsed[d].clamp(min=1e-3)).mean()}
            self._reset(d)
        log["/racing/period_ms"] = self.period.mean() * 1000
        extras = {"time_outs": truncated, "log": log,
                  "terminated": terminated, "truncated": truncated}
        return self.get_observations(), rew, done.long(), extras

    # ---------------------------------------------------------------------------------------- observations
    def _noise(self, key: str, shape) -> torch.Tensor:
        return NOISE[key] * self.cfg.noise_scale * torch.randn(shape, device=self.device)

    def get_observations(self) -> TensorDict:
        n, st, p = self.num_envs, self.st, self.p
        hw = self.bank.half_width[self.track]
        look = self.bank.lookahead_body(self.track, self.idx, st.x, st.y, st.psi, self.look)  # (N, K, 2)
        policy = torch.cat([
            (st.vx + self._noise("vx", n))[:, None] / 5.0,
            (st.r + self._noise("r", n))[:, None] / 3.0,
            (self.ax_meas + self._noise("acc", n))[:, None] / 5.0,
            (self.ay_meas + self._noise("acc", n))[:, None] / 5.0,
            (st.delta + self._noise("delta", n))[:, None] / p.steer_max[:, None],
            self.prev_action,
            ((self.e_lat + self._noise("lat", n)) / hw)[:, None],
            (self.e_head + self._noise("head", n))[:, None],
            hw[:, None],
            look.reshape(n, -1) / 3.0,
        ], dim=1)
        s_now = self.idx.float() * DS + self.s_frac
        mu_ahead = self.friction_at(s_now[:, None] + torch.tensor([0.0, 1.0, 2.0, 4.0], device=self.device)[None])
        nom = self.cfg.nominal
        privileged = torch.cat([
            st.vy[:, None], st.vx[:, None] / 5.0, st.r[:, None] / 3.0,
            self.alpha_f[:, None] * 5.0, self.alpha_r[:, None] * 5.0,
            mu_ahead,
            torch.stack([p.tire_b / nom.tire_b, p.tire_c, p.mass / nom.mass, p.iz / nom.iz, p.mu_front_scale,
                         p.tau_steer * 20.0, p.tau_motor * 10.0, self.delay.float()], dim=1),
        ], dim=1)
        timing = (self.period / self.cfg.nominal_period)[:, None]
        return TensorDict({"policy": policy, "privileged": privileged, "timing": timing}, batch_size=[n],
                          device=self.device)
