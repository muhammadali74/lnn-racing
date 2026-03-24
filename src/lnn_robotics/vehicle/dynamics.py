"""Batched dynamic single-track (bicycle) model with Pacejka tires, on the GPU (PLAN_E2_racing.md §2).

Every tensor has a leading batch dimension (num_envs). Nothing here knows about tracks, rewards or
observations; see env.py.

Model (body frame, x forward, y left, yaw rate r counter-clockwise):
    states     X, Y, psi, vx, vy, r, delta (actual steer angle), acc (actual longitudinal accel command)
    inputs     delta_cmd (rad), acc_cmd (m/s^2), held constant over a control period
    tires      simplified Magic Formula  F_y = mu_i Fz_i sin(C atan(B a - E (B a - atan(B a))))
               per axle; friction circle: |F_x| <= 0.95 mu Fz, lateral capacity derated by sqrt(1-(Fx/muFz)^2)
    load       static split + longitudinal load transfer (uses the previous step's longitudinal accel)
    drive      rear-wheel drive; brakes split 60/40 front/rear; motor force falls off linearly with speed
    actuators  steering: first-order lag tau_s with rate limit;  motor: first-order lag tau_m
    low speed  below ~1.5 m/s the yaw rate / lateral velocity are blended toward the kinematic model
               (the dynamic model's slip angles are singular as vx -> 0)

Integration: explicit midpoint (RK2) with a FIXED number of substeps per control step, so a control period
of 10..200 ms costs the same compute for every env (substep length = period / n_sub; stable for
substeps up to ~12 ms at the stiffest randomized tire, checked in tests/test_vehicle.py).

Nominal parameters: a 1/10-scale F1TENTH-class car (mass, inertia, geometry as in the F1TENTH gym /
CommonRoad single-track parameter set; tire shape values are generic small-car Magic Formula values, not a
fit to a specific car, so all claims are about this simulated vehicle).
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch

G = 9.81


@dataclass
class VehicleNominal:
    mass: float = 3.74          # kg
    iz: float = 0.04712         # kg m^2
    lf: float = 0.15875         # m, CoG -> front axle
    lr: float = 0.17145         # m, CoG -> rear axle
    h_cg: float = 0.074         # m
    mu: float = 1.0             # road friction coefficient (scaled per env)
    tire_b: float = 7.0         # Magic Formula stiffness factor
    tire_c: float = 1.5         # shape factor
    tire_e: float = 0.3         # curvature factor
    steer_max: float = 0.4189   # rad
    steer_rate_max: float = 3.2  # rad/s
    tau_steer: float = 0.04     # s
    tau_motor: float = 0.06     # s
    acc_drive_max: float = 7.0  # m/s^2 at standstill
    v_max: float = 10.0         # m/s, motor force reaches zero here
    acc_brake_max: float = 8.0  # m/s^2
    c_roll: float = 0.015       # rolling resistance coefficient
    c_drag: float = 0.025       # N/(m/s)^2


class VehicleParams:
    """Per-env physical parameters as (N,) tensors. Field names follow VehicleNominal, plus
    ``mu_front_scale`` (front/rear grip balance: >1 more front grip = oversteer-prone, <1 understeer-prone)."""

    def __init__(self, n: int, device, nominal: VehicleNominal | None = None) -> None:
        nominal = nominal or VehicleNominal()
        self.n, self.device = n, device
        for f in fields(VehicleNominal):
            setattr(self, f.name, torch.full((n,), float(getattr(nominal, f.name)), device=device))
        self.mu_front_scale = torch.ones(n, device=device)

    @property
    def wheelbase(self) -> torch.Tensor:
        return self.lf + self.lr

    def names(self) -> list[str]:
        return [f.name for f in fields(VehicleNominal)] + ["mu_front_scale"]


@dataclass
class VehicleState:
    x: torch.Tensor
    y: torch.Tensor
    psi: torch.Tensor
    vx: torch.Tensor
    vy: torch.Tensor
    r: torch.Tensor
    delta: torch.Tensor
    acc: torch.Tensor
    ax_prev: torch.Tensor  # last longitudinal acceleration (for load transfer), m/s^2

    @staticmethod
    def zeros(n: int, device) -> "VehicleState":
        z = lambda: torch.zeros(n, device=device)  # noqa: E731
        return VehicleState(z(), z(), z(), z(), z(), z(), z(), z(), z())

    def as_tuple(self):
        return (self.x, self.y, self.psi, self.vx, self.vy, self.r, self.delta, self.acc)


def magic_formula(alpha: torch.Tensor, b: torch.Tensor, c: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """Normalized lateral force F_y / (mu F_z) for slip angle alpha (rad)."""
    ba = b * alpha
    return torch.sin(c * torch.atan(ba - e * (ba - torch.atan(ba))))


def forces(p: VehicleParams, vx, vy, r, delta, acc, ax_prev, mu):
    """Tire forces and body-frame accelerations. Returns dict with dvx, dvy, dr and diagnostics."""
    lf, lr, m = p.lf, p.lr, p.mass
    L = lf + lr
    vx_s = torch.clamp(vx, min=1.0)
    alpha_f = delta - torch.atan((vy + lf * r) / vx_s)
    alpha_r = -torch.atan((vy - lr * r) / vx_s)
    fz_f = torch.clamp(m * (G * lr - ax_prev * p.h_cg) / L, min=0.1 * m * G)
    fz_r = torch.clamp(m * (G * lf + ax_prev * p.h_cg) / L, min=0.1 * m * G)
    mu_f = mu * p.mu_front_scale
    mu_r = mu
    # longitudinal: drive on the rear axle, braking split 60/40; brakes fade out near standstill (no reverse)
    fx_total = m * acc
    brake_gate = torch.clamp(vx / 0.2, 0.0, 1.0)
    drive = fx_total >= 0
    fx_f = torch.where(drive, torch.zeros_like(fx_total), 0.6 * fx_total * brake_gate)
    fx_r = torch.where(drive, fx_total, 0.4 * fx_total * brake_gate)
    cap_f, cap_r = mu_f * fz_f, mu_r * fz_r
    fx_f = torch.clamp(fx_f, -0.95 * cap_f, 0.95 * cap_f)
    fx_r = torch.clamp(fx_r, -0.95 * cap_r, 0.95 * cap_r)
    der_f = torch.sqrt(torch.clamp(1.0 - (fx_f / cap_f) ** 2, min=1e-4))
    der_r = torch.sqrt(torch.clamp(1.0 - (fx_r / cap_r) ** 2, min=1e-4))
    fy_f = cap_f * der_f * magic_formula(alpha_f, p.tire_b, p.tire_c, p.tire_e)
    fy_r = cap_r * der_r * magic_formula(alpha_r, p.tire_b, p.tire_c, p.tire_e)
    f_res = (p.c_roll * m * G * torch.tanh(vx / 0.1)) + p.c_drag * vx * vx.abs()
    cd, sd = torch.cos(delta), torch.sin(delta)
    fxb = fx_r + fx_f * cd - fy_f * sd - f_res      # body-frame force sums
    fyb = fy_r + fy_f * cd + fx_f * sd
    dvx = fxb / m + vy * r
    dvy = fyb / m - vx * r
    dr = (lf * (fy_f * cd + fx_f * sd) - lr * fy_r) / p.iz
    return {"dvx": dvx, "dvy": dvy, "dr": dr, "ax_meas": fxb / m, "ay_meas": fyb / m,
            "alpha_f": alpha_f, "alpha_r": alpha_r, "fz_f": fz_f, "fz_r": fz_r}


def derivatives(p: VehicleParams, s: tuple, u_delta, u_acc, ax_prev, mu):
    x, y, psi, vx, vy, r, delta, acc = s
    f = forces(p, vx, vy, r, delta, acc, ax_prev, mu)
    cps, sps = torch.cos(psi), torch.sin(psi)
    ddelta = torch.clamp((u_delta - delta) / p.tau_steer, -p.steer_rate_max, p.steer_rate_max)
    dacc = (u_acc - acc) / p.tau_motor
    d = (vx * cps - vy * sps, vx * sps + vy * cps, r, f["dvx"], f["dvy"], f["dr"], ddelta, dacc)
    return d, f


def kinematic_blend(p: VehicleParams, vx, vy, r, delta):
    """Blend (vy, r) toward the kinematic bicycle at low speed."""
    w = torch.clamp((vx - 0.5) / 1.0, 0.0, 1.0)
    r_kin = vx * torch.tan(delta) / p.wheelbase
    vy_kin = r_kin * p.lr
    return w * vy + (1 - w) * vy_kin, w * r + (1 - w) * r_kin


def command_to_inputs(p: VehicleParams, action: torch.Tensor, vx: torch.Tensor):
    """Map a policy action in [-1, 1]^2 to (delta_cmd rad, acc_cmd m/s^2)."""
    a = torch.clamp(action, -1.0, 1.0)
    delta_cmd = a[:, 0] * p.steer_max
    drive_cap = p.acc_drive_max * torch.clamp(1.0 - vx / p.v_max, 0.0, 1.0)
    acc_cmd = torch.where(a[:, 1] >= 0, a[:, 1] * drive_cap, a[:, 1] * p.acc_brake_max)
    return delta_cmd, acc_cmd


def integrate(p: VehicleParams, st: VehicleState, u_delta, u_acc, period: torch.Tensor, mu: torch.Tensor,
              n_sub: int = 16) -> dict:
    """Advance every env by its own control period (N,) seconds with inputs held. Updates ``st`` in place.
    Returns diagnostics from the final substep (accelerations as an IMU would measure them, slip angles)."""
    h = (period / n_sub)
    u_delta = torch.clamp(u_delta, -p.steer_max, p.steer_max)
    s = st.as_tuple()
    ax_prev = st.ax_prev
    f = None
    for _ in range(n_sub):
        k1, f1 = derivatives(p, s, u_delta, u_acc, ax_prev, mu)
        mid = tuple(si + 0.5 * h * ki for si, ki in zip(s, k1))
        k2, f = derivatives(p, mid, u_delta, u_acc, f1["ax_meas"], mu)
        s = tuple(si + h * ki for si, ki in zip(s, k2))
        x, y, psi, vx, vy, r, delta, acc = s
        vx = torch.clamp(vx, min=0.0)
        vy, r = kinematic_blend(p, vx, vy, r, delta)
        delta = torch.clamp(delta, -p.steer_max, p.steer_max)
        s = (x, y, psi, vx, vy, r, delta, acc)
        ax_prev = f["ax_meas"]
    st.x, st.y, st.psi, st.vx, st.vy, st.r, st.delta, st.acc = s
    st.psi = torch.atan2(torch.sin(st.psi), torch.cos(st.psi))
    st.ax_prev = ax_prev
    return f
