"""Physics sanity tests for the batched single-track model (src/lnn_robotics/vehicle/dynamics.py).

    pytest -q tests/test_vehicle.py
"""

import math

import pytest
import torch

from lnn_robotics.vehicle.dynamics import G, VehicleParams, VehicleState, integrate

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _params(n, **over):
    p = VehicleParams(n, DEV)
    p.c_roll.zero_()
    p.c_drag.zero_()
    for k, v in over.items():
        getattr(p, k).fill_(v) if not torch.is_tensor(v) else setattr(p, k, v.to(DEV))
    return p


def _state(n, v):
    st = VehicleState.zeros(n, DEV)
    st.vx.fill_(v)
    return st


def _run(p, st, delta, acc, seconds, period=0.02, mu=None):
    n = st.x.shape[0]
    mu = mu if mu is not None else p.mu
    per = torch.full((n,), period, device=DEV)
    d = torch.as_tensor(delta, device=DEV).expand(n).float()
    a = torch.as_tensor(acc, device=DEV).expand(n).float()
    f = None
    for _ in range(int(round(seconds / period))):
        f = integrate(p, st, d, a, per, mu)
    return f


@pytest.mark.parametrize("front", [0.85, 1.0, 1.15])
def test_linear_steady_state_yaw_rate(front):
    """Small steering at constant speed: yaw rate matches linear bicycle theory r = v d / (L + K v^2)."""
    v, delta = 3.0, 0.01
    p = _params(1, mu_front_scale=front)
    st = _state(1, v)
    st.delta.fill_(delta)
    _run(p, st, delta, 0.0, 4.0)
    m, lf, lr, mu = 3.74, 0.15875, 0.17145, 1.0
    L = lf + lr
    bc = 7.0 * 1.5
    cf = front * mu * m * G * lr / L * bc
    cr = mu * m * G * lf / L * bc
    k = m / L * (lr / cf - lf / cr)
    vnow = float(st.vx)
    r_th = vnow * delta / (L + k * vnow**2)
    assert float(st.r) == pytest.approx(r_th, rel=0.03)


def test_lateral_accel_bounded_by_friction():
    """Ramp steering at speed: measured lateral accel peaks near mu*g and never exceeds it noticeably."""
    for mu in (0.4, 1.0):
        p = _params(1, mu=mu)
        st = _state(1, 4.0)
        per = torch.full((1,), 0.01, device=DEV)
        peak = 0.0
        for i in range(150):
            d = torch.full((1,), min(0.4, 0.004 * i), device=DEV)
            f = integrate(p, st, d, torch.zeros(1, device=DEV), per, p.mu)
            peak = max(peak, abs(float(f["ay_meas"])))
        assert peak <= 1.03 * mu * G
        assert peak >= 0.80 * mu * G


def test_braking_stops_without_reversing():
    p = _params(1)
    st = _state(1, 5.0)
    per = torch.full((1,), 0.02, device=DEV)
    for _ in range(200):
        integrate(p, st, torch.zeros(1, device=DEV), torch.full((1,), -8.0, device=DEV), per, p.mu)
        assert float(st.vx) >= 0.0
    assert float(st.vx) < 0.05


def test_control_period_invariance():
    """Same constant inputs: 20 x 10 ms vs 1 x 200 ms give (almost) the same state."""
    pa, pb = _params(1), _params(1)
    sa, sb = _state(1, 4.0), _state(1, 4.0)
    d, a = torch.full((1,), 0.15, device=DEV), torch.full((1,), 1.0, device=DEV)
    for _ in range(20):
        integrate(pa, sa, d, a, torch.full((1,), 0.01, device=DEV), pa.mu)
    integrate(pb, sb, d, a, torch.full((1,), 0.2, device=DEV), pb.mu)
    for k in ("x", "y", "psi", "vx", "r"):
        assert float(getattr(sa, k)) == pytest.approx(float(getattr(sb, k)), abs=0.02), k


def test_stability_random_extremes():
    """Randomized parameters at the edges of the training ranges + random actions at 200 ms: finite, bounded."""
    n = 4096
    g = torch.Generator(device="cpu").manual_seed(0)
    u = lambda lo, hi: (lo + (hi - lo) * torch.rand(n, generator=g)).to(DEV)  # noqa: E731
    p = VehicleParams(n, DEV)
    p.mu, p.tire_b, p.tire_c = u(0.2, 1.1), u(5.0, 9.0), u(1.2, 1.8)
    p.mass, p.iz, p.mu_front_scale = 3.74 * u(0.8, 1.6), 0.04712 * u(0.7, 1.4), u(0.8, 1.2)
    p.tau_steer, p.tau_motor = u(0.01, 0.12), u(0.02, 0.2)
    st = _state(n, 0.0)
    st.vx = u(0.0, 9.0)
    for _ in range(100):
        per = u(0.01, 0.2)
        act_d = u(-0.42, 0.42)
        act_a = u(-8.0, 7.0)
        integrate(p, st, act_d, act_a, per, p.mu)
        for t in st.as_tuple():
            assert torch.isfinite(t).all()
        assert st.r.abs().max() < 40.0
        assert st.vx.max() < 15.0
