"""Unit tests for the memory cores (PLAN.md §8 week 1): shapes, Δt handling, state reset, PPO batch consistency."""

import pytest
import torch

from lnn_robotics.models.memory import build_core, count_params

F_IN = 46  # 45 proprio features + 1 Δt channel (Track A-like)
SPECS = {
    "mlp": {"type": "mlp", "k": 1},
    "mlp_hist": {"type": "mlp", "k": 5},
    "gru": {"type": "gru", "hidden_size": 64, "dt_mode": "drop"},
    "gru_dt": {"type": "gru", "hidden_size": 64, "dt_mode": "feature"},
    "lstm_dt": {"type": "lstm", "hidden_size": 64, "dt_mode": "feature"},
    "cfc": {"type": "cfc", "units": 64, "dt_mode": "timespan"},
    "cfc_const": {"type": "cfc", "units": 64, "dt_mode": "const"},
    "ncp_cfc": {"type": "ncp_cfc", "units": 48, "motor_neurons": 16, "dt_mode": "timespan"},
}


def _inputs(T=7, B=5, dt=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, B, F_IN, generator=g)
    x[..., -1] = dt
    return x


@pytest.mark.parametrize("name", SPECS)
def test_shapes_and_state(name):
    torch.manual_seed(0)
    core = build_core(SPECS[name], F_IN)
    x = _inputs()
    out, h = core(x)
    assert out.shape == (7, 5, core.out_dim)
    assert h.shape == (core.num_layers, 5, core.hidden_size)
    assert torch.isfinite(out).all()
    assert count_params(core) > 0


@pytest.mark.parametrize("name", SPECS)
def test_stepwise_equals_sequence(name):
    """Rollout (one step at a time) must match the PPO update path (whole sequence from the saved state)."""
    torch.manual_seed(0)
    core = build_core(SPECS[name], F_IN).eval()
    x = _inputs()
    x[..., -1] = torch.rand(7, 5) * 1.5 + 0.5  # irregular Δt
    out_seq, h_seq = core(x)
    h, outs = None, []
    for t in range(x.shape[0]):
        o, h = core(x[t : t + 1], h)
        outs.append(o)
    assert torch.allclose(torch.cat(outs), out_seq, atol=1e-5)
    assert torch.allclose(h, h_seq, atol=1e-5)


@pytest.mark.parametrize("name,expect_sensitive", [
    ("gru", False), ("mlp", False), ("mlp_hist", False), ("cfc_const", False),
    ("gru_dt", True), ("lstm_dt", True), ("cfc", True), ("ncp_cfc", True),
])
def test_dt_sensitivity(name, expect_sensitive):
    torch.manual_seed(0)
    core = build_core(SPECS[name], F_IN).eval()
    out_a, _ = core(_inputs(dt=1.0))
    out_b, _ = core(_inputs(dt=3.0))
    differs = not torch.allclose(out_a, out_b, atol=1e-6)
    assert differs == expect_sensitive


def test_cfc_dt_moves_toward_h_head():
    """CLAUDE.md §12.3: a larger Δt should push the time gate s = σ(t_a·Δt + t_b) toward the h head.

    Checked on the gate directly: with t_a > 0, s increases monotonically with Δt.
    """
    torch.manual_seed(0)
    core = build_core({"type": "cfc", "units": 32, "dt_mode": "timespan"}, F_IN)
    cell = core.cfc.rnn_cell
    with torch.no_grad():
        cell.time_a.weight.abs_()  # make t_a positive so the expected direction is defined
        cell.time_a.bias.zero_()
    z = torch.rand(4, cell.time_a.in_features)  # z >= 0 and W >= 0, b = 0  =>  t_a(z) >= 0
    gates = [torch.sigmoid(cell.time_a(z) * dt + cell.time_b(z)) for dt in (0.5, 1.0, 2.0, 4.0)]
    for a, b in zip(gates, gates[1:]):
        assert (b >= a - 1e-7).all()


@pytest.mark.parametrize("name", ["gru", "cfc", "ncp_cfc", "lstm_dt", "mlp_hist"])
def test_zero_state_is_reset_state(name):
    """Zeroing a batch entry's state must equal starting that entry from scratch (episode reset)."""
    torch.manual_seed(0)
    core = build_core(SPECS[name], F_IN).eval()
    x = _inputs(T=4, B=3)
    _, h = core(x)
    h = h.clone()
    h[:, 1] = 0.0
    x2 = _inputs(T=3, B=3, seed=1)
    out_cont, _ = core(x2, h)
    out_fresh, _ = core(x2[:, 1:2])
    assert torch.allclose(out_cont[:, 1:2], out_fresh, atol=1e-6)


@pytest.mark.parametrize("name", ["cfc", "ncp_cfc"])
def test_cfc_per_sample_dt(name):
    """Each batch entry must use ITS OWN Δt (guards against the ncps (B,) broadcasting bug), incl. B == 1."""
    torch.manual_seed(0)
    core = build_core(SPECS[name], F_IN).eval()
    x = _inputs(T=3, B=4)
    x[..., -1] = torch.tensor([0.5, 1.0, 2.0, 4.0])
    out_batch, _ = core(x)
    for b in range(4):
        out_single, _ = core(x[:, b : b + 1])
        assert torch.allclose(out_batch[:, b : b + 1], out_single, atol=1e-6)


@pytest.mark.parametrize("name", ["gru", "cfc"])
def test_gradients_flow(name):
    core = build_core(SPECS[name], F_IN)
    out, _ = core(_inputs())
    out.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters() if p.requires_grad)
