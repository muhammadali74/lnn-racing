"""Memory cores with a common sequence-first interface.

Every core mimics ``torch.nn.GRU`` (seq-first) so that it slots into rsl_rl's recurrent machinery:

    out, h_new = core(x, h)
    x:   (T, B, F_in)     F_in INCLUDES the Δt channel as the LAST feature
    h:   (L, B, H) or None (zeros)
    out: (T, B, out_dim)
    h_new: (L, B, H)

The Δt channel is the time since the previous policy step, normalized by the nominal control period
(so nominal timing gives Δt = 1.0). Each core decides what to do with it, via ``dt_mode``:

    "drop"     -> the core never sees Δt (GRU / LSTM baseline, M2)
    "feature"  -> Δt is an ordinary input feature (GRU+Δt / LSTM+Δt, M3/M4)
    "timespan" -> Δt is fed to the CfC time gate via ``timespans`` (M5/M6)
    "const"    -> CfC gets timespans = 1 regardless of real Δt (ablation M7)

Only this module differs between experiment variants; everything around it is frozen.
"""

from __future__ import annotations

import torch
import torch.nn as nn

DT_MODES = ("drop", "feature", "timespan", "const")


def split_dt(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split the trailing Δt channel off an input tensor of shape (..., F_in)."""
    return x[..., :-1], x[..., -1:]


class MemoryCore(nn.Module):
    """Base class. Subclasses set ``out_dim``, ``num_layers``, ``hidden_size`` and implement ``_forward``."""

    out_dim: int
    num_layers: int
    hidden_size: int

    def __init__(self, dt_mode: str) -> None:
        super().__init__()
        if dt_mode not in DT_MODES:
            raise ValueError(f"dt_mode must be one of {DT_MODES}, got {dt_mode!r}")
        self.dt_mode = dt_mode

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if x.dim() != 3:
            raise ValueError(f"expected (T, B, F) input, got shape {tuple(x.shape)}")
        if h is None:
            h = x.new_zeros(self.num_layers, x.shape[1], self.hidden_size)
        return self._forward(x, h)

    def _forward(self, x: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class TorchRNNCore(MemoryCore):
    """GRU or LSTM. LSTM state is packed as a single tensor (L, B, 2H) so all cores share one state format."""

    def __init__(self, input_size: int, hidden_size: int, rnn_type: str = "gru", num_layers: int = 1,
                 dt_mode: str = "drop") -> None:
        super().__init__(dt_mode)
        if dt_mode not in ("drop", "feature"):
            raise ValueError("GRU/LSTM support dt_mode 'drop' or 'feature' only")
        self.rnn_type = rnn_type.lower()
        in_features = input_size if dt_mode == "feature" else input_size - 1
        cls = {"gru": nn.GRU, "lstm": nn.LSTM}[self.rnn_type]
        self.rnn = cls(in_features, hidden_size, num_layers=num_layers)
        self.num_layers = num_layers
        self._h = hidden_size
        self.hidden_size = hidden_size * (2 if self.rnn_type == "lstm" else 1)
        self.out_dim = hidden_size

    def _forward(self, x, h):
        if self.dt_mode == "drop":
            x, _ = split_dt(x)
        if self.rnn_type == "lstm":
            hc = (h[..., : self._h].contiguous(), h[..., self._h :].contiguous())
            out, (hn, cn) = self.rnn(x, hc)
            return out, torch.cat([hn, cn], dim=-1)
        out, hn = self.rnn(x, h)
        return out, hn


class CfCCore(MemoryCore):
    """Closed-form continuous-time network (Hasani et al. 2022) via the official ``ncps`` package.

    ``units`` is an int (fully connected CfC) or an ncps ``Wiring`` (e.g. AutoNCP). The real Δt goes to
    the CfC time gate through ``timespans``; it is never also given as an input feature.
    """

    def __init__(self, input_size: int, units, dt_mode: str = "timespan", mode: str = "default",
                 backbone_units: int | None = None, backbone_layers: int | None = None,
                 mixed_memory: bool = False) -> None:
        super().__init__(dt_mode)
        if dt_mode not in ("timespan", "const"):
            raise ValueError("CfC supports dt_mode 'timespan' or 'const' only")
        if mixed_memory:
            raise NotImplementedError("mixed_memory adds an LSTM state; not supported by the packed state format")
        from ncps.torch import CfC  # local import keeps the module importable without ncps

        kwargs = {"mode": mode, "batch_first": True, "return_sequences": True}
        if backbone_units is not None:
            kwargs["backbone_units"] = backbone_units
        if backbone_layers is not None:
            kwargs["backbone_layers"] = backbone_layers
        self.cfc = CfC(input_size - 1, units, **kwargs)
        self.num_layers = 1
        self.hidden_size = self.cfc.state_size
        self.out_dim = self.cfc.output_size

    def _forward(self, x, h):
        # We step the ncps cell ourselves instead of calling CfC.forward: ncps 1.0.1 slices
        # ``timespans[:, t].squeeze()``, giving shape (B,), which broadcasts against (B, units) on the
        # WRONG axis (and collapses to a scalar when B == 1). Per-sample Δt needs shape (B, 1).
        feats, dt = split_dt(x)                       # (T, B, F), (T, B, 1)
        if self.dt_mode == "const":
            dt = torch.ones_like(dt)
        state = h[0]
        outs = []
        for t in range(feats.shape[0]):
            h_out, state = self.cfc.rnn_cell(feats[t], state, dt[t])
            outs.append(self.cfc.fc(h_out))
        return torch.stack(outs), state.unsqueeze(0)


class MLPHistoryCore(MemoryCore):
    """No memory (k=1, M0) or an MLP over the last k observations (M1).

    The rolling window is carried in the "hidden state" (L=1, B, (k-1)*F) so rsl_rl stores, resets and
    re-feeds it exactly like an RNN state; this keeps the training pipeline identical for every variant.
    Δt is dropped (M0/M1 baselines are time-agnostic).
    """

    def __init__(self, input_size: int, k: int = 1, hidden_dims: tuple[int, ...] = (128,)) -> None:
        super().__init__("drop")
        self.k = k
        self.f = input_size - 1
        layers, d = [], self.f * k
        for hd in hidden_dims:
            layers += [nn.Linear(d, hd), nn.ELU()]
            d = hd
        self.mlp = nn.Sequential(*layers)
        self.num_layers = 1
        self.hidden_size = max(1, (k - 1) * self.f)   # k=1 keeps a dummy 1-dim state
        self.out_dim = d

    def _forward(self, x, h):
        feats, _ = split_dt(x)
        outs = []
        window = h[0]
        for t in range(feats.shape[0]):
            if self.k > 1:
                stacked = torch.cat([window, feats[t]], dim=-1)
                window = stacked[:, self.f :]
            else:
                stacked = feats[t]
            outs.append(self.mlp(stacked))
        return torch.stack(outs), window.unsqueeze(0)


def build_core(spec: dict, input_size: int) -> MemoryCore:
    """Build a core from a config dict, e.g. {"type": "cfc", "units": 96, "dt_mode": "timespan"}."""
    spec = dict(spec)
    kind = spec.pop("type").lower()
    if kind in ("gru", "lstm"):
        return TorchRNNCore(input_size, rnn_type=kind, **spec)
    if kind == "cfc":
        return CfCCore(input_size, **spec)
    if kind == "ncp_cfc":
        from ncps.wirings import AutoNCP

        units, motor = spec.pop("units"), spec.pop("motor_neurons")
        seed = spec.pop("wiring_seed", 22222)
        return CfCCore(input_size, AutoNCP(units, motor, seed=seed), **spec)
    if kind in ("mlp", "mlp_history"):
        return MLPHistoryCore(input_size, **spec)
    raise ValueError(f"unknown memory type {kind!r}")


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
