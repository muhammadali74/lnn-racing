"""rsl_rl model whose recurrent part is a swappable memory core.

Targets rsl-rl-lib 5.5.1 (the version Isaac Lab 3.0.0 pins).

Use in an Isaac Lab rsl_rl config as
    class_name = "lnn_robotics.models.memory_model:MemoryModel"
with ``memory={"type": "cfc", "units": 96, "dt_mode": "timespan"}`` and the timing observation group
(1-dim Δt / Δt_nominal) listed in ``obs_groups["actor"]`` under the name given by ``dt_group``.

The Δt group is excluded from observation normalization and always appended as the LAST input channel, so
every core gets an identical input layout and decides for itself whether to drop, use, or time-gate Δt.
Apart from the core, the model is identical to rsl_rl's ``RNNModel`` (same MLP head, same distribution,
same hidden-state reset / detach / truncated-BPTT behaviour).
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import EmpiricalNormalization
from rsl_rl.utils import unpad_trajectories

from lnn_robotics.models.memory import build_core, count_params


class MemoryModel(MLPModel):
    is_recurrent: bool = True

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims=(256, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        memory: dict | None = None,
        dt_group: str = "timing",
    ) -> None:
        if memory is None:
            raise ValueError("MemoryModel needs a 'memory' spec, e.g. {'type': 'gru', 'hidden_size': 128}")
        groups = list(obs_groups[obs_set])
        self.dt_group = dt_group if dt_group in groups else None
        self._feat_groups = [g for g in groups if g != dt_group]
        feat_dim = sum(obs[g].shape[-1] for g in self._feat_groups)
        # The core is built before super().__init__ because the MLP head needs its output size.
        core = build_core(memory, input_size=feat_dim + 1)
        self.latent_dim = core.out_dim
        # rsl-rl-lib 5.5.1 (pinned by Isaac Lab 3.0.0) has no network_cfg argument: pass by keyword only.
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims=hidden_dims, activation=activation,
                         obs_normalization=obs_normalization, distribution_cfg=distribution_cfg)
        self.core = core
        self.memory_spec = dict(memory)
        # Normalize feature groups only (never Δt).
        self.obs_dim = feat_dim
        self.obs_normalizer = EmpiricalNormalization(feat_dim) if obs_normalization else torch.nn.Identity()
        self.hidden_state: torch.Tensor | None = None
        print(f"[MemoryModel:{obs_set}] memory={self.memory_spec} dt_group={self.dt_group} "
              f"memory_params={count_params(self.core)} total_params={count_params(self)}")

    # ------------------------------------------------------------------ inputs
    def _inputs(self, obs: TensorDict) -> torch.Tensor:
        feats = torch.cat([obs[g] for g in self._feat_groups], dim=-1)
        feats = self.obs_normalizer(feats)
        if self.dt_group is not None:
            dt = obs[self.dt_group][..., :1]
        else:
            dt = torch.ones_like(feats[..., :1])
        return torch.cat([feats, dt], dim=-1)

    def get_latent(self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state=None) -> torch.Tensor:
        x = self._inputs(obs)
        if masks is not None:  # PPO update: padded trajectories (T, B, F) + saved initial states
            if hidden_state is None:
                raise ValueError("Hidden states not passed to MemoryModel during policy update")
            out, _ = self.core(x, hidden_state)
            return unpad_trajectories(out, masks)
        out, self.hidden_state = self.core(x.unsqueeze(0), self.hidden_state)
        return out.squeeze(0)

    def update_normalization(self, obs: TensorDict) -> None:
        if self.obs_normalization:
            self.obs_normalizer.update(torch.cat([obs[g] for g in self._feat_groups], dim=-1))  # type: ignore

    def _get_latent_dim(self) -> int:
        return self.latent_dim

    # ------------------------------------------------------------ hidden state
    def reset(self, dones: torch.Tensor | None = None, hidden_state=None) -> None:
        if dones is None:
            self.hidden_state = hidden_state
        elif self.hidden_state is not None:
            if hidden_state is not None:
                raise NotImplementedError("Partial reset to a custom hidden state is not supported")
            # Out of place: the state may still be needed for backward (rsl_rl Distillation resets between
            # forward passes of one BPTT window; an in-place write broke the MLP-window core's gradient).
            keep = (dones != 1).to(self.hidden_state.dtype)[None, :, None]
            self.hidden_state = self.hidden_state * keep

    def get_hidden_state(self):
        return self.hidden_state

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        if self.hidden_state is None:
            return
        if dones is None:
            self.hidden_state = self.hidden_state.detach()
        else:
            m = (dones == 1)[None, :, None]
            self.hidden_state = torch.where(m, self.hidden_state.detach(), self.hidden_state)

    # ------------------------------------------------------------------ export
    def as_jit(self):
        raise NotImplementedError("Export for MemoryModel is written later (needed only for Go2 deployment)")

    def as_onnx(self, verbose: bool = False):
        raise NotImplementedError("Export for MemoryModel is written later (needed only for Go2 deployment)")
