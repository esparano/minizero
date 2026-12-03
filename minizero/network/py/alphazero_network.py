from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from .network_unit import (
    ConditionalPercentageHead,
    DiscreteValueNetwork,
    FactoredSpatialPolicyNetwork,
    PolicyNetwork,
    ValueNetwork,
    make_residual_blocks,
    make_spatial_norm,
)


class AlphaZeroNetwork(nn.Module):
    def __init__(self,
                 game_name,
                 num_input_channels,
                 input_channel_height,
                 input_channel_width,
                 num_hidden_channels,
                 hidden_channel_height,
                 hidden_channel_width,
                 num_blocks,
                 action_size,
                 num_value_hidden_channels,
                 discrete_value_size,
                 norm_type="BN",
                 policy_head_type="flat",
                 policy_head_embed_dim=32,
                 block_type="resnet",
                 num_send_pcts=1,
                 pair_action_size=0,
                 pct_head_hidden_dim=64):
        super(AlphaZeroNetwork, self).__init__()
        self.game_name = game_name
        self.num_input_channels = num_input_channels
        self.input_channel_height = input_channel_height
        self.input_channel_width = input_channel_width
        self.num_hidden_channels = num_hidden_channels
        self.hidden_channel_height = hidden_channel_height
        self.hidden_channel_width = hidden_channel_width
        self.num_blocks = num_blocks
        self.action_size = action_size
        self.num_value_hidden_channels = num_value_hidden_channels
        self.discrete_value_size = discrete_value_size
        self.norm_type = norm_type
        self.policy_head_type = policy_head_type
        self.policy_head_embed_dim = policy_head_embed_dim
        self.block_type = block_type
        self.num_send_pcts = max(1, int(num_send_pcts))
        self.pair_action_size = int(pair_action_size) if int(pair_action_size) > 0 else int(action_size)
        self.pct_head_hidden_dim = int(pct_head_hidden_dim)
        self.has_pct_head = (self.num_send_pcts > 1)

        # Galcon features are current-player-relative with 2 trailing turn planes (is_p1, is_p2).
        # Feeding only the relative planes into the trunk gives exact P1/P2 symmetry sharing while
        # multiplying the scalar value head by (is_p1 - is_p2) outputs MiniZero's P1-frame value.
        self.use_turn_sign = game_name.startswith("galcon") and num_input_channels > 2
        trunk_in_channels = num_input_channels - 2 if self.use_turn_sign else num_input_channels

        self.conv = nn.Conv2d(trunk_in_channels, num_hidden_channels, kernel_size=3, padding=1)
        self.bn = make_spatial_norm(norm_type, num_hidden_channels)
        self.residual_blocks = make_residual_blocks(num_blocks, num_hidden_channels, norm_type=norm_type, block_type=block_type)

        self.pct_head = None
        if policy_head_type == "factored_spatial":
            policy_head_ch = min(32, max(16, num_hidden_channels))
            self.policy = FactoredSpatialPolicyNetwork(
                num_hidden_channels,
                hidden_channel_height,
                hidden_channel_width,
                self.pair_action_size if self.has_pct_head else action_size,
                embed_dim=policy_head_embed_dim,
                policy_head_channels=policy_head_ch,
                pass_hidden_channels=max(64, 2 * policy_head_ch),
                norm_type=norm_type,
            )
            if self.has_pct_head:
                self.pct_head = ConditionalPercentageHead(
                    policy_head_channels=policy_head_ch,
                    channel_height=hidden_channel_height,
                    channel_width=hidden_channel_width,
                    num_send_pcts=self.num_send_pcts,
                    hidden_dim=self.pct_head_hidden_dim,
                )
            value_head_ch = min(8, num_hidden_channels)
        elif policy_head_type == "flat":
            if self.has_pct_head:
                raise ValueError("Conditional percentage head requires policy_head_type='factored_spatial'")
            self.policy = PolicyNetwork(num_hidden_channels, hidden_channel_height, hidden_channel_width, action_size, norm_type=norm_type)
            value_head_ch = 1
        else:
            raise ValueError(f"Unsupported policy_head_type: {policy_head_type!r}")

        if self.discrete_value_size == 1:
            self.value = ValueNetwork(
                num_hidden_channels,
                hidden_channel_height,
                hidden_channel_width,
                num_value_hidden_channels,
                norm_type=norm_type,
                value_head_channels=value_head_ch,
            )
        else:
            self.value = DiscreteValueNetwork(
                num_hidden_channels,
                hidden_channel_height,
                hidden_channel_width,
                num_value_hidden_channels,
                discrete_value_size,
                norm_type=norm_type,
            )

    @torch.jit.export
    def get_type_name(self):
        return "alphazero"

    @torch.jit.export
    def get_game_name(self):
        return self.game_name

    @torch.jit.export
    def get_num_input_channels(self):
        return self.num_input_channels

    @torch.jit.export
    def get_input_channel_height(self):
        return self.input_channel_height

    @torch.jit.export
    def get_input_channel_width(self):
        return self.input_channel_width

    @torch.jit.export
    def get_num_hidden_channels(self):
        return self.num_hidden_channels

    @torch.jit.export
    def get_hidden_channel_height(self):
        return self.hidden_channel_height

    @torch.jit.export
    def get_hidden_channel_width(self):
        return self.hidden_channel_width

    @torch.jit.export
    def get_num_blocks(self):
        return self.num_blocks

    @torch.jit.export
    def get_action_size(self):
        return self.action_size

    @torch.jit.export
    def get_num_value_hidden_channels(self):
        return self.num_value_hidden_channels

    @torch.jit.export
    def get_discrete_value_size(self):
        return self.discrete_value_size

    @torch.jit.export
    def get_num_send_pcts(self) -> int:
        return self.num_send_pcts

    @torch.jit.export
    def get_pair_action_size(self) -> int:
        return self.pair_action_size

    @torch.jit.export
    def score_pct(self, pct_feat: torch.Tensor, src_idx: torch.Tensor, dst_idx: torch.Tensor) -> torch.Tensor:
        if self.pct_head is not None:
            return self.pct_head(pct_feat, src_idx, dst_idx)
        return torch.zeros((pct_feat.shape[0], src_idx.shape[1], 1), dtype=pct_feat.dtype, device=pct_feat.device)

    @torch.jit.export
    def get_pct_head_weights(self) -> Dict[str, torch.Tensor]:
        if self.pct_head is not None:
            return self.pct_head.get_weights()
        empty: Dict[str, torch.Tensor] = {}
        return empty

    def forward(self, state: torch.Tensor) -> Dict[str, torch.Tensor]:
        if self.use_turn_sign:
            turn_sign = (state[:, -2, 0, 0] - state[:, -1, 0, 0]).unsqueeze(1)
            x = state[:, :-2]
        else:
            turn_sign = torch.ones((state.shape[0], 1), dtype=state.dtype, device=state.device)
            x = state

        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x)
        for residual_block in self.residual_blocks:
            x = residual_block(x)

        # policy
        if self.pct_head is not None:
            policy_logit, pct_feat = self.policy.forward_with_features(x)
            policy = torch.softmax(policy_logit, dim=1)
            if self.discrete_value_size == 1:
                value = self.value(x) * turn_sign
                return {"policy_logit": policy_logit,
                        "policy": policy,
                        "value": value,
                        "pct_feat": pct_feat}
            else:
                value_logit = self.value(x)
                value = torch.softmax(value_logit, dim=1)
                return {"policy_logit": policy_logit,
                        "policy": policy,
                        "value_logit": value_logit,
                        "value": value,
                        "pct_feat": pct_feat}

        policy_logit = self.policy(x)
        policy = torch.softmax(policy_logit, dim=1)

        # value
        if self.discrete_value_size == 1:
            value = self.value(x) * turn_sign
            return {"policy_logit": policy_logit,
                    "policy": policy,
                    "value": value}
        else:
            value_logit = self.value(x)
            value = torch.softmax(value_logit, dim=1)
            return {"policy_logit": policy_logit,
                    "policy": policy,
                    "value_logit": value_logit,
                    "value": value}
