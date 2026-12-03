import math
from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_spatial_norm(norm_type: str, num_channels: int) -> nn.Module:
    nt = norm_type.upper()
    if nt == "BN":
        return nn.BatchNorm2d(num_channels)
    if nt == "LN":
        return nn.GroupNorm(1, num_channels)
    if nt == "GN":
        num_groups = 1
        for g in (8, 4, 2, 1):
            if num_channels % g == 0:
                num_groups = g
                break
        return nn.GroupNorm(num_groups, num_channels)
    raise ValueError(f"Unsupported norm_type: {norm_type!r} (expected BN, LN, or GN)")


class ResidualBlock(nn.Module):
    def __init__(self, num_channels: int, norm_type: str = "BN"):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1)
        self.bn1 = make_spatial_norm(norm_type, num_channels)
        self.conv2 = nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1)
        self.bn2 = make_spatial_norm(norm_type, num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input = x

        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(input + x)
        return x


class GlobalPoolResidualBlock(nn.Module):
    """KataGo-style residual block with spatially-equivariant global mean+max pooling bias.

    Extracts compact global board context (total ships/production via mean, peak planet/threat
    via max) mid-block and adds a learned channel bias back to all spatial cells. Because mean
    and amax over (H, W) are strictly D4-invariant, this preserves exact 8-fold D4 equivariance.
    """

    def __init__(self, num_channels: int, norm_type: str = "LN"):
        super(GlobalPoolResidualBlock, self).__init__()
        g_channels = max(16, num_channels // 2)
        self.conv1 = nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1)
        self.bn1 = make_spatial_norm(norm_type, num_channels)
        self.gp_conv = nn.Conv2d(num_channels, g_channels, kernel_size=1)
        self.gp_norm = make_spatial_norm(norm_type, g_channels)
        self.gp_fc = nn.Linear(2 * g_channels, num_channels)
        self.conv2 = nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1)
        self.bn2 = make_spatial_norm(norm_type, num_channels)

        # Zero-init global bias projection so the block starts as a clean ResNet block.
        nn.init.zeros_(self.gp_fc.weight)
        nn.init.zeros_(self.gp_fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = F.relu(self.bn1(self.conv1(x)))
        g = F.relu(self.gp_norm(self.gp_conv(h)))
        g_mean = g.mean(dim=(-2, -1))
        g_max = g.amax(dim=(-2, -1))
        g_bias = self.gp_fc(torch.cat([g_mean, g_max], dim=1)).unsqueeze(-1).unsqueeze(-1)
        h = F.relu(h + g_bias)
        h = self.bn2(self.conv2(h))
        return F.relu(residual + h)


class SEResidualBlock(nn.Module):
    """LC0-style Squeeze-and-Excitation residual block with global mean+max scale & bias gating.

    Preserves exact 8-fold D4 equivariance and initializes to identity gating (scale=1, bias=0).
    """

    def __init__(self, num_channels: int, norm_type: str = "LN"):
        super(SEResidualBlock, self).__init__()
        se_hidden = max(16, num_channels // 2)
        self.conv1 = nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1)
        self.bn1 = make_spatial_norm(norm_type, num_channels)
        self.conv2 = nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1)
        self.bn2 = make_spatial_norm(norm_type, num_channels)
        self.se_fc1 = nn.Linear(2 * num_channels, se_hidden)
        self.se_fc2 = nn.Linear(se_hidden, 2 * num_channels)

        nn.init.zeros_(self.se_fc2.weight)
        nn.init.zeros_(self.se_fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        g_mean = h.mean(dim=(-2, -1))
        g_max = h.amax(dim=(-2, -1))
        se = self.se_fc2(F.relu(self.se_fc1(torch.cat([g_mean, g_max], dim=1))))
        scale_logit, bias = se.chunk(2, dim=1)
        # 2 * sigmoid(0) = 1.0 -> exact identity scaling at init
        scale = 2.0 * torch.sigmoid(scale_logit).unsqueeze(-1).unsqueeze(-1)
        h = h * scale + bias.unsqueeze(-1).unsqueeze(-1)
        return F.relu(residual + h)


def make_residual_blocks(num_blocks: int, num_channels: int, norm_type: str = "BN", block_type: str = "resnet") -> nn.ModuleList:
    bt = block_type.lower()
    if bt == "resnet":
        return nn.ModuleList([ResidualBlock(num_channels, norm_type=norm_type) for _ in range(num_blocks)])
    if bt == "global_pool":
        # KataGo-style cadence: place GlobalPool on every 2nd block (and last block if num_blocks == 1)
        return nn.ModuleList([
            GlobalPoolResidualBlock(num_channels, norm_type=norm_type)
            if (i % 2 == 1 or num_blocks == 1)
            else ResidualBlock(num_channels, norm_type=norm_type)
            for i in range(num_blocks)
        ])
    if bt == "se":
        return nn.ModuleList([SEResidualBlock(num_channels, norm_type=norm_type) for _ in range(num_blocks)])
    raise ValueError(f"Unsupported block_type: {block_type!r} (expected resnet, global_pool, or se)")


class PolicyNetwork(nn.Module):
    def __init__(self, num_channels: int, channel_height: int, channel_width: int, action_size: int, norm_type: str = "BN"):
        super(PolicyNetwork, self).__init__()
        self.channel_height = channel_height
        self.channel_width = channel_width
        self.num_output_channels = math.ceil(action_size / (channel_height * channel_width))
        self.conv = nn.Conv2d(num_channels, self.num_output_channels, kernel_size=1)
        self.bn = make_spatial_norm(norm_type, self.num_output_channels)
        self.fc = nn.Linear(self.num_output_channels * channel_height * channel_width, action_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x)
        x = x.view(-1, self.num_output_channels * self.channel_height * self.channel_width)
        x = self.fc(x)
        return x

    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.forward(x), x


class FactoredSpatialPolicyNetwork(nn.Module):
    """Factored spatial (src, dst) policy head for 2D grid games (e.g. Galcon).

    Maps trunk features (B, C, H, W) to action logits (B, 1 + L * N * N), where:
      - action 0 is PASS from global mean+max pooling
      - actions 1 + l*N^2 + i*N + j are (u_i . v_j) / sqrt(D) + s_i + t_j + b[l, |dy|, |dx|]
    On square grids (H == W), b is symmetrized (0.5 * (b + b^T)) for exact 8-fold D4 equivariance.
    """

    def __init__(
        self,
        num_channels: int,
        channel_height: int,
        channel_width: int,
        action_size: int,
        embed_dim: int = 32,
        policy_head_channels: int = 16,
        pass_hidden_channels: int = 64,
        norm_type: str = "LN",
    ):
        super(FactoredSpatialPolicyNetwork, self).__init__()
        num_cells = channel_height * channel_width
        pair_action_count = num_cells * num_cells
        send_action_count = action_size - 1
        if send_action_count <= 0 or send_action_count % pair_action_count != 0:
            raise ValueError(
                f"FactoredSpatialPolicyNetwork requires action_size = 1 + L*(H*W)^2, "
                f"got action_size={action_size} for grid ({channel_height}, {channel_width})"
            )

        self.channel_height = channel_height
        self.channel_width = channel_width
        self.num_cells = num_cells
        self.num_pair_layers = send_action_count // pair_action_count
        self.embed_dim = embed_dim
        self.scale = 1.0 / math.sqrt(float(embed_dim))
        self.is_square = (channel_height == channel_width)

        self.conv = nn.Conv2d(num_channels, policy_head_channels, kernel_size=1)
        self.norm = make_spatial_norm(norm_type, policy_head_channels)

        self.src_proj = nn.Conv2d(policy_head_channels, self.num_pair_layers * embed_dim, kernel_size=1)
        self.dst_proj = nn.Conv2d(policy_head_channels, self.num_pair_layers * embed_dim, kernel_size=1)
        self.src_bias_proj = nn.Conv2d(policy_head_channels, self.num_pair_layers, kernel_size=1)
        self.dst_bias_proj = nn.Conv2d(policy_head_channels, self.num_pair_layers, kernel_size=1)
        self.rel_dist_bias = nn.Parameter(torch.zeros(self.num_pair_layers, channel_height, channel_width))

        ys = torch.arange(channel_height, dtype=torch.long)
        xs = torch.arange(channel_width, dtype=torch.long)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        cell_y = grid_y.reshape(num_cells)
        cell_x = grid_x.reshape(num_cells)
        rel_dy = (cell_y[:, None] - cell_y[None, :]).abs()
        rel_dx = (cell_x[:, None] - cell_x[None, :]).abs()
        rel_flat_idx = (rel_dy * channel_width + rel_dx).reshape(-1)
        self.register_buffer("rel_flat_idx", rel_flat_idx, persistent=True)

        self.pass_fc1 = nn.Linear(2 * policy_head_channels, pass_hidden_channels)
        self.pass_norm = nn.LayerNorm(pass_hidden_channels) if norm_type.upper() != "BN" else nn.BatchNorm1d(pass_hidden_channels)
        self.pass_fc2 = nn.Linear(pass_hidden_channels, 1)

        # Zero-init dst_proj (v), unary biases, rel_dist_bias, and pass output so initial policy is
        # uniform without creating a u=v=0 gradient saddle point.
        nn.init.zeros_(self.dst_proj.weight)
        nn.init.zeros_(self.dst_proj.bias)
        nn.init.zeros_(self.src_bias_proj.weight)
        nn.init.zeros_(self.src_bias_proj.bias)
        nn.init.zeros_(self.dst_bias_proj.weight)
        nn.init.zeros_(self.dst_bias_proj.bias)
        nn.init.zeros_(self.rel_dist_bias)
        nn.init.zeros_(self.pass_fc2.weight)
        nn.init.zeros_(self.pass_fc2.bias)

    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = x.shape[0]
        p = F.relu(self.norm(self.conv(x)))

        u = self.src_proj(p).reshape(batch_size, self.num_pair_layers, self.embed_dim, self.num_cells).transpose(-2, -1)
        v_t = self.dst_proj(p).reshape(batch_size, self.num_pair_layers, self.embed_dim, self.num_cells)
        pair_scores = torch.matmul(u, v_t) * self.scale

        s = self.src_bias_proj(p).reshape(batch_size, self.num_pair_layers, self.num_cells, 1)
        t = self.dst_bias_proj(p).reshape(batch_size, self.num_pair_layers, 1, self.num_cells)

        bias_map = self.rel_dist_bias
        if self.is_square:
            bias_map = 0.5 * (bias_map + bias_map.transpose(-2, -1))
        rel_bias = bias_map.reshape(self.num_pair_layers, -1).index_select(1, self.rel_flat_idx).reshape(
            1, self.num_pair_layers, self.num_cells, self.num_cells
        )

        send_logits = (pair_scores + s + t + rel_bias).reshape(batch_size, -1)

        mean_pool = p.mean(dim=(-2, -1))
        max_pool = p.amax(dim=(-2, -1))
        pass_h = F.relu(self.pass_norm(self.pass_fc1(torch.cat([mean_pool, max_pool], dim=-1))))
        pass_logit = self.pass_fc2(pass_h)

        return torch.cat([pass_logit, send_logits], dim=-1), p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits


class ConditionalPercentageHead(nn.Module):
    """Conditional send-percentage head P(pct | state, src, dst) for Galcon.

    Given spatial policy trunk features p (B, C_p, H, W) and query cell indices
    src_idx, dst_idx (B, M), computes logits (B, M, num_send_pcts) from:
        ReLU(W_src p_src + W_dst p_dst + W_glob [mean(p), max(p)] + E_dist(|dy|, |dx|) + b1) -> W2 + b2.
    On square grids (H == W), E_dist is symmetrized (0.5 * (E + E^T)) for exact 8-fold D4 equivariance.
    """

    def __init__(
        self,
        policy_head_channels: int,
        channel_height: int,
        channel_width: int,
        num_send_pcts: int,
        hidden_dim: int = 64,
    ):
        super(ConditionalPercentageHead, self).__init__()
        self.policy_head_channels = int(policy_head_channels)
        self.channel_height = int(channel_height)
        self.channel_width = int(channel_width)
        self.num_cells = self.channel_height * self.channel_width
        self.num_send_pcts = int(num_send_pcts)
        self.hidden_dim = int(hidden_dim)
        self.is_square = (self.channel_height == self.channel_width)

        self.src_fc = nn.Linear(self.policy_head_channels, self.hidden_dim, bias=False)
        self.dst_fc = nn.Linear(self.policy_head_channels, self.hidden_dim, bias=False)
        self.glob_fc = nn.Linear(2 * self.policy_head_channels, self.hidden_dim, bias=True)
        self.rel_dist_embed = nn.Parameter(torch.zeros(self.hidden_dim, self.channel_height, self.channel_width))
        self.out_fc = nn.Linear(self.hidden_dim, self.num_send_pcts)

        ys = torch.arange(self.channel_height, dtype=torch.long)
        xs = torch.arange(self.channel_width, dtype=torch.long)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        cell_y = grid_y.reshape(self.num_cells)
        cell_x = grid_x.reshape(self.num_cells)
        rel_dy = (cell_y[:, None] - cell_y[None, :]).abs()
        rel_dx = (cell_x[:, None] - cell_x[None, :]).abs()
        rel_flat_idx = (rel_dy * self.channel_width + rel_dx).reshape(-1)
        self.register_buffer("rel_flat_idx", rel_flat_idx, persistent=True)

        # Zero-init output projection & relative distance embedding so initial conditional
        # percentage distribution is exact uniform without a zero-gradient saddle point.
        nn.init.zeros_(self.rel_dist_embed)
        nn.init.zeros_(self.out_fc.weight)
        nn.init.zeros_(self.out_fc.bias)

    def forward(self, p: torch.Tensor, src_idx: torch.Tensor, dst_idx: torch.Tensor) -> torch.Tensor:
        batch_size = p.shape[0]
        num_queries = src_idx.shape[1]
        p_flat = p.reshape(batch_size, self.policy_head_channels, self.num_cells).transpose(1, 2)

        src_g = src_idx.to(torch.long).unsqueeze(-1).expand(-1, -1, self.policy_head_channels)
        dst_g = dst_idx.to(torch.long).unsqueeze(-1).expand(-1, -1, self.policy_head_channels)
        p_src = torch.gather(p_flat, 1, src_g)
        p_dst = torch.gather(p_flat, 1, dst_g)

        mean_pool = p.mean(dim=(-2, -1))
        max_pool = p.amax(dim=(-2, -1))
        glob_h = self.glob_fc(torch.cat([mean_pool, max_pool], dim=-1)).unsqueeze(1)

        rel_map = self.rel_dist_embed
        if self.is_square:
            rel_map = 0.5 * (rel_map + rel_map.transpose(-2, -1))
        pair_flat = (src_idx.to(torch.long) * self.num_cells + dst_idx.to(torch.long)).reshape(-1)
        rel_idx = self.rel_flat_idx.index_select(0, pair_flat)
        rel_vec = rel_map.reshape(self.hidden_dim, -1).index_select(1, rel_idx).transpose(0, 1).reshape(
            batch_size, num_queries, self.hidden_dim
        )

        h = F.relu(self.src_fc(p_src) + self.dst_fc(p_dst) + glob_h + rel_vec)
        return self.out_fc(h)

    @torch.jit.export
    def get_weights(self) -> Dict[str, torch.Tensor]:
        rel_map = self.rel_dist_embed
        if self.is_square:
            rel_map = 0.5 * (rel_map + rel_map.transpose(-2, -1))
        return {
            "src_w": self.src_fc.weight.detach(),
            "dst_w": self.dst_fc.weight.detach(),
            "glob_w": self.glob_fc.weight.detach(),
            "glob_b": self.glob_fc.bias.detach(),
            "rel_embed": rel_map.detach(),
            "out_w": self.out_fc.weight.detach(),
            "out_b": self.out_fc.bias.detach(),
        }


class ValueNetwork(nn.Module):
    def __init__(
        self,
        num_channels: int,
        channel_height: int,
        channel_width: int,
        num_value_hidden_channels: int,
        norm_type: str = "BN",
        value_head_channels: int = 1,
    ):
        super(ValueNetwork, self).__init__()
        self.channel_height = channel_height
        self.channel_width = channel_width
        self.value_head_channels = value_head_channels
        self.conv = nn.Conv2d(num_channels, value_head_channels, kernel_size=1)
        self.bn = make_spatial_norm(norm_type, value_head_channels)
        self.fc1 = nn.Linear(value_head_channels * channel_height * channel_width, num_value_hidden_channels)
        self.fc2 = nn.Linear(num_value_hidden_channels, 1)
        self.tanh = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x)
        x = x.view(-1, self.value_head_channels * self.channel_height * self.channel_width)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = self.tanh(x)
        return x


class DiscreteValueNetwork(nn.Module):
    def __init__(self, num_channels: int, channel_height: int, channel_width: int, num_value_hidden_channels: int, value_size: int, norm_type: str = "BN"):
        super(DiscreteValueNetwork, self).__init__()
        self.channel_height = channel_height
        self.channel_width = channel_width
        self.hidden_channels = math.ceil(value_size / (channel_height * channel_width))
        self.conv = nn.Conv2d(num_channels, self.hidden_channels, kernel_size=1)
        self.bn = make_spatial_norm(norm_type, self.hidden_channels)
        self.fc1 = nn.Linear(channel_height * channel_width * self.hidden_channels, num_value_hidden_channels)
        self.fc2 = nn.Linear(num_value_hidden_channels, value_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x)
        x = x.view(-1, self.channel_height * self.channel_width * self.hidden_channels)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        return x
