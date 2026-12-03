import math
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeBiasedAttention(nn.Module):
    """Multi-head cross/self-attention with ALiBi distance-decay init, learned edge bias,
    and attention-weighted edge feature aggregation (zero 4D d_model tensor materialization).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        edge_dim: int,
        edge_hidden: int = 32,
        alibi_slopes: Tuple[float, ...] = (2.0, 0.5, -1.0, -4.0),
    ):
        super(EdgeBiasedAttention, self).__init__()
        assert d_model % num_heads == 0
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.edge_dim = int(edge_dim)
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

        self.edge_bias_fc1 = nn.Linear(edge_dim, edge_hidden)
        self.edge_bias_fc2 = nn.Linear(edge_hidden, num_heads)

        self.out_proj = nn.Linear(d_model + num_heads * edge_dim, d_model)

        # Learnable per-head ALiBi distance-decay slopes initialized from local -> global
        slopes = list(alibi_slopes)
        while len(slopes) < num_heads:
            slopes.append(0.0)
        init_slopes = torch.tensor(slopes[:num_heads], dtype=torch.float32).view(1, num_heads, 1, 1)
        self.dist_slope = nn.Parameter(init_slopes)

        # Zero-init learned edge bias residual and output projection for clean residual identity init
        nn.init.zeros_(self.edge_bias_fc2.weight)
        nn.init.zeros_(self.edge_bias_fc2.bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        edge_feat: torch.Tensor,
        edge_dist: torch.Tensor,
        key_valid: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            q_in:      (B, Nq, D)
            kv_in:     (B, Nk, D)
            edge_feat: (B, Nq, Nk, E)
            edge_dist: (B, Nq, Nk) physical flight time scaled (~1.0 per 4s)
            key_valid: (B, Nk) bool
        Returns:
            (B, Nq, D)
        """
        bsz = q_in.shape[0]
        nq = q_in.shape[1]
        nk = kv_in.shape[1]
        h = self.num_heads
        hd = self.head_dim

        q = self.q_proj(q_in).reshape(bsz, nq, h, hd).transpose(1, 2)   # (B, H, Nq, hd)
        k = self.k_proj(kv_in).reshape(bsz, nk, h, hd).transpose(1, 2)  # (B, H, Nk, hd)
        v = self.v_proj(kv_in).reshape(bsz, nk, h, hd).transpose(1, 2)  # (B, H, Nk, hd)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale      # (B, H, Nq, Nk)

        edge_b = self.edge_bias_fc2(F.silu(self.edge_bias_fc1(edge_feat)))  # (B, Nq, Nk, H)
        edge_b = edge_b.permute(0, 3, 1, 2)                                 # (B, H, Nq, Nk)
        alibi = -F.softplus(self.dist_slope) * edge_dist.unsqueeze(1)       # (B, H, Nq, Nk)
        scores = scores + edge_b + alibi

        # Mask invalid keys with -1e9 (finite) before softmax, then zero out invalid weights
        # so all-False key rows (e.g. turn 0 with 0 fleets) produce exact 0 with finite gradients.
        kv_mask = key_valid.unsqueeze(1).unsqueeze(2)                       # (B, 1, 1, Nk)
        scores = scores.masked_fill(~kv_mask, -1.0e9)
        attn = torch.softmax(scores, dim=-1)
        attn = attn * kv_mask.to(attn.dtype)                                # (B, H, Nq, Nk)

        # Value aggregation: (B, H, Nq, hd) -> (B, Nq, D)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, nq, self.d_model)

        # Attention-weighted edge summary per head: (B, Nq, H, Nk) @ (B, Nq, Nk, E) -> (B, Nq, H*E)
        attn_q = attn.transpose(1, 2)                                       # (B, Nq, H, Nk)
        edge_ctx = torch.matmul(attn_q, edge_feat).reshape(bsz, nq, h * self.edge_dim)

        return self.out_proj(torch.cat([ctx, edge_ctx], dim=-1))


class PreLNFFN(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int):
        super(PreLNFFN, self).__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, d_model)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(self.norm(x))))


class BipartiteEntityLayer(nn.Module):
    """One Bipartite Galcon Transformer layer:
      1. Fleets -> Planets cross-attention (P x F)
      2. Planets <-> Planets self-attention (P x P)
      3. Planet FFN
      4. Planets -> Fleets cross-attention (F x P)
      5. Fleet FFN
    """

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, pp_edge_dim: int = 8, fp_edge_dim: int = 9):
        super(BipartiteEntityLayer, self).__init__()
        self.norm_p_f2p = nn.LayerNorm(d_model)
        self.norm_f_f2p = nn.LayerNorm(d_model)
        self.attn_f2p = EdgeBiasedAttention(d_model, num_heads, edge_dim=fp_edge_dim)

        self.norm_p_self = nn.LayerNorm(d_model)
        self.attn_p2p = EdgeBiasedAttention(d_model, num_heads, edge_dim=pp_edge_dim)
        self.ffn_p = PreLNFFN(d_model, ffn_dim)

        self.norm_f_p2f = nn.LayerNorm(d_model)
        self.norm_p_p2f = nn.LayerNorm(d_model)
        self.attn_p2f = EdgeBiasedAttention(d_model, num_heads, edge_dim=fp_edge_dim)
        self.ffn_f = PreLNFFN(d_model, ffn_dim)

    def forward(
        self,
        h_p: torch.Tensor,
        h_f: torch.Tensor,
        e_pp: torch.Tensor,
        d_pp: torch.Tensor,
        e_fp: torch.Tensor,
        e_pf: torch.Tensor,
        d_fp: torch.Tensor,
        d_pf: torch.Tensor,
        p_valid: torch.Tensor,
        f_valid: torch.Tensor,
        has_fleets: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        p_valid_f = p_valid.to(h_p.dtype).unsqueeze(-1)
        if has_fleets:
            h_p = h_p + self.attn_f2p(self.norm_p_f2p(h_p), self.norm_f_f2p(h_f), e_pf, d_pf, f_valid)
            h_p = h_p * p_valid_f

        p_norm = self.norm_p_self(h_p)
        h_p = h_p + self.attn_p2p(p_norm, p_norm, e_pp, d_pp, p_valid)
        h_p = (h_p + self.ffn_p(h_p)) * p_valid_f

        if has_fleets:
            f_valid_f = f_valid.to(h_f.dtype).unsqueeze(-1)
            h_f = h_f + self.attn_p2f(self.norm_f_p2f(h_f), self.norm_p_p2f(h_p), e_fp, d_fp, p_valid)
            h_f = (h_f + self.ffn_f(h_f)) * f_valid_f

        return h_p, h_f


class EntityConditionalPercentageHead(nn.Module):
    """Size-agnostic conditional send-percentage head P(pct | state, src_planet, dst_planet).

    Given pct_feat of shape (B, C_p + 4, P_max, 1), where channels:
      [0 .. C_p-1]: planet policy features (zeroed on padded slots)
      [C_p]:        valid mask (1.0 valid, 0.0 padded)
      [C_p+1]:      x_norm
      [C_p+2]:      y_norm
      [C_p+3]:      radius_sec
    computes exact bit-for-bit parity with C++ AlphaZeroNetwork::evalPctLogits().
    """

    def __init__(self, policy_head_channels: int, num_send_pcts: int, hidden_dim: int = 64):
        super(EntityConditionalPercentageHead, self).__init__()
        self.policy_head_channels = int(policy_head_channels)
        self.num_send_pcts = int(num_send_pcts)
        self.hidden_dim = int(hidden_dim)

        self.src_fc = nn.Linear(self.policy_head_channels, self.hidden_dim, bias=False)
        self.dst_fc = nn.Linear(self.policy_head_channels, self.hidden_dim, bias=False)
        self.glob_fc = nn.Linear(2 * self.policy_head_channels, self.hidden_dim, bias=True)
        self.edge_fc = nn.Linear(2, self.hidden_dim, bias=False)
        self.out_fc = nn.Linear(self.hidden_dim, self.num_send_pcts)

        nn.init.zeros_(self.edge_fc.weight)
        nn.init.zeros_(self.out_fc.weight)
        nn.init.zeros_(self.out_fc.bias)

    def forward(self, pct_feat: torch.Tensor, src_idx: torch.Tensor, dst_idx: torch.Tensor) -> torch.Tensor:
        c_p = self.policy_head_channels
        bsz = pct_feat.shape[0]
        p_max = pct_feat.shape[2]
        feat_3d = pct_feat.reshape(bsz, c_p + 4, p_max)  # (B, C_p+4, P_max)

        p_ch = feat_3d[:, :c_p, :].transpose(1, 2)       # (B, P_max, C_p)
        valid = feat_3d[:, c_p, :] > 0.5                 # (B, P_max)
        px = feat_3d[:, c_p + 1, :]                      # (B, P_max)
        py = feat_3d[:, c_p + 2, :]                      # (B, P_max)
        pr = feat_3d[:, c_p + 3, :]                      # (B, P_max)

        valid_f = valid.to(p_ch.dtype)
        valid_cnt = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean_pool = (p_ch * valid_f.unsqueeze(-1)).sum(dim=1) / valid_cnt
        neg_inf = torch.full_like(p_ch, -1.0e9)
        max_raw = torch.where(valid.unsqueeze(-1), p_ch, neg_inf).amax(dim=1)
        has_valid = (valid.sum(dim=1, keepdim=True) > 0).to(p_ch.dtype)
        max_pool = max_raw * has_valid
        glob_h = self.glob_fc(torch.cat([mean_pool, max_pool], dim=-1)).unsqueeze(1)

        src_l = src_idx.to(torch.long)
        dst_l = dst_idx.to(torch.long)
        src_g = src_l.unsqueeze(-1).expand(-1, -1, c_p)
        dst_g = dst_l.unsqueeze(-1).expand(-1, -1, c_p)
        p_src = torch.gather(p_ch, 1, src_g)
        p_dst = torch.gather(p_ch, 1, dst_g)

        x_src = torch.gather(px, 1, src_l)
        y_src = torch.gather(py, 1, src_l)
        r_src = torch.gather(pr, 1, src_l)
        x_dst = torch.gather(px, 1, dst_l)
        y_dst = torch.gather(py, 1, dst_l)
        r_dst = torch.gather(pr, 1, dst_l)

        dx = x_dst - x_src
        dy = y_dst - y_src
        dist = torch.sqrt(dx * dx + dy * dy + 1.0e-12)
        flight_sec = torch.clamp(4.0 * dist - r_src - r_dst, min=0.0)
        e0 = torch.log1p(flight_sec) / 3.0
        e1 = 1.0 / (1.0 + 0.5 * flight_sec)
        edge_vec = torch.stack([e0, e1], dim=-1)

        h = F.relu(self.src_fc(p_src) + self.dst_fc(p_dst) + glob_h + self.edge_fc(edge_vec))
        return self.out_fc(h)

    @torch.jit.export
    def get_weights(self) -> Dict[str, torch.Tensor]:
        return {
            "src_w": self.src_fc.weight.detach(),
            "dst_w": self.dst_fc.weight.detach(),
            "glob_w": self.glob_fc.weight.detach(),
            "glob_b": self.glob_fc.bias.detach(),
            "edge_w": self.edge_fc.weight.detach(),
            "out_w": self.out_fc.weight.detach(),
            "out_b": self.out_fc.bias.detach(),
        }


class GalconEntityTransformerNetwork(nn.Module):
    """Size- & shape-agnostic Bipartite Planet/Fleet Entity Transformer for AlphaZero Galcon.

    Input state tensor: (B, 32, P_max + 2*F_side, 1)
      - rows [0 .. P_max-1]:                   planet tokens
      - rows [P_max .. P_max+F_side-1]:        friendly fleet tokens (cur_player)
      - rows [P_max+F_side .. P_max+2*F_side]: enemy fleet tokens
      - channels 0..29: entity features (see GalconEnv::getEntityFeatures)
      - channels 30..31: P1 / P2 turn-indicator planes (used solely for turn_sign value flip)

    Outputs:
      - policy_logit: (B, pair_action_size) = 1 + P_max^2 (+ F_side*P_max if redir)
      - policy:       softmax(policy_logit, dim=1)
      - value:        (B, 1) in P1 perspective
      - pct_feat:     (B, C_p + 4, P_max, 1) when num_send_pcts > 1
    """

    def __init__(
        self,
        game_name: str,
        num_input_channels: int,
        input_channel_height: int,
        input_channel_width: int,
        num_hidden_channels: int,
        hidden_channel_height: int,
        hidden_channel_width: int,
        num_blocks: int,
        action_size: int,
        num_value_hidden_channels: int,
        discrete_value_size: int,
        max_planets: int = 64,
        max_fleets_per_side: int = 50,
        policy_head_embed_dim: int = 64,
        num_send_pcts: int = 1,
        pair_action_size: int = 0,
        pct_head_hidden_dim: int = 64,
    ):
        super(GalconEntityTransformerNetwork, self).__init__()
        self.game_name = game_name
        self.num_input_channels = int(num_input_channels)
        self.input_channel_height = int(input_channel_height)
        self.input_channel_width = int(input_channel_width)
        self.num_hidden_channels = int(num_hidden_channels)
        self.hidden_channel_height = int(hidden_channel_height)
        self.hidden_channel_width = int(hidden_channel_width)
        self.num_blocks = int(num_blocks)
        self.action_size = int(action_size)
        self.num_value_hidden_channels = int(num_value_hidden_channels)
        self.discrete_value_size = int(discrete_value_size)

        self.max_planets = int(max_planets)
        self.max_fleets_per_side = int(max_fleets_per_side)
        self.num_send_pcts = max(1, int(num_send_pcts))
        self.pair_action_size = int(pair_action_size) if int(pair_action_size) > 0 else int(action_size)
        self.has_pct_head = (self.num_send_pcts > 1)
        self.has_redirect = (self.pair_action_size > 1 + self.max_planets * self.max_planets)
        self.is_entity_transformer = True

        d_model = self.num_hidden_channels
        num_heads = 4
        if d_model % num_heads != 0:
            num_heads = 2 if (d_model % 2 == 0) else 1
        ffn_dim = 2 * d_model
        embed_dim = int(policy_head_embed_dim)
        self.embed_dim = embed_dim
        self.pair_scale = 1.0 / math.sqrt(float(embed_dim))

        # Node encoders: strictly exclude raw (x, y), raw (vx, vy), valid flag, and target_idx
        # Planet features: ch 3..29 -> 27 dims
        self.planet_in = nn.Sequential(
            nn.Linear(27, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # Fleet features: ch [3..9, 12, 14..19] -> 14 dims
        self.fleet_in = nn.Sequential(
            nn.Linear(14, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        self.layers = nn.ModuleList([
            BipartiteEntityLayer(d_model, num_heads, ffn_dim, pp_edge_dim=8, fp_edge_dim=9)
            for _ in range(self.num_blocks)
        ])
        self.final_norm_p = nn.LayerNorm(d_model)
        self.final_norm_f = nn.LayerNorm(d_model)

        # Policy head: planet send (u_i . v_j + s_i + t_j + mlp(e_pp))
        policy_ch = min(32, max(16, d_model))
        self.policy_ch = policy_ch
        self.p_policy_proj = nn.Linear(d_model, policy_ch)
        self.p_policy_norm = nn.LayerNorm(policy_ch)

        self.send_src_proj = nn.Linear(policy_ch, embed_dim)
        self.send_dst_proj = nn.Linear(policy_ch, embed_dim)
        self.send_src_bias = nn.Linear(policy_ch, 1)
        self.send_dst_bias = nn.Linear(policy_ch, 1)
        self.send_edge_mlp = nn.Sequential(
            nn.Linear(8, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

        # Redirect policy head: friendly fleet -> planet
        self.f_policy_proj = nn.Linear(d_model, policy_ch)
        self.f_policy_norm = nn.LayerNorm(policy_ch)
        self.redir_src_proj = nn.Linear(policy_ch, embed_dim)
        self.redir_dst_proj = nn.Linear(policy_ch, embed_dim)
        self.redir_src_bias = nn.Linear(policy_ch, 1)
        self.redir_dst_bias = nn.Linear(policy_ch, 1)
        self.redir_edge_mlp = nn.Sequential(
            nn.Linear(9, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

        # PASS logit from masked [mean_p, max_p, mean_f, max_f]
        pass_hidden = max(64, 2 * policy_ch)
        self.pass_fc1 = nn.Linear(4 * policy_ch, pass_hidden)
        self.pass_norm = nn.LayerNorm(pass_hidden)
        self.pass_fc2 = nn.Linear(pass_hidden, 1)

        # Conditional send-percentage head
        if self.has_pct_head:
            self.pct_head: Optional[EntityConditionalPercentageHead] = EntityConditionalPercentageHead(
                policy_head_channels=policy_ch,
                num_send_pcts=self.num_send_pcts,
                hidden_dim=int(pct_head_hidden_dim),
            )
        else:
            self.pct_head = None

        # Size-agnostic global-pool Value head from masked [mean_p, max_p, mean_f, max_f]
        self.val_fc1 = nn.Linear(4 * d_model, self.num_value_hidden_channels)
        self.val_norm = nn.LayerNorm(self.num_value_hidden_channels)
        self.val_fc2 = nn.Linear(self.num_value_hidden_channels, 1)

        # Zero-init dst projections, unary biases, edge logit MLPs, and pass output for uniform init
        nn.init.zeros_(self.send_dst_proj.weight)
        nn.init.zeros_(self.send_dst_proj.bias)
        nn.init.zeros_(self.send_src_bias.weight)
        nn.init.zeros_(self.send_src_bias.bias)
        nn.init.zeros_(self.send_dst_bias.weight)
        nn.init.zeros_(self.send_dst_bias.bias)
        nn.init.zeros_(self.send_edge_mlp[2].weight)
        nn.init.zeros_(self.send_edge_mlp[2].bias)

        nn.init.zeros_(self.redir_dst_proj.weight)
        nn.init.zeros_(self.redir_dst_proj.bias)
        nn.init.zeros_(self.redir_src_bias.weight)
        nn.init.zeros_(self.redir_src_bias.bias)
        nn.init.zeros_(self.redir_dst_bias.weight)
        nn.init.zeros_(self.redir_dst_bias.bias)
        nn.init.zeros_(self.redir_edge_mlp[2].weight)
        nn.init.zeros_(self.redir_edge_mlp[2].bias)

        nn.init.zeros_(self.pass_fc2.weight)
        nn.init.zeros_(self.pass_fc2.bias)

    @torch.jit.export
    def get_type_name(self) -> str:
        return "alphazero"

    @torch.jit.export
    def get_game_name(self) -> str:
        return self.game_name

    @torch.jit.export
    def get_num_input_channels(self) -> int:
        return self.num_input_channels

    @torch.jit.export
    def get_input_channel_height(self) -> int:
        return self.input_channel_height

    @torch.jit.export
    def get_input_channel_width(self) -> int:
        return self.input_channel_width

    @torch.jit.export
    def get_num_hidden_channels(self) -> int:
        return self.num_hidden_channels

    @torch.jit.export
    def get_hidden_channel_height(self) -> int:
        return self.hidden_channel_height

    @torch.jit.export
    def get_hidden_channel_width(self) -> int:
        return self.hidden_channel_width

    @torch.jit.export
    def get_num_blocks(self) -> int:
        return self.num_blocks

    @torch.jit.export
    def get_action_size(self) -> int:
        return self.action_size

    @torch.jit.export
    def get_num_value_hidden_channels(self) -> int:
        return self.num_value_hidden_channels

    @torch.jit.export
    def get_discrete_value_size(self) -> int:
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

    def _masked_mean_max(self, x: torch.Tensor, valid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        vf = valid.to(x.dtype)
        cnt = vf.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean_v = (x * vf.unsqueeze(-1)).sum(dim=1) / cnt
        neg_inf = torch.full_like(x, -1.0e9)
        max_raw = torch.where(valid.unsqueeze(-1), x, neg_inf).amax(dim=1)
        has_any = (valid.sum(dim=1, keepdim=True) > 0).to(x.dtype)
        return mean_v, max_raw * has_any

    def forward(self, state: torch.Tensor) -> Dict[str, torch.Tensor]:
        bsz = state.shape[0]
        device = state.device
        dtype = state.dtype
        p_max = self.max_planets
        f_side = self.max_fleets_per_side

        turn_sign = (state[:, -2, 0, 0] - state[:, -1, 0, 0]).unsqueeze(1)
        ent = state[:, :30, :, 0].transpose(1, 2)  # (B, P_max + 2*F_side, 30)

        p_full = ent[:, :p_max, :]
        f_own_full = ent[:, p_max:p_max + f_side, :]
        f_ene_full = ent[:, p_max + f_side:p_max + 2 * f_side, :]

        p_valid_full = p_full[:, :, 0] > 0.5
        f_own_valid_full = f_own_full[:, :, 0] > 0.5
        f_ene_valid_full = f_ene_full[:, :, 0] > 0.5

        # Dynamic slicing to max active entities in this batch (contiguous slots 0..count-1)
        p_act = int(p_valid_full.sum(dim=1).max().item())
        if p_act < 1:
            p_act = 1
        f_own_act = int(f_own_valid_full.sum(dim=1).max().item())
        f_ene_act = int(f_ene_valid_full.sum(dim=1).max().item())
        f_act = f_own_act + f_ene_act
        has_fleets = f_act > 0

        p_raw = p_full[:, :p_act, :]
        p_valid = p_valid_full[:, :p_act]
        p_valid_f = p_valid.to(dtype)

        # Planet pairwise geometry (B, P_act, P_act)
        px = p_raw[:, :, 1]
        py = p_raw[:, :, 2]
        pr = p_raw[:, :, 8]
        dx_pp = px.unsqueeze(1) - px.unsqueeze(2)    # x_j - x_i
        dy_pp = py.unsqueeze(1) - py.unsqueeze(2)    # y_j - y_i
        dist_pp = torch.sqrt(dx_pp * dx_pp + dy_pp * dy_pp + 1.0e-8)
        flight_pp = torch.clamp(4.0 * dist_pp - pr.unsqueeze(2) - pr.unsqueeze(1), min=0.0)
        log_eta_pp = torch.log1p(flight_pp) / 3.0
        inv_eta_pp = 1.0 / (1.0 + 0.5 * flight_pp)
        pp_valid = p_valid.unsqueeze(2) & p_valid.unsqueeze(1)
        pp_valid_f = pp_valid.to(dtype)
        map_diam = (dist_pp * pp_valid_f).amax(dim=(-2, -1), keepdim=True).clamp_min(1.0e-3)
        dist_rel_pp = dist_pp / map_diam
        eye_p = torch.eye(p_act, device=device, dtype=dtype).unsqueeze(0).expand(bsz, -1, -1)
        e_pp = torch.stack(
            [dx_pp, dy_pp, dist_pp, log_eta_pp, inv_eta_pp, dist_rel_pp, eye_p, pp_valid_f],
            dim=-1,
        )
        d_pp = 0.25 * flight_pp  # 1.0 per 4 seconds of flight

        # Embed planets (exclude ch 0 valid and ch 1, 2 raw x/y)
        h_p = self.planet_in(p_raw[:, :, 3:30]) * p_valid_f.unsqueeze(-1)

        if has_fleets:
            if f_own_act > 0 and f_ene_act > 0:
                f_raw = torch.cat([f_own_full[:, :f_own_act, :], f_ene_full[:, :f_ene_act, :]], dim=1)
                f_valid = torch.cat([f_own_valid_full[:, :f_own_act], f_ene_valid_full[:, :f_ene_act]], dim=1)
            elif f_own_act > 0:
                f_raw = f_own_full[:, :f_own_act, :]
                f_valid = f_own_valid_full[:, :f_own_act]
            else:
                f_raw = f_ene_full[:, :f_ene_act, :]
                f_valid = f_ene_valid_full[:, :f_ene_act]
            f_valid_f = f_valid.to(dtype)

            fx = f_raw[:, :, 1]
            fy = f_raw[:, :, 2]
            fvx = f_raw[:, :, 10]
            fvy = f_raw[:, :, 11]
            ftgt = f_raw[:, :, 13].round().to(torch.long)

            # Fleet -> Planet edges (B, F_act, P_act)
            dx_fp = px.unsqueeze(1) - fx.unsqueeze(2)
            dy_fp = py.unsqueeze(1) - fy.unsqueeze(2)
            dist_fp = torch.sqrt(dx_fp * dx_fp + dy_fp * dy_fp + 1.0e-8)
            ux_fp = dx_fp / dist_fp
            uy_fp = dy_fp / dist_fp
            flight_fp = torch.clamp(4.0 * dist_fp - pr.unsqueeze(1) - 0.15, min=0.0)
            log_eta_fp = torch.log1p(flight_fp) / 3.0
            inv_eta_fp = 1.0 / (1.0 + 0.5 * flight_fp)
            dist_rel_fp = dist_fp / map_diam
            cos_align = fvx.unsqueeze(2) * ux_fp + fvy.unsqueeze(2) * uy_fp
            sin_align = fvx.unsqueeze(2) * uy_fp - fvy.unsqueeze(2) * ux_fp
            p_idx = torch.arange(p_act, device=device, dtype=torch.long).view(1, 1, p_act)
            is_tgt = (ftgt.unsqueeze(2) == p_idx).to(dtype) * f_valid_f.unsqueeze(2)

            e_fp = torch.stack(
                [dx_fp, dy_fp, dist_fp, log_eta_fp, inv_eta_fp, dist_rel_fp, cos_align, sin_align, is_tgt],
                dim=-1,
            )
            e_pf = e_fp.transpose(1, 2).contiguous()
            d_fp = 0.25 * flight_fp
            d_pf = d_fp.transpose(1, 2).contiguous()

            # Embed fleets: ch [3..9, 12, 14..19] (14 dims; excludes x, y, vx, vy, target_idx)
            f_node_feat = torch.cat(
                [f_raw[:, :, 3:10], f_raw[:, :, 12:13], f_raw[:, :, 14:20]],
                dim=-1,
            )
            h_f = self.fleet_in(f_node_feat) * f_valid_f.unsqueeze(-1)
        else:
            f_valid = torch.zeros((bsz, 1), device=device, dtype=torch.bool)
            h_f = torch.zeros((bsz, 1, self.num_hidden_channels), device=device, dtype=dtype)
            e_fp = torch.zeros((bsz, 1, p_act, 9), device=device, dtype=dtype)
            e_pf = torch.zeros((bsz, p_act, 1, 9), device=device, dtype=dtype)
            d_fp = torch.zeros((bsz, 1, p_act), device=device, dtype=dtype)
            d_pf = torch.zeros((bsz, p_act, 1), device=device, dtype=dtype)

        # Bipartite Transformer trunk
        for layer in self.layers:
            h_p, h_f = layer(h_p, h_f, e_pp, d_pp, e_fp, e_pf, d_fp, d_pf, p_valid, f_valid, has_fleets)

        h_p = self.final_norm_p(h_p) * p_valid_f.unsqueeze(-1)
        if has_fleets:
            h_f = self.final_norm_f(h_f) * f_valid.to(dtype).unsqueeze(-1)

        # Policy features
        p_pol = F.relu(self.p_policy_norm(self.p_policy_proj(h_p))) * p_valid_f.unsqueeze(-1)
        p_pol_mean, p_pol_max = self._masked_mean_max(p_pol, p_valid)

        if has_fleets:
            f_pol = F.relu(self.f_policy_norm(self.f_policy_proj(h_f))) * f_valid.to(dtype).unsqueeze(-1)
            f_pol_mean, f_pol_max = self._masked_mean_max(f_pol, f_valid)
        else:
            f_pol = torch.zeros((bsz, 1, self.policy_ch), device=device, dtype=dtype)
            f_pol_mean = torch.zeros((bsz, self.policy_ch), device=device, dtype=dtype)
            f_pol_max = torch.zeros((bsz, self.policy_ch), device=device, dtype=dtype)

        # PASS logit
        pass_in = torch.cat([p_pol_mean, p_pol_max, f_pol_mean, f_pol_max], dim=-1)
        pass_logit = self.pass_fc2(F.relu(self.pass_norm(self.pass_fc1(pass_in))))  # (B, 1)

        # Planet send pair logits (B, P_act, P_act) -> scatter into (B, P_max, P_max)
        u_send = self.send_src_proj(p_pol)
        v_send = self.send_dst_proj(p_pol)
        send_act = (
            torch.matmul(u_send, v_send.transpose(-2, -1)) * self.pair_scale
            + self.send_src_bias(p_pol)
            + self.send_dst_bias(p_pol).transpose(-2, -1)
            + self.send_edge_mlp(e_pp).squeeze(-1)
        )
        # Mask invalid planet pairs, non-owned sources, and self-sends
        p_own_mine = p_valid & (p_raw[:, :, 3] > 0.5)
        send_valid = p_own_mine.unsqueeze(2) & p_valid.unsqueeze(1) & (eye_p < 0.5)
        send_act = send_act.masked_fill(~send_valid, -1.0e4)

        send_full = torch.full((bsz, p_max, p_max), -1.0e4, device=device, dtype=dtype)
        send_full[:, :p_act, :p_act] = send_act
        send_flat = send_full.reshape(bsz, p_max * p_max)

        if self.has_redirect:
            redir_full = torch.full((bsz, f_side, p_max), -1.0e4, device=device, dtype=dtype)
            if f_own_act > 0:
                f_own_pol = f_pol[:, :f_own_act, :]
                e_fp_own = e_fp[:, :f_own_act, :, :]
                u_red = self.redir_src_proj(f_own_pol)
                v_red = self.redir_dst_proj(p_pol)
                redir_act = (
                    torch.matmul(u_red, v_red.transpose(-2, -1)) * self.pair_scale
                    + self.redir_src_bias(f_own_pol)
                    + self.redir_dst_bias(p_pol).transpose(-2, -1)
                    + self.redir_edge_mlp(e_fp_own).squeeze(-1)
                )
                f_own_v = f_valid[:, :f_own_act]
                # Forbid invalid fleet/planet pairs and no-op redirect to current target
                is_tgt_own = e_fp_own[:, :, :, 8] > 0.5
                redir_valid = f_own_v.unsqueeze(2) & p_valid.unsqueeze(1) & (~is_tgt_own)
                redir_act = redir_act.masked_fill(~redir_valid, -1.0e4)
                redir_full[:, :f_own_act, :p_act] = redir_act
            policy_logit = torch.cat([pass_logit, send_flat, redir_full.reshape(bsz, f_side * p_max)], dim=-1)
        else:
            policy_logit = torch.cat([pass_logit, send_flat], dim=-1)

        policy = torch.softmax(policy_logit, dim=1)

        # Value head (size-agnostic masked global pooling)
        hp_mean, hp_max = self._masked_mean_max(h_p, p_valid)
        if has_fleets:
            hf_mean, hf_max = self._masked_mean_max(h_f, f_valid)
        else:
            hf_mean = torch.zeros((bsz, self.num_hidden_channels), device=device, dtype=dtype)
            hf_max = torch.zeros((bsz, self.num_hidden_channels), device=device, dtype=dtype)
        val_in = torch.cat([hp_mean, hp_max, hf_mean, hf_max], dim=-1)
        val_h = F.relu(self.val_norm(self.val_fc1(val_in)))
        value = torch.tanh(self.val_fc2(val_h)) * turn_sign

        out: Dict[str, torch.Tensor] = {
            "policy_logit": policy_logit,
            "policy": policy,
            "value": value,
        }
        if self.has_pct_head:
            # Pack (B, policy_ch + 4, P_max, 1): [p_pol, valid, x_norm, y_norm, radius_sec]
            pct_feat = torch.zeros((bsz, self.policy_ch + 4, p_max, 1), device=device, dtype=dtype)
            pct_feat[:, :self.policy_ch, :p_act, 0] = p_pol.transpose(1, 2)
            pct_feat[:, self.policy_ch, :p_act, 0] = p_valid_f
            pct_feat[:, self.policy_ch + 1, :p_act, 0] = px
            pct_feat[:, self.policy_ch + 2, :p_act, 0] = py
            pct_feat[:, self.policy_ch + 3, :p_act, 0] = pr
            out["pct_feat"] = pct_feat
        return out
