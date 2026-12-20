"""
model_v7_plus_v2.py — Self-Contained V7-Plus V2 Models (Strict P-Decoupled Monotonic Heads + Ablations)
=======================================================================================================
Key upgrades over frozen Model_v7_plus.py (100% backward-compatible options):
  1. Strict pressure-decoupled monotonic heads (mathematically provable dx1/dP > 0 for ALL P >= 0):
       - head_type='rational_1p_mono':
           Removes P and Pr from state branch (uses only [T, Tr, omega]).
           s = Softplus(f_theta(cat, ani, ref, T, Tr, omega, desc)) > 0,  ds/dP == 0
           x1_hat = (P * s) / (1 + P * s)
           => x1_hat(0) = 0,  0 <= x1_hat < 1,  dx1_hat/dP = s / (1 + P*s)^2 > 0  strictly.
       - head_type='rational_1p_mono_n':
           2-parameter Sips-like P-decoupled monotonic head:
           s = Softplus(raw_s) > 0,  n = 0.5 + 1.5 * sigmoid(raw_n) in (0.5, 2.0),  ds/dP == dn/dP == 0
           With eps = 1e-12 shift for exact zero at P=0 and finite autograd at P=0:
           u = (max(P,0) * s + eps)^n - eps^n,  x1_hat = u / (1 + u)
           => x1_hat(0) = 0,  0 <= x1_hat < 1,  dx1_hat/dP > 0  strictly for all P >= 0.
  2. inter_use_residual: bool = True (set False to test attention-collapse hypothesis C1_F4_NoInterRes).
  3. Tracks intramolecular encoder activation sparsity (dead_relu_ratio) when diagnostics are requested.
  4. Tabular MLP_ANN_2022 baseline (Asensio-Delgado 2022 style) supporting both unconstrained ('affine')
     and P-decoupled monotonic ('rational_1p_mono') output heads.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool

NUM_ATOM_TYPE = 119
NUM_HBRID = 8
NUM_ARO = 2
NUM_DEGREE = 7
NUM_CHARGE = 3
NUM_ENEG = 8
NUM_RADIUS = 8

NUM_BOND_TYPE = 5
NUM_BOND_RING = 2
NUM_BOND_AROMATIC = 2
NUM_BOND_STEREO = 6

# Column indices inside THERMO5 state = [T, P, Tr, Pr, omega]
NO_P_STATE_POS = (0, 2, 4)  # [T, Tr, omega] — strictly excludes P (1) and Pr (3)


def _make_gatv2_layer(in_dim: int, out_dim: int, heads: int, concat: bool, edge_dim: int, add_self_loops: bool = True):
    if concat:
        if out_dim % heads != 0:
            raise ValueError(f"out_dim={out_dim} must be divisible by heads={heads} when concat=True")
        head_dim = out_dim // heads
    else:
        head_dim = out_dim
    return GATv2Conv(in_dim, head_dim, heads=heads, concat=concat, edge_dim=edge_dim, add_self_loops=add_self_loops)


def _make_norm(norm_type: str, dim: int) -> nn.Module:
    if norm_type == "layernorm":
        return nn.LayerNorm(dim)
    if norm_type == "batchnorm":
        return nn.BatchNorm1d(dim)
    raise ValueError(f"Unknown norm_type='{norm_type}'")


def _make_act(act_type: str) -> nn.Module:
    if act_type == "relu":
        return nn.ReLU()
    if act_type == "silu":
        return nn.SiLU()
    if act_type == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unknown act_type='{act_type}'")


class _MolGATStackV2(nn.Module):
    """Configurable 3-layer GATv2 intramolecular encoder + global mean pooling + optional zero-rate stats."""

    def __init__(
        self,
        in_dim: int,
        dims: tuple[int, int, int],
        heads: int,
        concat: bool,
        edge_dim: int,
        dropout_rate: float,
        act_type: str = "relu",
        norm_type: str = "none",
        use_residual: bool = False,
    ):
        super().__init__()
        d1, d2, d3 = dims
        self.l1 = _make_gatv2_layer(in_dim, d1, heads=heads, concat=concat, edge_dim=edge_dim)
        self.l2 = _make_gatv2_layer(d1, d2, heads=heads, concat=concat, edge_dim=edge_dim)
        self.l3 = _make_gatv2_layer(d2, d3, heads=heads, concat=concat, edge_dim=edge_dim)
        self.act = _make_act(act_type)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.use_residual = use_residual

        if norm_type == "layernorm":
            self.norm1 = nn.LayerNorm(d1)
            self.norm2 = nn.LayerNorm(d2)
            self.norm3 = nn.LayerNorm(d3)
        elif norm_type == "none":
            self.norm1 = nn.Identity()
            self.norm2 = nn.Identity()
            self.norm3 = nn.Identity()
        else:
            raise ValueError(f"Unknown mol norm_type='{norm_type}'")

        if use_residual:
            self.res1 = nn.Identity() if in_dim == d1 else nn.Linear(in_dim, d1)
            self.res2 = nn.Identity() if d1 == d2 else nn.Linear(d1, d2)
            self.res3 = nn.Identity() if d2 == d3 else nn.Linear(d2, d3)
        else:
            self.res1 = self.res2 = self.res3 = None

        self.last_zero_frac: float | None = None

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        e: torch.Tensor,
        batch: torch.Tensor,
        track_stats: bool = False,
    ) -> torch.Tensor:
        a1 = self.act(self.l1(h, edge_index, edge_attr=e))
        x1 = self.dropout(a1)
        x1 = self.norm1(self.res1(h) + x1) if self.use_residual else self.norm1(x1)
        a2 = self.act(self.l2(x1, edge_index, edge_attr=e))
        x2 = self.dropout(a2)
        x2 = self.norm2(self.res2(x1) + x2) if self.use_residual else self.norm2(x2)
        a3 = self.act(self.l3(x2, edge_index, edge_attr=e))
        x3 = self.dropout(a3)
        x3 = self.norm3(self.res3(x2) + x3) if self.use_residual else self.norm3(x3)
        if track_stats:
            z1 = float((a1 == 0).float().mean().item())
            z2 = float((a2 == 0).float().mean().item())
            z3 = float((a3 == 0).float().mean().item())
            self.last_zero_frac = (z1 + z2 + z3) / 3.0
        return global_mean_pool(x3, batch)


class IL_GAT_v7_Plus_V2(nn.Module):
    def __init__(self, args: dict | None = None):
        super().__init__()
        self.args = args or {}
        self.emb_dim = int(self.args.get("emb_dim", 128))
        self.enc_dims = tuple(self.args.get("enc_dims", (128, 256, 128)))
        self.hidden_dim = int(self.enc_dims[2])
        self.heads = int(self.args.get("heads", 4))
        self.concat = bool(self.args.get("concat", True))
        self.share_encoder = bool(self.args.get("share_encoder", True))
        self.dropout_rate = float(self.args.get("dropout_rate", 0.2))
        self.norm_type = str(self.args.get("norm_type", "layernorm"))
        self.init_embeddings = str(self.args.get("init_embeddings", "xavier"))

        self.raw_state_dim = int(self.args.get("state_dim", 5))
        self.desc_dim = int(self.args.get("desc_dim", 7))
        self.desc_dropout_p = float(self.args.get("desc_dropout_p", 0.25))
        self.inverted_moddrop = bool(self.args.get("inverted_moddrop", True))

        self.head_type = str(self.args.get("head_type", "rational_1p_mono"))
        self.decouple_p = self.head_type in ("rational_1p_mono", "rational_1p_mono_n")
        if self.decouple_p:
            if self.raw_state_dim != 5:
                raise ValueError(f"P-decoupled head expects raw state_dim=5 ([T,P,Tr,Pr,omega]), got {self.raw_state_dim}")
            self.eff_state_dim = len(NO_P_STATE_POS)  # 3: [T, Tr, omega]
        else:
            self.eff_state_dim = self.raw_state_dim

        self.fusion_mode = str(self.args.get("fusion_mode", "balanced"))
        self.fusion_graph_dim = int(self.args.get("fusion_graph_dim", 64))
        self.fusion_state_dim = int(self.args.get("fusion_state_dim", 32))
        self.fusion_desc_dim = int(self.args.get("fusion_desc_dim", 32))

        self.inter_add_self_loops = bool(self.args.get("inter_add_self_loops", False))
        self.inter_use_residual = bool(self.args.get("inter_use_residual", True))
        self.mol_act = str(self.args.get("mol_act", "relu"))
        self.mol_norm = str(self.args.get("mol_norm", "none"))
        self.mol_residual = bool(self.args.get("mol_residual", False))
        self.inter_act = str(self.args.get("inter_act", "relu"))
        self.head_mlp_dims = tuple(self.args.get("head_mlp_dims", (256, 128)))
        self.head_dropouts = tuple(self.args.get("head_dropouts", (0.2, 0.1)))

        # Embeddings
        self.x_embedding1 = nn.Embedding(NUM_ATOM_TYPE, self.emb_dim)
        self.x_embedding2 = nn.Embedding(NUM_HBRID, self.emb_dim)
        self.x_embedding3 = nn.Embedding(NUM_ARO, self.emb_dim)
        self.x_embedding4 = nn.Embedding(NUM_DEGREE, self.emb_dim)
        self.x_embedding5 = nn.Embedding(NUM_CHARGE, self.emb_dim)
        self.x_embedding6 = nn.Embedding(NUM_ENEG, self.emb_dim)
        self.x_embedding7 = nn.Embedding(NUM_RADIUS, self.emb_dim)

        self.edge_embedding1 = nn.Embedding(NUM_BOND_TYPE, self.emb_dim)
        self.edge_embedding2 = nn.Embedding(NUM_BOND_RING, self.emb_dim)
        self.edge_embedding3 = nn.Embedding(NUM_BOND_AROMATIC, self.emb_dim)
        self.edge_embedding4 = nn.Embedding(NUM_BOND_STEREO, self.emb_dim)
        self.mol_embedding = nn.Embedding(3, self.emb_dim)

        # Intramolecular encoders
        self.il_encoder = _MolGATStackV2(
            self.emb_dim, self.enc_dims, self.heads, self.concat, self.emb_dim, self.dropout_rate,
            act_type=self.mol_act, norm_type=self.mol_norm, use_residual=self.mol_residual,
        )
        self.ref_encoder = None if self.share_encoder else _MolGATStackV2(
            self.emb_dim, self.enc_dims, self.heads, self.concat, self.emb_dim, self.dropout_rate,
            act_type=self.mol_act, norm_type=self.mol_norm, use_residual=self.mol_residual,
        )
        self.act = _make_act(self.inter_act)

        # 3-Node intermolecular interaction graph
        self.inter_edge_embed = nn.Embedding(3, self.hidden_dim)
        self.inter_conv = _make_gatv2_layer(
            self.hidden_dim, self.hidden_dim, heads=self.heads, concat=self.concat,
            edge_dim=self.hidden_dim, add_self_loops=self.inter_add_self_loops,
        )
        self.inter_norm = nn.LayerNorm(self.hidden_dim)

        self.register_buffer("base_src", torch.tensor([0, 1, 0, 2, 1, 2], dtype=torch.long), persistent=False)
        self.register_buffer("base_dst", torch.tensor([1, 0, 2, 0, 2, 1], dtype=torch.long), persistent=False)
        self.register_buffer("base_type", torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long), persistent=False)
        self.register_buffer("no_p_idx", torch.tensor(NO_P_STATE_POS, dtype=torch.long), persistent=False)

        self.sys_proj = nn.Sequential(
            nn.Linear(self.hidden_dim * 3, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.1),
        )

        if self.init_embeddings == "xavier":
            for emb in (
                self.x_embedding1, self.x_embedding2, self.x_embedding3, self.x_embedding4,
                self.x_embedding5, self.x_embedding6, self.x_embedding7,
                self.edge_embedding1, self.edge_embedding2, self.edge_embedding3, self.edge_embedding4,
                self.mol_embedding, self.inter_edge_embed,
            ):
                nn.init.xavier_uniform_(emb.weight.data)

        # Balanced fusion
        if self.fusion_mode != "balanced":
            raise ValueError(f"V2 supports fusion_mode='balanced', got '{self.fusion_mode}'")
        self.graph_proj = nn.Sequential(
            nn.Linear(self.hidden_dim, self.fusion_graph_dim),
            nn.LayerNorm(self.fusion_graph_dim),
            nn.SiLU(),
        )
        self.state_proj = nn.Sequential(
            nn.Linear(self.eff_state_dim, self.fusion_state_dim),
            nn.LayerNorm(self.fusion_state_dim),
            nn.SiLU(),
        )
        if self.desc_dim > 0:
            self.desc_proj = nn.Sequential(
                nn.Linear(self.desc_dim, self.fusion_desc_dim),
                nn.LayerNorm(self.fusion_desc_dim),
                nn.SiLU(),
            )
            head_in_dim = self.fusion_graph_dim + self.fusion_state_dim + self.fusion_desc_dim
        else:
            self.desc_proj = None
            head_in_dim = self.fusion_graph_dim + self.fusion_state_dim

        out_dim = 2 if self.head_type == "rational_1p_mono_n" else 1
        h1, h2 = self.head_mlp_dims
        d1, d2 = self.head_dropouts
        self.head = nn.Sequential(
            nn.Linear(head_in_dim, h1),
            _make_norm(self.norm_type, h1),
            nn.ReLU(),
            nn.Dropout(p=d1),
            nn.Linear(h1, h2),
            _make_norm(self.norm_type, h2),
            nn.ReLU(),
            nn.Dropout(p=d2),
            nn.Linear(h2, out_dim),
        )

        self._last_inter_attention = None
        self._last_comp_stds: tuple[float, float, float] | None = None
        self._last_zero_fracs: list[float] = []

    def _embed_graph(self, data, mol_type_idx: int):
        h = (
            self.x_embedding1(data.x[:, 0])
            + self.x_embedding2(data.x[:, 1])
            + self.x_embedding3(data.x[:, 2])
            + self.x_embedding4(data.x[:, 3])
            + self.x_embedding5(data.x[:, 4])
            + self.x_embedding6(data.x[:, 5])
            + self.x_embedding7(data.x[:, 6])
        )
        mol_idx_t = torch.full((1,), mol_type_idx, dtype=torch.long, device=data.x.device)
        h = h + self.mol_embedding(mol_idx_t)
        e = (
            self.edge_embedding1(data.edge_attr[:, 0])
            + self.edge_embedding2(data.edge_attr[:, 1])
            + self.edge_embedding3(data.edge_attr[:, 2])
        )
        if data.edge_attr.size(1) >= 4:
            e = e + self.edge_embedding4(data.edge_attr[:, 3])
        return h, e

    def _encode_component(self, data, mol_type_idx: int, track_stats: bool = False) -> torch.Tensor:
        h, e = self._embed_graph(data, mol_type_idx)
        enc = self.ref_encoder if (mol_type_idx == 2 and self.ref_encoder is not None) else self.il_encoder
        out = enc(h, data.edge_index, e, data.batch, track_stats=track_stats)
        if track_stats and enc.last_zero_frac is not None:
            self._last_zero_fracs.append(enc.last_zero_frac)
        return out

    def _build_interaction_graph(
        self,
        h_cat: torch.Tensor,
        h_ani: torch.Tensor,
        h_ref: torch.Tensor,
        return_attention: bool = False,
    ):
        B = h_cat.size(0)
        device = h_cat.device
        h_nodes = torch.stack([h_cat, h_ani, h_ref], dim=1).view(B * 3, self.hidden_dim)
        offsets = (torch.arange(B, device=device) * 3).unsqueeze(1)
        src = (self.base_src.unsqueeze(0) + offsets).view(-1)
        dst = (self.base_dst.unsqueeze(0) + offsets).view(-1)
        edge_types = self.base_type.repeat(B)
        inter_edge_index = torch.stack([src, dst], dim=0)
        inter_edge_attr = self.inter_edge_embed(edge_types)

        if return_attention:
            h_upd, attn = self.inter_conv(
                h_nodes, inter_edge_index, edge_attr=inter_edge_attr, return_attention_weights=True
            )
            self._last_inter_attention = attn
        else:
            h_upd = self.inter_conv(h_nodes, inter_edge_index, edge_attr=inter_edge_attr)

        h_upd = self.act(h_upd)
        if self.inter_use_residual:
            h_upd = self.inter_norm(h_nodes + h_upd)
        else:
            h_upd = self.inter_norm(h_upd)
        h_mol = h_upd.view(B, 3, self.hidden_dim)
        return h_mol[:, 0, :], h_mol[:, 1, :], h_mol[:, 2, :]

    def forward(
        self,
        batch_data: dict,
        override_mask_desc: float | None = None,
        override_zero_graph: bool = False,
        override_shuffle_graph: bool = False,
        return_attention: bool = False,
        track_stats: bool = False,
    ) -> torch.Tensor:
        state_full = batch_data["state"]
        desc = batch_data["desc"]
        B = state_full.size(0)

        # Strictly strip P & Pr columns inside forward for P-decoupled monotonic heads
        state = state_full.index_select(dim=1, index=self.no_p_idx) if self.decouple_p else state_full

        if track_stats:
            self._last_zero_fracs = []
        h_cat = self._encode_component(batch_data["cat"], 0, track_stats=track_stats)
        h_ani = self._encode_component(batch_data["ani"], 1, track_stats=track_stats)
        h_ref = self._encode_component(batch_data["ref"], 2, track_stats=track_stats)

        if track_stats and B > 1:
            self._last_comp_stds = (
                float(h_cat.std(dim=0).mean().item()),
                float(h_ani.std(dim=0).mean().item()),
                float(h_ref.std(dim=0).mean().item()),
            )

        if override_shuffle_graph and B > 1:
            perm = torch.roll(torch.arange(B, device=state.device), shifts=max(1, B // 2))
            h_cat, h_ani, h_ref = h_cat[perm], h_ani[perm], h_ref[perm]

        h_cat_p, h_ani_p, h_ref_p = self._build_interaction_graph(
            h_cat, h_ani, h_ref, return_attention=return_attention
        )
        h_sys = self.sys_proj(torch.cat([h_cat_p, h_ani_p, h_ref_p], dim=-1))
        if override_zero_graph:
            h_sys = torch.zeros_like(h_sys)

        g_branch = (
            torch.zeros((B, self.fusion_graph_dim), device=state.device, dtype=state.dtype)
            if override_zero_graph
            else self.graph_proj(h_sys)
        )
        s_branch = self.state_proj(state)

        if self.desc_dim > 0:
            d_branch = self.desc_proj(desc)
            if self.training and self.desc_dropout_p > 0.0:
                mask = (torch.rand(B, 1, device=d_branch.device) >= self.desc_dropout_p).float()
                if self.inverted_moddrop:
                    mask = mask / (1.0 - self.desc_dropout_p)
                d_branch = d_branch * mask
            elif override_mask_desc is not None:
                d_branch = d_branch * override_mask_desc
            fused = torch.cat([g_branch, s_branch, d_branch], dim=-1)
        else:
            fused = torch.cat([g_branch, s_branch], dim=-1)

        out = self.head(fused)
        if self.head_type == "affine":
            return out.squeeze(-1)

        p_raw = batch_data["p_raw"].to(out.device, dtype=out.dtype).view(-1)
        p_raw = torch.where(p_raw >= 0.0, p_raw, torch.zeros_like(p_raw))
        if self.head_type in ("rational_1p", "rational_1p_mono"):
            s = F.softplus(out.squeeze(-1))
            ps = p_raw * s
            return ps / (1.0 + ps)
        if self.head_type == "rational_1p_mono_n":
            s = F.softplus(out[:, 0])
            n = 0.5 + 1.5 * torch.sigmoid(out[:, 1])
            eps = 1e-12
            ps = p_raw * s
            # Exact zero at P=0, finite strictly positive derivative w.r.t. P for all P >= 0
            u = torch.pow(ps + eps, n) - (eps ** n)
            return u / (1.0 + u)
        if self.head_type == "henry":
            s = F.softplus(out.squeeze(-1))
            return p_raw * s

        raise ValueError(f"Unsupported head_type='{self.head_type}'")


class MLP_ANN_2022(nn.Module):
    """Asensio-Delgado (2022)-style tabular ANN benchmark on mreduced_12 features."""

    def __init__(
        self,
        in_dim: int = 12,
        hidden_dims: tuple[int, ...] = (128, 64, 32),
        dropout: float = 0.1,
        act_type: str = "tanh",
        head_type: str = "affine",
    ):
        super().__init__()
        self.head_type = head_type
        self.decouple_p = (head_type == "rational_1p_mono")
        # For mreduced_12: [T(0), P(1), Tr(2), Pr(3), omega(4), desc(5..11)]
        keep_idx = [0, 2, 4, 5, 6, 7, 8, 9, 10, 11] if self.decouple_p else list(range(in_dim))
        self.register_buffer("keep_idx", torch.tensor(keep_idx, dtype=torch.long), persistent=False)

        layers: list[nn.Module] = []
        d_prev = len(keep_idx)
        for h in hidden_dims:
            layers.extend([nn.Linear(d_prev, h), _make_act(act_type), nn.Dropout(dropout)])
            d_prev = h
        layers.append(nn.Linear(d_prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, p_raw: torch.Tensor | None = None) -> torch.Tensor:
        x_in = x.index_select(dim=1, index=self.keep_idx) if self.decouple_p else x
        raw = self.net(x_in).squeeze(-1)
        if self.head_type == "affine":
            return raw
        assert p_raw is not None
        p_pos = p_raw.to(raw.device, dtype=raw.dtype).view(-1)
        p_pos = torch.where(p_pos >= 0.0, p_pos, torch.zeros_like(p_pos))
        s = F.softplus(raw)
        ps = p_pos * s
        return ps / (1.0 + ps)
