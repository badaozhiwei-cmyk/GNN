"""
Model_v7_plus.py — Upgraded V7-Plus Architecture with Capacity Controls, Physics Heads & ModDrop Isolation
=============================================================================================================
Supports exact legacy Anchor (P0: 29.26M, dual encoder, BN) alongside slim shared-encoder V7-Plus variants:
  - Shared intramolecular GATv2 encoder (matching V6 / Rittig 2023) vs dual encoder
  - Concat=False (Medium 1.26M) vs Concat=True (UltraSlim ~216k)
  - Xavier embedding initialization & LayerNorm stability
  - 3-node SolvGNN intermolecular interaction with optional add_self_loops=False & attention export
  - Isolated state vs desc normalization so inverted-scale ModDrop on desc never distorts state features
  - Physical heads: 'affine', 'henry' (P*Softplus(s)), 'rational_1p' (P*s/(1+P*s)), 'res_physics'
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
    raise ValueError(f"Unknown act_type='{act_type}'")


class _MolGATStack(nn.Module):
    """Configurable 3-layer GATv2 intramolecular encoder + global mean pooling."""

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

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, e: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        x1 = self.dropout(self.act(self.l1(h, edge_index, edge_attr=e)))
        x1 = self.norm1(self.res1(h) + x1) if self.use_residual else self.norm1(x1)
        x2 = self.dropout(self.act(self.l2(x1, edge_index, edge_attr=e)))
        x2 = self.norm2(self.res2(x1) + x2) if self.use_residual else self.norm2(x2)
        x3 = self.dropout(self.act(self.l3(x2, edge_index, edge_attr=e)))
        x3 = self.norm3(self.res3(x2) + x3) if self.use_residual else self.norm3(x3)
        return global_mean_pool(x3, batch)


class IL_GAT_v7_Plus(nn.Module):
    def __init__(self, args: dict | None = None):
        super().__init__()
        self.args = args or {}
        self.emb_dim = int(self.args.get("emb_dim", 128))
        self.enc_dims = tuple(self.args.get("enc_dims", (128, 256, 128)))
        self.hidden_dim = int(self.enc_dims[2])
        self.heads = int(self.args.get("heads", 4))
        self.concat = bool(self.args.get("concat", False))
        self.share_encoder = bool(self.args.get("share_encoder", True))
        self.dropout_rate = float(self.args.get("dropout_rate", 0.2))
        self.norm_type = str(self.args.get("norm_type", "layernorm"))
        self.init_embeddings = str(self.args.get("init_embeddings", "xavier"))

        self.state_dim = int(self.args.get("state_dim", 5))
        self.desc_dim = int(self.args.get("desc_dim", 7))
        self.desc_dropout_p = float(self.args.get("desc_dropout_p", 0.0))
        self.inverted_moddrop = bool(self.args.get("inverted_moddrop", True))

        self.fusion_mode = str(self.args.get("fusion_mode", "balanced"))  # 'legacy' or 'balanced'
        self.fusion_graph_dim = int(self.args.get("fusion_graph_dim", 64))
        self.fusion_state_dim = int(self.args.get("fusion_state_dim", 32))
        self.fusion_desc_dim = int(self.args.get("fusion_desc_dim", 32))

        self.head_type = str(self.args.get("head_type", "rational_1p"))  # 'affine', 'henry', 'rational_1p', 'res_physics'
        self.use_sigmoid = bool(self.args.get("use_sigmoid", False))
        self.inter_add_self_loops = bool(self.args.get("inter_add_self_loops", False))
        self.mol_act = str(self.args.get("mol_act", "relu"))
        self.mol_norm = str(self.args.get("mol_norm", "none"))
        self.mol_residual = bool(self.args.get("mol_residual", False))
        self.inter_act = str(self.args.get("inter_act", "relu"))

        # ── 1. Atom, Bond & Component Identity Embeddings ──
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

        # ── 2. Intramolecular Encoders ──
        self.il_encoder = _MolGATStack(
            self.emb_dim, self.enc_dims, self.heads, self.concat, self.emb_dim, self.dropout_rate,
            act_type=self.mol_act, norm_type=self.mol_norm, use_residual=self.mol_residual,
        )
        if not self.share_encoder:
            self.ref_encoder = _MolGATStack(
                self.emb_dim, self.enc_dims, self.heads, self.concat, self.emb_dim, self.dropout_rate,
                act_type=self.mol_act, norm_type=self.mol_norm, use_residual=self.mol_residual,
            )
        else:
            self.ref_encoder = None

        self.act = _make_act(self.inter_act)

        # ── 3. SolvGNN-Style 3-Node Molecular Interaction Graph ──
        self.inter_edge_embed = nn.Embedding(3, self.hidden_dim)
        self.inter_conv = _make_gatv2_layer(
            self.hidden_dim, self.hidden_dim, heads=self.heads, concat=self.concat,
            edge_dim=self.hidden_dim, add_self_loops=self.inter_add_self_loops
        )
        self.inter_norm = nn.LayerNorm(self.hidden_dim)

        self.register_buffer("base_src", torch.tensor([0, 1, 0, 2, 1, 2], dtype=torch.long), persistent=False)
        self.register_buffer("base_dst", torch.tensor([1, 0, 2, 0, 2, 1], dtype=torch.long), persistent=False)
        self.register_buffer("base_type", torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long), persistent=False)

        self.sys_proj = nn.Sequential(
            nn.Linear(self.hidden_dim * 3, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.1),
        )

        # ── 4. Fusion & Head ──
        if self.init_embeddings == "xavier":
            for emb in (
                self.x_embedding1, self.x_embedding2, self.x_embedding3, self.x_embedding4,
                self.x_embedding5, self.x_embedding6, self.x_embedding7,
                self.edge_embedding1, self.edge_embedding2, self.edge_embedding3, self.edge_embedding4,
                self.mol_embedding, self.inter_edge_embed,
            ):
                nn.init.xavier_uniform_(emb.weight.data)

        self.head_mlp_dims = tuple(self.args.get("head_mlp_dims", (256, 128)))
        self.head_dropouts = tuple(self.args.get("head_dropouts", (0.2, 0.1)))

        if self.fusion_mode == "legacy":
            head_in_dim = self.hidden_dim + self.state_dim + self.desc_dim
            self.graph_proj = None
            self.state_proj = None
            self.desc_proj = None
        elif self.fusion_mode == "balanced":
            self.graph_proj = nn.Sequential(
                nn.Linear(self.hidden_dim, self.fusion_graph_dim),
                nn.LayerNorm(self.fusion_graph_dim),
                nn.SiLU(),
            )
            self.state_proj = nn.Sequential(
                nn.Linear(self.state_dim, self.fusion_state_dim),
                nn.LayerNorm(self.fusion_state_dim),
                nn.SiLU(),
            )
            if self.desc_dim > 0:
                self.desc_proj = nn.Sequential(
                    nn.Linear(self.desc_dim, self.fusion_desc_dim),
                    nn.LayerNorm(self.fusion_desc_dim),
                    nn.SiLU(),
                )
            else:
                self.desc_proj = None
            head_in_dim = self.fusion_graph_dim + self.fusion_state_dim + (self.fusion_desc_dim if self.desc_dim > 0 else 0)
        else:
            raise ValueError(f"Unknown fusion_mode='{self.fusion_mode}'")

        if self.head_type == "res_physics":
            cond_total = self.state_dim + self.desc_dim
            self.scalar_head = nn.Sequential(
                nn.Linear(cond_total, 64),
                nn.LayerNorm(64),
                nn.SiLU(),
                nn.Linear(64, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )
            self.res_alpha = nn.Parameter(torch.zeros(1))
        else:
            self.scalar_head = None
            self.res_alpha = None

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
            nn.Linear(h2, 1),
        )

        self._last_inter_attention = None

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

    def _encode_component(self, data, mol_type_idx: int) -> torch.Tensor:
        h, e = self._embed_graph(data, mol_type_idx)
        enc = self.ref_encoder if (mol_type_idx == 2 and self.ref_encoder is not None) else self.il_encoder
        return enc(h, data.edge_index, e, data.batch)

    def _build_interaction_graph(
        self, h_cat: torch.Tensor, h_ani: torch.Tensor, h_ref: torch.Tensor, return_attention: bool = False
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
            h_updated, attn = self.inter_conv(
                h_nodes, inter_edge_index, edge_attr=inter_edge_attr, return_attention_weights=True
            )
            self._last_inter_attention = attn
        else:
            h_updated = self.inter_conv(h_nodes, inter_edge_index, edge_attr=inter_edge_attr)

        h_updated = self.inter_norm(h_nodes + self.act(h_updated))
        h_mol = h_updated.view(B, 3, self.hidden_dim)
        return h_mol[:, 0, :], h_mol[:, 1, :], h_mol[:, 2, :]

    def embed_all_components(self, batch_data: dict):
        h_cat, e_cat = self._embed_graph(batch_data["cat"], mol_type_idx=0)
        h_ani, e_ani = self._embed_graph(batch_data["ani"], mol_type_idx=1)
        h_ref, e_ref = self._embed_graph(batch_data["ref"], mol_type_idx=2)
        return (h_cat, h_ani, h_ref), (e_cat, e_ani, e_ref)

    def _encode_with_embeds(self, data, h: torch.Tensor, e: torch.Tensor, mol_type_idx: int) -> torch.Tensor:
        enc = self.ref_encoder if (mol_type_idx == 2 and self.ref_encoder is not None) else self.il_encoder
        return enc(h, data.edge_index, e, data.batch)

    def forward(
        self,
        batch_data: dict,
        override_mask_desc: float | None = None,
        override_zero_graph: bool = False,
        override_shuffle_graph: bool = False,
        return_attention: bool = False,
        override_atom_embeds: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        override_edge_embeds: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        state = batch_data["state"]
        desc = batch_data["desc"]
        B = state.size(0)

        if override_atom_embeds is not None and override_edge_embeds is not None:
            h_c0, h_a0, h_r0 = override_atom_embeds
            e_c, e_a, e_r = override_edge_embeds
            h_cat = self._encode_with_embeds(batch_data["cat"], h_c0, e_c, mol_type_idx=0)
            h_ani = self._encode_with_embeds(batch_data["ani"], h_a0, e_a, mol_type_idx=1)
            h_ref = self._encode_with_embeds(batch_data["ref"], h_r0, e_r, mol_type_idx=2)
        else:
            h_cat = self._encode_component(batch_data["cat"], mol_type_idx=0)
            h_ani = self._encode_component(batch_data["ani"], mol_type_idx=1)
            h_ref = self._encode_component(batch_data["ref"], mol_type_idx=2)

        if override_shuffle_graph and B > 1:
            perm = torch.roll(torch.arange(B, device=state.device), shifts=max(1, B // 2))
            h_cat, h_ani, h_ref = h_cat[perm], h_ani[perm], h_ref[perm]

        h_cat_p, h_ani_p, h_ref_p = self._build_interaction_graph(
            h_cat, h_ani, h_ref, return_attention=return_attention
        )
        h_sys = self.sys_proj(torch.cat([h_cat_p, h_ani_p, h_ref_p], dim=-1))
        if override_zero_graph:
            h_sys = torch.zeros_like(h_sys)

        if self.fusion_mode == "legacy":
            d_branch = desc
            d_raw_for_res = desc
            if self.desc_dim > 0:
                if self.training and self.desc_dropout_p > 0.0:
                    mask = (torch.rand(B, 1, device=desc.device) >= self.desc_dropout_p).float()
                    if self.inverted_moddrop:
                        mask = mask / (1.0 - self.desc_dropout_p)
                    d_branch = d_branch * mask
                    d_raw_for_res = d_raw_for_res * mask
                elif override_mask_desc is not None:
                    d_branch = d_branch * override_mask_desc
                    d_raw_for_res = d_raw_for_res * override_mask_desc
            fused = torch.cat([h_sys, state, d_branch], dim=-1) if self.desc_dim > 0 else torch.cat([h_sys, state], dim=-1)
        else:
            g_branch = torch.zeros((B, self.fusion_graph_dim), device=state.device, dtype=state.dtype) if override_zero_graph else self.graph_proj(h_sys)
            s_branch = self.state_proj(state)
            d_raw_for_res = desc
            if self.desc_dim > 0:
                # Apply ModDrop strictly AFTER independent LayerNorm(desc_proj) so state_proj is untouched
                d_branch = self.desc_proj(desc)
                if self.training and self.desc_dropout_p > 0.0:
                    mask = (torch.rand(B, 1, device=d_branch.device) >= self.desc_dropout_p).float()
                    if self.inverted_moddrop:
                        mask = mask / (1.0 - self.desc_dropout_p)
                    d_branch = d_branch * mask
                    d_raw_for_res = d_raw_for_res * mask
                elif override_mask_desc is not None:
                    d_branch = d_branch * override_mask_desc
                    d_raw_for_res = d_raw_for_res * override_mask_desc
                fused = torch.cat([g_branch, s_branch, d_branch], dim=-1)
            else:
                fused = torch.cat([g_branch, s_branch], dim=-1)

        raw = self.head(fused).squeeze(-1)

        if self.head_type == "affine":
            return torch.sigmoid(raw) if self.use_sigmoid else raw

        p_raw = batch_data["p_raw"].to(raw.device, dtype=raw.dtype).view(-1)
        if self.head_type == "henry":
            s = F.softplus(raw)
            return p_raw * s
        if self.head_type == "rational_1p":
            s = F.softplus(raw)
            ps = p_raw * s
            return ps / (1.0 + ps)
        if self.head_type == "res_physics":
            cond = torch.cat([state, d_raw_for_res], dim=-1) if self.desc_dim > 0 else state
            s_sc = self.scalar_head(cond).squeeze(-1)
            if override_zero_graph:
                raw = torch.zeros_like(raw)
            s = F.softplus(s_sc + self.res_alpha * raw)
            ps = p_raw * s
            return ps / (1.0 + ps)

        raise ValueError(f"Unsupported head_type='{self.head_type}'")
