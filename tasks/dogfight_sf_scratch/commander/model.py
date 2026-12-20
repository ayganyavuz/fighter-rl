"""Commander networks (Exp 26 / Exp 27 / Exp 31): size-independent, permutation-equivariant tactical commanders.

Four backbones sharing a unified `forward_structured` / `act_structured` interface (arbitrary team size `S`):
- `CommanderNet(kind="transformer")` (TR): Pre-LN Transformer Encoder over aircraft tokens (+ learnable `[NAV]`
  token when `nav_enabled=True`), token-only self-attention (no edges inside attention) -> Pointer MLP discrete head,
  optional 5D continuous Dubins Navigation head, and pooled value head.
- `CommanderNet(kind="deepsets")` (DS): Zaheer et al. (2017) shared per-token MLP + masked mean/max team pools ->
  Pointer MLP discrete head (and optional Nav head).
- `DETRCommanderNet` (DETR): 2-layer Pre-LN Scene Encoder -> Pre-LN Relative-Attention Decoder (`E_bb` in blue<->blue
  Self-Attn K+V, `E_br` in blue->cand Cross-Attn K+V) -> native relative dot-product discrete head, 5D Dubins Nav
  head, and pooled value head.
- `GNNCommanderNet` (GNN): Pre-LN Heterogeneous Edge-GATv2 (Brody et al., ICLR 2022) over the complete directed
  combat graph. Every layer performs bidirectional dynamic GATv2 message passing (`blue<-blue` with `E_bb`,
  `blue<-cand` with `E_br`, `red<-blue` with mirrored `E_rb`, `red<-red` node-only, and `[NAV]<-aircraft`) ->
  Pointer MLP discrete head, 5D Dubins Nav head, and pooled value head.

All networks keep backward compatibility with saved Exp 26 / Exp 27 `.pt` checkpoints via `load_commander()`.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from tasks.dogfight_sf_scratch.commander.env import (
    BB_PAIR_DIM,
    DETR_TOKEN_DIM,
    DIMS,
    MAX_SIDE,
    N_CAND,
    NAV_CHOICE,
    NAV_PARAM_DIM,
    PAIR_DIM,
    TOKEN_DIM,
    unpack_detr_obs,
    unpack_obs,
)

NEG = -1e9


def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


def _masked_mean(x, m):
    w = m.unsqueeze(-1)
    return (x * w).sum(1) / w.sum(1).clamp(min=1.0)


def _masked_max(x, m):
    return torch.where(m.unsqueeze(-1) > 0, x, torch.full_like(x, NEG)).max(1).values.clamp(min=-1e4) * (
        m.sum(1, keepdim=True) > 0)


def _make_nav_head(d, init_log_std=0.0):
    nav_mlp = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, NAV_PARAM_DIM))
    nn.init.orthogonal_(nav_mlp[-1].weight, gain=0.01)
    nn.init.zeros_(nav_mlp[-1].bias)
    nav_log_std = nn.Parameter(torch.full((NAV_PARAM_DIM,), float(init_log_std)))
    return nav_mlp, nav_log_std


def _mirror_br_to_rb(br_pairs: torch.Tensor) -> torch.Tensor:
    """Derive Red->Blue pair features `(B, S, S, PAIR_DIM)` from Blue->Red `br_pairs (B, S, S[+1], PAIR_DIM)`
    without leaking Blue's private `is_current_target` (idx 6) or `on_target` (idx 7) flags.
    Swaps `ata_b <-> ata_r`, negates `d_alt`, swaps `kill_ctr[b->r] <-> kill_ctr[r->b]`."""
    S = br_pairs.shape[1]
    br = br_pairs[:, :, :S, :].transpose(1, 2)  # (B, S_red, S_blue, 10)
    z = torch.zeros_like(br[..., 0])
    return torch.stack([
        br[..., 0],   # d / 1e5
        br[..., 1],   # log(d / 1000) / 5
        br[..., 3],   # ata_r (now own ATA)
        br[..., 2],   # ata_b (now opp ATA)
        br[..., 4],   # closure (symmetric)
        -br[..., 5],  # d_alt = alt_blue - alt_red
        z,            # private is_cur hidden
        z,            # private on_target hidden
        br[..., 9],   # kill_ctr[r -> b]
        br[..., 8],   # kill_ctr[b -> r]
    ], dim=-1)


def top_targets(disc_logits):
    """One normalized enemy slot per unused NAV field, or -1 for padding."""
    scores, slots = disc_logits[..., :-1].topk(NAV_PARAM_DIM, dim=-1)
    return (slots.float() / MAX_SIDE).masked_fill(scores <= NEG, -1.0)


def _sample_or_argmax_structured(disc_logits, nav_mean, nav_log_std, S, nav_enabled, deterministic, allow_nav):
    lg = disc_logits[0].clone()
    if nav_enabled and not allow_nav:
        has_opp = (lg[:, :S] > -1e8).any(-1)
        lg[has_opp, S] = NEG
    if deterministic:
        disc = lg.argmax(-1).numpy().astype(int)
        cont = nav_mean[0].numpy().astype("float32") if nav_enabled else None
    else:
        disc = torch.distributions.Categorical(logits=lg).sample().numpy().astype(int)
        cont = (
            torch.distributions.Normal(nav_mean[0], nav_log_std[0].exp()).sample().numpy().astype("float32")
            if nav_enabled else None
        )
    return disc, cont


# --------------------------------------------------------------------------- TR / DeepSets
class CommanderNet(nn.Module):
    def __init__(self, kind="transformer", d=64, layers=2, heads=4, nav_enabled=False, nav_init_log_std=0.0):
        super().__init__()
        self.kind = kind
        self.d = d
        self.nav_enabled = bool(nav_enabled)
        tok_dim = DETR_TOKEN_DIM if self.nav_enabled else TOKEN_DIM
        self.arch = {"kind": kind, "d": d, "layers": layers, "heads": heads}
        if self.nav_enabled:
            self.arch["nav_enabled"] = True
            self.arch["nav_init_log_std"] = float(nav_init_log_std)
        if kind == "transformer":
            self.embed = nn.Linear(tok_dim, d)
            layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.out_norm = nn.LayerNorm(d)
        else:
            self.phi = _mlp(tok_dim, d, d)
            self.mix = _mlp(d + 4 * d, d, d)
        if self.nav_enabled:
            self.nav_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.nav_mlp, self.nav_log_std = _make_nav_head(d, init_log_std=nav_init_log_std)
        self.pointer = _mlp(2 * d + PAIR_DIM, d, 1)
        self.value_head = _mlp(2 * d, d, 1)

    def encode_structured(self, tokens, blue_present, red_alive):
        """tokens (B, 2*S, tok_dim), blue_present (B, S), red_alive (B, S) -> hb (B, S, d), hr (B, S, d), h_cand (B, S[+1], d)."""
        B, S = blue_present.shape
        present = torch.cat([blue_present, red_alive], dim=1)
        if self.kind == "transformer":
            x = self.embed(tokens)
            pad = (present <= 0).clone()
            if self.nav_enabled:
                x = torch.cat([x, self.nav_token.expand(B, 1, self.d)], dim=1)
                pad = torch.cat([pad, torch.zeros((B, 1), dtype=torch.bool, device=tokens.device)], dim=1)
            else:
                pad[pad.all(1), 0] = False
            h = self.out_norm(self.encoder(x, src_key_padding_mask=pad))
            hb, hr = h[:, :S], h[:, S:2 * S]
            h_cand = torch.cat([hr, h[:, 2 * S:]], dim=1) if self.nav_enabled else hr
            return hb, hr, h_cand

        h0 = self.phi(tokens)
        hb0, hr0 = h0[:, :S], h0[:, S:]
        ctx = torch.cat([
            _masked_mean(hb0, blue_present), _masked_max(hb0, blue_present),
            _masked_mean(hr0, red_alive), _masked_max(hr0, red_alive),
        ], dim=-1)
        h = self.mix(torch.cat([h0, ctx.unsqueeze(1).expand(-1, h0.shape[1], -1)], dim=-1))
        hb, hr = h[:, :S], h[:, S:]
        if self.nav_enabled:
            h_nav = self.mix(torch.cat([self.nav_token.expand(B, 1, self.d), ctx.unsqueeze(1)], dim=-1))
            h_cand = torch.cat([hr, h_nav], dim=1)
        else:
            h_cand = hr
        return hb, hr, h_cand

    def encode(self, tokens, present):
        """Legacy helper (Exp 26 tests): tokens (B, 2*MAX_SIDE, 12), present (B, 2*MAX_SIDE) -> (B, 2*MAX_SIDE, d)."""
        S = present.shape[1] // 2
        hb, hr, _ = self.encode_structured(tokens, present[:, :S], present[:, S:])
        return torch.cat([hb, hr], dim=1)

    def forward_structured(self, tokens, br_pairs, bb_pairs, blue_present, red_alive):
        """Size-agnostic forward pass for any S = blue_present.shape[1].
        Returns (disc_logits (B, S, S[+1]), nav_mean (B, S, 5) or None, nav_log_std or None, values (B,))."""
        B, S = blue_present.shape
        n_cand = S + 1 if self.nav_enabled else S
        hb, hr, h_cand = self.encode_structured(tokens, blue_present, red_alive)
        hi = hb.unsqueeze(2).expand(B, S, n_cand, self.d)
        hj = h_cand.unsqueeze(1).expand(B, S, n_cand, self.d)
        disc_logits = self.pointer(torch.cat([hi, hj, br_pairs], dim=-1)).squeeze(-1)

        if self.nav_enabled:
            cand_ok = torch.cat([red_alive > 0, torch.ones((B, 1), dtype=torch.bool, device=tokens.device)], dim=1)
            cand_ok = cand_ok.unsqueeze(1).expand(B, S, n_cand)
            first = torch.zeros_like(cand_ok)
            first[..., 0] = True
            valid = torch.where((blue_present <= 0).unsqueeze(-1), first, cand_ok)
            disc_logits = torch.where(valid, disc_logits, torch.full_like(disc_logits, NEG))
            nav_mean = self.nav_mlp(hb)
            nav_log_std = self.nav_log_std.clamp(-2.0, 0.5).view(1, 1, NAV_PARAM_DIM).expand(B, S, NAV_PARAM_DIM)
        else:
            red_ok = red_alive.unsqueeze(1) > 0
            no_red = ~red_ok.any(-1, keepdim=True)
            first = torch.zeros_like(red_ok)
            first[..., 0] = True
            valid = torch.where(no_red, first, red_ok)
            valid = torch.where((blue_present <= 0).unsqueeze(-1), first, valid)
            disc_logits = torch.where(valid, disc_logits, torch.full_like(disc_logits, NEG))
            nav_mean, nav_log_std = None, None

        values = self.value_head(torch.cat([_masked_mean(hb, blue_present), _masked_mean(hr, red_alive)], dim=-1)).squeeze(-1)
        return disc_logits, nav_mean, nav_log_std, values

    def forward_parts(self, obs):
        if self.nav_enabled:
            tokens, br_pairs, bb_pairs, blue_present, red_alive = unpack_detr_obs(obs)
        else:
            tokens, br_pairs, blue_present, red_alive = unpack_obs(obs)
            bb_pairs = None
        return self.forward_structured(tokens, br_pairs, bb_pairs, blue_present, red_alive)

    def forward(self, obs):
        """obs (B, OBS_DIM or DETR_OBS_DIM) -> flat logits, values (B,)."""
        disc_logits, nav_mean, nav_log_std, values = self.forward_parts(obs)
        B = obs.shape[0]
        if self.nav_enabled:
            disc_flat = disc_logits.reshape(B, MAX_SIDE * N_CAND)
            cont_flat = torch.cat([nav_mean, nav_log_std], dim=-1).reshape(B, MAX_SIDE * 2 * NAV_PARAM_DIM)
            return torch.cat([disc_flat, cont_flat], dim=-1), values
        return disc_logits.reshape(B, MAX_SIDE * MAX_SIDE), values

    def act_structured(self, tokens, br_pairs, bb_pairs, blue_present, red_alive, deterministic=True, allow_nav=True):
        S = int(blue_present.shape[0])
        with torch.no_grad():
            disc_logits, nav_mean, nav_log_std, _ = self.forward_structured(
                torch.as_tensor(tokens, dtype=torch.float32).unsqueeze(0),
                torch.as_tensor(br_pairs, dtype=torch.float32).unsqueeze(0),
                None if bb_pairs is None else torch.as_tensor(bb_pairs, dtype=torch.float32).unsqueeze(0),
                torch.as_tensor(blue_present, dtype=torch.float32).unsqueeze(0),
                torch.as_tensor(red_alive, dtype=torch.float32).unsqueeze(0),
            )
            return _sample_or_argmax_structured(
                disc_logits, nav_mean, nav_log_std, S, self.nav_enabled, deterministic, allow_nav
            )

    def act(self, obs, deterministic=True, allow_nav=True):
        """numpy obs -> action (MAX_SIDE,) ints if engage-only, else 20-element hybrid list for CommanderEnv.step()."""
        with torch.no_grad():
            disc_logits, nav_mean, nav_log_std, _ = self.forward_parts(
                torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            )
            disc, cont = _sample_or_argmax_structured(
                disc_logits, nav_mean, nav_log_std, MAX_SIDE, self.nav_enabled, deterministic, allow_nav
            )
        if self.nav_enabled:
            return [int(disc[i]) for i in range(MAX_SIDE)] + [cont[i] for i in range(MAX_SIDE)]
        return disc


# --------------------------------------------------------------------------- DETR (Relative Attention)
class RelativeAttention(nn.Module):
    """Multi-head attention with relative edge features injected into both Key and Value (Shaw et al.):
    score(i, j) = q_i . (k_j + W_ke e_ij) / sqrt(d_h),  out_i = sum_j attn(i, j) * (v_j + W_ve e_ij)."""

    def __init__(self, d, heads, edge_dim):
        super().__init__()
        if d % heads != 0:
            raise ValueError(f"d ({d}) must be divisible by heads ({heads})")
        self.d, self.heads, self.hd = d, heads, d // heads
        self.scale = self.hd ** -0.5
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.ke_proj = nn.Linear(edge_dim, d, bias=False)
        self.ve_proj = nn.Linear(edge_dim, d, bias=False)
        self.o_proj = nn.Linear(d, d)

    def forward(self, q_in, kv_in, edges, key_pad_mask):
        """Factored along the small edge_dim (no 5D edge projections materialized)."""
        B, Nq, _ = q_in.shape
        Nk = kv_in.shape[1]
        H, Dh = self.heads, self.hd
        q = self.q_proj(q_in).view(B, Nq, H, Dh).transpose(1, 2)
        k = self.k_proj(kv_in).view(B, Nk, H, Dh).transpose(1, 2)
        v = self.v_proj(kv_in).view(B, Nk, H, Dh).transpose(1, 2)
        q_e = torch.einsum("bhid,hde->bhie", q, self.ke_proj.weight.view(H, Dh, -1))
        scores = (torch.matmul(q, k.transpose(-2, -1)) + torch.einsum("bhie,bije->bhij", q_e, edges)) * self.scale
        pad = key_pad_mask.clone()
        pad[pad.all(1), 0] = False
        scores = scores.masked_fill(pad[:, None, None, :], NEG)
        attn = torch.softmax(scores, dim=-1)
        edge_ctx = torch.einsum("bhij,bije->bhie", attn, edges)
        out_edge = torch.einsum("bhie,hde->bhid", edge_ctx, self.ve_proj.weight.view(H, Dh, -1))
        out = torch.matmul(attn, v) + out_edge
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, Nq, self.d))


class DETRDecoderLayer(nn.Module):
    """Pre-LN DETR decoder layer: Relative Self-Attn (blue<->blue, E_bb) -> Relative Cross-Attn (blue->cand, E_br) -> FFN."""

    def __init__(self, d, heads, bb_dim=BB_PAIR_DIM, br_dim=PAIR_DIM):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.self_attn = RelativeAttention(d, heads, bb_dim)
        self.norm2_q = nn.LayerNorm(d)
        self.norm2_kv = nn.LayerNorm(d)
        self.cross_attn = RelativeAttention(d, heads, br_dim)
        self.norm3 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))

    def forward(self, z, m_cand, bb_pairs, br_pairs, blue_pad, cand_pad):
        z = z + self.self_attn(self.norm1(z), self.norm1(z), bb_pairs, blue_pad)
        z = z + self.cross_attn(self.norm2_q(z), self.norm2_kv(m_cand), br_pairs, cand_pad)
        z = z + self.ffn(self.norm3(z))
        return z


class DETRCommanderNet(nn.Module):
    """Relative-Attention DETR commander (Exp 27 / Exp 31):
    Scene Encoder -> Relative-Attention Decoder (E_bb in Self-Attn K+V, E_br in Cross-Attn K+V) ->
    native Relative dot-product discrete head, continuous Dubins+V_plan head, and pooled value head."""

    def __init__(self, d=64, enc_layers=2, dec_layers=3, heads=4, nav_init_log_std=0.0, stacked=False):
        super().__init__()
        self.kind = "detr_nav"
        self.nav_enabled = True
        self.arch = {"kind": "detr_nav", "d": d, "enc_layers": enc_layers, "dec_layers": dec_layers, "heads": heads}
        if nav_init_log_std != 0.0:
            self.arch["nav_init_log_std"] = float(nav_init_log_std)
        self.d = d
        # Encoder
        self.stacked = stacked
        if stacked:
            self.arch["stacked"] = True
        self.dims = DIMS if stacked else (DETR_TOKEN_DIM, PAIR_DIM, BB_PAIR_DIM)
        self.embed = nn.Linear(self.dims[0], d)
        self.nav_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, enc_layers, enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(d)
        # Decoder
        self.decoder = nn.ModuleList([DETRDecoderLayer(d, heads, self.dims[2], self.dims[1]) for _ in range(dec_layers)])
        self.dec_norm = nn.LayerNorm(d)
        # Native discrete relative dot-product head
        self.q_act = nn.Linear(d, d)
        self.k_act = nn.Linear(d, d)
        self.ke_act = nn.Linear(self.dims[1], d, bias=False)
        # Continuous Navigation head
        self.nav_mlp, self.nav_log_std = _make_nav_head(d, init_log_std=nav_init_log_std)
        # Value head
        self.value_head = _mlp(2 * d + (2 if stacked else 0), d, 1)

    def forward_structured(self, tokens, br_pairs, bb_pairs, blue_present, red_alive):
        B, S = blue_present.shape
        x_air = self.embed(tokens)
        nav_tok = self.nav_token.expand(B, 1, self.d)
        x = torch.cat([x_air, nav_tok], dim=1)
        blue_pad = blue_present <= 0
        red_pad = red_alive <= 0
        nav_pad = torch.zeros((B, 1), dtype=torch.bool, device=tokens.device)
        enc_pad = torch.cat([blue_pad, red_pad, nav_pad], dim=1)
        h = self.enc_norm(self.encoder(x, src_key_padding_mask=enc_pad))
        m_blue, m_red, m_nav = h[:, :S], h[:, S:2 * S], h[:, 2 * S:]
        m_cand = torch.cat([m_red, m_nav], dim=1)
        cand_pad = torch.cat([red_pad, nav_pad], dim=1)
        z = m_blue
        for layer in self.decoder:
            z = layer(z, m_cand, bb_pairs, br_pairs, blue_pad, cand_pad)
        z_out = self.dec_norm(z)
        qa = self.q_act(z_out)
        ka = self.k_act(m_cand)
        qa_e = qa @ self.ke_act.weight
        disc_logits = (
            torch.matmul(qa, ka.transpose(-2, -1))
            + torch.einsum("bie,bije->bij", qa_e, br_pairs)
        ) * (self.d ** -0.5)
        cand_ok = (~cand_pad).unsqueeze(1).expand(B, S, S + 1)
        first = torch.zeros_like(cand_ok)
        first[..., 0] = True
        valid = torch.where(blue_pad.unsqueeze(-1), first, cand_ok)
        disc_logits = torch.where(valid, disc_logits, torch.full_like(disc_logits, NEG))
        nav_mean = self.nav_mlp(z_out)
        nav_log_std = self.nav_log_std.clamp(-3.0 if self.stacked else -2.0, 0.5).expand(B, S, NAV_PARAM_DIM)
        pooled = [_masked_mean(z_out, blue_present), _masked_mean(m_red, red_alive)]
        if self.stacked:
            pooled.extend(mask.sum(-1, keepdim=True) / MAX_SIDE for mask in (blue_present, red_alive))
        values = self.value_head(torch.cat(pooled, dim=-1)).squeeze(-1)
        return disc_logits, nav_mean, nav_log_std, values

    def forward_parts(self, obs):
        tokens, br_pairs, bb_pairs, blue_present, red_alive = unpack_detr_obs(obs, self.dims)
        return self.forward_structured(tokens, br_pairs, bb_pairs, blue_present, red_alive)

    def forward(self, obs):
        disc_logits, nav_mean, nav_log_std, values = self.forward_parts(obs)
        B = obs.shape[0]
        disc_flat = disc_logits.reshape(B, MAX_SIDE * N_CAND)
        cont_flat = torch.cat([nav_mean, nav_log_std], dim=-1).reshape(B, MAX_SIDE * 2 * NAV_PARAM_DIM)
        return torch.cat([disc_flat, cont_flat], dim=-1), values

    def act_structured(self, tokens, br_pairs, bb_pairs, blue_present, red_alive, deterministic=True, allow_nav=True):
        S = int(blue_present.shape[0])
        with torch.no_grad():
            disc_logits, nav_mean, nav_log_std, _ = self.forward_structured(
                torch.as_tensor(tokens, dtype=torch.float32).unsqueeze(0),
                torch.as_tensor(br_pairs, dtype=torch.float32).unsqueeze(0),
                torch.as_tensor(bb_pairs, dtype=torch.float32).unsqueeze(0),
                torch.as_tensor(blue_present, dtype=torch.float32).unsqueeze(0),
                torch.as_tensor(red_alive, dtype=torch.float32).unsqueeze(0),
            )
            disc, cont = _sample_or_argmax_structured(disc_logits, nav_mean, nav_log_std, S, True, deterministic, allow_nav)
        return disc, self._add_target_order(disc, cont, disc_logits)

    def _add_target_order(self, disc, cont, disc_logits):
        if self.stacked:
            cont = np.where(disc[:, None] == len(disc), cont, top_targets(disc_logits[0]).numpy())
        return cont

    def act(self, obs, deterministic=True, allow_nav=True):
        with torch.no_grad():
            disc_logits, nav_mean, nav_log_std, _ = self.forward_parts(
                torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            )
            disc, cont = _sample_or_argmax_structured(
                disc_logits, nav_mean, nav_log_std, MAX_SIDE, True, deterministic, allow_nav
            )
            cont = self._add_target_order(disc, cont, disc_logits)
        return [int(disc[i]) for i in range(MAX_SIDE)] + [cont[i] for i in range(MAX_SIDE)]


# --------------------------------------------------------------------------- GNN (Heterogeneous Edge-GATv2)
class EdgeGATv2Conv(nn.Module):
    """Multi-head Edge-Conditioned GATv2 message passing (Brody et al., ICLR 2022):
      score_{hij} = a_h^T LeakyReLU(W_q h_i + W_k h_j [+ W_e e_ij])
      out_i       = W_o concat_h sum_j softmax_j(score_{hij}) * (W_v h_j [+ W_ve e_ij])

    The value edge term is factored along `edge_dim` so no 5D value tensor is materialized, keeping CPU
    minibatch throughput fast alongside DETR and TR.
    """

    def __init__(self, d, heads, edge_dim=0, attn_dim=None):
        super().__init__()
        if d % heads != 0:
            raise ValueError(f"d ({d}) must be divisible by heads ({heads})")
        self.d, self.heads, self.hd = d, heads, d // heads
        self.ad = (attn_dim // heads) if attn_dim is not None else self.hd
        self.edge_dim = int(edge_dim)
        self.q_proj = nn.Linear(d, heads * self.ad, bias=True)
        self.k_proj = nn.Linear(d, heads * self.ad, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.attn_vec = nn.Parameter(torch.empty(heads, self.ad))
        nn.init.xavier_uniform_(self.attn_vec)
        if self.edge_dim > 0:
            self.e_proj = nn.Linear(self.edge_dim, heads * self.ad, bias=False)
            self.ve_proj = nn.Linear(self.edge_dim, d, bias=False)
        else:
            self.e_proj = None
            self.ve_proj = None
        self.o_proj = nn.Linear(d, d)

    def forward(self, q_in, kv_in, key_pad_mask, edges=None):
        B, Nq, _ = q_in.shape
        Nk = kv_in.shape[1]
        H, Ad, Dh = self.heads, self.ad, self.hd
        q = self.q_proj(q_in).view(B, Nq, H, Ad).permute(0, 2, 1, 3)  # (B, H, Nq, Ad)
        k = self.k_proj(kv_in).view(B, Nk, H, Ad).permute(0, 2, 1, 3)  # (B, H, Nk, Ad)
        h_sum = q.unsqueeze(3) + k.unsqueeze(2)  # (B, H, Nq, Nk, Ad)
        if self.e_proj is not None and edges is not None:
            e = self.e_proj(edges).view(B, Nq, Nk, H, Ad).permute(0, 3, 1, 2, 4)
            h_sum = h_sum + e
        scores = torch.einsum("bhijd,hd->bhij", F.leaky_relu(h_sum, negative_slope=0.2), self.attn_vec)
        pad = key_pad_mask.clone()
        pad[pad.all(1), 0] = False
        scores = scores.masked_fill(pad[:, None, None, :], NEG)
        attn = torch.softmax(scores, dim=-1)
        v = self.v_proj(kv_in).view(B, Nk, H, Dh).transpose(1, 2)
        out = torch.matmul(attn, v)
        if self.ve_proj is not None and edges is not None:
            edge_ctx = torch.einsum("bhij,bije->bhie", attn, edges)
            out = out + torch.einsum("bhie,hde->bhid", edge_ctx, self.ve_proj.weight.view(H, Dh, -1))
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, Nq, self.d))


class HeteroGATv2Layer(nn.Module):
    """One bidirectional Heterogeneous Edge-GATv2 layer updating Blue, Red, and (optional) `[NAV]` nodes:
      - Blue receives edge-conditioned messages from Blue teammates (`E_bb`) and Red+[NAV] (`E_br`)
      - Red receives edge-conditioned messages from Blue (`E_rb`) and node-only messages from Red teammates
      - `[NAV]` summarizes all living Blue+Red nodes via GATv2 cross-attention
    """

    def __init__(self, d, heads, nav_enabled=True, attn_dim=32):
        super().__init__()
        self.nav_enabled = bool(nav_enabled)
        # Blue updates
        self.nb_1 = nn.LayerNorm(d)
        self.conv_bb = EdgeGATv2Conv(d, heads, edge_dim=BB_PAIR_DIM, attn_dim=attn_dim)
        self.nb_2q = nn.LayerNorm(d)
        self.nb_2kv = nn.LayerNorm(d)
        self.conv_br = EdgeGATv2Conv(d, heads, edge_dim=PAIR_DIM, attn_dim=attn_dim)
        self.nb_ffn = nn.LayerNorm(d)
        self.ffn_b = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))
        # Red updates
        self.nr_1 = nn.LayerNorm(d)
        self.conv_rr = EdgeGATv2Conv(d, heads, edge_dim=0, attn_dim=attn_dim)
        self.nr_2q = nn.LayerNorm(d)
        self.nr_2kv = nn.LayerNorm(d)
        self.conv_rb = EdgeGATv2Conv(d, heads, edge_dim=PAIR_DIM, attn_dim=attn_dim)
        self.nr_ffn = nn.LayerNorm(d)
        self.ffn_r = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))
        # Optional [NAV] global summary node
        if self.nav_enabled:
            self.nn_q = nn.LayerNorm(d)
            self.nn_kv = nn.LayerNorm(d)
            self.conv_nav = EdgeGATv2Conv(d, heads, edge_dim=0, attn_dim=attn_dim)
            self.nn_ffn = nn.LayerNorm(d)
            self.ffn_n = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))

    def forward(self, hb, hr, h_nav, bb_pairs, br_pairs, rb_pairs, blue_pad, red_pad):
        # Compute messages synchronously from the layer's input states (standard GNN message passing)
        hb_n = self.nb_1(hb)
        hr_n = self.nr_1(hr)
        m_cand = torch.cat([hr, h_nav], dim=1) if self.nav_enabled else hr
        cand_pad = (
            torch.cat([red_pad, torch.zeros((hb.shape[0], 1), dtype=torch.bool, device=hb.device)], dim=1)
            if self.nav_enabled else red_pad
        )
        hb_next = hb + self.conv_bb(hb_n, hb_n, blue_pad, edges=bb_pairs)
        hb_next = hb_next + self.conv_br(self.nb_2q(hb_next), self.nb_2kv(m_cand), cand_pad, edges=br_pairs)
        hb_next = hb_next + self.ffn_b(self.nb_ffn(hb_next))

        hr_next = hr + self.conv_rr(hr_n, hr_n, red_pad, edges=None)
        hr_next = hr_next + self.conv_rb(self.nr_2q(hr_next), self.nr_2kv(hb), blue_pad, edges=rb_pairs)
        hr_next = hr_next + self.ffn_r(self.nr_ffn(hr_next))

        if self.nav_enabled:
            all_air = torch.cat([hb, hr], dim=1)
            all_pad = torch.cat([blue_pad, red_pad], dim=1)
            hn_next = h_nav + self.conv_nav(self.nn_q(h_nav), self.nn_kv(all_air), all_pad, edges=None)
            hn_next = hn_next + self.ffn_n(self.nn_ffn(hn_next))
        else:
            hn_next = None
        return hb_next, hr_next, hn_next


class GNNCommanderNet(nn.Module):
    """Edge-Conditioned GATv2 Commander (Exp 31):
    Node embed -> L bidirectional HeteroGATv2Layers (`E_bb`, `E_br`, mirrored `E_rb`) ->
    Pointer MLP discrete head, optional 5D continuous Dubins Navigation head, and pooled value head."""

    def __init__(self, d=64, layers=2, heads=4, nav_enabled=True, nav_init_log_std=0.0, attn_dim=32):
        super().__init__()
        self.kind = "gnn"
        self.d = d
        self.nav_enabled = bool(nav_enabled)
        tok_dim = DETR_TOKEN_DIM if self.nav_enabled else TOKEN_DIM
        self.arch = {
            "kind": "gnn", "d": d, "layers": layers, "heads": heads,
            "nav_enabled": self.nav_enabled, "nav_init_log_std": float(nav_init_log_std), "attn_dim": int(attn_dim),
        }
        self.embed = nn.Linear(tok_dim, d)
        self.layers = nn.ModuleList([HeteroGATv2Layer(d, heads, nav_enabled=self.nav_enabled, attn_dim=attn_dim) for _ in range(layers)])
        self.out_norm_b = nn.LayerNorm(d)
        self.out_norm_r = nn.LayerNorm(d)
        if self.nav_enabled:
            self.nav_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.out_norm_n = nn.LayerNorm(d)
            self.nav_mlp, self.nav_log_std = _make_nav_head(d, init_log_std=nav_init_log_std)
        self.pointer = _mlp(2 * d + PAIR_DIM, d, 1)
        self.value_head = _mlp(2 * d, d, 1)

    def forward_structured(self, tokens, br_pairs, bb_pairs, blue_present, red_alive):
        B, S = blue_present.shape
        n_cand = S + 1 if self.nav_enabled else S
        x = self.embed(tokens)
        hb, hr = x[:, :S], x[:, S:2 * S]
        h_nav = self.nav_token.expand(B, 1, self.d) if self.nav_enabled else None
        blue_pad = blue_present <= 0
        red_pad = red_alive <= 0
        rb_pairs = _mirror_br_to_rb(br_pairs)
        bb = bb_pairs if bb_pairs is not None else torch.zeros((B, S, S, BB_PAIR_DIM), dtype=tokens.dtype, device=tokens.device)
        for layer in self.layers:
            hb, hr, h_nav = layer(hb, hr, h_nav, bb, br_pairs, rb_pairs, blue_pad, red_pad)
        hb = self.out_norm_b(hb)
        hr = self.out_norm_r(hr)
        h_cand = torch.cat([hr, self.out_norm_n(h_nav)], dim=1) if self.nav_enabled else hr

        hi = hb.unsqueeze(2).expand(B, S, n_cand, self.d)
        hj = h_cand.unsqueeze(1).expand(B, S, n_cand, self.d)
        disc_logits = self.pointer(torch.cat([hi, hj, br_pairs], dim=-1)).squeeze(-1)

        if self.nav_enabled:
            cand_ok = torch.cat([red_alive > 0, torch.ones((B, 1), dtype=torch.bool, device=tokens.device)], dim=1)
            cand_ok = cand_ok.unsqueeze(1).expand(B, S, n_cand)
            first = torch.zeros_like(cand_ok)
            first[..., 0] = True
            valid = torch.where(blue_pad.unsqueeze(-1), first, cand_ok)
            disc_logits = torch.where(valid, disc_logits, torch.full_like(disc_logits, NEG))
            nav_mean = self.nav_mlp(hb)
            nav_log_std = self.nav_log_std.clamp(-2.0, 0.5).view(1, 1, NAV_PARAM_DIM).expand(B, S, NAV_PARAM_DIM)
        else:
            red_ok = red_alive.unsqueeze(1) > 0
            no_red = ~red_ok.any(-1, keepdim=True)
            first = torch.zeros_like(red_ok)
            first[..., 0] = True
            valid = torch.where(no_red, first, red_ok)
            valid = torch.where(blue_pad.unsqueeze(-1), first, valid)
            disc_logits = torch.where(valid, disc_logits, torch.full_like(disc_logits, NEG))
            nav_mean, nav_log_std = None, None

        values = self.value_head(torch.cat([_masked_mean(hb, blue_present), _masked_mean(hr, red_alive)], dim=-1)).squeeze(-1)
        return disc_logits, nav_mean, nav_log_std, values

    def forward_parts(self, obs):
        if self.nav_enabled:
            tokens, br_pairs, bb_pairs, blue_present, red_alive = unpack_detr_obs(obs)
        else:
            tokens, br_pairs, blue_present, red_alive = unpack_obs(obs)
            bb_pairs = None
        return self.forward_structured(tokens, br_pairs, bb_pairs, blue_present, red_alive)

    def forward(self, obs):
        disc_logits, nav_mean, nav_log_std, values = self.forward_parts(obs)
        B = obs.shape[0]
        if self.nav_enabled:
            disc_flat = disc_logits.reshape(B, MAX_SIDE * N_CAND)
            cont_flat = torch.cat([nav_mean, nav_log_std], dim=-1).reshape(B, MAX_SIDE * 2 * NAV_PARAM_DIM)
            return torch.cat([disc_flat, cont_flat], dim=-1), values
        return disc_logits.reshape(B, MAX_SIDE * MAX_SIDE), values

    def act_structured(self, tokens, br_pairs, bb_pairs, blue_present, red_alive, deterministic=True, allow_nav=True):
        S = int(blue_present.shape[0])
        with torch.no_grad():
            disc_logits, nav_mean, nav_log_std, _ = self.forward_structured(
                torch.as_tensor(tokens, dtype=torch.float32).unsqueeze(0),
                torch.as_tensor(br_pairs, dtype=torch.float32).unsqueeze(0),
                None if bb_pairs is None else torch.as_tensor(bb_pairs, dtype=torch.float32).unsqueeze(0),
                torch.as_tensor(blue_present, dtype=torch.float32).unsqueeze(0),
                torch.as_tensor(red_alive, dtype=torch.float32).unsqueeze(0),
            )
            return _sample_or_argmax_structured(
                disc_logits, nav_mean, nav_log_std, S, self.nav_enabled, deterministic, allow_nav
            )

    def act(self, obs, deterministic=True, allow_nav=True):
        with torch.no_grad():
            disc_logits, nav_mean, nav_log_std, _ = self.forward_parts(
                torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            )
            disc, cont = _sample_or_argmax_structured(
                disc_logits, nav_mean, nav_log_std, MAX_SIDE, self.nav_enabled, deterministic, allow_nav
            )
        if self.nav_enabled:
            return [int(disc[i]) for i in range(MAX_SIDE)] + [cont[i] for i in range(MAX_SIDE)]
        return disc


# --------------------------------------------------------------------------- serialization
def save_commander(net, path, steps=None):
    torch.save({"arch": net.arch, "state_dict": net.state_dict(), "steps": steps}, path)


def load_commander(path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    arch = dict(blob["arch"])
    kind = arch.get("kind")
    if kind == "detr_nav":
        arch.pop("kind")
        net = DETRCommanderNet(**arch)
    elif kind == "gnn":
        arch.pop("kind")
        net = GNNCommanderNet(**arch)
    else:
        net = CommanderNet(**arch)
    net.load_state_dict(blob["state_dict"])
    net.eval()
    return net
