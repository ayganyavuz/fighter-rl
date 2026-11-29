"""Commander networks (Exp 26): aircraft tokens -> per-token embeddings -> a pointer head scoring every (blue, red)
pair, and a pooled value head. Two encoders on the same heads:

- transformer: a token embedding, then self-attention layers (pre-LN) over all living aircraft, so every aircraft's
  embedding can look at specific others (who threatens whom, who is already on which target);
- deepsets (Zaheer et al., 2017): every token through the same MLP phi, the teams summarised by masked mean and max
  pools, every token's embedding = MLP([phi(x_i), pools]); no token-to-token attention, only the pooled summary.

Both are permutation-equivariant and independent of the team sizes: the weights do not depend on N or M, the
padding up to MAX_SIDE a side is masked. The pointer logit of blue i on red j is MLP([h_i, h_j, pair_ij]); dead or
absent reds get -1e9 (a finite mask, so log-probs stay finite), an absent blue slot a single valid choice (slot 0), so
it adds no entropy or gradient.
"""

import torch
from torch import nn

from tasks.dogfight_sf_scratch.commander.env import (
    BB_PAIR_DIM,
    DETR_TOKEN_DIM,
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


class CommanderNet(nn.Module):
    def __init__(self, kind="transformer", d=64, layers=2, heads=4):
        super().__init__()
        self.kind = kind
        self.arch = {"kind": kind, "d": d, "layers": layers, "heads": heads}
        if kind == "transformer":
            self.embed = nn.Linear(TOKEN_DIM, d)
            layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.out_norm = nn.LayerNorm(d)
        else:
            self.phi = _mlp(TOKEN_DIM, d, d)
            self.mix = _mlp(d + 4 * d, d, d)
        self.pointer = _mlp(2 * d + PAIR_DIM, d, 1)
        self.value_head = _mlp(2 * d, d, 1)

    def encode(self, tokens, present):
        """tokens (B, 2*MAX_SIDE, TOKEN_DIM), present (B, 2*MAX_SIDE) -> embeddings (B, 2*MAX_SIDE, d)."""
        if self.kind == "transformer":
            pad = present <= 0
            pad = pad.clone()
            pad[pad.all(1), 0] = False  # an all-padded row (terminal obs) would give NaN attention
            h = self.encoder(self.embed(tokens), src_key_padding_mask=pad)
            return self.out_norm(h)
        h = self.phi(tokens)
        mb, mr = present[:, :MAX_SIDE], present[:, MAX_SIDE:]
        hb, hr = h[:, :MAX_SIDE], h[:, MAX_SIDE:]
        ctx = torch.cat([_masked_mean(hb, mb), _masked_max(hb, mb), _masked_mean(hr, mr), _masked_max(hr, mr)], -1)
        return self.mix(torch.cat([h, ctx.unsqueeze(1).expand(-1, h.shape[1], -1)], -1))

    def forward(self, obs):
        """obs (B, OBS_DIM) -> logits (B, MAX_SIDE * MAX_SIDE) blue-major, values (B,)."""
        tokens, pairs, blue_present, red_alive = unpack_obs(obs)
        present = torch.cat([blue_present, red_alive], 1)
        h = self.encode(tokens, present)
        hb, hr = h[:, :MAX_SIDE], h[:, MAX_SIDE:]
        B = obs.shape[0]
        hi = hb.unsqueeze(2).expand(B, MAX_SIDE, MAX_SIDE, hb.shape[-1])
        hj = hr.unsqueeze(1).expand(B, MAX_SIDE, MAX_SIDE, hr.shape[-1])
        logits = self.pointer(torch.cat([hi, hj, pairs], -1)).squeeze(-1)  # (B, blue, red)
        red_ok = red_alive.unsqueeze(1) > 0
        no_red = ~red_ok.any(-1, keepdim=True)  # no living red at all (terminal obs): slot 0 valid
        first = torch.zeros_like(red_ok)
        first[..., 0] = True
        valid = torch.where(no_red, first, red_ok)
        absent = blue_present.unsqueeze(-1) <= 0  # absent / dead blue slot: only slot 0
        valid = torch.where(absent, first, valid)
        logits = torch.where(valid, logits, torch.full_like(logits, NEG))
        values = self.value_head(torch.cat([_masked_mean(hb, blue_present), _masked_mean(hr, red_alive)], -1)).squeeze(-1)
        return logits.reshape(B, MAX_SIDE * MAX_SIDE), values

    def act(self, obs, deterministic=True):
        """numpy obs (OBS_DIM,) -> action (MAX_SIDE,) ints, for evaluation."""
        with torch.no_grad():
            logits, _ = self.forward(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
            logits = logits.reshape(MAX_SIDE, MAX_SIDE)
            a = logits.argmax(-1) if deterministic else torch.distributions.Categorical(logits=logits).sample()
        return a.numpy()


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
        """q_in (B, Nq, d), kv_in (B, Nk, d), edges (B, Nq, Nk, edge_dim), key_pad_mask (B, Nk) bool (True=masked).
        Factored along the small edge_dim (no 5D edge projections materialized):
          q_i . (W_ke e_ij) = (q_i W_ke) . e_ij,   sum_j attn_ij (W_ve e_ij) = W_ve (sum_j attn_ij e_ij)."""
        B, Nq, _ = q_in.shape
        Nk = kv_in.shape[1]
        H, Dh = self.heads, self.hd
        q = self.q_proj(q_in).view(B, Nq, H, Dh).transpose(1, 2)
        k = self.k_proj(kv_in).view(B, Nk, H, Dh).transpose(1, 2)
        v = self.v_proj(kv_in).view(B, Nk, H, Dh).transpose(1, 2)
        q_e = torch.einsum("bhid,hde->bhie", q, self.ke_proj.weight.view(H, Dh, -1))
        scores = (torch.matmul(q, k.transpose(-2, -1)) + torch.einsum("bhie,bije->bhij", q_e, edges)) * self.scale
        pad = key_pad_mask.clone()
        pad[pad.all(1), 0] = False  # guard all-padded rows (terminal obs)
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
    """Relative-Attention DETR commander (Exp 27):
    2-layer scene Encoder (20 aircraft + learnable [NAV] token) -> 3-layer Relative-Attention Decoder
    (E_bb in Self-Attn K+V, E_br in Cross-Attn K+V) -> Relative dot-product discrete head (11 choices: 0..9 engage,
    10 nav), continuous Dubins+V_plan head (5 params), and pooled value head."""

    def __init__(self, d=64, enc_layers=2, dec_layers=3, heads=4):
        super().__init__()
        self.kind = "detr_nav"
        self.arch = {"kind": "detr_nav", "d": d, "enc_layers": enc_layers, "dec_layers": dec_layers, "heads": heads}
        self.d = d
        # Encoder
        self.embed = nn.Linear(DETR_TOKEN_DIM, d)
        self.nav_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, enc_layers, enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(d)
        # Decoder
        self.decoder = nn.ModuleList([DETRDecoderLayer(d, heads) for _ in range(dec_layers)])
        self.dec_norm = nn.LayerNorm(d)
        # Discrete relative dot-product head
        self.q_act = nn.Linear(d, d)
        self.k_act = nn.Linear(d, d)
        self.ke_act = nn.Linear(PAIR_DIM, d, bias=False)
        # Continuous Navigation head (small last-layer init for stable PPO start)
        self.nav_mlp = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, NAV_PARAM_DIM))
        nn.init.orthogonal_(self.nav_mlp[-1].weight, gain=0.01)
        nn.init.zeros_(self.nav_mlp[-1].bias)
        self.nav_log_std = nn.Parameter(torch.zeros(NAV_PARAM_DIM))
        # Value head
        self.value_head = _mlp(2 * d, d, 1)

    def forward_parts(self, obs):
        """obs (B, DETR_OBS_DIM) -> disc_logits (B, 10, 11), nav_mean (B, 10, 5), nav_log_std (B, 10, 5), values (B,)."""
        tokens, br_pairs, bb_pairs, blue_present, red_alive = unpack_detr_obs(obs)
        B = obs.shape[0]
        # 1. Encoder: 20 aircraft + 1 learnable [NAV] token
        x_air = self.embed(tokens)
        nav_tok = self.nav_token.expand(B, 1, self.d)
        x = torch.cat([x_air, nav_tok], dim=1)  # (B, 21, d)
        blue_pad = blue_present <= 0
        red_pad = red_alive <= 0
        nav_pad = torch.zeros((B, 1), dtype=torch.bool, device=obs.device)
        enc_pad = torch.cat([blue_pad, red_pad, nav_pad], dim=1)  # [NAV] is always unmasked -> never all-True
        h = self.enc_norm(self.encoder(x, src_key_padding_mask=enc_pad))
        m_blue, m_red, m_nav = h[:, :MAX_SIDE], h[:, MAX_SIDE:2 * MAX_SIDE], h[:, 2 * MAX_SIDE:]
        m_cand = torch.cat([m_red, m_nav], dim=1)  # (B, 11, d)
        cand_pad = torch.cat([red_pad, nav_pad], dim=1)  # (B, 11)
        # 2. Decoder: 3 layers of Relative Self-Attn (E_bb) + Relative Cross-Attn (E_br) + FFN
        z = m_blue
        for layer in self.decoder:
            z = layer(z, m_cand, bb_pairs, br_pairs, blue_pad, cand_pad)
        z_out = self.dec_norm(z)
        # 3. Discrete logits (B, 10, 11): relative dot-product (factored along PAIR_DIM)
        qa = self.q_act(z_out)
        ka = self.k_act(m_cand)
        qa_e = qa @ self.ke_act.weight  # (B, 10, PAIR_DIM)
        disc_logits = (torch.matmul(qa, ka.transpose(-2, -1))
                       + torch.einsum("bie,bije->bij", qa_e, br_pairs)) * (self.d ** -0.5)
        cand_ok = (~cand_pad).unsqueeze(1).expand(B, MAX_SIDE, N_CAND)
        first = torch.zeros_like(cand_ok)
        first[..., 0] = True  # absent/dead blues locked strictly to slot 0 (!= NAV_CHOICE) -> 0 entropy & 0 nav grad
        valid = torch.where(blue_pad.unsqueeze(-1), first, cand_ok)
        disc_logits = torch.where(valid, disc_logits, torch.full_like(disc_logits, NEG))
        # 4. Continuous Navigation head (B, 10, 5)
        nav_mean = self.nav_mlp(z_out)
        nav_log_std = self.nav_log_std.clamp(-2.0, 0.5).view(1, 1, NAV_PARAM_DIM).expand(B, MAX_SIDE, NAV_PARAM_DIM)
        # 5. Value head (B,)
        values = self.value_head(torch.cat([_masked_mean(z_out, blue_present), _masked_mean(m_red, red_alive)], -1)).squeeze(-1)
        return disc_logits, nav_mean, nav_log_std, values

    def forward(self, obs):
        """obs (B, DETR_OBS_DIM) -> params_flat (B, 10*11 + 10*2*5 = 210), values (B,)."""
        disc_logits, nav_mean, nav_log_std, values = self.forward_parts(obs)
        B = obs.shape[0]
        disc_flat = disc_logits.reshape(B, MAX_SIDE * N_CAND)
        cont_flat = torch.cat([nav_mean, nav_log_std], dim=-1).reshape(B, MAX_SIDE * 2 * NAV_PARAM_DIM)
        return torch.cat([disc_flat, cont_flat], dim=-1), values

    def act(self, obs, deterministic=True, allow_nav=True):
        """numpy obs (DETR_OBS_DIM,) -> 20-element tuple [disc_0..9, cont_0..9] for CommanderEnv.step()."""
        with torch.no_grad():
            disc_logits, nav_mean, nav_log_std, _ = self.forward_parts(
                torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            )
            lg = disc_logits[0].clone()
            if not allow_nav:
                # Mask out NAV_CHOICE for living blues that have at least one living red
                has_red = (lg[:, :MAX_SIDE] > -1e8).any(-1)
                lg[has_red, NAV_CHOICE] = NEG
            if deterministic:
                disc = lg.argmax(-1).numpy()
                cont = nav_mean[0].numpy()
            else:
                disc = torch.distributions.Categorical(logits=lg).sample().numpy()
                cont = torch.distributions.Normal(nav_mean[0], nav_log_std[0].exp()).sample().numpy()
        return [int(disc[i]) for i in range(MAX_SIDE)] + [cont[i].astype("float32") for i in range(MAX_SIDE)]


def save_commander(net, path, steps=None):
    torch.save({"arch": net.arch, "state_dict": net.state_dict(), "steps": steps}, path)


def load_commander(path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    arch = dict(blob["arch"])
    if arch.get("kind") == "detr_nav":
        arch.pop("kind")
        net = DETRCommanderNet(**arch)
    else:
        net = CommanderNet(**arch)
    net.load_state_dict(blob["state_dict"])
    net.eval()
    return net
