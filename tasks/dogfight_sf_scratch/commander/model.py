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

from tasks.dogfight_sf_scratch.commander.env import MAX_SIDE, PAIR_DIM, TOKEN_DIM, unpack_obs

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


def save_commander(net, path, steps=None):
    torch.save({"arch": net.arch, "state_dict": net.state_dict(), "steps": steps}, path)


def load_commander(path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    net = CommanderNet(**blob["arch"])
    net.load_state_dict(blob["state_dict"])
    net.eval()
    return net
