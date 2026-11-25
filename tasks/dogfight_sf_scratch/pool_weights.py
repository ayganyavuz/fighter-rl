"""Weighted opponent sampling for the league pool (Exp 23.2). No Sample Factory, no heavy imports: the env workers import it.

The gate (pool_gate.PoolGate) writes <run_dir>/pool_weights.json, {pool file name: weight}; every env worker reads it at each
reset (re-read only when the file changed) and draws the episode's opponent with those weights instead of uniformly. A weight is
`max(score - base, floor)` of the opponent's Han win rate: with base 0.5 and floor 0.02 a 78% opponent weighs 0.28, a 61% one
0.11, one at or under 52% only 0.02 (seen rarely, not never). A pool file without a weight gets the median of the others.
"""

import json
import os

import numpy as np

_CACHE = {}  # path -> (mtime, {name: weight})


def weights_path(pool_dir):
    """<run_dir>/pool_weights.json for the pool dir <run_dir>/opponent_pool"""
    return os.path.join(os.path.dirname(os.path.normpath(pool_dir)), "pool_weights.json")


def weight_of(score, base=0.5, floor=0.02):
    return max(float(score) - base, floor)


def write_weights(path, weights):
    tmp = path + ".tmp"  # atomic: workers read the file while the gate rewrites it
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(weights, f, indent=1)
    os.replace(tmp, path)


def read_weights(path):
    try:
        mtime = os.path.getmtime(path)
        if path in _CACHE and _CACHE[path][0] == mtime:
            return _CACHE[path][1]
        with open(path, encoding="utf-8") as f:
            weights = json.load(f)
        _CACHE[path] = (mtime, weights)
        return weights
    except (OSError, ValueError):
        return {}  # missing / mid-replace: the caller falls back to uniform


def probabilities(paths, weights):
    """Sampling probabilities of the pool files `paths` under `weights` (None if there are no weights at all)."""
    known = [weights[os.path.basename(p)] for p in paths if os.path.basename(p) in weights]
    if not known:
        return None
    default = float(np.median(known))
    w = np.array([weights.get(os.path.basename(p), default) for p in paths], dtype=float)
    return w / w.sum() if w.sum() > 0 else None


def choose(paths, path_to_weights):
    """One pool file, drawn with the weights in `path_to_weights` (uniform if the file is missing or empty)."""
    p = probabilities(paths, read_weights(path_to_weights))
    return str(np.random.choice(paths, p=p))


def effective_size(p):
    """1 / sum(p^2): how many equally likely opponents the distribution is worth."""
    p = np.asarray(p, dtype=float)
    return float(1.0 / np.sum(p ** 2))


# ---------------------------------------------------------------------------------------------------------------------
# Exp 24.4 (pfsp_gate.PfspGate): the pool is drawn with 0.5 * P_bot + 0.5 * P_PFSP, capped per member. The gate does this
# arithmetic and writes the final probabilities in the file format above, so the env workers need nothing new.
# ---------------------------------------------------------------------------------------------------------------------
def pfsp_weight(p, power=2.0, floor=0.02):
    """AlphaStar's f_hard: (1 - p)^power for p, the learner's win rate against the opponent, never below `floor`."""
    return max((1.0 - float(p)) ** float(power), floor)


def normalised(weights):
    """{name: weight} -> {name: probability}; uniform when every weight is 0."""
    total = sum(weights.values())
    if total <= 0:
        return {name: 1.0 / len(weights) for name in weights}
    return {name: w / total for name, w in weights.items()}


def mixture(parts):
    """[(share, {name: probability}), ...] -> {name: probability}, the share-weighted sum (the shares add up to 1)."""
    return {name: sum(share * probs[name] for share, probs in parts) for name in parts[0][1]}


def share_cap(n, max_share):
    """The cap a pool of n members really gets: max_share, but never below 1 / n (a cap of 25% cannot be met by fewer than 4
    members; the pool is then uniform)."""
    return max(float(max_share), 1.0 / n)


def cap_shares(probs, max_share):
    """Clip every probability to share_cap and give the excess to the others in proportion to what they have, until nobody
    is over: one member cannot take the pool (e.g. a snapshot that always runs away and so is never beaten)."""
    names = list(probs)
    p = np.array([probs[name] for name in names], dtype=float)
    cap = share_cap(len(p), max_share)
    for _ in range(len(p)):
        over = p > cap + 1e-12
        if not over.any():
            break
        excess = float((p[over] - cap).sum())
        p[over] = cap
        room = ~over & (p < cap - 1e-12)
        if not room.any():
            break
        p[room] += excess * (p[room] / p[room].sum() if p[room].sum() > 0 else 1.0 / room.sum())
    return {name: float(v) for name, v in zip(names, p)}


def anchor_share(n, min_share):
    """Exp 24.7: the pool share of the anchor (the learner's start policy) in a pool of n members, itself included:
    max(min_share, 1 / n), the rule of share_cap. One member (the first 5M steps) is the whole pool."""
    return max(float(min_share), 1.0 / n)
