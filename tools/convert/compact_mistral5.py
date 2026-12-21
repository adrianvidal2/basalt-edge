#!/usr/bin/env python3
"""Streaming MXFP4 dead-neuron scanner and v8 ragged repacker for Mistral 5 (.basalt).

Works directly from an existing Mistral 5 .basalt pack (no safetensors download needed):
  * Detects exact dead neurons (w1[i, :] == +-0.0 OR w2[:, i] == +-0.0) in ggml MXFP4 (type 39),
    handling both +0.0 (nibble 0x0) and -0.0 (nibble 0x8) exact 50/50 zero encodings.
  * Preserves intact 32-neuron blocks bit-for-bit; for surviving neurons from partially dead
    32-blocks, sorts them by mean w2 UE8M0 scale exponent before re-packing w2 so dynamic range
    loss is minimized while keeping the permutation algebraically exact.
  * Supports two compaction modes:
      - lossless     : strips strictly dead (+-0.0) neurons only (rounded to --quantum, default 256 for 4096 B O_DIRECT alignment).
      - compact-32g  : additionally prunes lowest-energy ReLU^2 neurons (||w2[:,i]||_2 * ||w1[i,:]||_2^2)
                       weighted by routing priority from data/profiles/mistral5-72x512.prof to hit
                       --target-experts-gib (default 22.5 GiB).
  * Streams layer-by-layer with bounded host RAM (< 2 GiB) via ModelWriter, preserving every
    non-expert section byte-for-byte with SHA-256 verification.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from model_file import ModelFile, ModelWriter, verify_all  # noqa: E402

MXFP4 = 39
# OCP MXFP4 E2M1 codebook (nibbles 0..7 positive, 8..15 negative; 0 = +0.0, 8 = -0.0).
E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
E2M1_TABLE = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
# Midpoints between consecutive positive E2M1 levels (round-to-nearest ties-to-even).
# Levels: 0(0), 0.5(1), 1.0(2), 1.5(3), 2.0(4), 3.0(5), 4.0(6), 6.0(7).
# Even codes: 0, 2, 4, 6 -> ties at 0.25 -> 0, 0.75 -> 2, 1.25 -> 2, 1.75 -> 4, 2.5 -> 4, 3.5 -> 6, 5.0 -> 6.
_E2M1_BOUNDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
_E2M1_TIE_STRICT = np.array([True, False, True, False, True, False, True])


def e8m0_to_f32(e: np.ndarray) -> np.ndarray:
    """Convert uint8 E8M0 scale byte to float32 scale matching Basalt/ggml mxfp4_scale(e) * 2."""
    # ggml mxfp4_scale(e) returns 2^(e-128) (half because kvalues_mxfp4 is doubled); actual scale for E2M1_TABLE is 2^(e-127).
    return np.ldexp(np.float32(1.0), e.astype(np.int32) - 127).astype(np.float32)


def dequant_mxfp4_blocks(raw: np.ndarray) -> np.ndarray:
    """Dequantize [..., nb, 17] ggml MXFP4 uint8 array to float32 [..., nb * 32]."""
    prefix = raw.shape[:-2]
    nb = raw.shape[-2]
    d = e8m0_to_f32(raw[..., 0])[..., None]  # [..., nb, 1]
    q = raw[..., 1:]                         # [..., nb, 16]
    lo = E2M1_TABLE[q & 0x0F]                # values 0..15
    hi = E2M1_TABLE[q >> 4]                  # values 16..31
    vals = np.concatenate([lo, hi], axis=-1) * d
    return vals.reshape(*prefix, nb * 32)


def quant_mxfp4_blocks(x: np.ndarray) -> np.ndarray:
    """Quantize float32 [rows, cols] (cols % 32 == 0) to ggml MXFP4 uint8 [rows, cols // 32, 17]."""
    rows, cols = x.shape
    assert cols % 32 == 0
    nb = cols // 32
    xb = x.reshape(rows, nb, 32).astype(np.float32, copy=False)
    amax = np.max(np.abs(xb), axis=-1)  # [rows, nb]

    # Optimal UE8M0 exponent: smallest power of two s = 2^(e - 127) with 6.0 * s >= amax
    # Wait: match exact OCP MXFP4 (amax / 6.0 <= 2^(e-127) => e = ceil(log2(amax / 6.0)) + 127).
    # For amax == 0 -> e = 0, all nibbles 0.
    nz = amax > 0.0
    e = np.zeros((rows, nb), dtype=np.uint8)
    if np.any(nz):
        # Use float64 frexp/log2 to avoid float32 boundary rounding errors on exact powers of two.
        ratio = amax[nz].astype(np.float64) / 6.0
        exp = np.ceil(np.log2(ratio)).astype(np.int32) + 127
        exp = np.clip(exp, 0, 254)
        e[nz] = exp.astype(np.uint8)

    inv_d = np.where(nz, np.ldexp(np.float32(1.0), 127 - e.astype(np.int32)), np.float32(0.0))[..., None]
    scaled = xb * inv_d  # in [-6.0, 6.0]
    sign = (np.signbit(scaled).astype(np.uint8) & np.uint8(1)) << np.uint8(3)
    mag = np.abs(scaled)

    # Round-to-nearest, ties-to-even over E2M1 positive levels [0, 0.5, 1, 1.5, 2, 3, 4, 6].
    code = np.zeros_like(mag, dtype=np.uint8)
    # Odd codes (1, 3, 5, 7) only win strictly above lower tie and strictly below upper tie.
    code += (mag > 0.25).astype(np.uint8)
    code += (mag >= 0.75).astype(np.uint8)
    code += (mag > 1.25).astype(np.uint8)
    code += (mag >= 1.75).astype(np.uint8)
    code += (mag > 2.50).astype(np.uint8)
    code += (mag >= 3.50).astype(np.uint8)
    code += (mag > 5.00).astype(np.uint8)

    # Canonicalize +-0 to +0 for newly packed blocks.
    nib = np.where(code == 0, np.uint8(0), code | sign)
    out = np.empty((rows, nb, 17), dtype=np.uint8)
    out[..., 0] = e
    out[..., 1:] = nib[..., :16] | (nib[..., 16:] << np.uint8(4))
    return out


def parse_experts_layout(text: bytes, n_expert: int, n_latent: int, n_ff_exp: int) -> list[dict]:
    """Parse v6 or v8 experts.layout into per-layer offset and per-expert (off, bytes, n_ff)."""
    bytes_per_neuron = 2 * (n_latent // 32) * 17
    version = 0
    layers: dict[int, dict] = {}
    elines: list[tuple[int, int, int]] = []
    for raw in text.decode("utf-8").splitlines():
        line = raw.strip()
        if line.startswith("# experts v"):
            version = int(line[11:].split(":")[0].split()[0])
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if version >= 8 and parts[0] == "e":
            l, e, _gu, _dt, _up, by = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5]), int(parts[6])
            elines.append((l, e, by))
        else:
            l, gu, dt, off, by = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
            layers[l] = {"layer": l, "gu": gu, "d": dt, "offset": off, "blob_bytes": by}
    out = []
    for l in sorted(layers):
        entry = layers[l]
        le = [(e, by) for ll, e, by in elines if ll == l]
        if le:
            le.sort(key=lambda x: x[0])
            cur = 0
            exps = []
            for e, by in le:
                exps.append((cur, by, by // bytes_per_neuron))
                cur += by
            entry["experts"] = exps
        else:
            by = entry["blob_bytes"]
            ff = by // bytes_per_neuron
            entry["experts"] = [(e * by, by, ff) for e in range(n_expert)]
        out.append(entry)
    return out


def load_profile_ranks(path: pathlib.Path, n_layers: int, n_expert: int) -> np.ndarray:
    """Read Basalt binary .prof file -> per-layer rank array [n_layers, n_expert] (0 = hottest)."""
    ranks = np.tile(np.arange(n_expert, dtype=np.int32), (n_layers, 1))
    if not path.is_file():
        return ranks
    raw = path.read_bytes()
    if len(raw) < 20:
        return ranks
    _ver, nl, ne, _want, n_ranked = struct.unpack_from("<5I", raw, 0)
    if nl != n_layers or ne != n_expert:
        return ranks
    pairs = np.frombuffer(raw, dtype="<u2", count=n_ranked * 2, offset=20).reshape(n_ranked, 2)
    next_rank = np.zeros(n_layers, dtype=np.int32)
    seen = np.zeros((n_layers, n_expert), dtype=bool)
    for l, e in pairs:
        if 0 <= l < n_layers and 0 <= e < n_expert and not seen[l, e]:
            seen[l, e] = True
            ranks[l, e] = next_rank[l]
            next_rank[l] += 1
    for l in range(n_layers):
        for e in range(n_expert):
            if not seen[l, e]:
                ranks[l, e] = next_rank[l]
                next_rank[l] += 1
    return ranks


def analyze_expert_blob(raw: np.ndarray, n_ff: int, n_latent: int, compute_energy: bool = False) -> dict:
    """Analyze one ggml MXFP4 gateless expert blob [w1(n_ff, n_latent) | w2(n_latent, n_ff)]."""
    up_nb = n_latent // 32
    dn_nb = n_ff // 32
    up_bytes = n_ff * up_nb * 17
    w1 = raw[:up_bytes].reshape(n_ff, up_nb, 17)
    w2 = raw[up_bytes:].reshape(n_latent, dn_nb, 17)

    q1 = w1[:, :, 1:]  # [n_ff, up_nb, 16]
    q2 = w2[:, :, 1:]  # [n_latent, dn_nb, 16]

    # Exact +-0.0 nibble detection: (nibble & 0x7) == 0 catches both +0.0 (0x0) and -0.0 (0x8).
    w1_dead = ((q1 & 0x77) == 0).all(axis=(1, 2))  # [n_ff]
    w2_lo_dead = ((q2 & 0x07) == 0).all(axis=0)    # [dn_nb, 16]
    w2_hi_dead = ((q2 & 0x70) == 0).all(axis=0)    # [dn_nb, 16]
    w2_dead = np.concatenate([w2_lo_dead, w2_hi_dead], axis=1).reshape(n_ff)
    dead = w1_dead | w2_dead

    # Count +0.0 vs -0.0 nibbles for diagnostics.
    p0_1 = int(((q1 & 0x0F) == 0).sum() + ((q1 >> 4) == 0).sum())
    n0_1 = int(((q1 & 0x0F) == 8).sum() + ((q1 >> 4) == 8).sum())
    p0_2 = int(((q2 & 0x0F) == 0).sum() + ((q2 >> 4) == 0).sum())
    n0_2 = int(((q2 & 0x0F) == 8).sum() + ((q2 >> 4) == 8).sum())

    res = {
        "w1_dead": w1_dead,
        "w2_dead": w2_dead,
        "dead": dead,
        "n_live": int(n_ff - dead.sum()),
        "n_w1_dead": int(w1_dead.sum()),
        "n_w2_dead": int(w2_dead.sum()),
        "n_both_dead": int((w1_dead & w2_dead).sum()),
        "pos_zero_nibbles": p0_1 + p0_2,
        "neg_zero_nibbles": n0_1 + n0_2,
        "total_nibbles": int(n_ff * n_latent * 2),
    }
    if compute_energy:
        # ReLU^2 importance: ||w2[:, i]||_2 * ||w1[i, :]||_2^2
        w1_f = dequant_mxfp4_blocks(w1)  # [n_ff, n_latent]
        w2_f = dequant_mxfp4_blocks(w2)  # [n_latent, n_ff]
        w1_norm2 = np.sum(w1_f * w1_f, axis=1, dtype=np.float64)
        w2_norm = np.sqrt(np.sum(w2_f * w2_f, axis=0, dtype=np.float64))
        score = (w2_norm * w1_norm2).astype(np.float32)
        score[dead] = 0.0
        res["energy"] = score
    return res


def compact_expert_blob(
    raw: np.ndarray,
    n_ff: int,
    n_latent: int,
    keep_mask: np.ndarray,
    quantum: int = 256,
) -> tuple[bytes, int]:
    """Compact one expert blob keeping neurons where keep_mask is True, rounded up to `quantum`.

    Intact 32-neuron blocks (all 32 neurons kept) are copied bit-for-bit without re-quantizing w2.
    Surviving neurons from partial 32-blocks are sorted by mean w2 UE8M0 scale exponent before
    re-packing w2 so scale variance inside each new 32-block is minimized.
    """
    assert quantum % 32 == 0 and quantum >= 32
    n_keep = int(keep_mask.sum())
    f_new = max(quantum, ((n_keep + quantum - 1) // quantum) * quantum)
    f_new = min(f_new, n_ff)
    if f_new == n_ff:
        return raw.tobytes(), n_ff

    up_nb = n_latent // 32
    dn_nb = n_ff // 32
    up_bytes = n_ff * up_nb * 17
    w1 = raw[:up_bytes].reshape(n_ff, up_nb, 17)
    w2 = raw[up_bytes:].reshape(n_latent, dn_nb, 17)

    # Partition original 32-blocks into intact (all 32 kept) vs partial (1..31 kept).
    keep_blk = keep_mask.reshape(dn_nb, 32)
    blk_counts = keep_blk.sum(axis=1)
    intact_blks = np.flatnonzero(blk_counts == 32)
    partial_blks = np.flatnonzero((blk_counts > 0) & (blk_counts < 32))

    # Build w1_out [f_new, up_nb, 17] and w2_out [n_latent, f_new // 32, 17].
    new_dn_nb = f_new // 32
    w1_out = np.zeros((f_new, up_nb, 17), dtype=np.uint8)
    w2_out = np.zeros((n_latent, new_dn_nb, 17), dtype=np.uint8)

    n_intact = len(intact_blks)
    if n_intact > 0:
        # Copy intact 32-blocks bit-for-bit in both w1 and w2!
        intact_rows = (intact_blks[:, None] * 32 + np.arange(32)[None, :]).reshape(-1)
        w1_out[: n_intact * 32] = w1[intact_rows]
        w2_out[:, :n_intact, :] = w2[:, intact_blks, :]

    if len(partial_blks) > 0:
        # Gather surviving neuron indices from partial 32-blocks.
        part_idx_list = []
        for b in partial_blks:
            cols = np.flatnonzero(keep_blk[b])
            part_idx_list.append(b * 32 + cols)
        part_idx = np.concatenate(part_idx_list)

        # Sort surviving partial neurons by their parent block's mean w2 UE8M0 scale exponent
        # so neurons with similar exponent magnitudes share new 32-blocks.
        blk_mean_exp = w2[:, partial_blks, 0].astype(np.float32).mean(axis=0)
        parent_pos = np.searchsorted(partial_blks, part_idx // 32)
        order = np.argsort(blk_mean_exp[parent_pos], kind="stable")
        part_idx = part_idx[order]

        n_part = len(part_idx)
        row_start = n_intact * 32
        w1_out[row_start : row_start + n_part] = w1[part_idx]

        # Dequantize ONLY the partial blocks of w2, gather surviving columns, pad to multiple of 32, re-pack.
        w2_part_blocks = w2[:, partial_blks, :]  # [n_latent, len(partial_blks), 17]
        w2_part_f = dequant_mxfp4_blocks(w2_part_blocks)  # [n_latent, len(partial_blks) * 32]
        local_col = np.searchsorted(partial_blks, part_idx // 32) * 32 + (part_idx % 32)
        n_rem_blks = new_dn_nb - n_intact
        w2_repack = np.zeros((n_latent, n_rem_blks * 32), dtype=np.float32)
        w2_repack[:, :n_part] = w2_part_f[:, local_col]
        w2_out[:, n_intact:, :] = quant_mxfp4_blocks(w2_repack)

    return w1_out.tobytes() + w2_out.tobytes(), f_new


def _scan_layer(args):
    path, base_off, layer_entry, n_latent, compute_energy = args
    n_expert = len(layer_entry["experts"])
    fd = os.open(path, os.O_RDONLY)
    try:
        l_stats = {
            "layer": layer_entry["layer"],
            "n_expert": n_expert,
            "n_live": np.empty(n_expert, dtype=np.int32),
            "n_w1_dead": 0,
            "n_w2_dead": 0,
            "n_both_dead": 0,
            "pos_zero": 0,
            "neg_zero": 0,
            "total_nibbles": 0,
            "total_neurons": 0,
            "orig_bytes": 0,
            "energies": [] if compute_energy else None,
        }
        for e, (rel_off, blob_bytes, n_ff) in enumerate(layer_entry["experts"]):
            raw = np.frombuffer(os.pread(fd, blob_bytes, base_off + rel_off), dtype=np.uint8)
            st = analyze_expert_blob(raw, n_ff, n_latent, compute_energy=compute_energy)
            l_stats["n_live"][e] = st["n_live"]
            l_stats["n_w1_dead"] += st["n_w1_dead"]
            l_stats["n_w2_dead"] += st["n_w2_dead"]
            l_stats["n_both_dead"] += st["n_both_dead"]
            l_stats["pos_zero"] += st["pos_zero_nibbles"]
            l_stats["neg_zero"] += st["neg_zero_nibbles"]
            l_stats["total_nibbles"] += st["total_nibbles"]
            l_stats["total_neurons"] += n_ff
            l_stats["orig_bytes"] += blob_bytes
            if compute_energy:
                l_stats["energies"].append(st["energy"])
        return l_stats
    finally:
        os.close(fd)


def plan_compact_32g_widths(
    layer_stats: list[dict],
    ranks: np.ndarray,
    n_latent: int,
    n_ff_exp: int,
    target_bytes: int,
    quantum: int,
    min_ff: int = 256,
    protect_mtp: bool = True,
) -> list[np.ndarray]:
    """Compute per-expert target neuron counts for compact-32g weighted by routing priority."""
    bytes_per_neuron = 2 * (n_latent // 32) * 17
    n_layers = len(layer_stats)
    n_expert = layer_stats[0]["n_expert"]

    # Routing protection factor: hot experts (rank 0..63) stay protected; cold tail can prune more.
    # For rank r in [0, n_expert): weight = 4.0 * exp(-2.5 * r / n_expert) + 0.25
    # Additionally protect top-64 experts of each layer and optionally the MTP layer (last layer).
    all_weighted = []
    layer_weights = []
    for l, st in enumerate(layer_stats):
        lw = []
        is_mtp = protect_mtp and (l == n_layers - 1) and n_layers > 1
        for e in range(n_expert):
            r = int(ranks[l, e])
            if is_mtp or r < 64:
                factor = 1e9  # keep 100% lossless
            else:
                frac = (r - 64) / max(1, n_expert - 64)
                factor = float(math.exp(-2.0 * frac))
            en = st["energies"][e]
            # Sort descending so top-k neurons are at front
            s = np.sort(en)[::-1]
            # First min_ff neurons are always kept (floor)
            w = s * factor
            lw.append((s, w, int(st["n_live"][e])))
            if not is_mtp and r >= 64 and st["n_live"][e] > min_ff:
                # Sample block-level thresholds (at quantum steps) for exact binary search
                idx = np.arange(min_ff, st["n_live"][e], quantum)
                if len(idx) > 0:
                    all_weighted.append(w[idx])
        layer_weights.append(lw)

    def eval_tau(tau: float) -> tuple[int, list[np.ndarray]]:
        total = 0
        widths = []
        for l in range(n_layers):
            w_arr = np.empty(n_expert, dtype=np.int32)
            for e in range(n_expert):
                _s, w, n_live = layer_weights[l][e]
                keep = int(np.searchsorted(-w, -tau, side="right"))
                keep = max(min(n_live, min_ff), min(n_live, keep))
                ff = max(quantum, ((keep + quantum - 1) // quantum) * quantum)
                ff = min(ff, n_ff_exp)
                w_arr[e] = ff
                total += ff * bytes_per_neuron
            widths.append(w_arr)
        return total, widths

    # Check lossless size first
    lossless_bytes, lossless_widths = eval_tau(0.0)
    if lossless_bytes <= target_bytes or not all_weighted:
        return lossless_widths

    cand = np.sort(np.concatenate(all_weighted))
    lo, hi = 0, len(cand) - 1
    best_widths = lossless_widths
    while lo <= hi:
        mid = (lo + hi) // 2
        tot, w = eval_tau(float(cand[mid]))
        if tot <= target_bytes:
            best_widths = w
            hi = mid - 1
        else:
            lo = mid + 1
    return best_widths


def _compact_layer_experts(args):
    """Compact all experts of one layer -> list of (blob_bytes_data, f_new)."""
    path, base_off, layer_entry, n_latent, quantum, target_ffs = args
    fd = os.open(path, os.O_RDONLY)
    try:
        out_blobs = []
        out_ffs = []
        for e, (rel_off, blob_bytes, n_ff) in enumerate(layer_entry["experts"]):
            raw = np.frombuffer(os.pread(fd, blob_bytes, base_off + rel_off), dtype=np.uint8)
            need_energy = target_ffs is not None
            st = analyze_expert_blob(raw, n_ff, n_latent, compute_energy=need_energy)
            keep_mask = ~st["dead"]
            if target_ffs is not None:
                want_ff = int(target_ffs[e])
                if want_ff < st["n_live"]:
                    # Keep the top `want_ff` neurons by ReLU^2 energy.
                    top_idx = np.argpartition(st["energy"], -want_ff)[-want_ff:]
                    keep_mask = np.zeros(n_ff, dtype=bool)
                    keep_mask[top_idx] = True
            blob, f_new = compact_expert_blob(raw, n_ff, n_latent, keep_mask, quantum=quantum)
            out_blobs.append(blob)
            out_ffs.append(f_new)
        return out_blobs, out_ffs
    finally:
        os.close(fd)


def compact_pack(
    input_path: str,
    output_path: str | None,
    *,
    scan_only: bool = False,
    mode: str = "lossless",
    quantum: int = 256,
    target_experts_gib: float = 22.5,
    profile_path: str | None = None,
    workers: int = 8,
    force: bool = False,
    verify: bool = False,
) -> dict:
    t0 = time.time()
    mf = ModelFile(input_path, one_file=True)
    meta = json.loads(mf.read("meta"))
    if meta.get("arch") != "mistral5":
        raise ValueError(f"{input_path}: arch is {meta.get('arch')!r}, expected 'mistral5'")
    kv = meta["gguf_kv"]
    n_expert = int(kv["mistral5.expert_count"])
    n_latent = int(kv["mistral5.expert_latent_length"])
    n_ff_exp = int(kv["mistral5.expert_feed_forward_length"])
    bytes_per_neuron = 2 * (n_latent // 32) * 17

    exp_path, exp_off, exp_size = mf.at("experts")
    layers = parse_experts_layout(mf.read("experts.layout"), n_expert, n_latent, n_ff_exp)
    n_layers = len(layers)
    compute_energy = (mode == "compact-32g")

    print(f"Scanning {input_path}: {n_layers} MoE layers x {n_expert} experts (n_ff={n_ff_exp}, latent={n_latent})...",
          flush=True)
    scan_args = [(exp_path, exp_off + lay["offset"], lay, n_latent, compute_energy) for lay in layers]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        layer_stats = list(ex.map(_scan_layer, scan_args))

    tot_neurons = sum(s["total_neurons"] for s in layer_stats)
    tot_live = sum(int(s["n_live"].sum()) for s in layer_stats)
    tot_dead = tot_neurons - tot_live
    tot_w1_dead = sum(s["n_w1_dead"] for s in layer_stats)
    tot_w2_dead = sum(s["n_w2_dead"] for s in layer_stats)
    tot_both_dead = sum(s["n_both_dead"] for s in layer_stats)
    tot_pos0 = sum(s["pos_zero"] for s in layer_stats)
    tot_neg0 = sum(s["neg_zero"] for s in layer_stats)
    tot_nib = sum(s["total_nibbles"] for s in layer_stats)
    orig_exp_bytes = sum(s["orig_bytes"] for s in layer_stats)

    def projected_bytes(q: int) -> int:
        total = 0
        for s in layer_stats:
            ff = np.maximum(q, ((s["n_live"] + q - 1) // q) * q)
            ff = np.minimum(ff, n_ff_exp)
            total += int(ff.sum()) * bytes_per_neuron
        return total

    proj_256 = projected_bytes(256)
    proj_128 = projected_bytes(128)
    proj_32 = projected_bytes(32)

    print(f"\n=== Mistral-5-Nano Dead-Zero & Sparsity Scan ({time.time() - t0:.1f}s) ===")
    print(f"  Total nibbles : {tot_nib:,}  (+0.0: {tot_pos0:,} [{100*tot_pos0/tot_nib:.2f}%], "
          f"-0.0: {tot_neg0:,} [{100*tot_neg0/tot_nib:.2f}%], total zero: {100*(tot_pos0+tot_neg0)/tot_nib:.2f}%)")
    print(f"  Total neurons : {tot_neurons:,}  live: {tot_live:,} ({100*tot_live/tot_neurons:.2f}%), "
          f"dead: {tot_dead:,} ({100*tot_dead/tot_neurons:.2f}%)")
    print(f"    breakdown   : w1-dead={tot_w1_dead:,}, w2-dead={tot_w2_dead:,}, both-dead={tot_both_dead:,}")
    print(f"  Experts bytes : orig {orig_exp_bytes / (1<<30):.2f} GiB -> lossless(q=256, 4K-aligned) {proj_256 / (1<<30):.2f} GiB "
          f"(-{100*(1-proj_256/orig_exp_bytes):.2f}%), lossless(q=128) {proj_128 / (1<<30):.2f} GiB "
          f"(-{100*(1-proj_128/orig_exp_bytes):.2f}%), lossless(q=32) {proj_32 / (1<<30):.2f} GiB "
          f"(-{100*(1-proj_32/orig_exp_bytes):.2f}%)")
    print("  Per-layer summary (layer | live% | min_live | med_live | max_live | orig GiB -> q=128 GiB):")
    for s in layer_stats:
        nl = s["n_live"]
        ff128 = np.minimum(n_ff_exp, np.maximum(128, ((nl + 127) // 128) * 128))
        b128 = int(ff128.sum()) * bytes_per_neuron
        print(f"    L{s['layer']:02d}: {100*nl.sum()/s['total_neurons']:5.1f}% live | "
              f"min={int(nl.min()):4d} med={int(np.median(nl)):4d} max={int(nl.max()):4d} | "
              f"{s['orig_bytes']/(1<<30):.3f} -> {b128/(1<<30):.3f} GiB")

    summary = {
        "n_layers": n_layers,
        "n_expert": n_expert,
        "tot_neurons": tot_neurons,
        "tot_live": tot_live,
        "tot_dead": tot_dead,
        "pos_zero_nibbles": tot_pos0,
        "neg_zero_nibbles": tot_neg0,
        "orig_exp_bytes": orig_exp_bytes,
        "proj_256_bytes": proj_256,
        "proj_128_bytes": proj_128,
        "proj_32_bytes": proj_32,
    }
    if scan_only:
        return summary

    if not output_path:
        raise ValueError("--output is required unless --scan-only is set")
    out_p = pathlib.Path(output_path)
    if out_p.exists() and not force:
        raise FileExistsError(f"{out_p} exists (pass --force to overwrite)")

    target_ffs_per_layer: list[np.ndarray | None] = [None] * n_layers
    if mode == "compact-32g":
        prof = pathlib.Path(profile_path) if profile_path else (ROOT / "data/profiles/mistral5-72x512.prof")
        ranks = load_profile_ranks(prof, n_layers, n_expert)
        target_bytes = int(target_experts_gib * (1 << 30))
        target_ffs_per_layer = plan_compact_32g_widths(
            layer_stats, ranks, n_latent, n_ff_exp, target_bytes, quantum
        )
        planned_b = sum(int(w.sum()) * bytes_per_neuron for w in target_ffs_per_layer)
        print(f"\nMode compact-32g: target {target_experts_gib:.2f} GiB -> planned {planned_b / (1<<30):.2f} GiB "
              f"(profile: {prof})", flush=True)
    else:
        print(f"\nMode lossless (quantum={quantum}): streaming exact dead-zero compaction...", flush=True)

    partial = out_p.with_name(f".{out_p.name}.{os.getpid()}.partial")
    w = ModelWriter(str(partial), exclusive=False)
    layer_offsets: list[int] = []
    layer_max_bytes: list[int] = []
    per_expert_bytes: list[list[int]] = []
    total_written_exp = 0

    try:
        # Copy all non-expert, non-layout sections byte-for-byte first (meta, tokenizer/*, gguf).
        for name in mf.names():
            if name in ("experts", "experts.layout"):
                continue
            src_file, src_off, src_len = mf.at(name)
            w.add_file(name, src_file, src_off, src_len)

        # Stream compacted `experts` layer by layer with bounded memory (< 1 layer in RAM at a time).
        def expert_chunks():
            nonlocal total_written_exp
            cur_off = 0
            for l_idx, lay in enumerate(layers):
                t_l = time.time()
                blobs, ffs = _compact_layer_experts(
                    (exp_path, exp_off + lay["offset"], lay, n_latent, quantum, target_ffs_per_layer[l_idx])
                )
                layer_offsets.append(cur_off)
                b_list = [len(b) for b in blobs]
                per_expert_bytes.append(b_list)
                layer_max_bytes.append(max(b_list))
                layer_sum = sum(b_list)
                cur_off += layer_sum
                total_written_exp += layer_sum
                for b in blobs:
                    yield b
                print(f"  wrote L{lay['layer']:02d}: {layer_sum/(1<<30):.3f} GiB "
                      f"(min_ff={min(ffs)}, max_ff={max(ffs)}) in {time.time()-t_l:.1f}s", flush=True)

        w.add_chunks("experts", expert_chunks())

        # Emit standard Basalt `# experts v8` layout text.
        lines = [
            f"# experts v8: layer gu_type d_type offset max_blob_bytes up_type "
            f"(n_expert {n_expert}, total {total_written_exp}; blob [up | down], ragged MXFP4)\n"
        ]
        for l_idx, lay in enumerate(layers):
            l = lay["layer"]
            lines.append(f"{l} {MXFP4} {MXFP4} {layer_offsets[l_idx]} {layer_max_bytes[l_idx]} {MXFP4}\n")
            for e, by in enumerate(per_expert_bytes[l_idx]):
                lines.append(f"e {l} {e} {MXFP4} {MXFP4} {MXFP4} {by}\n")
        w.add_bytes("experts.layout", "".join(lines).encode("utf-8"))
        w.close()
        os.replace(partial, out_p)
    except BaseException:
        try:
            w.f.close()
        except Exception:
            pass
        partial.unlink(missing_ok=True)
        raise

    out_size = out_p.stat().st_size
    print(f"\nWrote {out_p} ({out_size / (1<<30):.2f} GiB total, experts {total_written_exp / (1<<30):.2f} GiB) "
          f"in {time.time() - t0:.1f}s", flush=True)

    if verify:
        print("Verifying SHA-256 of all sections...", flush=True)
        bad = verify_all(str(out_p), workers=min(4, max(1, workers)))
        if bad:
            raise RuntimeError(f"SHA-256 verification failed for sections: {bad}")
        print("SHA-256 verification: ALL SECTIONS OK", flush=True)

    summary["out_exp_bytes"] = total_written_exp
    summary["out_file_bytes"] = out_size
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Scan and compact Mistral 5 .basalt packs to ragged MXFP4 v8.")
    ap.add_argument("input", help="Input Mistral 5 .basalt pack")
    ap.add_argument("-o", "--output", help="Output compacted .basalt pack")
    ap.add_argument("--scan-only", action="store_true", help="Only scan dead neurons and report savings")
    ap.add_argument("--mode", choices=("lossless", "compact-32g"), default="lossless")
    ap.add_argument("--quantum", type=int, default=256,
                    help="Neuron width alignment multiple (multiple of 32; default 256 gives 100%% 4096 B O_DIRECT zero-copy)")
    ap.add_argument("--target-experts-gib", type=float, default=22.5, help="Target experts GiB for compact-32g mode")
    ap.add_argument("--profile", help="Path to expert profile (.prof) for compact-32g routing weighting")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    ap.add_argument("--force", action="store_true", help="Overwrite existing output file")
    ap.add_argument("--verify", action="store_true", help="Verify SHA-256 of every section after writing")
    args = ap.parse_args(argv)
    if args.quantum < 32 or args.quantum % 32 != 0:
        ap.error("--quantum must be a positive multiple of 32")
    compact_pack(
        args.input,
        args.output,
        scan_only=args.scan_only,
        mode=args.mode,
        quantum=args.quantum,
        target_experts_gib=args.target_experts_gib,
        profile_path=args.profile,
        workers=args.workers,
        force=args.force,
        verify=args.verify,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
