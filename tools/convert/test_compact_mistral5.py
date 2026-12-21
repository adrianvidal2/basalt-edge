"""Unit tests for tools/convert/compact_mistral5.py."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))

import compact_mistral5 as CM  # noqa: E402
from model_file import ModelFile, ModelWriter, verify_all  # noqa: E402


def _make_mxfp4_expert(rng: np.random.Generator, n_ff: int, n_latent: int,
                       dead_w1: list[int], dead_w2: list[int]) -> np.ndarray:
    """Create a synthetic MXFP4 gateless expert blob with explicit +-0.0 dead neurons."""
    w1_f = rng.normal(0.0, 0.5, size=(n_ff, n_latent)).astype(np.float32)
    w2_f = rng.normal(0.0, 0.5, size=(n_latent, n_ff)).astype(np.float32)
    w1_q = CM.quant_mxfp4_blocks(w1_f)  # [n_ff, n_latent // 32, 17]
    w2_q = CM.quant_mxfp4_blocks(w2_f)  # [n_latent, n_ff // 32, 17]

    # Inject 50/50 +0.0 (0x0) and -0.0 (0x8) nibbles into dead_w1 rows.
    for idx, r in enumerate(dead_w1):
        # Mix 0x00, 0x08, 0x80, 0x88 bytes randomly so both +0.0 and -0.0 appear 50/50.
        pattern = rng.choice(np.array([0x00, 0x08, 0x80, 0x88], dtype=np.uint8), size=w1_q[r, :, 1:].shape)
        w1_q[r, :, 1:] = pattern
        # Keep non-zero scale byte to verify detection relies on nibbles (not scale == 0).
        w1_q[r, :, 0] = 127

    # Inject 50/50 +0.0 (0x0) and -0.0 (0x8) nibbles into dead_w2 columns.
    for c in dead_w2:
        b = c // 32
        j = c % 32
        signs = rng.choice(np.array([0x0, 0x8], dtype=np.uint8), size=n_latent)
        if j < 16:
            w2_q[:, b, 1 + j] = (w2_q[:, b, 1 + j] & np.uint8(0xF0)) | signs
        else:
            w2_q[:, b, 1 + (j - 16)] = (w2_q[:, b, 1 + (j - 16)] & np.uint8(0x0F)) | (signs << np.uint8(4))

    return np.frombuffer(w1_q.tobytes() + w2_q.tobytes(), dtype=np.uint8)


def _eval_expert(blob: np.ndarray, n_ff: int, n_latent: int, x: np.ndarray, clamp: float = 16.0) -> np.ndarray:
    up_nb = n_latent // 32
    up_bytes = n_ff * up_nb * 17
    w1 = CM.dequant_mxfp4_blocks(blob[:up_bytes].reshape(n_ff, up_nb, 17)).astype(np.float64)
    w2 = CM.dequant_mxfp4_blocks(blob[up_bytes:].reshape(n_latent, n_ff // 32, 17)).astype(np.float64)
    u = x.astype(np.float64) @ w1.T
    h = np.maximum(clamp * np.tanh(u / clamp), 0.0) ** 2
    return h @ w2.T


def test_dead_zero_detection_pos_and_neg_zero():
    rng = np.random.default_rng(42)
    n_ff, n_latent = 256, 128
    dead_w1 = list(range(0, 64))       # 64 dead in w1
    dead_w2 = list(range(32, 96))      # 64 dead in w2 (32 overlap with w1)
    blob = _make_mxfp4_expert(rng, n_ff, n_latent, dead_w1, dead_w2)
    st = CM.analyze_expert_blob(blob, n_ff, n_latent, compute_energy=True)
    assert st["n_w1_dead"] == 64
    assert st["n_w2_dead"] == 64
    assert st["n_both_dead"] == 32
    assert st["n_live"] == n_ff - 96
    assert st["pos_zero_nibbles"] > 0 and st["neg_zero_nibbles"] > 0
    assert np.all(st["energy"][:96] == 0.0)
    assert np.all(st["energy"][96:] > 0.0)


def test_compact_block_aligned_is_bit_exact():
    rng = np.random.default_rng(123)
    n_ff, n_latent = 512, 256
    # Kill 4 full 32-blocks (128 neurons) with mixed +0.0 / -0.0.
    dead_w1 = list(range(64, 128))
    dead_w2 = list(range(256, 320))
    blob = _make_mxfp4_expert(rng, n_ff, n_latent, dead_w1, dead_w2)
    st = CM.analyze_expert_blob(blob, n_ff, n_latent)
    assert st["n_live"] == 384

    comp_bytes, f_new = CM.compact_expert_blob(blob, n_ff, n_latent, ~st["dead"], quantum=128)
    assert f_new == 384
    comp = np.frombuffer(comp_bytes, dtype=np.uint8)

    x = rng.normal(0.0, 0.5, size=(8, n_latent)).astype(np.float32)
    y_orig = _eval_expert(blob, n_ff, n_latent, x)
    y_comp = _eval_expert(comp, f_new, n_latent, x)
    max_err = float(np.max(np.abs(y_orig - y_comp)))
    cos = float(np.sum(y_orig * y_comp) / (np.linalg.norm(y_orig) * np.linalg.norm(y_comp)))
    assert max_err < 1e-11
    assert abs(cos - 1.0) < 1e-12


def test_compact_scattered_dead_preserves_output():
    rng = np.random.default_rng(7)
    n_ff, n_latent = 512, 256
    # Scattered dead neurons across every block (total 200 dead -> 312 live -> rounds to 384 at q=128, 320 at q=32).
    dead_all = rng.choice(n_ff, size=200, replace=False)
    dead_w1 = dead_all[:100].tolist()
    dead_w2 = dead_all[100:].tolist()
    blob = _make_mxfp4_expert(rng, n_ff, n_latent, dead_w1, dead_w2)
    st = CM.analyze_expert_blob(blob, n_ff, n_latent)
    assert st["n_live"] == 312

    comp_bytes, f_new = CM.compact_expert_blob(blob, n_ff, n_latent, ~st["dead"], quantum=32)
    assert f_new == 320
    comp = np.frombuffer(comp_bytes, dtype=np.uint8)

    x = rng.normal(0.0, 0.5, size=(8, n_latent)).astype(np.float32)
    y_orig = _eval_expert(blob, n_ff, n_latent, x)
    y_comp = _eval_expert(comp, f_new, n_latent, x)
    cos = float(np.sum(y_orig * y_comp) / (np.linalg.norm(y_orig) * np.linalg.norm(y_comp)))
    assert cos > 0.9999


def test_end_to_end_synthetic_basalt_pack(tmp_path: pathlib.Path):
    rng = np.random.default_rng(999)
    n_layers, n_expert, n_latent, n_ff_exp = 2, 8, 256, 512
    bytes_per_neuron = 2 * (n_latent // 32) * 17
    full_blob = n_ff_exp * bytes_per_neuron

    src_path = tmp_path / "mini.basalt"
    meta = {
        "arch": "mistral5",
        "gguf_kv": {
            "mistral5.expert_count": n_expert,
            "mistral5.expert_latent_length": n_latent,
            "mistral5.expert_feed_forward_length": n_ff_exp,
        },
        "tensors": {},
    }
    gguf_dummy = rng.integers(0, 256, size=8192, dtype=np.uint8).tobytes()
    tok_dummy = b"synthetic-tokenizer-bytes"

    w = ModelWriter(str(src_path))
    w.add_bytes("meta", json.dumps(meta).encode("utf-8"))
    w.add_bytes("gguf", gguf_dummy)
    w.add_bytes("tokenizer/vocab", tok_dummy)

    exp_blobs = []
    layout_lines = [f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {n_expert})\n"]
    cur = 0
    for l in range(n_layers):
        layout_lines.append(f"{l} 39 39 {cur} {full_blob}\n")
        for e in range(n_expert):
            # Vary dead neuron counts per expert: 0, 64, 128, 192, 256, ...
            n_dead = ((l * 3 + e) % 5) * 64
            dead_w1 = list(range(0, n_dead))
            blob = _make_mxfp4_expert(rng, n_ff_exp, n_latent, dead_w1, [])
            assert len(blob) == full_blob
            exp_blobs.append(blob.tobytes())
            cur += full_blob
    w.add_chunks("experts", iter(exp_blobs))
    w.add_bytes("experts.layout", "".join(layout_lines).encode("utf-8"))
    w.close()

    # 1. Lossless compaction
    out_lossless = tmp_path / "mini-lossless.basalt"
    res1 = CM.compact_pack(str(src_path), str(out_lossless), mode="lossless", quantum=128, workers=2, verify=True)
    assert res1["out_exp_bytes"] < res1["orig_exp_bytes"]
    assert verify_all(str(out_lossless), workers=2) == []

    mf_out = ModelFile(str(out_lossless), one_file=True)
    assert mf_out.read("meta") == json.dumps(meta).encode("utf-8")
    assert mf_out.read("gguf") == gguf_dummy
    assert mf_out.read("tokenizer/vocab") == tok_dummy
    lay_text = mf_out.read("experts.layout").decode("utf-8")
    assert lay_text.startswith("# experts v8:")
    parsed = CM.parse_experts_layout(lay_text.encode("utf-8"), n_expert, n_latent, n_ff_exp)
    assert len(parsed) == n_layers
    for l in range(n_layers):
        for e in range(n_expert):
            n_dead = ((l * 3 + e) % 5) * 64
            expected_ff = max(128, ((n_ff_exp - n_dead + 127) // 128) * 128)
            assert parsed[l]["experts"][e][2] == expected_ff

    # 2. Compact-32g mode (target half of lossless size)
    out_c32 = tmp_path / "mini-c32.basalt"
    target_gib = (res1["out_exp_bytes"] * 0.7) / (1 << 30)
    res2 = CM.compact_pack(str(src_path), str(out_c32), mode="compact-32g", quantum=128,
                           target_experts_gib=target_gib, workers=2, verify=True)
    assert res2["out_exp_bytes"] <= res1["out_exp_bytes"]
    assert verify_all(str(out_c32), workers=2) == []
