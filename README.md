# `basalt-edge`

**Interactive 95B MXFP4 MoE Inference (`Mistral 5 Nano`) on a 12 GB VRAM / 32 GB RAM Laptop — 100% Lossless, 64K Context, Zero Swap.**

> Fork of [**Basalt**](https://github.com/jesdga95/basalt) by Jesús Gulfo (`jesdga95`) and contributors (see [`README.upstream.md`](README.upstream.md) for the original documentation, supported models, and upstream features). Designed for partial-NVMe tiering when a large Mixture-of-Experts model overflows both GPU VRAM and host RAM.

---

## Why `basalt-edge` Exists

Mistral 5 Nano (`95B-A7B`, 29 MoE layers × 512 experts, $k=16$) occupies **55.15 GiB** in native OCP MXFP4 (46.22 GiB experts + 4.28 GiB MXFP8 dense layers + 1.50 GiB embeddings + 3.11 GiB Pixtral vision). On a consumer laptop with **12 GB VRAM** and **32 GB RAM**, ~70% of the experts must stay on NVMe storage.

Under that partial-NVMe regime, standard `mmap` spills thrash the Linux page cache against CUDA-pinned RAM, wake `kswapd`, stall on synchronous $\text{QD}=1$ faults, and leave static DDR5/VRAM budgets underutilized. **`basalt-edge`** replaces that path with an end-to-end **100% lossless** three-tier storage, cache, and speculation hierarchy:

- **`O_DIRECT` + `io_uring` streaming** (`IORING_REGISTER_FILES`, `IORING_SETUP_COOP_TASKRUN`, batched `submit_batch()`, per-blob CQE `wait_ready()` overlapping CPU waves with remaining NVMe reads) — **0 B swap growth** over 52-minute endurance runs.
- **Global shared DDR5 LRU pool (`L00–L27`) with live L1/L2 exclusivity** — dynamically migrates RAM slots to high-entropy layers (`L00–L05`: up to 386 slots) and reclaims VRAM-promoted duplicates in $O(1)$ (**−22.3% SSD reads**, **−54.9%** on `L21–L25`).
- **Lazy Pixtral vision staging** — **0 MiB RAM at rest** (`+3.11 GiB` reclaimed for DDR5 experts), loaded on demand only when a request contains images.
- **Native ragged MXFP4 (`experts.layout v8`) + 4096 B zero-copy alignment (`--quantum 256`)** — strips the 1,273,614 strictly dead neurons (`2.09%`, concentrated in `L00–L07`) while preserving exact 4 KiB page alignment ($256 \times 816 = 51 \times 4096\text{ B}$), restoring **100.0% (14,848/14,848) 4K zero-copy** (vs 42.6% at `quantum=128`) and cutting `ext4` extents 4× (`1,011 -> 247`).
- **Adaptive MTP Layer 28 + 5-draft speculative chains (`--spec 6`, `kMaxDrafts = 15`) + elastic `ext_` VRAM slots (`60 -> 65/layer`)** — `76–82%` acceptance on steps 4–5 with dynamic `DraftPolicy` trimming (**−7.4%** additional SSD reads).

---

## Results (RTX 5070 Ti Laptop 12 GB · Core Ultra 7 255HX · 32 GB DDR5 · Micron 2500 NVMe)

### Controlled Progression (`basalt-bench`, 64K INT8 KV, `--vision`, `--diag-tier-ram 155`, 14 CPU workers, seed 42)

| Milestone | `tg conv` | `tg struct` | `tg prose` | `pp16384` | SSD Reads / VRAM Hit | BF16 Fidelity (`basalt-quality-v2`) |
|---|---:|---:|---:|---:|---:|---|
| Static `O_DIRECT` baseline | `6.25` | `6.30` | `7.75` | `548` | — / `32.9–58.7%` | KLD `0.00314` · Top-1 `98.11%` (`345 s`) |
| `edge-v0.1.0` (`O_DIRECT` LRU + `v8` + lazy vision) | `31.1` | `48.8` | `44.9` | `498` | `291.8K` ($r=2$) / `67.4%` | KLD `0.00300` · Top-1 `98.09%` (`86 s`) |
| `edge-v0.2.0` (Adaptive MTP `L28` + `ext_` 65 + `FIXED_FILE`) | `32.4` | `64.3` | `43.1` | `489` | `134.3K` / `70.9%` | lossless |
| `edge-v0.3.0` (Global shared DDR5 pool + live L1/L2 excl.) | `32.0` | `79.0` | `47.1` | `487` | `104.3K` / `70.5%` | KLD `0.00296` · Top-1 `98.22%` (`98 s`) |
| `edge-v0.4.0` (CQE streaming + `q256` 100% 4K — **SLC peak**) | **`43.9`** | **`103.5`** | **`57.7`** | **`716`** | `105.1K` / `70.2%` | KLD `0.00323` · Top-1 `98.25%` (`64 s`, **5.4×**) |
| `edge-v0.4.0` (`q256` cooled steady state, `--spec 4`) | `33.6` | `79.0` | `47.9` | — | `112.6K` / `70.2%` | lossless |
| **`edge-v0.4.1`** (`q256` cooled steady state, **`--spec 6`**) | **`35.8`** | **`81.6`** | **`48.3`** | — | **`104.2K`** / **`70.3%`** | KLD `0.00332` · Top-1 `98.03%` (12 convs) |

### Live Interactive Sessions (`basalt serve`, native Linux 7.0 `io_uring`, auto RAM sizing)
- **Short reasoning chat (207 tokens):** **`46.1 tok/s`**, `72.1%` VRAM hit, `~1.7%` SSD, `1.0 s` TTFT.
- **Long Python coding + explanation (1,221 tokens in 29.8 s):** **`41.8 tok/s`** sustained, **`57 tok/s` peak**, `0.55 s` TTFT (`31%` prompt cache), only `~1.6%` SSD misses.

### Documented Negative Results (Not Merged)
Four ablations were tested cleanly and discarded to map the true lossless hardware ceiling:
1. **Uncalibrated static pruning (`compact-32g`, 20.5 GiB experts):** `+43.8%` PPL (`Top-1 83.96%`) because **97.91%** of Mistral 5 Nano's 60.8M neurons are strictly live.
2. **Concurrent PCIe+CPU DDR5 expert offloading (`exp/pcie-cpu-hybrid`):** `−6.9%` to `−10.6%` across all workloads; PCIe DMA contended on the shared DDR5 controller, cutting CPU pool bandwidth from `64.9 -> 57.3 GB/s` (`−11.7%`) and costing 4 VRAM slots/layer.
3. **Aggressive `ext_` VRAM growth (`65 -> 67` slots/layer):** Reclaiming the 371 MiB post-CUDA-Graph headroom forced mid-conversation `ext_` shrinks (`67 -> 66 -> 65`) as KV grew past 7.5K tokens (`struct 79.0 -> 74.5 tok/s`).
4. **Speculative cross-layer NVMe prefetch inside CUDA Graphs:** Pre-MoE router evaluation (~6 µs on idle GPU) reached **80.8%** all-expert recall and **76.7%** cold-SSD precision (top-8), yet inter-layer lead time (`0.15–0.35 ms`) is 4–8× shorter than a cold NVMe read (`1.1–1.5 ms`), so only `0.1%` landed in time while `+9.9%–21.7%` speculative reads degraded net throughput (`struct 81.9 -> 67.6–74.1 tok/s`).

---

## Quick Start

### 1. Build (Linux x86-64, NVIDIA Blackwell `sm_120`, CUDA 13+, GCC 13+)

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target basalt basalt-bench -j
```

### 2. Repack Official Mistral 5 Nano `.basalt` to Lossless 4K-Aligned `v8` (`--quantum 256`)

Takes ~2 minutes in streaming mode (`< 2 GiB` RAM) and verifies every non-expert section via SHA-256:

```bash
python3 tools/convert/compact_mistral5.py \
  Mistral-5-Nano-Preview-MXFP4.basalt \
  -o Mistral-5-Nano-Preview-MXFP4-v8-lossless-q256.basalt \
  --mode lossless --quantum 256 --verify
```

### 3. Serve Interactively (64K Context, INT8 KV, On-Demand Vision, 5-Draft MTP)

```bash
./bin/basalt serve \
  --model Mistral-5-Nano-Preview-MXFP4-v8-lossless-q256.basalt \
  --vision dynamic --max-context 65536 --kv int8 \
  --pool-workers 14 --vram-reserve-mib 150 --ram-reserve-mib 1024 --open
```

*(Override speculation depth anytime via `--spec 4` .. `--spec 16`; default is `--spec 6`.)*

---

## Technical Papers (IEEE Conference Format)

Full architecture, MXFP4 dead-neuron audit, 4096 B alignment derivation, NVMe FTL microbenchmarks, controlled A/B tables, and negative-result ablations:

- **English:** [`docs/paper/mistral5_basalt_ieee_en.pdf`](docs/paper/mistral5_basalt_ieee_en.pdf) ([LaTeX source](docs/paper/mistral5_basalt_ieee_en.tex))
- **Español:** [`docs/paper/mistral5_basalt_ieee.pdf`](docs/paper/mistral5_basalt_ieee.pdf) ([LaTeX source](docs/paper/mistral5_basalt_ieee.tex))

---

## Credits & Upstream

- **Upstream inference engine:** [Basalt (`jesdga95/basalt`)](https://github.com/jesdga95/basalt) by Jesús Gulfo and contributors. See [`README.upstream.md`](README.upstream.md).
- **Base model:** Mistral 5 Nano Preview by [Mistral AI](https://mistral.ai). No model weights are redistributed in this repository; use `tools/convert/compact_mistral5.py` locally on your own official `.basalt` pack.
