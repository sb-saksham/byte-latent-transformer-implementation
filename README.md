<div align="center">

# ⚡ Byte Latent Transformer — Minimal Replication

**Tokenizer-free language modeling with dynamic entropy patching, in a single runnable notebook.**

A minimal replication of **Pagnoni et al., 2024** · [arXiv:2412.09871](https://arxiv.org/abs/2412.09871) · FAIR at Meta · UW · UChicago

`Last Lab` · `Iteration 1` · co-authored with Claude

</div>

---

## What this is

A self-contained Jupyter notebook that reproduces the **core mechanism** of the Byte Latent Transformer (BLT) — the architecture that drops the tokenizer and instead groups raw bytes into **dynamically sized patches**, placing patch boundaries where a small byte-level LM finds the next byte *hard to predict* (high entropy). The expensive "Latent Transformer" then runs **once per patch** instead of once per byte, which is what lets patches trade compute for quality.

It is built for **learning**: read it top-to-bottom, run each cell, watch the intermediate output, and train the model yourself on a laptop GPU. It is **not** built to match the paper's absolute numbers — see [Honest scope](#honest-scope).

## What it reproduces

| | Result | Status |
|---|---|---|
| 🧩 **Mechanism** | Entropy-based **dynamic patching** — variable-length patches aligned to text structure, long on predictable spans (paper **Figure 4**) | ✅ reproduced |
| 🎯 **Headline** | The **compute ↔ quality tradeoff** — bigger average patch size ⇒ fewer Latent-Transformer steps ⇒ higher BPB (paper **Figure 1**'s scaling axis) | ✅ reproduced (clean monotonic curve) |
| ⚖️ **Ablation** | Entropy vs fixed-stride patching at matched compute (paper **Figure 6** right) | ⚠️ within noise at this scale — reported honestly |
| 📏 **Absolute BPB** | ~0.8 in the paper | ❌ not matched (~6 orders less compute) — expected |

> The architecture itself is implemented faithfully: local encoder → latent transformer → local decoder with cross-attention, the "predict-next-patch" decoder causality (taken from the [official repo](https://github.com/facebookresearch/blt)), hash n-gram embeddings, and SwiGLU / RMSNorm / RoPE / AdamW. Every method cell links back to a specific equation or section of the paper.

## Honest scope

This is a **deliberately minimal first iteration**. We optimized for *understanding* and *runs-on-a-laptop*, and we were strict about reporting numbers as-is rather than tuning until they flattered the paper:

- The paper's quality *advantage* of entropy over fixed-stride patching is a **scale phenomenon** (it needs a large global model over coherent patches). At our toy scale the two are statistically indistinguishable, and the notebook says so.
- Absolute BPB is far above the paper's because our model (~32M params), data (~1 MB), and training (a few hundred steps) are ~6 orders of magnitude smaller.

What we *can* show robustly — the patching mechanism and the compute/quality tradeoff — is the conceptual heart of the paper, and it reproduces cleanly. The notebook's final cell lists a concrete [roadmap](#roadmap) for later iterations.

## Quickstart

```bash
# 1. install (use the torch build matching your CUDA, or the CPU build)
pip install -r requirements.txt

# 2. open and "Run All"
jupyter lab replicate_blt.ipynb
```

- **Hardware:** developed on an RTX 4070 Laptop (8 GB). Auto-detects GPU/CPU and shrinks work on CPU.
- **Runtime:** end-to-end *Run All* is ~4–6 min on the 4070 (a few minutes more on CPU). Every cell returns fast; training cells take tens of seconds.
- **Data:** auto-downloads tinyshakespeare (~1 MB, public) with a synthetic fallback if offline. Cached after first run.
- **No** keys, paid APIs, or manual edits required.

## Repository layout

```
.
├── replicate_blt.ipynb     # the walkthrough — start here (outputs cleared; you generate them)
├── build_nb.py             # generator script for the notebook (provenance / regeneration)
├── requirements.txt         # pinned dependencies
├── README.md
└── Byte Latent Transformer ... .pdf   # the source paper
```

To regenerate the notebook from source: `python build_nb.py`.

## Results at a glance

The headline figure — **BPB rises smoothly as patches grow** (compute shrinks), reproducing Figure 1's tradeoff axis on a single laptop:

| avg patch size | ~2 | ~4 | ~6 | ~8 | ~12 |
|---|---|---|---|---|---|
| validation BPB | 2.493 | 2.496 | 2.498 | 2.503 | 2.508 |
| global compute / byte | 1/2 | 1/4 | 1/6 | 1/8 | 1/12 |

*(Indicative numbers from one run; exact values vary slightly with seed/hardware. The notebook regenerates them live.)*

## Roadmap

Future iterations (each needs more compute or more code than a read-and-run-in-minutes notebook allows):

- ⏭️ A flop-matched **BPE / Llama-3-tokenizer baseline** — the paper's true external headline (BLT ≈ tokens).
- ⏭️ **Scale up** (gradient accumulation, longer context, more data) to the regime where the entropy-vs-fixed gap emerges.
- ⏭️ **Fuller architecture:** windowed FlexAttention, `cross_attn_k=2` patch-vector splitting, max-pool query init, multi-hash n-grams, approximate-monotonicity patching.
- ⏭️ **Generation + inference-FLOP accounting** to demonstrate the ~50% inference savings.

## Citation

```bibtex
@article{pagnoni2024blt,
  title   = {Byte Latent Transformer: Patches Scale Better Than Tokens},
  author  = {Pagnoni, Artidoro and Pasunuru, Ram and Rodriguez, Pedro and Nguyen, John and
             Muller, Benjamin and Li, Margaret and Zhou, Chunting and Yu, Lili and Weston, Jason and
             Zettlemoyer, Luke and Ghosh, Gargi and Lewis, Mike and Holtzman, Ari and Iyer, Srinivasan},
  journal = {arXiv preprint arXiv:2412.09871},
  year    = {2024}
}
```

---

<div align="center">
<sub>Built for <b>Last Lab</b> · Iteration 1 · co-authored with Claude. A replication for learning, not a product — improvements land in later iterations.</sub>
</div>
