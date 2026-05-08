# SVD Attention Intervention on Phi-2 — Technical Guide

> A self-contained reference for anyone who wants to understand, reproduce, and extend the SVD-based attention intervention experiments on Microsoft's **Phi-2** language model.

---

## Table of Contents

1. [What Is This Project?](#1-what-is-this-project)
2. [The Core Idea — Why SVD on Attention?](#2-the-core-idea)
3. [Mathematical Foundation](#3-mathematical-foundation)
4. [How the Intervention Works](#4-how-the-intervention-works)
5. [The Monkey-Patching Mechanism](#5-the-monkey-patching-mechanism)
6. [Spectral Metrics Explained](#6-spectral-metrics-explained)
7. [The Experiment Pipeline](#7-the-experiment-pipeline)
8. [Key Findings](#8-key-findings)
9. [How to Rebuild From Scratch](#9-how-to-rebuild-from-scratch)
10. [Glossary](#10-glossary)

---

## 1. What Is This Project?

This project applies **Singular Value Decomposition (SVD)** to the internal attention matrices of Phi-2 **at inference time** — without modifying any model weights — to study how much information is truly load-bearing inside an attention layer.

The central question is:

> *"If we surgically remove the weaker 'modes' of an attention matrix and keep only the top-k strongest ones, does the model's output change?"*

This property is called **spectral transparency** — attention is dominated by a small number of principal components and stays stable after aggressive rank truncation.

The experiments span four configurations:

| Script | Prompt Type | Purpose |
|---|---|---|
| `svd_attention_intervention.py` | Single prompt | Proof-of-concept baseline |
| `svd_multilayer_sweep.py` | Single prompt, layers 15–20 + 31 | Multi-layer simultaneous truncation |
| `svd_btl_sweep.py` | 42 prompts across 6 cognitive levels | Spectral behaviour vs reasoning complexity |
| `svd_rag_sweep.py` | 7 RAG-augmented medical prompts | Spectral behaviour under long grounded context |

---

## 2. The Core Idea

### What Is Attention?

```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) · V
```

After the softmax you have an attention weight matrix `A` of shape `(seq_len × seq_len)`. Each entry `A[i,j]` expresses how much token `i` attends to token `j`.

### The Hypothesis

This matrix has `seq_len²` values, but most of its meaningful structure is concentrated in its **top few singular vectors**. We intercept `A` after softmax, compress it to its rank-k approximation, and continue the forward pass. If output barely changes, attention is spectrally low-rank.

---

## 3. Mathematical Foundation

### SVD

For any real matrix `A` of shape `(m × n)`:

```
A = U · Σ · Vᵀ
```

- `U` — left singular vectors `(m × m)`
- `Σ` — diagonal matrix of singular values `σ₁ ≥ σ₂ ≥ … ≥ 0`
- `Vᵀ` — right singular vectors `(n × n)`

### Rank-k Truncation

```python
S_truncated = torch.zeros_like(S_vals)
S_truncated[:k] = S_vals[:k]
A_reconstructed = U @ torch.diag(S_truncated) @ Vt
```

By the Eckart–Young theorem, this is the **optimal rank-k approximation** in Frobenius norm.

### Energy Retention

```
Energy_k / Energy_total = (σ₁² + … + σₖ²) / (σ₁² + … + σₙ²)
```

If 99% of energy sits in the top-1 mode, the attention is effectively rank-1.

### Spectral Entropy

```
pᵢ = σᵢ² / Σσⱼ²
H = -Σ pᵢ · log₂(pᵢ)   (bits)
```

Low H → concentrated on one mode. High H → spread across many modes.

### Effective Rank

```
Effective Rank = exp(-Σ pᵢ · ln(pᵢ))
```

A continuous measure of "how many singular modes effectively matter."

---

## 4. How the Intervention Works

Full data flow during one patched forward pass:

```
Input Prompt
     │
     ▼
[Tokenizer] → token IDs
     │
     ▼
[Phi-2 Forward Pass]
     ├── Layers 0–N-1:  Normal (unpatched)
     └── Target Layer:  PATCHED
              │
              ├─ 1. hidden → Q, K, V via q_proj / k_proj / v_proj
              ├─ 2. Apply Rotary Position Embeddings (RoPE) to Q and K
              ├─ 3. scores = (Q @ Kᵀ) * scaling
              ├─ 4. Add causal mask
              ├─ 5. Softmax → attention weights A   (B, H, S, S)
              ├─ 6. ◀─ SVD TRUNCATION HERE ─▶
              │         for each (batch, head):
              │             U, Σ, Vᵀ = SVD(A[b, h])
              │             zero Σ[k:]
              │             A[b,h] = U @ diag(Σ_truncated) @ Vᵀ
              ├─ 7. attn_output = A @ V
              └─ 8. Dense projection → output hidden state
```

**Important:** The SVD targets the post-softmax attention weights, not the model's weight matrices. No parameters are changed — this is a pure runtime intervention.

---

## 5. The Monkey-Patching Mechanism

We cannot easily sub-class Phi-2 internals cleanly, so we use Python's ability to replace object methods at runtime.

### Single-Layer Patcher

```python
class SVDAttentionPatcher:
    def __enter__(self):
        target_attn = self.model.model.layers[self.layer_idx].self_attn
        self._original_forward = target_attn.forward
        target_attn.forward = patched_forward   # inject our version
        return self

    def __exit__(self, *args):
        self._target_attn.forward = self._original_forward  # restore
```

Usage:

```python
with SVDAttentionPatcher(model, top_k=5, layer_idx=-1) as patcher:
    output = model(**inputs)   # SVD-modified attention
    capture = patcher.capture  # original + truncated matrices stored here
# After block: model is fully restored
```

### Multi-Layer Patcher

Extends the pattern to patch **multiple layers simultaneously**. A critical Python gotcha — closures share loop variables — is avoided by wrapping each layer's forward in a factory function:

```python
def make_patched_forward(attn_mod, lid):
    def patched_forward(...):
        ...  # lid is frozen here, not a shared reference
    return patched_forward

target_attn.forward = make_patched_forward(attn_mod, layer_idx)
```

`__exit__` restores all originals from the `self._originals` dict.

---

## 6. Spectral Metrics Explained

Computed by `compute_spectral_metadata()` on the captured original attention tensor.

| Metric | Formula | Interpretation |
|---|---|---|
| Singular Values | `σ₁ ≥ σ₂ ≥ …` | Raw spectral structure |
| Energy Retained (%) | `Σᵢ₌₁ᵏ σᵢ² / Σσᵢ² × 100` | % information kept by top-k modes |
| Spectral Entropy | `-Σ pᵢ log₂(pᵢ)` | Information spread across modes |
| Effective Rank | `exp(-Σ pᵢ ln pᵢ)` | Continuous number of significant modes |
| Top-1 Dominance | `σ₁ / Σσᵢ` | How dominant the leading mode is |
| Spectral Gap | `σ₁ - σ₂` | Separation between top two modes |
| Frobenius Norm | `√(Σ σᵢ²)` | Overall matrix magnitude |
| # Significant SVs | `count(σᵢ > 0.01·σ₁)` | Modes above 1% of maximum |

---

## 7. The Experiment Pipeline

### Experiment 1 — Single Layer (`svd_attention_intervention.py`)

1. Tokenize one prompt
2. Baseline forward pass → capture logits
3. Patched forward pass (`top_k=5`, last layer)
4. Compare: KL divergence, L2 logit diff, top-5 tokens, generated text
5. Visualize: attention heatmaps, SV spectrum, energy retention bar chart

---

### Experiment 2 — Multi-Layer Sweep (`svd_multilayer_sweep.py`)

For each `k ∈ {1,2,3,4,5}`:
- Patch layers **15, 16, 17, 18, 19, 20, 31** simultaneously
- Run forward pass + text generation
- Compute per-layer spectral metadata
- Save per-k plots (SV spectrum grid, energy retention grid, metadata heatmaps)

Cross-k comparison plots: KL vs k, mean energy retained vs k per layer, effective rank vs k per layer.

---

### Experiment 3 — BTL Sweep (`svd_btl_sweep.py`)

**42 prompts across Bloom's Taxonomy Levels:**

| Level | Sample Prompt |
|---|---|
| 1 Remembering | "List 3 US Presidents who served during the 20th century..." |
| 2 Understanding | "Explain how a four-stroke internal combustion engine works..." |
| 3 Applying | "Calculate the trajectory of a projectile launched at 45 degrees..." |
| 4 Analyzing | "Deconstruct the 2008 financial crisis by naming 3 systemic causes." |
| 5 Evaluating | "Evaluate the effectiveness of a four-day workweek..." |
| 6 Creating | "Design a public transportation system for a mountainous city..." |

For each prompt: baseline + k∈{1..5} sweeps with full spectral metadata and generation comparison. Supports **incremental saving** for crash recovery.

---

### Experiment 4 — RAG Sweep (`svd_rag_sweep.py`)

7 complex medical neurology case presentations, each augmented with 2 context chunks retrieved via:
1. BM25 sparse keyword search on child chunks
2. FAISS dense vector search on child chunks
3. Ensemble fusion (50/50 weights)
4. Cross-encoder reranking → top-2 parent chunks selected

K_VALUES = `[1, 5]` (coarser sweep due to longer sequences).

---

## 8. Key Findings

| Finding | Description |
|---|---|
| **Spectral Transparency** | At `k=1`, energy retention across all heads in layers 15–20 typically exceeds 90–95% |
| **Generation Stability** | For `k≥3`, generated text is identical to baseline for most prompts |
| **KL Threshold Effect** | KL divergence near-zero for `k≥3`, rises sharply only at `k=1` |
| **BTL Independence** | Spectral entropy and effective rank do not vary dramatically with cognitive task type |
| **Layer Depth Effect** | Layer 31 shows higher top-1 dominance than middle layers |

---

## 9. How to Rebuild From Scratch

### Install dependencies

```bash
pip install torch transformers matplotlib numpy tqdm
# For RAG:
pip install langchain langchain-community langchain-huggingface \
    sentence-transformers faiss-cpu pymupdf4llm rank_bm25
```

### Single-layer baseline

```bash
python svd_attention_intervention.py \
    --prompt "Explain the concept of entropy in thermodynamics step by step." \
    --top_k 5 --max_new_tokens 50 --device cpu --output_dir ./svd_outputs
```

### Multi-layer sweep

```bash
python svd_multilayer_sweep.py
# Edit CONFIG block at top to change PROMPT, TARGET_LAYERS, K_VALUES, OUTPUT_DIR
```

### BTL sweep

```bash
python svd_btl_sweep.py
# Saves to ./svd_btl_results/ — supports crash resume automatically
```

### Build RAG prompts → RAG sweep

```bash
python rag_pipeline.py          # → rag_augmented_prompts.json
python svd_rag_sweep.py         # → ./svd_rag_results/
```

---

## 10. Glossary

| Term | Definition |
|---|---|
| **SVD** | Singular Value Decomposition — factorizes matrix `A = U Σ Vᵀ` |
| **Rank-k Truncation** | Keeping only top-k singular modes, zeroing the rest |
| **Attention Weights** | Post-softmax matrix `A` — token-to-token attention distribution |
| **Spectral Transparency** | Model output stability under dropping lower singular modes |
| **Effective Rank** | `exp(spectral entropy in nats)` — continuous approximation of significant modes |
| **KL Divergence** | Kullback-Leibler divergence between baseline and truncated output distributions |
| **Monkey-Patching** | Dynamically replacing a method on an object at Python runtime |
| **Eager Attention** | Non-Flash attention — needed to intercept the attention weight matrix |
| **Phi-2** | Microsoft's 2.7B parameter language model used in all experiments |
| **BTL** | Bloom's Taxonomy Levels — Remembering (1) through Creating (6) |
| **RAG** | Retrieval-Augmented Generation — augmenting prompts with retrieved context |
| **Top-1 Dominance** | `σ₁ / Σσᵢ` — fraction of nuclear norm from the largest singular value |

---

*For a file-by-file code reference, see [README_CODE_GUIDE.md](./README_CODE_GUIDE.md).*
