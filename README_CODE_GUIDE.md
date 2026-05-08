# Code Reference Guide

> A file-by-file walkthrough of every script in this repository. Written for engineers joining the project mid-stream — assumes Python and basic ML familiarity, but not prior knowledge of this codebase.

For the underlying theory and experiment design, see **[README_SVD_INTERVENTION.md](./README_SVD_INTERVENTION.md)**.

---

## Repository Map

```
scripts/
├── svd_attention_intervention.py   # Single-layer SVD intervention (proof-of-concept)
├── svd_multilayer_sweep.py         # Multi-layer sweep across k=1–5
├── svd_btl_sweep.py                # 42 Bloom's Taxonomy prompts × k sweep
├── svd_rag_sweep.py                # RAG-augmented medical prompts × k sweep
├── rag_pipeline.py                 # Builds the RAG prompt dataset from a PDF
├── rag_augmented_prompts.json      # Output of rag_pipeline.py (input to svd_rag_sweep.py)
├── README_SVD_INTERVENTION.md      # Theory + experiment design documentation
└── README_CODE_GUIDE.md            # This file
```

---

## File 1: `svd_attention_intervention.py`

**Role:** The foundational proof-of-concept script. Runs one prompt through Phi-2 with and without SVD truncation on the last attention layer, then compares outputs and produces visualizations.

**Run it:**
```bash
python svd_attention_intervention.py --prompt "Your prompt here" --top_k 5 --device cpu
```

---

### Functions

#### `svd_truncate_attention(attn_weights, top_k)`

```
Input:  attn_weights  — torch.Tensor (B, H, S, S)  post-softmax attention
        top_k         — int  number of singular modes to keep

Output: reconstructed — torch.Tensor (B, H, S, S)  rank-k approximation
```

**What it does:**
1. Casts attention to `float32` for numerical stability
2. Loops over every `(batch, head)` pair
3. Calls `torch.linalg.svd()` → `U, S_vals, Vt`
4. Zeros out `S_vals[k:]` (all modes below rank k)
5. Reconstructs: `U @ diag(S_truncated) @ Vt`
6. Returns the reconstructed tensor cast back to the original dtype

**Why float32?** `bfloat16` can introduce precision artifacts in SVD decomposition, so we upcast, compute, then downcast.

---

#### `svd_eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout, top_k, capture_dict, **kwargs)`

**What it does:** A complete reimplementation of Phi-2's `eager_attention_forward` that injects SVD truncation between softmax and the value multiplication.

**Step-by-step:**

| Step | Code | Purpose |
|---|---|---|
| 1 | `repeat_kv(key, num_key_value_groups)` | Handle GQA (Phi-2 is MHA so this is a no-op, but keeps the code generic) |
| 2 | `attn_weights = Q @ Kᵀ * scaling` | Raw attention scores |
| 3 | `attn_weights += attention_mask` | Apply causal mask (upper triangle = −∞) |
| 4 | `softmax(attn_weights, dim=-1)` | Convert scores to probabilities |
| 5 | `svd_truncate_attention(attn_weights, top_k)` | **SVD injection point** |
| 6 | Store in `capture_dict` if provided | Captures both original and truncated matrices for analysis |
| 7 | `attn_output = attn_weights @ value_states` | Weighted sum of values |
| 8 | `transpose + contiguous` | Reshape for downstream projection |

**Returns:** `(attn_output, attn_weights)` — matching the signature expected by the surrounding Phi-2 code.

---

#### `class SVDAttentionPatcher`

A **context manager** that temporarily replaces one attention layer's `forward` method with a patched version.

**Constructor args:**
- `model` — the loaded Phi-2 `AutoModelForCausalLM`
- `top_k` — rank truncation level
- `layer_idx` — which layer to patch (`-1` = last layer)

**`__enter__`:**
1. Gets the target layer: `model.model.layers[layer_idx].self_attn`
2. Saves the original `forward` reference
3. Builds a `patched_forward` closure that:
   - Manually computes Q, K, V projections
   - Applies RoPE (rotary positional embeddings) on the rotary-dimension slice
   - Calls `svd_eager_attention_forward` with the SVD injection
   - Applies the `dense` output projection
4. Assigns `patched_forward` to `target_attn.forward`

**`__exit__`:**
- Restores `self._original_forward` back to the attention module — the model is completely reverted.

**`self.capture` dict:**
After the `with` block, `patcher.capture` holds:
```python
{
    "original_attn": Tensor,    # (B, H, S, S) pre-SVD
    "truncated_attn": Tensor,   # (B, H, S, S) post-SVD
}
```

---

#### Visualization Functions

##### `plot_attention_comparison(capture, head_idx, tokens, save_path)`

Plots three heatmaps side-by-side for a given attention head:
1. Original attention matrix
2. SVD-truncated attention matrix
3. Difference (Original − Truncated)

Useful for visually confirming that truncation removes fine-grained noise while preserving the dominant pattern.

---

##### `plot_singular_value_spectrum(capture, save_path)`

For every attention head in the captured layer, plots the sorted singular value spectrum on a log-scale y-axis.

Shows: how quickly singular values decay (rapid decay → effectively low-rank).

---

##### `plot_energy_retention(capture, top_k, save_path)`

Bar chart: for each head, what percentage of the total Frobenius energy is retained by the top-k singular values.

A bar near 100% means the head is essentially rank-k.

---

#### `main()`

Orchestrates the full pipeline:

1. **Parse CLI args** — prompt, top_k, device, output_dir, layer_idx, max_new_tokens
2. **Load Phi-2** with `attn_implementation="eager"` (required — Flash Attention bypasses our hook point)
3. **Tokenize** the prompt
4. **Baseline forward pass** — captures logits from the unmodified model
5. **SVD-modified forward pass** — wraps model call in `SVDAttentionPatcher`
6. **Comparison metrics** — mean/max absolute logit difference, KL divergence
7. **Text generation** — greedy decoding for both baseline and modified
8. **Visualizations** — calls the three plot functions above

---

## File 2: `svd_multilayer_sweep.py`

**Role:** Extends the single-layer concept to patch **multiple layers simultaneously** and sweeps across `k = 1 → 5`. Also collects rich per-layer spectral metadata.

**Note:** This script has no `main()` function — the pipeline runs at module level when the script is executed.

---

### Config Block (top of file)

```python
PROMPT = "Explain the concept of entropy..."
TARGET_LAYERS = [15, 16, 17, 18, 19, 20, -1]   # -1 resolves to layer 31
K_VALUES = [1, 2, 3, 4, 5]
OUTPUT_DIR = "./svd_multilayer_outputs"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
```

Edit this block directly — no CLI args here.

---

### Functions

#### `svd_truncate_attention(attn_weights, top_k)`

Functionally identical to the version in `svd_attention_intervention.py`. Repeated here for self-containment (each script is designed to be runnable independently).

---

#### `compute_spectral_metadata(attn_tensor, top_k)`

**The most analytically rich function in the codebase.**

```
Input:  attn_tensor  — (B, H, Q, K) captured attention tensor (CPU, float)
        top_k        — int

Output: metadata dict with keys (all arrays of shape (H,)):
    singular_values       — list of arrays (one per head)
    effective_rank        — H-vector
    spectral_entropy      — H-vector (bits)
    energy_total          — H-vector
    energy_retained       — H-vector
    energy_retained_pct   — H-vector
    top1_dominance        — H-vector  (σ₁ / Σσᵢ)
    spectral_gap          — H-vector  (σ₁ - σ₂)
    frobenius_norm        — H-vector
    nuclear_norm          — H-vector
```

**For each head `h`:**
1. Extract `A = attn[h]` shape `(Q, K)`
2. `sv = np.linalg.svd(A, compute_uv=False)` — singular values only (faster)
3. Filter out numerical zeros (`sv > 1e-30`)
4. Compute energy metrics from `energy = sv²`
5. Compute spectral entropy: `p = energy/sum(energy)`, then `-Σ p·log₂(p)`
6. Compute effective rank: same `p` but using `log` in nats → `exp(entropy)`
7. Top-1 dominance: `sv[0] / sum(sv)`
8. Spectral gap: `sv[0] - sv[1]` (or just `sv[0]` if only one mode exists)

---

#### `svd_eager_attention_forward(..., layer_id=None)`

Same as the version in file 1, with an added `layer_id` parameter. When capturing, it keys the `capture_dict` by `layer_id`, enabling multi-layer storage:

```python
capture_dict[layer_id] = {
    "original_attn": ...,
    "truncated_attn": ...,
}
```

**Prefill-only capture:** Only captures when `Q_len == K_len` (square attention matrix). During autoregressive generation, Q is length 1 and K grows — non-square matrices are skipped to avoid shape mismatches in spectral analysis.

---

#### `class MultiLayerSVDPatcher`

Patches **multiple layers simultaneously**.

**`__enter__`:**
```python
for layer_idx in resolved:
    target_attn = model.model.layers[layer_idx].self_attn
    self._originals[layer_idx] = target_attn.forward   # save

    def make_patched_forward(attn_mod, lid):
        def patched_forward(...):
            ...   # lid is frozen in the closure
        return patched_forward

    target_attn.forward = make_patched_forward(attn_mod, layer_idx)
```

**Why `make_patched_forward`?** Python closures close over variables by *reference*, not by value. If you wrote `def patched_forward(): use(layer_idx)` inside the loop directly, all closures would share the same `layer_idx` and all point to the last value after the loop completes. The factory function freezes `lid` as a local parameter.

**`__exit__`:**
```python
for layer_idx, orig_fwd in self._originals.items():
    model.model.layers[layer_idx].self_attn.forward = orig_fwd
```

---

#### Visualization Functions

| Function | Inputs | Output |
|---|---|---|
| `plot_sv_spectrum_grid` | `all_metadata`, k, layers | Grid of per-layer SV spectra (log-scale) |
| `plot_energy_retention_grid` | `all_metadata`, k, layers | Grid of per-layer energy retention bar charts |
| `plot_metadata_summary` | `all_metadata`, k, layers | 2×2 heatmap grid: effective rank, spectral entropy, top-1 dominance, spectral gap |
| `plot_attn_comparison_for_layer` | `capture_layer`, head_idx, tokens, layer_idx | Original vs truncated side-by-side for one head |
| `plot_k_sweep_summary` | `all_results` | Line plots: KL div, mean logit diff, max logit diff vs k |
| `plot_layer_energy_vs_k` | `all_k_metadata`, layers | Line plot: mean energy retained per layer as k increases |
| `plot_effective_rank_vs_k` | `all_k_metadata`, layers | Line plot: mean effective rank per layer as k increases |

---

### Main Pipeline (module-level execution)

```
1. Load Phi-2 once (bfloat16 on CUDA, float32 on CPU)
2. Tokenize PROMPT
3. Baseline forward pass + greedy generation
4. For k in K_VALUES:
   a. Patch all TARGET_LAYERS via MultiLayerSVDPatcher
   b. Forward pass → capture attention per layer
   c. Greedy generation
   d. Compute metrics (KL, logit diff, text match)
   e. Compute spectral metadata per layer
   f. Save per-k plots to ./svd_multilayer_outputs/k{k}/
   g. Cleanup + gc.collect()
5. Cross-k comparison plots
6. Final summary table (printed to stdout)
```

**Data structures:**
- `all_results` — list of `{k, mean_diff, max_diff, kl, text, same}` dicts
- `all_k_metadata` — `{k: {layer_idx: metadata_dict}}`
- `all_k_captures` — `{k: {layer_idx: {original_attn, truncated_attn}}}` (deleted after loop to free memory)

---

## File 3: `svd_btl_sweep.py`

**Role:** The largest experiment script. Runs the full SVD sweep across 42 prompts spanning Bloom's 6 cognitive levels. Designed for Kaggle GPU environments with crash recovery.

---

### Config Block

```python
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_DIR = "./svd_btl_results"
TARGET_LAYERS = [15, 16, 17, 18, 19, 20, -1]
K_VALUES = [1, 2, 3, 4, 5]
MAX_NEW_TOKENS = 200
RUN_GENERATION = True     # set False to skip generation (saves ~30 min)
SAVE_INCREMENTALLY = True # save after each prompt for crash recovery
```

---

### Prompt Dataset: `BTL_PROMPTS`

A hardcoded dict with 6 keys (BTL levels) each containing 7 prompts:

```python
BTL_PROMPTS = {
    "1_Remembering": [...],
    "2_Understanding": [...],
    "3_Applying": [...],
    "4_Analyzing": [...],
    "5_Evaluating": [...],
    "6_Creating": [...],
}
```

42 prompts total. Each is carefully crafted to target a specific Bloom's level.

Prompts are formatted for Phi-2's instruction format: `"Instruct: {prompt}\n\nOutput:"`

---

### Core SVD Functions

`svd_truncate_attention`, `compute_spectral_metadata`, `svd_eager_attention_forward`, and `MultiLayerSVDPatcher` are **identical in logic** to `svd_multilayer_sweep.py` — copied for script independence.

`compute_spectral_metadata` here adds one extra field:
```python
"num_significant_sv": count of sv > 0.01 * sv[0]   # modes above 1% of σ₁
```

---

### `run_single_prompt(model, tokenizer, prompt, resolved_layers)`

**The core experiment unit.** Runs the full baseline + SVD sweep for one prompt.

```
Input:  prompt — raw string (unformatted)
Output: result dict with structure:
    {
        "prompt": str,
        "seq_len": int,
        "baseline": {
            "top5_tokens": [...],
            "top5_logits": [...],
            "generated": str
        },
        "k_results": {
            "1": {
                "top_k": 1,
                "mean_logit_diff": float,
                "max_logit_diff": float,
                "kl_divergence": float,
                "top5_tokens": [...],
                "top5_logits": [...],
                "top1_match": bool,
                "generated": str,
                "same_as_baseline": bool,
                "layers": {
                    "15": { spectral metadata ... },
                    "16": { ... },
                    ...
                }
            },
            "2": { ... },
            ...
        }
    }
```

**Internal flow:**
1. Format prompt → tokenize
2. Baseline forward (no patch) → store top-5 tokens, logits
3. If `RUN_GENERATION`: baseline `model.generate()` → store decoded text
4. For each `top_k` in `K_VALUES`:
   - Patch all target layers via `MultiLayerSVDPatcher`
   - Forward pass → compute KL, logit diff, top-1 match
   - Extract spectral metadata per layer from `capture`
   - If `RUN_GENERATION`: generate with patch active → compare to baseline
   - Explicit cleanup: `del` tensors, `gc.collect()`, `cuda.empty_cache()`

---

### `plot_btl_comparison(all_data, resolved_layers)`

Generates 10 aggregate plots comparing spectral/output metrics across BTL levels:

| Plot | File | Description |
|---|---|---|
| KL vs BTL per k | `kl_vs_btl.png` | Error bars across 7 prompts per level |
| Logit diff vs BTL | `logit_diff_vs_btl.png` | Mean absolute logit change per level |
| Effective rank vs BTL | `eff_rank_vs_btl.png` | Per-layer, at k=1 |
| Energy vs BTL | `energy_vs_btl.png` | Per-layer, at k=1 |
| Entropy vs BTL | `entropy_vs_btl.png` | Per-layer, at k=1 |
| Top-1 dominance vs BTL | `dominance_vs_btl.png` | Per-layer |
| Heatmap: rank (BTL × layer) | `heatmap_rank_btl_layer.png` | Full BTL × Layer matrix |
| Heatmap: KL (BTL × k) | `heatmap_kl_btl_k.png` | Full BTL × K matrix |
| SeqLen vs rank scatter | `seqlen_vs_rank.png` | Sequence length correlation with effective rank |
| Generation match rate | `gen_match_vs_btl.png` | % identical to baseline per level per k |

---

### `print_summary_table(all_data, resolved_layers)`

Prints two console tables:

1. **KL and logit diff** — per BTL level, per k
2. **Per-layer spectral metrics** — BTL × layer at k=1

---

### Main Execution (module-level)

```
1. Load Phi-2 once
2. Check for existing ./svd_btl_results/data/all_results.json (resume support)
3. For each BTL level:
   For each unfinished prompt:
     - run_single_prompt()
     - append to all_data[btl_level]
     - if SAVE_INCREMENTALLY: write all_results.json + individual prompt JSON
4. Final JSON save
5. plot_btl_comparison()
6. print_summary_table()
```

**Crash recovery:** Because `SAVE_INCREMENTALLY=True`, the script checks on startup how many prompts are already done and skips them. A crash at prompt 25/42 restarts from prompt 26.

---

## File 4: `svd_rag_sweep.py`

**Role:** Same SVD sweep, applied to RAG-augmented medical prompts. Structurally very similar to `svd_btl_sweep.py` but operates on a flat list of prompts instead of a BTL-keyed dict.

---

### Key Differences from `svd_btl_sweep.py`

| Aspect | BTL Sweep | RAG Sweep |
|---|---|---|
| Prompts | 42 (6 × 7, hardcoded) | 7 (from `rag_augmented_prompts.json`) |
| Prompt source | `BTL_PROMPTS` dict | `JSON_PROMPTS_PATH` file |
| K_VALUES | `[1,2,3,4,5]` | `[1,5]` (coarser, longer seqs) |
| Data structure | `{btl_level: [results]}` | `[results]` (flat list) |
| Results file | `all_results.json` | `rag_results.json` |

---

### `run_single_prompt(model, tokenizer, prompt, resolved_layers)`

Identical logic to the BTL version. Returns the same result dict structure.

---

### `plot_rag_summary(all_data_list, resolved_layers)`

Two plots only (simpler than BTL, since there's no BTL axis to plot against):

1. **KL Divergence Boxplot** — distribution of KL across all 7 prompts, per k
2. **Effective Rank Heatmap** — `(top_k × layer)` matrix averaged across all prompts

---

### Prompt Loading

```python
JSON_PROMPTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rag_augmented_prompts.json")
```

Raises `FileNotFoundError` if the file is missing — run `rag_pipeline.py` first.

---

## File 5: `rag_pipeline.py`

**Role:** Builds the RAG prompt dataset. Reads a clinical neurology PDF, indexes it, and for each raw medical question retrieves the most relevant context chunks, reranks them, and assembles augmented prompts.

---

### Architecture

```
PDF
 │
 ▼ PyMuPDF4LLM (markdown extraction, preserving tables)
 │
 ▼ MarkdownHeaderTextSplitter (section-aware splits)
 │
 ├─ Parent Splitter (chunk_size=2500, overlap=250)
 │   → Large, LLM-friendly chunks
 │
 └─ Child Splitter (chunk_size=400, overlap=50)
     → Small, search-optimized chunks
     → Each child stores doc_id → parent UUID

Indexing:
 ├─ BM25Retriever on children (sparse keyword)
 └─ FAISS on children (dense semantic, MMR)
     → EnsembleRetriever (50/50 fusion)

For each query:
 1. Ensemble retrieval → top-N children
 2. Map children → unique parent UUIDs
 3. Cross-encoder reranking on (query, parent_text) pairs
 4. Keep top-2 parent chunks
 5. Assemble augmented prompt
```

---

### Config

```python
PDF_PATH = "/path/to/nihms-1917198.pdf"          # Clinical neurology review paper
OUTPUT_JSON = "./rag_augmented_prompts.json"
PARENT_CHUNK_SIZE = 2500
CHILD_CHUNK_SIZE = 400
CHILDREN_TO_FETCH_PER_RETRIEVER = 10
FINAL_PARENTS_TO_KEEP = 2
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
```

---

### `run_rag_pipeline()`

**Step 1 — Document Extraction:**
`pymupdf4llm.to_markdown(PDF_PATH)` extracts rich markdown including tables.

**Step 2 — Multi-Vector Splitting:**
- `MarkdownHeaderTextSplitter` on `#`, `##`, `###` headers → preserves section structure
- Parent splitter → 2500-char chunks for LLM context
- Child splitter → 400-char chunks for precise retrieval
- Each child is tagged with its parent's `doc_id` (UUID) for reconstitution

**Step 3 — Hybrid Indexing:**
- `BM25Retriever` on child chunks (keyword matching)
- `FAISS` vectorstore on child chunks (semantic similarity, MMR for diversity)
- `EnsembleRetriever` fuses both with 0.5/0.5 weights

**Step 4 — Cross-Encoder Reranking:**
`CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")` scores each `(query, parent_chunk)` pair.

**Step 5 — Augmented Prompt Assembly:**

```python
augmented_prompt = (
    f"Context Information:\n"
    f"--------------------\n"
    f"{context_str}\n"
    f"--------------------\n\n"
    f"Based strictly on the context information above, answer the following request.\n"
    f"Request: {prompt}"
)
```

**Step 6 — Save:** Writes list of augmented prompt strings to `rag_augmented_prompts.json`.

---

### Why Parent-Child Multi-Vector?

**The problem:** Large chunks have good context for the LLM but poor retrieval precision (semantic dilution). Small chunks have sharp retrieval but miss surrounding context.

**The solution:** Index small (child) chunks for retrieval precision, then map hits back to their large (parent) chunks to give the LLM full context. Best of both worlds.

---

### Dependencies

```bash
pip install langchain langchain-community langchain-huggingface \
    sentence-transformers faiss-cpu pymupdf4llm rank_bm25
```

Note: `langchain_classic` must be available for `EnsembleRetriever`. This import may need updating depending on your LangChain version.

---

## File 6: `rag_augmented_prompts.json`

**Role:** Output artifact from `rag_pipeline.py`. Input to `svd_rag_sweep.py`.

**Format:** JSON array of strings. Each string is a complete, self-contained augmented prompt:

```json
[
    "Context Information:\n--------------------\nChunk 1:\n...\nChunk 2:\n...\n--------------------\n\nBased strictly on...\nRequest: A 27-year-old woman...",
    ...
]
```

7 entries total — one per raw medical query.

---

## Common Patterns Across All Scripts

### 1. Model Loading

```python
model = AutoModelForCausalLM.from_pretrained(
    "microsoft/phi-2",
    torch_dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32,
    trust_remote_code=True,
    attn_implementation="eager",   # CRITICAL — enables attention matrix access
)
model.eval()
```

`attn_implementation="eager"` is **required**. Flash Attention and SDPA implementations fuse the QK softmax computation and never materialise the full attention matrix — we cannot intercept it.

### 2. Pad Token Setup

```python
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
```

Phi-2 has no pad token by default. Without this, batch tokenization raises an error.

### 3. Negative Index Resolution

```python
resolved = [idx if idx >= 0 else num_layers + idx for idx in layer_indices]
```

`layer_idx = -1` → `31` (for Phi-2's 32-layer architecture). Always resolved before patching.

### 4. Prefill-Only Capture Guard

```python
if Q_len == K_len:
    capture_dict[layer_id] = {...}
```

During autoregressive generation, Q is length 1 (only the new token). Non-square attention matrices are excluded from spectral analysis.

### 5. Memory Management

```python
del large_tensor
gc.collect()
if DEVICE == "cuda":
    torch.cuda.empty_cache()
```

Called after each k-sweep iteration. Critical for running 42+ prompts without OOM on Kaggle's 16GB GPU.

---

## Output Directory Structure

```
./svd_outputs/                       # svd_attention_intervention.py
    sv_spectrum.png
    energy_retention.png
    attn_comparison_head{0..3}.png

./svd_multilayer_outputs/            # svd_multilayer_sweep.py
    k_sweep_summary.png
    energy_vs_k_per_layer.png
    eff_rank_vs_k_per_layer.png
    k1/
        sv_spectra.png
        energy_retention.png
        metadata_heatmaps.png
        attn_L15_H0.png
        attn_L31_H0.png
    k2/ ... k5/

./svd_btl_results/                   # svd_btl_sweep.py
    data/
        all_results.json             # Full results (resume checkpoint)
        1_Remembering_P0.json        # Individual prompt results
        ...
    plots/
        kl_vs_btl.png
        logit_diff_vs_btl.png
        eff_rank_vs_btl.png
        energy_vs_btl.png
        entropy_vs_btl.png
        dominance_vs_btl.png
        heatmap_rank_btl_layer.png
        heatmap_kl_btl_k.png
        seqlen_vs_rank.png
        gen_match_vs_btl.png

./svd_rag_results/                   # svd_rag_sweep.py
    data/
        rag_results.json
        RAG_P0.json ... RAG_P6.json
    plots/
        kl_distribution.png
        heatmap_eff_rank.png
```

---

*For theory, mathematical derivations, and experiment design rationale, see [README_SVD_INTERVENTION.md](./README_SVD_INTERVENTION.md).*
