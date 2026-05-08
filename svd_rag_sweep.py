"""
SVD Attention Intervention × RAG Grounded Prompts — Phi-2 (Kaggle Edition)
=====================================================================
Runs SVD truncation (k=1-5) across layers 15-20 + 31 for RAG-augmented prompts.
Collects per-layer spectral metadata and evaluates grounding impact.
"""

import os, gc, json, time
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_DIR = "./svd_rag_results"
JSON_PROMPTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rag_augmented_prompts.json")
TARGET_LAYERS = [15, 16, 17, 18, 19, 20, -1]
K_VALUES = [1, 5]
MAX_NEW_TOKENS = 200       
RUN_GENERATION = True      
SAVE_INCREMENTALLY = True  

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "plots"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "data"), exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
# LOAD RAG PROMPTS
# ═══════════════════════════════════════════════════════════════════════════════
if not os.path.exists(JSON_PROMPTS_PATH):
    raise FileNotFoundError(f"Could not find {JSON_PROMPTS_PATH}. Please run the RAG pipeline script first.")

with open(JSON_PROMPTS_PATH, "r") as f:
    RAG_PROMPTS = json.load(f)

# ═══════════════════════════════════════════════════════════════════════════════
# SVD CORE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════
def svd_truncate_attention(attn_weights, top_k):
    B, H, Q, K = attn_weights.shape
    attn_f32 = attn_weights.float()
    reconstructed = torch.zeros_like(attn_f32)
    for b in range(B):
        for h in range(H):
            A = attn_f32[b, h]
            U, S_vals, Vt = torch.linalg.svd(A, full_matrices=False)
            k = min(top_k, S_vals.shape[0])
            S_vals[k:] = 0.0
            reconstructed[b, h] = U @ torch.diag(S_vals) @ Vt
    return reconstructed.to(attn_weights.dtype)

def compute_spectral_metadata(attn_tensor, top_k):
    """Per-head spectral metadata from attention tensor (B, H, Q, K)."""
    attn = attn_tensor[0].cpu().numpy()
    H = attn.shape[0]
    meta = {
        "singular_values_top5": [],
        "effective_rank": np.zeros(H),
        "spectral_entropy": np.zeros(H),
        "energy_retained_pct": np.zeros(H),
        "top1_dominance": np.zeros(H),
        "spectral_gap": np.zeros(H),
        "frobenius_norm": np.zeros(H),
        "num_significant_sv": np.zeros(H),
    }
    for h in range(H):
        sv = np.linalg.svd(attn[h], compute_uv=False)
        sv = sv[sv > 1e-30]
        meta["singular_values_top5"].append(sv[:5].tolist())
        energy = sv ** 2
        total = np.sum(energy)
        meta["frobenius_norm"][h] = np.sqrt(total)
        k = min(top_k, len(sv))
        meta["energy_retained_pct"][h] = (np.sum(energy[:k]) / total * 100) if total > 0 else 100.0
        if total > 0:
            p = energy / total; p = p[p > 0]
            meta["spectral_entropy"][h] = -np.sum(p * np.log2(p))
            ent_nats = -np.sum(p * np.log(p))
            meta["effective_rank"][h] = np.exp(ent_nats)
        else:
            meta["spectral_entropy"][h] = 0.0
            meta["effective_rank"][h] = 1.0
        meta["top1_dominance"][h] = sv[0] / np.sum(sv) if len(sv) > 0 else 1.0
        meta["spectral_gap"][h] = (sv[0] - sv[1]) if len(sv) > 1 else sv[0]
        meta["num_significant_sv"][h] = np.sum(sv > 0.01 * sv[0]) if len(sv) > 0 else 0
    return meta

def svd_eager_attention_forward(module, query, key, value, attention_mask, scaling,
                                 dropout=0.0, top_k=5, capture_dict=None, layer_id=None, **kwargs):
    from transformers.models.phi.modeling_phi import repeat_kv
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    original = attn_weights.clone()
    attn_weights = svd_truncate_attention(attn_weights, top_k=top_k)
    if capture_dict is not None and layer_id is not None:
        Q_len, K_len = original.shape[2], original.shape[3]
        if Q_len == K_len:
            capture_dict[layer_id] = {
                "original_attn": original.detach().cpu().float(),
                "truncated_attn": attn_weights.detach().cpu().float(),
            }
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights

class MultiLayerSVDPatcher:
    def __init__(self, model, top_k=5, layer_indices=None):
        self.model, self.top_k = model, top_k
        self.layer_indices = layer_indices or [-1]
        self.capture = {}
        self._originals = {}

    def __enter__(self):
        num_layers = len(self.model.model.layers)
        resolved = [i if i >= 0 else num_layers + i for i in self.layer_indices]
        for layer_idx in resolved:
            attn_mod = self.model.model.layers[layer_idx].self_attn
            self._originals[layer_idx] = attn_mod.forward
            top_k, capture = self.top_k, self.capture

            def make_fwd(am, lid):
                def fwd(hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kw):
                    from transformers.models.phi.modeling_phi import apply_rotary_pos_emb
                    shape = hidden_states.shape[:-1]
                    hshape = (*shape, -1, am.head_dim)
                    q = am.q_proj(hidden_states).view(hshape).transpose(1, 2)
                    k = am.k_proj(hidden_states).view(hshape).transpose(1, 2)
                    v = am.v_proj(hidden_states).view(hshape).transpose(1, 2)
                    if getattr(am, "qk_layernorm", False):
                        q, k = am.q_layernorm(q), am.k_layernorm(k)
                    cos, sin = position_embeddings
                    nd = am.rotary_ndims
                    qr, kr = apply_rotary_pos_emb(q[..., :nd], k[..., :nd], cos, sin)
                    q = torch.cat((qr, q[..., nd:]), dim=-1)
                    k = torch.cat((kr, k[..., nd:]), dim=-1)
                    if past_key_values is not None:
                        k, v = past_key_values.update(k, v, am.layer_idx)
                    out, w = svd_eager_attention_forward(am, q, k, v, attention_mask,
                        dropout=0.0, scaling=am.scaling, top_k=top_k, capture_dict=capture, layer_id=lid)
                    out = out.reshape(*shape, -1).contiguous()
                    out = getattr(am, "dense", getattr(am, "o_proj", None))(out)
                    return out, w
                return fwd
            attn_mod.forward = make_fwd(attn_mod, layer_idx)
        return self

    def __exit__(self, *a):
        for li, fwd in self._originals.items():
            self.model.model.layers[li].self_attn.forward = fwd
        self._originals.clear()

# ═══════════════════════════════════════════════════════════════════════════════
# SINGLE PROMPT PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════
def run_single_prompt(model, tokenizer, prompt, resolved_layers):
    """Run baseline + k=1-5 SVD intervention for one prompt. Returns dict of results."""
    formatted = f"Instruct: {prompt}\n\nOutput:"
    inputs = tokenizer(formatted, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    seq_len = input_ids.shape[1]

    result = {
        "prompt": prompt,
        "seq_len": seq_len,
        "baseline": {},
        "k_results": {},
    }

    # ── Baseline forward ──
    with torch.no_grad():
        baseline_out = model(**inputs)
    baseline_logits = baseline_out.logits
    baseline_next = baseline_logits[0, -1, :]
    baseline_probs = torch.softmax(baseline_next, dim=0)
    top5_base = torch.topk(baseline_next, 5)

    result["baseline"]["top5_tokens"] = [tokenizer.decode(i) for i in top5_base.indices.tolist()]
    result["baseline"]["top5_logits"] = [round(v, 4) for v in top5_base.values.tolist()]

    if RUN_GENERATION:
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                 do_sample=False, pad_token_id=tokenizer.eos_token_id)
        prompt_len = input_ids.shape[1]
        result["baseline"]["generated"] = tokenizer.decode(gen[0][prompt_len:], skip_special_tokens=True)
        del gen
    else:
        result["baseline"]["generated"] = ""

    # ── SVD sweep ──
    for top_k in K_VALUES:
        k_data = {"top_k": top_k, "layers": {}}
        with torch.no_grad():
            with MultiLayerSVDPatcher(model, top_k=top_k, layer_indices=TARGET_LAYERS) as patcher:
                mod_out = model(**inputs)
                capture = dict(patcher.capture)

        mod_logits = mod_out.logits
        mod_next = mod_logits[0, -1, :]
        mod_probs = torch.softmax(mod_next, dim=0)
        mod_top5 = torch.topk(mod_next, 5)

        logit_diff = (baseline_logits - mod_logits).abs()
        kl = torch.sum(baseline_probs * (torch.log(baseline_probs + 1e-10) - torch.log(mod_probs + 1e-10))).item()

        k_data["mean_logit_diff"] = round(logit_diff.mean().item(), 6)
        k_data["max_logit_diff"] = round(logit_diff.max().item(), 6)
        k_data["kl_divergence"] = round(kl, 8)
        k_data["top5_tokens"] = [tokenizer.decode(i) for i in mod_top5.indices.tolist()]
        k_data["top5_logits"] = [round(v, 4) for v in mod_top5.values.tolist()]
        k_data["top1_match"] = (mod_top5.indices[0].item() == top5_base.indices[0].item())

        for layer_idx in resolved_layers:
            if layer_idx in capture:
                meta = compute_spectral_metadata(capture[layer_idx]["original_attn"], top_k)
                k_data["layers"][str(layer_idx)] = {
                    "mean_effective_rank": round(float(np.mean(meta["effective_rank"])), 4),
                    "mean_spectral_entropy": round(float(np.mean(meta["spectral_entropy"])), 4),
                    "mean_energy_retained_pct": round(float(np.mean(meta["energy_retained_pct"])), 2),
                    "mean_top1_dominance": round(float(np.mean(meta["top1_dominance"])), 4),
                    "mean_spectral_gap": round(float(np.mean(meta["spectral_gap"])), 4),
                    "mean_num_significant_sv": round(float(np.mean(meta["num_significant_sv"])), 2),
                }

        if RUN_GENERATION:
            with torch.no_grad():
                with MultiLayerSVDPatcher(model, top_k=top_k, layer_indices=TARGET_LAYERS):
                    gen = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                         do_sample=False, pad_token_id=tokenizer.eos_token_id)
            prompt_len = input_ids.shape[1]
            gen_text = tokenizer.decode(gen[0][prompt_len:], skip_special_tokens=True)
            k_data["generated"] = gen_text
            k_data["same_as_baseline"] = (gen_text == result["baseline"]["generated"])
            del gen
        else:
            k_data["generated"] = ""
            k_data["same_as_baseline"] = None

        result["k_results"][str(top_k)] = k_data
        del mod_out, mod_logits, mod_next, mod_probs, logit_diff, capture
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    del baseline_out, baseline_logits, baseline_next, baseline_probs
    gc.collect()
    return result

# ═══════════════════════════════════════════════════════════════════════════════
# PLOTTING FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════
def plot_rag_summary(all_data_list, resolved_layers):
    """Simplified plots for RAG prompts."""
    plot_dir = os.path.join(OUTPUT_DIR, "plots")
    num_prompts = len(all_data_list)
    colors = plt.cm.Set2(np.linspace(0, 1, len(K_VALUES)))

    # 1. KL Divergence (Boxplot per k)
    fig, ax = plt.subplots(figsize=(10, 6))
    kl_matrix = []
    for k in K_VALUES:
        kl_matrix.append([p["k_results"][str(k)]["kl_divergence"] for p in all_data_list])
    
    ax.boxplot(kl_matrix, labels=[f"k={k}" for k in K_VALUES])
    ax.set_ylabel("KL Divergence")
    ax.set_title("KL Divergence Distribution across Grounded Prompts", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(plot_dir, "kl_distribution.png"), dpi=150); plt.close()

    # 2. Spectral Metrics Heatmap (Layer vs top_k for avg across prompts)
    # Target: Effective Rank
    fig, ax = plt.subplots(figsize=(10, 6))
    matrix = []
    for k in K_VALUES:
        row = []
        for layer_idx in resolved_layers:
            ranks = [p["k_results"][str(k)]["layers"][str(layer_idx)]["mean_effective_rank"] 
                     for p in all_data_list if str(layer_idx) in p["k_results"][str(k)]["layers"]]
            row.append(np.mean(ranks))
        matrix.append(row)
    matrix = np.array(matrix)
    im = ax.imshow(matrix, cmap="magma", aspect="auto")
    ax.set_xticks(range(len(resolved_layers))); ax.set_xticklabels([f"L{l}" for l in resolved_layers])
    ax.set_yticks(range(len(K_VALUES))); ax.set_yticklabels([f"k={k}" for k in K_VALUES])
    ax.set_xlabel("Layer"); ax.set_ylabel("top_k")
    ax.set_title("Avg Effective Rank (top_k × Layer)", fontsize=14, fontweight="bold")
    plt.colorbar(im)
    plt.tight_layout(); plt.savefig(os.path.join(plot_dir, "heatmap_eff_rank.png"), dpi=150); plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN EXECUTION
# ═══════════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("  SVD Attention Intervention × RAG Grounded — Phi-2")
print("=" * 70)

print("\n📦 Loading Phi-2...")
model = AutoModelForCausalLM.from_pretrained(
    "microsoft/phi-2",
    torch_dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32,
    trust_remote_code=True, attn_implementation="eager",
).to(DEVICE)
model.eval()
tokenizer = AutoTokenizer.from_pretrained("microsoft/phi-2", trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

num_layers = len(model.model.layers)
resolved_layers = [i if i >= 0 else num_layers + i for i in TARGET_LAYERS]

# Resume support
results_file = os.path.join(OUTPUT_DIR, "data", "rag_results.json")
if os.path.exists(results_file):
    with open(results_file) as f:
        all_data_list = json.load(f)
    print(f"Resuming from {len(all_data_list)}/{len(RAG_PROMPTS)} completed prompts.")
else:
    all_data_list = []

start_time = time.time()
total = len(RAG_PROMPTS)

for idx in range(len(all_data_list), total):
    prompt = RAG_PROMPTS[idx]
    prompt_id = f"RAG_P{idx}"
    
    print(f"\n[{idx+1}/{total}] {prompt_id}")
    print(f"  \"{prompt[:100]}...\"")
    
    result = run_single_prompt(model, tokenizer, prompt, resolved_layers)
    result["prompt_id"] = prompt_id
    all_data_list.append(result)

    if SAVE_INCREMENTALLY:
        with open(results_file, "w") as f:
            json.dump(all_data_list, f)
        with open(os.path.join(OUTPUT_DIR, "data", f"{prompt_id}.json"), "w") as f:
            json.dump(result, f)

print(f"\n✅ All prompts completed in {(time.time() - start_time)/60:.1f} minutes")
with open(results_file, "w") as f:
    json.dump(all_data_list, f, indent=2)

print("\n🎨 Generating plots...")
plot_rag_summary(all_data_list, resolved_layers)

print(f"\n✅ Complete! Outputs in: {OUTPUT_DIR}")
