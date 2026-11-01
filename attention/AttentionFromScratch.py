"""
Attention from scratch — numpy only.

Builds the core of a Transformer layer step by step on a toy 5-token sequence:
  1. Q / K / V projections
  2. Scaled dot-product attention:  softmax(Q K^T / sqrt(d_k)) V
  3. Why the sqrt(d_k) scaling matters
  4. Causal mask (what a decoder like GPT uses)
  5. Multi-head attention
  6. Attention ignores word order -> why positional encodings exist

No training: the weights are random. The point is the math, not the learned values.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(42)

TOKENS = ["the", "cat", "sat", "on", "mat"]
D_MODEL = 8   # embedding size
N_HEADS = 2   # multi-head: each head gets D_MODEL / N_HEADS = 4 dims


def softmax(x):
    # subtract the row max first so exp() can't overflow; result is unchanged
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)            # (seq, seq): how much each query matches each key
    if mask is not None:
        scores = np.where(mask, scores, -1e9)  # blocked positions get ~0 weight after softmax
    weights = softmax(scores)                  # each row sums to 1
    return weights @ V, weights                # output = weighted average of the values


# --- 1. Toy input and Q/K/V projections -------------------------------------
X = rng.normal(size=(len(TOKENS), D_MODEL))    # one random embedding per token
W_q = rng.normal(size=(D_MODEL, D_MODEL)) / np.sqrt(D_MODEL)
W_k = rng.normal(size=(D_MODEL, D_MODEL)) / np.sqrt(D_MODEL)
W_v = rng.normal(size=(D_MODEL, D_MODEL)) / np.sqrt(D_MODEL)

Q, K, V = X @ W_q, X @ W_k, X @ W_v
print(f"Input X: {X.shape}  ->  Q, K, V: {Q.shape} each\n")

# --- 2. Single-head scaled dot-product attention -----------------------------
out, weights = scaled_dot_product_attention(Q, K, V)
print("=== Single-head attention weights (row = query, column = key) ===")
print("        " + "  ".join(f"{t:>5}" for t in TOKENS))
for t, row in zip(TOKENS, weights):
    print(f"{t:>6}  " + "  ".join(f"{w:5.3f}" for w in row))
print(f"Row sums: {weights.sum(axis=1)}")
print(f"Output shape: {out.shape} (same as input, so layers can be stacked)\n")

# --- 3. Why divide by sqrt(d_k)? ----------------------------------------------
# For random unit-variance vectors, the dot product q.k has variance d_k.
# Large scores push softmax towards a one-hot vector, which kills the gradient.
print("=== Effect of the sqrt(d_k) scaling (random q, k, 1000 trials) ===")
print(f"{'d_k':>5} {'std(q.k)':>9} {'max weight unscaled':>20} {'max weight scaled':>18}")
for d_k in [4, 64, 512]:
    q = rng.normal(size=(1000, 1, d_k))
    k = rng.normal(size=(1000, len(TOKENS), d_k))
    raw = (q @ k.transpose(0, 2, 1))[:, 0, :]  # (1000, seq)
    unscaled = softmax(raw).max(axis=1).mean()
    scaled = softmax(raw / np.sqrt(d_k)).max(axis=1).mean()
    print(f"{d_k:>5} {raw.std():>9.2f} {unscaled:>20.3f} {scaled:>18.3f}")
print("Unscaled, the largest weight goes to ~1.0 as d_k grows (softmax saturates).\n")

# --- 4. Causal mask -------------------------------------------------------------
causal_mask = np.tril(np.ones((len(TOKENS), len(TOKENS)), dtype=bool))
_, causal_weights = scaled_dot_product_attention(Q, K, V, mask=causal_mask)
print("=== Causal (decoder) attention: a token may only look at itself and the past ===")
print(causal_weights)
print(f"Weight above the diagonal (future tokens): {np.triu(causal_weights, k=1).sum():.1e}\n")


# --- 5. Multi-head attention ----------------------------------------------------
def multi_head_attention(X, W_q, W_k, W_v, W_o, n_heads):
    d_head = X.shape[1] // n_heads
    Q, K, V = X @ W_q, X @ W_k, X @ W_v
    head_outputs, head_weights = [], []
    for h in range(n_heads):
        cols = slice(h * d_head, (h + 1) * d_head)  # each head works on its own slice
        o, w = scaled_dot_product_attention(Q[:, cols], K[:, cols], V[:, cols])
        head_outputs.append(o)
        head_weights.append(w)
    concat = np.concatenate(head_outputs, axis=1)   # (seq, d_model) again
    return concat @ W_o, head_weights               # W_o mixes the heads back together


W_o = rng.normal(size=(D_MODEL, D_MODEL)) / np.sqrt(D_MODEL)
mha_out, head_weights = multi_head_attention(X, W_q, W_k, W_v, W_o, N_HEADS)
print(f"=== Multi-head attention: {N_HEADS} heads x {D_MODEL // N_HEADS} dims ===")
for h, w in enumerate(head_weights):
    focus = [TOKENS[j] for j in w.argmax(axis=1)]
    print(f"Head {h}: each token attends most to -> {dict(zip(TOKENS, focus))}")
print(f"Output shape: {mha_out.shape}")
print("Same Q/K/V matrices, different slices -> each head produces its own pattern.\n")

# --- 6. Attention has no sense of order ------------------------------------------
# Shuffle the input tokens: the output rows are shuffled the same way, nothing else changes.
perm = np.array([4, 2, 0, 3, 1])
shuffled_out, _ = multi_head_attention(X[perm], W_q, W_k, W_v, W_o, N_HEADS)
print("=== Permutation test ===")
print(f"Shuffled input gives the shuffled output: {np.allclose(shuffled_out, mha_out[perm])}")
print("'cat sat on mat' and 'mat on sat cat' look identical to attention,")
print("which is why Transformers add positional encodings to the embeddings.")

# --- Plot ----------------------------------------------------------------------
panels = [("Single head", weights), ("Causal mask", causal_weights)]
panels += [(f"Head {h} of {N_HEADS}", w) for h, w in enumerate(head_weights)]

fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
for ax, (title, w) in zip(axes, panels):
    im = ax.imshow(w, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(TOKENS)))
    ax.set_xticklabels(TOKENS)
    ax.set_yticks(range(len(TOKENS)))
    ax.set_yticklabels(TOKENS)
    ax.set_xlabel("key")
    ax.set_title(title)
axes[0].set_ylabel("query")
fig.colorbar(im, ax=axes, shrink=0.8, label="attention weight")

os.makedirs("plots", exist_ok=True)
fig.savefig("plots/attention_weights.png", dpi=120, bbox_inches="tight")
print("\nSaved plots/attention_weights.png")
