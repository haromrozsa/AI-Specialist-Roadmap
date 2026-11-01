# Deep Learning – Attention from Scratch

One script, one figure, numpy only. Builds the core of a Transformer layer by
hand on a toy 5-token sequence (`the cat sat on mat`):

1. **Q / K / V projections** — three matrix multiplications of the same input
2. **Scaled dot-product attention** — `softmax(Q Kᵀ / √d_k) V`
3. **Why the `√d_k` scaling** is there
4. **Causal mask** — what a decoder (GPT-style) uses
5. **Multi-head attention** — split, attend per head, concatenate, project
6. **Permutation test** — why positional encodings are needed

There is no training. The embeddings and weight matrices are random (fixed seed),
so the attention patterns themselves mean nothing. What this demo covers is the
math. Training a full Transformer was left out on purpose.

## Run

```bash
cd attention
python AttentionFromScratch.py
```

Needs only `numpy` and `matplotlib`. Runs in about a second. Writes `plots/attention_weights.png`.

## Results (as measured)

**Single-head attention weights** (row = query token, column = key token, each row sums to 1):

| | the | cat | sat | on | mat |
|---|---|---|---|---|---|
| **the** | 0.200 | 0.258 | 0.166 | 0.126 | 0.250 |
| **cat** | 0.191 | 0.258 | 0.193 | 0.185 | 0.173 |
| **sat** | 0.143 | 0.240 | 0.218 | 0.223 | 0.177 |
| **on** | 0.080 | 0.280 | 0.170 | 0.310 | 0.161 |
| **mat** | 0.231 | 0.216 | 0.193 | 0.178 | 0.181 |

**Effect of scaling** (random q and 5 random keys, averaged over 1000 trials):

| d_k | std of q·k | max weight, unscaled | max weight, scaled by √d_k |
|---|---|---|---|
| 4 | 2.04 | 0.611 | 0.445 |
| 64 | 8.13 | 0.904 | 0.465 |
| 512 | 22.19 | 0.961 | 0.458 |

![Attention weights](plots/attention_weights.png)

## What was learned

- **Attention is a weighted average.** Each output row is a mix of the value
  vectors, and the weights come from how well that token's query matches every
  key. The output has the same shape as the input `(5, 8)`, which is what lets
  Transformer layers stack.
- **The `√d_k` is there because of variance.** For unit-variance vectors the dot
  product has standard deviation `√d_k` (measured: 2.04, 8.13, 22.19 for d_k = 4,
  64, 512). Without scaling, the softmax saturates: the top weight climbs to
  0.961 at d_k = 512, which is almost one-hot, and the gradient through the
  softmax vanishes. With scaling it stays at ~0.45 whatever d_k is.
- **A causal mask is just `-inf` above the diagonal.** Setting those scores to a
  huge negative number before the softmax gives exactly 0 weight to future
  tokens. The first token can only attend to itself (weight 1.0). The last row
  is identical to the unmasked one, because the last token can already see
  everything.
- **Multi-head attention doesn't add parameters.** The same `W_q`, `W_k`, `W_v`
  are used, and each head works on its own 4-dim slice of their output. Two
  heads gave two different patterns (head 0 sends `cat → the`, head 1 sends
  `cat → on`). `W_o` then mixes the concatenated heads back to `d_model`.
- **Attention on its own ignores word order.** Shuffling the input tokens just
  shuffles the output rows the same way (`np.allclose` → `True`). To attention,
  "cat sat on mat" and "mat on sat cat" are the same set. This is why
  Transformers add positional encodings to the embeddings before the first
  layer.
