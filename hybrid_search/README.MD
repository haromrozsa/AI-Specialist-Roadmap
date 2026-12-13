# Hybrid Search — BM25 + Dense Embeddings, Fused with RRF

One script, no plots. Two retrievers run over a 15-document IT-helpdesk knowledge base,
and then their rankings are merged:

| Retriever | How it scores | Good at | Bad at |
|---|---|---|---|
| **BM25** (written by hand, ~25 lines) | shared words, with rare words weighted up (IDF) | exact tokens: error codes, model numbers | paraphrases with no shared words |
| **Dense** (`all-MiniLM-L6-v2`) | cosine similarity of sentence embeddings | meaning, paraphrases | telling apart look-alike codes |
| **Hybrid** | Reciprocal Rank Fusion of the two | — | — |

Reciprocal Rank Fusion only uses ranks, so it never has to compare a BM25 score
(unbounded) with a cosine similarity (−1..1):

```
score(doc) = Σ over retrievers  1 / (60 + rank)
```

There are 10 queries, each with one relevant document: 5 **keyword** queries (`0x80070005`,
`XPS-9520 firmware`, ...) and 5 **paraphrase** queries that share (almost) no words with
the answer (`my PC is really sluggish` → "Slow computer performance...").

Left out on purpose: weighted fusion, score normalisation, a vector DB, an LLM answer
step, and stemming or stopwords in BM25.

## Run

```bash
cd hybrid_search
python hybrid_search.py      # needs sentence-transformers and numpy; ~90 MB model download on first run
```

## Results (measured)

Rank of the relevant document (`-` = BM25 found no shared word):

| Query | Type | BM25 | Dense | Hybrid |
|---|---|---|---|---|
| `0x80070005` | keyword | 1 | **2** | 1 |
| `XPS-9520 firmware` | keyword | 1 | 1 | 1 |
| `VPN error 809` | keyword | 1 | 1 | 1 |
| `BitLocker key` | keyword | 1 | 1 | 1 |
| `Error 0x80070057 update` | keyword | 1 | 1 | 1 |
| `my machine won't boot up at all, nothing happens` | paraphrase | - | 1 | 2 |
| `I can't remember my login` | paraphrase | - | 1 | 1 |
| `the internet keeps disconnecting` | paraphrase | 13 | 1 | 5 |
| `my PC is really sluggish` | paraphrase | 3 | 1 | 1 |
| `nobody can hear me in meetings` | paraphrase | - | 1 | 4 |

| Method | Keyword R@3 | Paraphrase R@3 | All R@3 | MRR |
|---|---|---|---|---|
| BM25 | 1.00 | 0.20 | 0.60 | 0.541 |
| Dense | 1.00 | 1.00 | **1.00** | **0.950** |
| Hybrid (RRF) | 1.00 | 0.60 | 0.80 | 0.795 |

## What I learned

- **On this data, hybrid was worse than dense alone.** I expected the usual story,
  "hybrid beats both". It did not happen: dense was already almost perfect, and
  equal-weight RRF mixed in BM25's poor rankings on the paraphrase queries. Fusion pulls
  the result toward the *average* of the two retrievers. That helps only when each one
  is right where the other is wrong.
- **BM25 found the one case dense got wrong.** For `0x80070005`, dense put the
  look-alike `0x80070057` document first. To an embedding model the two codes are nearly
  the same string. BM25 treats them as different tokens, and hybrid fixed the ranking (2 → 1).
- **BM25's paraphrase "hits" were mostly accidents.** `my PC is really sluggish` reached
  rank 3 only through the word `is`. `the internet keeps disconnecting` matched on `the`
  and `keeps` and came in at rank 13. `won't boot up` matched `boot`, so the BitLocker
  doc ("prompt at boot") came first. Three queries had no shared word at all, and BM25
  returned nothing for them.
- **When BM25 returns nothing, RRF still costs something.** For
  `nobody can hear me in meetings`, BM25 matched only `in`, and its top results got RRF
  points that pushed the correct document from 1 to 4. A query with no shared words at
  all (`I can't remember my login`) did no harm, because BM25's list was empty.
- **Caveat: the corpus is tiny.** With 15 documents, a small embedding model has an easy
  job. Keyword search pays off with many near-duplicate identifiers (thousands of error
  codes, SKUs, ticket IDs) and with domain terms the embedding model never saw. That is
  where hybrid search is the default in production, and this demo does not test it.
