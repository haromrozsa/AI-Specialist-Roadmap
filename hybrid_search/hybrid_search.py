"""
Hybrid search: BM25 + dense embeddings, fused with Reciprocal Rank Fusion
=========================================================================

Two retrievers that fail in opposite ways:

* **BM25 (lexical)** scores documents by shared words. It nails exact tokens --
  error codes, model numbers, product names -- but finds nothing when the query
  uses different words for the same thing ("sluggish" vs. "slow").
* **Dense (embeddings)** compares meaning vectors. It handles paraphrases, but a
  rare token like "0x80070005" is just noise to it, and a near-identical code
  ("0x80070057") looks the same.

**Hybrid search** runs both and merges the two rankings. The merge used here is
**Reciprocal Rank Fusion (RRF)**:

    score(doc) = sum over retrievers of  1 / (k + rank_in_that_retriever)

RRF only looks at *ranks*, so it never has to compare a BM25 score (unbounded)
with a cosine similarity (-1..1). k = 60 is the value from the original paper.

The corpus is a tiny IT-helpdesk knowledge base. Half the queries are keyword
queries, half are paraphrases with (almost) no word overlap.

CPU-only. Downloads all-MiniLM-L6-v2 (~90 MB) on first run.
"""

import math
import re
from collections import Counter

import numpy as np
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RRF_K = 60
TOP_K = 3

DOCS = [
    "Error 0x80070005 during Windows Update means access is denied; run the updater as administrator.",
    "If your laptop will not turn on, hold the power button for 30 seconds to drain residual charge, then connect the charger.",
    "To reset a forgotten password, open the self-service portal and verify your identity with the code sent to your phone.",
    "VPN error 809 appears when a firewall blocks the L2TP/IPsec ports; ask the network team to open UDP 500 and 4500.",
    "Outlook keeps asking for credentials when the cached token expires; sign out of Office and sign back in.",
    "Printer shows offline: restart the print spooler service and re-add the printer from the control panel.",
    "The screen flickers on external monitors when the refresh rate is mismatched; set both displays to 60 Hz.",
    "Slow computer performance is often caused by too many startup programs; disable them in Task Manager.",
    "XPS-9520 docking stations need firmware 1.0.13 or later to drive two 4K displays.",
    "Phishing emails often fake urgency; report suspicious emails with the Report button and do not click links.",
    "Wi-Fi drops every few minutes when power saving turns off the wireless adapter; disable it in Device Manager.",
    "Teams microphone not working: check that the correct input device is selected under Settings > Devices.",
    "Error 0x80070057 means a parameter is incorrect, usually a corrupted update cache; clear the SoftwareDistribution folder.",
    "Disk space running low? Use Storage Sense to delete temporary files and empty the recycle bin.",
    "BitLocker recovery key prompt at boot: retrieve the 48-digit key from your account page.",
]

# (query, index of the one relevant document, query type)
QUERIES = [
    ("0x80070005", 0, "keyword"),
    ("XPS-9520 firmware", 8, "keyword"),
    ("VPN error 809", 3, "keyword"),
    ("BitLocker key", 14, "keyword"),
    ("Error 0x80070057 update", 12, "keyword"),
    ("my machine won't boot up at all, nothing happens", 1, "paraphrase"),
    ("I can't remember my login", 2, "paraphrase"),
    ("the internet keeps disconnecting", 10, "paraphrase"),
    ("my PC is really sluggish", 7, "paraphrase"),
    ("nobody can hear me in meetings", 11, "paraphrase"),
]


# --------------------------------------------------------------------------- #
# BM25, written out by hand (Okapi BM25 with the Lucene-style IDF)
# --------------------------------------------------------------------------- #
def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(d)) for d in docs]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / len(docs)
        n = len(docs)
        df = Counter(word for d in self.docs for word in d)
        # Rare words get a high IDF, words in every document get ~0.
        self.idf = {w: math.log((n - f + 0.5) / (f + 0.5) + 1) for w, f in df.items()}

    def scores(self, query):
        out = np.zeros(len(self.docs))
        for i, (tf, length) in enumerate(zip(self.docs, self.lengths)):
            for word in tokenize(query):
                if word not in tf:
                    continue
                # Term frequency saturates (k1) and is normalised by doc length (b).
                f = tf[word]
                norm = f + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                out[i] += self.idf[word] * f * (self.k1 + 1) / norm
        return out


def ranking(scores, drop_zero=False):
    """Document indices, best first. BM25 returns nothing for zero-overlap docs."""
    order = np.argsort(-scores, kind="stable")
    if drop_zero:
        order = [i for i in order if scores[i] > 0]
    return list(order)


def rrf(*rankings, k=RRF_K):
    fused = Counter()
    for r in rankings:
        for rank, doc in enumerate(r, start=1):
            fused[doc] += 1 / (k + rank)
    return [doc for doc, _ in fused.most_common()]


def rank_of(doc, ranked):
    return ranked.index(doc) + 1 if doc in ranked else None


def main():
    bm25 = BM25(DOCS)
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    doc_vecs = model.encode(DOCS, normalize_embeddings=True)

    results = {"BM25": [], "Dense": [], "Hybrid (RRF)": []}
    print(f"Rank of the relevant document (1 = top, - = not retrieved), {len(DOCS)} docs\n")
    print(f"{'query':<50} {'type':<11} {'BM25':>5} {'Dense':>6} {'Hybrid':>7}")
    print("-" * 82)
    for query, relevant, qtype in QUERIES:
        lexical = ranking(bm25.scores(query), drop_zero=True)
        query_vec = model.encode([query], normalize_embeddings=True)[0]
        dense = ranking(doc_vecs @ query_vec)
        hybrid = rrf(lexical, dense)

        ranks = [rank_of(relevant, r) for r in (lexical, dense, hybrid)]
        for name, r in zip(results, ranks):
            results[name].append((qtype, r))
        cells = [str(r) if r else "-" for r in ranks]
        print(f"{query:<50} {qtype:<11} {cells[0]:>5} {cells[1]:>6} {cells[2]:>7}")

    print(f"\nRecall@{TOP_K} (relevant doc in the top {TOP_K}) and MRR (mean of 1/rank)\n")
    print(f"{'method':<14} {'keyword R@3':>12} {'paraphrase R@3':>15} {'all R@3':>8} {'MRR':>6}")
    print("-" * 59)
    for name, rows in results.items():
        def recall(subset):
            return np.mean([r is not None and r <= TOP_K for _, r in subset])
        kw = [x for x in rows if x[0] == "keyword"]
        para = [x for x in rows if x[0] == "paraphrase"]
        mrr = np.mean([1 / r if r else 0 for _, r in rows])
        print(f"{name:<14} {recall(kw):>12.2f} {recall(para):>15.2f} {recall(rows):>8.2f} {mrr:>6.3f}")


if __name__ == "__main__":
    main()
