"""
A vector database with persistence: Qdrant in embedded mode
===========================================================

`langchain_rag/` uses FAISS. FAISS is an *index*: it stores vectors and finds the
nearest ones. Saving, metadata and updates are left to the code around it.

A vector *database* stores vector + id + payload (metadata) together, and gives you:

1. **Persistence**  - every write goes to disk; there is no separate "save" step.
2. **Filtering**    - "nearest vectors WHERE os = linux", inside the search itself.
3. **Upsert by id** - change one document without rebuilding the index.

Qdrant normally runs as a server. `QdrantClient(path=...)` runs the same API inside
this process and writes to a local folder, so there is nothing to install or start.

**Run this script twice.** The first run embeds and stores the documents. The second
run finds them on disk, skips that step, and still sees the update made in run 1.

CPU-only. Downloads all-MiniLM-L6-v2 (~90 MB) on first run.
"""

from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

DB_PATH = Path(__file__).parent / "qdrant_data"
COLLECTION = "helpdesk"
TOP_K = 2

# (text, os) -- the position in the list is the document id
DOCS = [
    ("Reset a forgotten Windows password from the sign-in screen with your security questions.", "windows"),
    ("Change your Windows account password under Settings > Accounts > Sign-in options.", "windows"),
    ("Windows runs slowly when too many startup apps are enabled; disable them in Task Manager.", "windows"),
    ("Free up disk space on Windows with Storage Sense.", "windows"),
    ("Reset a forgotten Mac login password with your Apple ID from the login window.", "macos"),
    ("Change your Mac user password in System Settings > Users & Groups.", "macos"),
    ("Find what is slowing down a Mac with Activity Monitor and quit heavy processes.", "macos"),
    ("Free up disk space on a Mac by emptying the Trash and optimising storage.", "macos"),
    ("On Linux, boot into recovery mode and run passwd to set a new password for a locked-out user.", "linux"),
    ("On Linux, use top or htop to find the process that is using all the CPU.", "linux"),
    ("On Linux, check disk usage with df -h and clean the package cache with apt clean.", "linux"),
    ("On Linux, restart the network with systemctl restart NetworkManager.", "linux"),
]


def make_point(model, doc_id, text, os_name):
    vector = model.encode(text, normalize_embeddings=True).tolist()
    return PointStruct(id=doc_id, vector=vector, payload={"text": text, "os": os_name})


def search(client, model, query, query_filter=None):
    vector = model.encode(query, normalize_embeddings=True).tolist()
    return client.query_points(COLLECTION, query=vector, query_filter=query_filter, limit=TOP_K).points


def show(hits):
    for h in hits:
        print(f"  {h.score:.3f}  id={h.id:<3} [{h.payload['os']:<7}] {h.payload['text']}")
    if not hits:
        print("  (nothing)")


def main():
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    client = QdrantClient(path=str(DB_PATH))

    print("=== 1. Persistence ===")
    if client.collection_exists(COLLECTION):
        print(f"Found {client.count(COLLECTION).count} documents on disk, nothing to embed.")
    else:
        # The vector size is fixed per collection: switching the embedding model means re-indexing.
        size = model.get_sentence_embedding_dimension()
        client.create_collection(COLLECTION, vectors_config=VectorParams(size=size, distance=Distance.COSINE))
        client.upsert(COLLECTION, [make_point(model, i, text, os_name) for i, (text, os_name) in enumerate(DOCS)])
        print(f"First run: embedded and stored {client.count(COLLECTION).count} documents.")

    print("\n=== 2. Filtering ===")
    query = "I forgot my password"
    print(f'Query: "{query}", user is on Linux\n')
    print(f"No filter, top {TOP_K}:")
    hits = search(client, model, query)
    show(hits)
    print("\nFilter in Python AFTER the search (what you do with a bare index):")
    show([h for h in hits if h.payload["os"] == "linux"])
    print("\nFilter INSIDE the search:")
    linux_only = Filter(must=[FieldCondition(key="os", match=MatchValue(value="linux"))])
    show(search(client, model, query, linux_only))

    print("\n=== 3. Update one document (upsert by id) ===")
    query = "how do I restart the wifi on linux"
    print(f'Query: "{query}"\n')
    print("Top hit before:")
    show(search(client, model, query)[:1])
    client.upsert(COLLECTION, [make_point(
        model, 11, "On Linux, restart Wi-Fi with nmcli radio wifi off, then nmcli radio wifi on.", "linux")])
    print("Top hit after:")
    show(search(client, model, query)[:1])
    print(f"Documents in the collection: {client.count(COLLECTION).count} (same id = replaced, not added)")

    client.close()


if __name__ == "__main__":
    main()
