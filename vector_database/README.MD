# Vector Database with Persistence — Qdrant (Embedded Mode)

One script, no plots. `langchain_rag/` uses FAISS, which is an *index*: it finds the
nearest vectors, and everything else is up to the code around it. This demo stores 12
short helpdesk documents in **Qdrant**, a vector *database*, and shows three things it
adds:

| | Bare FAISS index | Qdrant |
|---|---|---|
| **Persistence** | you call save and load yourself | every write goes to disk |
| **Metadata** | kept outside the index, filtered after the search | stored as a *payload*, filtered inside the search |
| **Changing one document** | you manage ids, removal and re-adding | `upsert` with the same id |

(LangChain's FAISS wrapper, used in `langchain_rag/`, does add `save_local` / `load_local`
and keeps the metadata. The point is that this is wrapper code, not the index.)

**Why Qdrant and not Chroma?** Both can run embedded, without a server. I chose Qdrant
because the embedded client has few dependencies.

Left out on purpose: a Qdrant server in Docker, an LLM answer step, chunking, and a speed
benchmark.

## Run

```bash
cd vector_database
pip install qdrant-client sentence-transformers   # ran with 1.12.1 and 3.2.1
python vector_database.py      # run 1: embeds and stores; ~90 MB model download the first time
python vector_database.py      # run 2: finds the data on disk
```

The database is the `qdrant_data/` folder (git-ignored). Delete it to start over.

## Results (measured)

**Persistence.** Run 1 prints `First run: embedded and stored 12 documents`. Run 2, a new
process, prints `Found 12 documents on disk, nothing to embed`.

**Filtering.** The query is `I forgot my password`, the user is on Linux, top 2:

| Search | Results |
|---|---|
| No filter | macOS doc (0.570), Windows doc (0.553) |
| Filter in Python after the search | **nothing** |
| Filter inside the search | **Linux password doc (0.499)**, Linux network doc (0.131) |

**Upsert.** Document 11 is rewritten from "restart the network with systemctl" to "restart
Wi-Fi with nmcli". For `how do I restart the wifi on linux` its score goes from 0.581 to
0.657, and the collection still has 12 documents. In run 2 the score is 0.657 from the
start, so the update was persisted too.

## What I learned

- **Filtering after the search can lose the right answer.** The Linux document was ranked
  3rd, so a top-2 search cut it off before the filter saw it. Fetching more results
  (top 3 here) would fix this case, but you can't know in advance how many are enough.
- **A filter doesn't make the results relevant.** The filtered search returned the Linux
  *network* document in second place with a score of 0.131, because it fills up to `limit`
  with whatever passes the filter. A RAG system would also need a minimum score
  (`score_threshold` in Qdrant).
- **The collection is tied to the embedding model.** The vector size is fixed when the
  collection is created. A different model means embedding everything again, even if the
  size happens to match, because the vectors are not comparable.
- **Persistence brings a stale-data problem.** On the second run the script only checks
  that the collection exists. If you edit `DOCS`, nothing happens until you delete
  `qdrant_data/`. A real pipeline has to detect changed documents.
- **Caveat: embedded mode is for development.** It only allows one process at a time (the
  folder is locked), and payload indexes have no effect. The same client code should work
  against a server by swapping `path=...` for `url=...`, but I did not run that here.
