# Local semantic retrieval index cache

The local event retriever can persist the normalized corpus embedding matrix so
repeat searches over the same event corpus and SentenceTransformer model do not
re-encode every event.

## CLI

Semantic retrieval uses `.cache/retrieval` by default:

```powershell
python -m scripts.search_events `
  --events "artifacts/my-run/ingestion/events.jsonl" `
  --query "database connection failures" `
  --semantic-model "sentence-transformers/all-MiniLM-L6-v2" `
  --device cpu `
  --top-k 10
```

The first run reports `semantic_cache_status: "miss"` and builds the corpus
embedding matrix. Subsequent runs report `"hit"` when the source event IDs,
retrieval text, and model identity match. Query embeddings are still computed
per search; only corpus embeddings are cached.

Use `--no-cache` to explicitly rebuild corpus embeddings, or `--cache-dir` to
choose another local cache directory:

```powershell
python -m scripts.search_events ... --cache-dir .cache/my-model-cache
python -m scripts.search_events ... --no-cache
```

The cache key fingerprints the ordered event IDs, the exact service/severity/
template/message text used by the encoder, and the encoder identity. For
SentenceTransformers, the identity includes the model's resolved commit hash
when exposed by the loaded model, falling back to the supplied model ID.

Each cache entry includes a JSON manifest and a NumPy matrix. The loader checks
schema version, event count, encoder identity, dimensions, dtype, and a SHA-256
hash of the matrix. Invalid or stale entries are treated as cache misses and
rebuilt. Matrix and manifest writes use temporary files and atomic replacement.

Cache files can be large. The default `.cache/` directory is Git-ignored and
should remain local; do not commit embedding matrices or model artifacts.

## Interpretation and limitations

Caching changes index-build cost, not retrieval semantics. It does not make
retrieval more accurate and does not alter lexical/semantic ranking. Retrieval
scores remain relevance signals, not evidence polarity, causal confidence, or
proof of root cause. A cache hit must return the same ranking as a cache miss
for an identical corpus/model pair.

The cache does not currently persist the TF-IDF vectorizer or sparse lexical
matrix. The lexical index is rebuilt for each CLI invocation. Query vectors are
also always computed anew.
