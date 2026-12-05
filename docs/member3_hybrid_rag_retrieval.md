# Member 3 — Local hybrid event retrieval (Phase 1)

## Scope

This phase adds a standalone, local event retriever. It is deliberately not
connected to hypothesis generation or the production incident runner yet. The
retrieval index must first be evaluated independently before its results are
allowed to influence an RCA evidence package.

## Current implementation

`src/retrieval/HybridEventRetriever` builds an in-memory index over validated,
sanitized LogEvent-like records (or the canonical `events.jsonl` artifact).

- **Lexical channel:** scikit-learn TF-IDF with word unigrams and bigrams.
- **Semantic channel:** optional caller-supplied local encoder. The provided
  `sentence_transformer_encoder` factory adapts a SentenceTransformer model.
- **Fusion:** weighted reciprocal-rank fusion (RRF), not raw-score addition,
  because lexical cosine and dense cosine scores are not necessarily calibrated
  to the same scale.
- **Filters:** exact service and severity filters.
- **Provenance:** every hit retains the original event snapshot and ID, plus
  per-channel rank, score, and retrieval source.

The index does not infer evidence polarity. A high retrieval score means that an
event matched the query according to the retrieval model; it does not mean the
event supports a candidate or is causal evidence.

## Use

```python
from src.retrieval import HybridEventRetriever

# `events` must already be sanitized and must preserve canonical event IDs.
retriever = HybridEventRetriever(events)
hits = retriever.search(
    "checkoutservice CPU saturation",
    top_k=10,
    services={"checkoutservice"},
)
for hit in hits:
    print(hit.event.event_id, hit.retrieval_score, hit.retrieval_sources)
```

Optional local semantic retrieval:

```python
from src.retrieval import HybridEventRetriever, sentence_transformer_encoder

# This can resolve/download model files if they are not cached. Pre-cache and
# pin the model revision for offline/reproducible experiments.
encoder = sentence_transformer_encoder(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu",
)
retriever = HybridEventRetriever(events, semantic_encoder=encoder)
hits = retriever.search("processor saturation on checkout")
```

For an existing canonical ingestion artifact, search from the CLI:

```powershell
python -m scripts.search_events `
  --events artifacts/my-run/events.jsonl `
  --query "checkoutservice CPU saturation" `
  --top-k 10
```

Add `--service checkoutservice` or repeat `--severity ERROR` to apply exact
metadata filters. The command prints event IDs, provenance, channel-specific
scores/ranks, index build time, and query time. It does not read ground-truth
labels or call an LLM provider.

The same index can be created programmatically:

```python
retriever = HybridEventRetriever.from_jsonl("artifacts/my-run/events.jsonl")
```

## Reproduce the synthetic benchmark

```powershell
python -m pytest -q tests/test_event_retriever.py
python -m scripts.benchmark_event_retrieval
```

To run the hybrid benchmark with a locally available sentence-transformer model:

```powershell
python -m scripts.benchmark_event_retrieval --semantic-model sentence-transformers/all-MiniLM-L6-v2
```

The default benchmark uses synthetic events and hand-authored synthetic
relevance annotations. It makes no provider calls and uses no RCAEval labels.
It reports Recall@K, Precision@K, MRR, and nDCG@K. These results are only a
retrieval smoke test; they are not evidence of real-benchmark retrieval quality.

## Safety and research limitations

1. Only sanitized logs should be indexed. `EventSnapshot` does not redact PII or
   credentials; callers remain responsible for redaction before indexing.
2. Retrieval scores and RRF scores are ranking signals, not confidence values,
   evidence polarity, or proof of causality.
3. Results retain event IDs for exact provenance and later citation checks.
4. The semantic encoder is opt-in. The default lexical mode does not load or
   download a model.
5. The index is in-memory and is rebuilt from source events. Persistent/vector
   database storage is deferred until corpus scale and measured latency justify it.
6. RAG integration into `EvidenceBuilder`/`HypothesisGenerator` is intentionally
   deferred until an independently annotated retrieval set exists and the
   retriever has been evaluated on real incidents without using their RCA labels.
