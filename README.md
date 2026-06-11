# Production Healthcare RAG System

A production-grade Retrieval-Augmented Generation system built on NIH MedlinePlus and PubMed health data, designed to answer medical questions with source-grounded accuracy.

This project goes beyond standard RAG tutorials by implementing **hybrid retrieval**, **cross-encoder re-ranking**, **automated evaluation with quality gates**, **semantic caching**, **intelligent model routing**, and **full observability** — the engineering depth expected in production ML systems.

> 🚧 **Active Development** — Architecture and core pipeline are implemented. Evaluation framework, cost optimization, and monitoring are being built incrementally. Results shown below will be updated with real, measured metrics as each component ships.

---

## Why This Project Exists

Most RAG projects on GitHub follow the same pattern: embed documents, retrieve top-k, generate. They stop there. Production RAG systems need to answer three questions that tutorials ignore:

1. **"Is the answer actually correct?"** → Automated evaluation (RAGAS/DeepEval) with 200+ golden test cases, wired into CI/CD
2. **"How much does it cost?"** → Semantic caching + model routing to cut per-query cost without sacrificing quality
3. **"Is it healthy in production?"** → Prometheus metrics + Grafana dashboards tracking cost, latency, cache efficiency, and answer quality in real time

This project answers all three.

---

## System Architecture

```
                            ┌──────────────────┐
                            │    User Query     │
                            └────────┬─────────┘
                                     │
                                     ▼
                          ┌─────────────────────┐
                          │   FastAPI Gateway    │
                          │  (rate limit, auth)  │
                          └────────┬────────────┘
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                              ▼
           ┌──────────────┐              ┌──────────────┐
           │   ChromaDB   │              │     BM25     │
           │ Dense Vectors│              │ Sparse Search│
           └──────┬───────┘              └──────┬───────┘
                  └────────────┬────────────────┘
                               ▼
                  ┌──────────────────────┐
                  │ Reciprocal Rank      │
                  │ Fusion (RRF)         │
                  └──────────┬───────────┘
                             ▼
                  ┌──────────────────────┐
                  │ Cross-Encoder        │
                  │ Re-Ranking (BGE)     │
                  └──────────┬───────────┘
                             ▼
                  ┌──────────────────────┐
                  │ Semantic Cache       │
                  │ (Redis)              │
                  │ Hit → Return cached  │
                  │ Miss → Continue      │
                  └──────────┬───────────┘
                             ▼
                  ┌──────────────────────┐
                  │ Model Router         │
                  │ Simple → GPT-4o-mini │
                  │ Complex → Claude     │
                  └──────────┬───────────┘
                             ▼
                  ┌──────────────────────┐
                  │ LLM Generation       │
                  │ (grounded in context)│
                  └──────────┬───────────┘
                             ▼
                  ┌──────────────────────┐
                  │ Prometheus + Grafana │
                  │ (12+ custom metrics) │
                  └──────────────────────┘
```

---

## Tech Stack

**Core Pipeline:** Python 3.10+, FastAPI, LangChain, ChromaDB, BM25 (rank-bm25)

**Re-ranking:** BGE cross-encoder (`BAAI/bge-reranker-large`)

**Caching:** Redis with vector similarity lookup (cosine threshold: 0.95)

**LLMs:** OpenAI GPT-4o-mini (simple queries), Anthropic Claude Sonnet (complex reasoning)

**Evaluation:** RAGAS (faithfulness, relevancy, context precision, recall), DeepEval

**Monitoring:** Prometheus, Grafana (8 dashboard panels), OpenTelemetry

**CI/CD:** GitHub Actions — evaluation runs on every PR, merges blocked below quality thresholds

**Infrastructure:** Docker Compose (FastAPI + ChromaDB + Redis + Prometheus + Grafana)

**Data:** NIH MedlinePlus health topics, PubMed abstracts

---

## Quick Start

```bash
# Clone
git clone https://github.com/Killol392/Production-RAG-System.git
cd Production-RAG-System

# Configure
cp .env.example .env
# Add OPENAI_API_KEY and ANTHROPIC_API_KEY to .env

# Run
docker-compose up --build
```

| Service | URL |
|---------|-----|
| RAG API | http://localhost:8000 |
| API Docs (Swagger) | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

### Example Query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the common side effects of metformin?"}'
```

---

## Project Structure

```
Production-RAG-System/
├── app/
│   ├── main.py                 # FastAPI application
│   ├── rag_pipeline.py         # Core RAG orchestration
│   ├── retrieval.py            # Hybrid retrieval (ChromaDB + BM25)
│   ├── reranking.py            # BGE cross-encoder re-ranking
│   ├── cache.py                # Redis semantic caching
│   ├── router.py               # Model routing logic
│   ├── metrics.py              # Prometheus instrumentation
│   └── config.py               # Configuration
├── evaluation/
│   ├── evaluate_rag.py         # RAGAS evaluation pipeline
│   ├── check_thresholds.py     # CI/CD quality gates
│   └── test_set_curation.py    # Golden test set generation
├── data/
│   ├── documents/              # NIH MedlinePlus corpus
│   └── golden_test_set.json    # 200+ verified test cases
├── grafana/
│   └── dashboards/
│       └── rag-dashboard.json
├── tests/
├── .github/
│   └── workflows/
│       └── rag-evaluation.yml
├── docker-compose.yml
├── Dockerfile
├── prometheus.yml
└── ARCHITECTURE.md
```

---

## Design Decisions

**Why hybrid retrieval?** Dense vector search captures semantic similarity ("heart problems" → "cardiovascular disease") but misses exact medical terminology. BM25 catches specific drug names, dosages, and clinical terms. Combining both via Reciprocal Rank Fusion consistently outperforms either approach alone.

**Why cross-encoder re-ranking?** Initial retrieval casts a wide net. The BGE cross-encoder scores query-document pairs bidirectionally — more expensive per document but significantly more accurate for the final top-k selection.

**Why semantic caching?** Medical questions cluster around common topics. "What are diabetes symptoms?" and "symptoms of diabetes" are semantically identical. Caching the first response and serving it for the second saves an LLM call entirely.

**Why model routing?** Not every question needs the most expensive model. "What is ibuprofen?" is a simple lookup. "Compare ACE inhibitors vs ARBs for patients with diabetic nephropathy" requires complex multi-document reasoning. Routing based on query complexity cuts cost without sacrificing quality where it matters.

**Why RAGAS in CI/CD?** Manual testing doesn't scale. Automated evaluation on every PR catches quality regressions before they reach main. Blocking merges below faithfulness thresholds enforces a quality floor across the entire development lifecycle.

---

## Monitoring

Grafana dashboard tracks 8 panels across cost, performance, and quality:

| Panel | Metric |
|-------|--------|
| Cost Burn Rate | Real-time $/sec |
| Cache Hit Rate | % queries served from cache |
| Model Routing | GPT-4o-mini vs Claude distribution |
| Query Latency | p50 / p95 / p99 |
| Projected Monthly Cost | Extrapolated from current usage |
| Cost Breakdown | Embedding vs LLM inference |
| Query Throughput | Queries/min |
| Quality Scores | Faithfulness + relevancy over time |

---

## Evaluation Framework

**Golden Test Set:** 200+ curated question-answer pairs across healthcare topics, verified against NIH sources.

**Distribution:** 60% factual retrieval · 25% multi-hop reasoning · 15% adversarial edge cases

**RAGAS Metrics:**
- **Faithfulness** — Is the answer grounded in retrieved context?
- **Answer Relevancy** — Does the response address the question asked?
- **Context Precision** — Were the right documents retrieved?
- **Context Recall** — Were all necessary documents retrieved?

**CI/CD Integration:** GitHub Actions runs the full evaluation suite on every PR. Merges are blocked if faithfulness falls below the configured threshold.

---

## Environment Variables

```env
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
REDIS_URL=redis://redis:6379
CHROMA_PERSIST_DIR=./chroma_db
CACHE_SIMILARITY_THRESHOLD=0.95
CACHE_TTL=3600
```

---

## Author

**Vidhi Babariya** — MS Computer Science, Stevens Institute of Technology

[LinkedIn](https://www.linkedin.com/in/vidhi-babariya/) · [GitHub](https://github.com/Vid-02) · [Portfolio](https://vidhibabariya.vercel.app)

---

## License

MIT
