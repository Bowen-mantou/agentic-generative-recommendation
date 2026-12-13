# Agentic Generative Recommendation

[![CI](https://github.com/Bowen-mantou/agentic-generative-recommendation/actions/workflows/ci.yml/badge.svg)](https://github.com/Bowen-mantou/agentic-generative-recommendation/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

An experimental, auditable **agentic generative recommender** for shopping requests.
The [verified end-to-end prototype](docs/E2E_INTEGRATION_REPORT.md) uses **E5/FAISS as its only retrieval path**:

```
User request (+ Mem0 memory)
      │
      ▼
Planner / Replanner (DeepSeek) ──► RecommendationPlan
      │
      └──► E5 + FAISS: multi-query semantic retrieval
                 │
                 ▼
        Candidate Fusion (RRF across E5 queries)
                 │
                 ▼
   Python hard-constraint evaluator (pass / fail / unknown)
                 │
                 ▼
        Qwen3-Reranker-0.6B (frozen, CPU baseline)
                 │
                 ▼
     Per-product Judgment (DeepSeek, structured)
                 │
                 ▼
   Adaptive Controller (LangGraph + Python): REPLAN / STOP / CLARIFY
                 │
                 ▼
   Grounded Generator (DeepSeek)  ──►  Feedback
                                          ├──► Mem0 (semantic memory)
                                          └──► SQLite (InteractionEvent)
```

This is a **research prototype**, not a production service. Offline evaluation uses
Amazon Reviews 2023 review/rating proxy events; results are **not** purchase or conversion
metrics. The planned second retrieval path, TIGER, was tested separately: the team trained
an RQ-VAE and an autoregressive next-item model in a pilot. TIGER did not beat the popularity
baseline at the D11 gate, and combining it with E5 did not improve on E5 alone. The pilot
is **No-Go** and was not added to the verified end-to-end path.

> **2026-12-13 data-loss notice:** the S4000 server and NFS data are gone; results are historical
> and not currently reproducible. See [the incident/recovery plan](docs/INCIDENT_2026-12-13_DATA_LOSS.md).
>
> **Live status snapshot:** [docs/STATUS.md](docs/STATUS.md).
> **Team discussion briefing:** [docs/BRIEFING.md](docs/BRIEFING.md) (2026-11-25 00:23 Asia/Shanghai).

## Current status (2026-11-24)

| Area | Status | Notes |
|---|---|---|
| Phase 0 — project skeleton, config, logging, trace | ✅ done | Pydantic contracts, observability |
| Phase 1 — catalog + E5 + FAISS | ✅ done | 112,590 All_Beauty products, 768-dim E5, CPU index, manifests |
| Phase 2 — fusion, constraints, candidate pool | ✅ done | E5 multi-query RRF and three-state constraint evaluator verified in E2E; cross-path RRF is part of the dual-retrieval design |
| Phase 3 — Qwen3-Reranker-0.6B | ✅ done | Transformers-native CPU baseline, frozen |
| Phase 4 — TIGER | ⛔ **No-Go** | Real RQ-VAE + autoregressive generator trained; Recall@10 0.15%/0.25%/0.07% (A1/B1/B2) vs popularity 0.34–0.82% and E5-profile 2.9–4.4%. No full training. [Report](docs/phase4/D1_B1_B2_GATE_REPORT.md) |
| Phase 5 — Planner / Judgment / Controller | ✅ real E2E | DeepSeek Planner/Judgment + LangGraph controller executed end-to-end; STOP/REPLAN traces |
| Phase 6 — Generator / Memory | ✅ implemented | DeepSeek Generator and Mem0 Adapter; real add/read/isolation validated in E2E |
| Phase 7 — evaluation | ✅ v1.0 frozen / 🟡 P1 | 2,224 final samples; P1 reordered the same top 10, so Recall@10 could not change. NDCG@10 +0.0006 (95% CI crosses zero); MRR comparison invalid pending rerun; CPU reranking 1,306 ms/sample. [P1 report](docs/phase7/P1_RERANKER_REPORT.md) |

Test snapshot: **311 passed / 15 skipped** locally; the real E2E integration test passes on the
CPU server (35.9 s). Unit tests run without GPUs, model weights, API keys or datasets.

## Quick start

End-to-end (real E5 + Qwen3-Reranker + DeepSeek; see [runbook](docs/E2E_RUNBOOK.md)):

```bash
agr recommend --query "fragrance-free moisturizer for sensitive skin" \
  --user-id demo_user --catalog artifacts/catalog/all_beauty_v2 \
  --bundle artifacts/faiss/e5-base-v2_all_beauty_v2
agr feedback --user-id demo_user --product-id <product_id> --feedback positive
```

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"

pytest tests/unit -q               # no external services required
ruff check src tests
mypy
agr config validate
```

Optional retrieval stack (E5 + FAISS; installs torch/transformers):

```bash
python -m pip install -e ".[retrieval]"
```

Copy [`.env.example`](.env.example) to `.env` for `DEEPSEEK_API_KEY` and the HF mirror.
`.env` is gitignored; never commit keys.

### Amazon Reviews 2023 data

The raw dataset is **not** included (it is large and subject to its own terms). Download it
from the official Amazon Reviews 2023 distribution, then build the catalog and index:

```bash
agr catalog download --category All_Beauty
agr catalog build --meta data/raw/meta_All_Beauty.jsonl --category All_Beauty
agr index build --catalog artifacts/catalog/all_beauty_v2
agr search --bundle artifacts/faiss/e5-base-v2_all_beauty_v2 \
  --query "lightweight daily moisturizer" --query "fragrance-free face cream" --top-k 5
```

See [docs/audit/phase1-report.md](docs/audit/phase1-report.md) for exact sizes, checksums and
reproduction commands. Original data, model weights, indexes and caches are excluded from Git.

## Repository layout

```text
src/recommender/
  schemas/        Pydantic contracts (source of truth)
  catalog/        Amazon metadata, ProductRecord, text templates
  retrieval/e5/   E5 encoder, FAISS index, multi-query RRF
  retrieval/tiger/RQ-VAE, Semantic IDs, time-split sequences, AR generator
  fusion/         two-stage RRF and candidate pool
  constraints/    single Python hard-constraint evaluator
  reranking/      Qwen3-Reranker-0.6B (Transformers native)
  api/ planner/ judgment/ controller/  Phase 5
  e2e/                                 agr recommend / feedback service
  generation/ memory/                  DeepSeek Generator + Mem0 adapter
  evaluation/     temporal samples, profiles, query generator/auditor, validation, pilot
  interaction_history/ SQLite event store and review→event ETL
  observability/  JSON logs, request/trace context, JSONL trace
configs/          validated YAML (local overrides gitignored)
docs/             design docs, audit reports, decisions, risk register
scripts/          data/index/deployment/evaluation helpers
tests/unit/       fast tests, no external services
tests/integration/ model/index/service tests (opt-in; skipped by default)
```

## Documentation

- Design baseline and engineering rules: [AGENTS.md](AGENTS.md), [STARTUP_PROMPT.md](STARTUP_PROMPT.md)
- Phase reports: [Phase 1](docs/audit/phase1-report.md), [Phase 2](docs/audit/phase2-report.md), [Phase 3](docs/audit/phase3-report.md)
- TIGER: [implementation plan](docs/phase4/TIGER_IMPLEMENTATION_PLAN.md), [pilot](docs/phase4/TIGER_PILOT_REPORT.md), [D11 gate report](docs/phase4/D1_B1_B2_GATE_REPORT.md)
- Phase 5: [Planner / Judgment / Controller](docs/phase5/PLANNER_JUDGMENT_CONTROLLER.md)
- E2E: [integration report](docs/E2E_INTEGRATION_REPORT.md), [runbook](docs/E2E_RUNBOOK.md), [acceptance checklist](docs/ACCEPTANCE_CHECKLIST.md), [frozen baseline](docs/BASELINE_V1.md), [next roadmap](docs/NEXT_PHASE_ROADMAP.md)
- Phase 6: [Generator + Mem0 adapter](docs/phase6/GENERATOR_MEMORY.md), [Qdrant + multilingual E5 deployment](docs/phase6/D9_MEMORY_DEPLOYMENT.md)
- Phase 7: [P1 reranker report](docs/phase7/P1_RERANKER_REPORT.md), [dataset protocol](docs/phase7/EVALUATION_DATASET_CONSTRUCTION_PROTOCOL_V1.0.md), [pilot report](docs/phase7/PILOT_REPORT_V0.1.md)
- Decisions and risk register: [docs/decisions/FINAL_DECISIONS_AND_RISK_REGISTER.md](docs/decisions/FINAL_DECISIONS_AND_RISK_REGISTER.md)

## What is real vs. not yet verified

**Real and reproducible**

- E5/FAISS index built from 112,590 real All_Beauty products; real retrieval latency and manifests.
- Qwen3-Reranker-0.6B loaded through Transformers on CPU, verified yes/no scoring.
- DeepSeek Planner and per-product Judgment smoke tests with real API calls (JSON mode).
- TIGER RQ-VAE and generator trained on real event sequences; evaluation includes popularity and
  E5-profile baselines and paired bootstrap confidence intervals.

- The E5/FAISS single-retrieval path was verified end to end, including Qwen3 scoring in the integration test and real STOP/REPLAN traces.

**Not yet verified / intentionally incomplete**

- The dual-path TIGER + E5 retrieval design did not pass end-to-end acceptance.
- Controller thresholds remain uncalibrated (`calibrated: false`); P1 reranker was run on all 2,224 samples with a top-10 candidate budget (no significant gain), while a top-100/GPU run is still pending.
- Mem0 `infer=True`, BM25 and multi-process concurrency are not verified.
- TIGER is No-Go on the tested pilots and is not part of the verified retrieval path.

## Limitations

- Amazon All_Beauty metadata is sparse for price/description; hard constraints frequently return
  `unknown` and are never treated as satisfied.
- TIGER pilot used 8,201 users with ≥3 events (All_Beauty only); results do not generalize to
  larger catalogs without re-running the gate.
- CPU-only baseline; GPU/MUSA acceleration is not part of this release.
- LLM outputs are schema-validated, but structural validity is not the same as semantic correctness.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Please do not include datasets, weights, indexes, API keys
or private infrastructure details in issues or pull requests.

## License

[MIT](LICENSE) © 2026 Agentic Generative Recommendation contributors.

## Acknowledgements

Amazon Reviews 2023 (data), `intfloat/e5-base-v2`, Qwen3-Reranker-0.6B, DeepSeek API,
Mem0, Qdrant, LangGraph, FAISS. The TIGER implementation was informed by the public TIGER and
RQ-VAE literature; the Cornac audit is documented in [docs/phase4/TIGER_IMPLEMENTATION_PLAN.md](docs/phase4/TIGER_IMPLEMENTATION_PLAN.md).
