# Scaling Multi-Model Systems — Week 12

Session materials for the 1-hour Week 12 class on scaling multi-model ML systems in production.
Content is aligned to the course video outline covering routing/ensembles, sharding/caching,
multi-tenancy, and vector DB/RAG.

## Contents

| File | Description |
|---|---|
| `scaling_multi_model_systems.pptx` | 40-slide deck covering all four topic areas in depth |
| `Week12_Scaling_Multi_Model_Systems_Lab.ipynb` | Main hands-on lab notebook, fully executed with outputs |
| `Week12_MLflow_Model_Registry_Demo.ipynb` | Standalone MLflow model registry demo, fully executed with outputs |

## Deck Outline

1. **Title & Agenda** (slides 1–2)
2. **Patterns for Multi-Model Systems** (slides 3–11) — single vs. multi-model, why multi-model systems happen (localization, versioning, specialization, scale), routing architectures, rule-based routing segments/pros/cons, fallback models, ensemble patterns (voting/stacking/cascade), trade-offs connected back to Week 8's accuracy-latency-cost-UX framework, practical tips
3. **Sharding & Caching for Scalable Inference** (slides 12–22) — why a single instance can't scale, replication vs. sharding, hash-based and segment-based sharding, a brief aside on model-parameter sharding, caching layers, cache keys and embedding caching, cache expiration/invalidation, cold-start problem and mitigation, putting it all together
4. **Multi-Tenant Systems & the Noisy Neighbor Problem** (slides 23–29) — what a tenant is, the noisy neighbor problem, layered isolation strategies, namespace/cluster isolation, resource quotas and fairness scheduling, data/logging isolation
5. **Vector Databases & Retrieval-Augmented Systems** (slides 30–37) — embeddings and similarity search, vector DB architecture, ANN speed-vs-exactness trade-off, the embedding pipeline, RAG as multi-model by design, RAG-at-scale pitfalls, example use cases
6. **Lab Intro, Key Takeaways, Q&A** (slides 38–40)

Design: dark navy/teal palette, Cambria headings, Calibri body — consistent with the course's standard visual style.

**Note on session length:** this deck is comprehensive by design and will very likely run past 60
minutes if presented in full. Options: trim the "aside" and "example use case" slides for time, or
treat this as reference material and pace the live session more loosely around it.

## Lab Notebook Overview — `Week12_Scaling_Multi_Model_Systems_Lab.ipynb`

Built on the real **Breast Cancer Wisconsin** dataset (scikit-learn), with three trained models
packaged as `joblib` pipelines. No synthetic or placeholder data — every measurement is a real,
reproducible number from code that runs top to bottom.

1. **Setup** — load data, imports
2. **Train three models** — Logistic Regression, Random Forest, SVM (saved via `joblib`)
3. **Ensemble routing** — interactive cascade router with a fallback path, confidence-threshold slider, and strategy dropdown
4. **Caching** — real in-memory cache keyed on input + model version, with measured hit vs. miss latency and a bar chart
5. **Cold-start simulation** — simulated weight-load delay, cold vs. warm request timing
6. **Traffic sharding** — hash-based vs. segment-based (region) request partitioning, with a load-balance comparison chart; includes a brief aside simulating model-parameter sharding for contrast
7. **Multi-tenant fairness** — FCFS vs. quota-based scheduling across three simulated tenants, with a comparison chart
8. **Vector search / RAG mini-demo** — offline TF-IDF + SVD embeddings, indexed with FAISS, interactive query box
9. **Wrap-up summary table**

### Running the notebook

```bash
pip install scikit-learn joblib ipywidgets faiss-cpu numpy pandas matplotlib
jupyter notebook Week12_Scaling_Multi_Model_Systems_Lab.ipynb
```

Run all cells top to bottom. The interactive widgets (routing strategy dropdown, confidence slider,
RAG query box) require a live Jupyter kernel — they won't respond in a static HTML export.

### Notes for facilitation

- Timings (cache speedup, cold-start penalty, sharding speedup) are measured live and will vary by
  machine — expect students' numbers to differ from the ones in this executed copy.
- The fairness simulation is a good discussion point: under quota scheduling, `tenant_A`'s own
  average wait rises slightly while `tenant_B`/`tenant_C` improve. That's the fairness trade-off
  itself, not a bug — worth calling out explicitly.
- The sharding section's *primary* content is traffic/data sharding (hash-based and segment-based)
  — this matches the deck's definition. Model-parameter sharding is included only as a labeled
  aside, since it's a different (if related) concept.

## MLflow Demo Overview — `Week12_MLflow_Model_Registry_Demo.ipynb`

A short, standalone notebook (kept separate so it doesn't require the main lab's dependencies or
disrupt the main lab if MLflow isn't set up). Covers:

1. Logging each of the three models as MLflow runs (params, metrics, artifact)
2. Registering each run's model in the Model Registry
3. Promoting a model version with a `champion` alias (the current recommended approach — MLflow
   deprecated fixed stage names in favor of aliases)
4. Loading a model by alias for inference, without hardcoding a version number
5. Inspecting the registry's registered models, versions, and aliases
6. A simulated retrain → register → compare → promote lifecycle (champion vs. challenger)

Uses a local SQLite-backed tracking store (`sqlite:///mlflow.db`) — no external tracking server
needed. Note: MLflow 3.x deprecated the plain file-based tracking store in favor of a database
backend, so this notebook uses SQLite rather than the older `file:./mlruns` approach.

### Running the notebook

```bash
pip install mlflow scikit-learn
jupyter notebook Week12_MLflow_Model_Registry_Demo.ipynb
```

Running it creates `mlflow.db` and an `mlartifacts/` directory alongside the notebook. To inspect
the registry visually, run `mlflow ui --backend-store-uri sqlite:///mlflow.db` from that directory
and open the printed local URL.
