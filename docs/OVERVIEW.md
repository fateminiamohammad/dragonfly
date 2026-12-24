# Dragonfly at a glance

This page draws the whole project:
- the services and how they connect;
- what they share through Redis;
- the path of an API key;
- where the models come from;
- how a commit reaches production.

For the algorithm itself (one pass, tiers, cascade, calibration), see [ALGORITHM.md](ALGORITHM.md). In the UI, every
page of `docs/` is under **Docs**, diagrams included.

## 1. The services

```mermaid
flowchart TB
    SDK["SDKs · curl<br/>TypeSafe and Kev clients"]
    WEB["browser"]
    subgraph EDGE["nginx edge :8080 (TLS in production)"]
        V1["/v1 · /health"]
        API["/api"]
        ROOT["/"]
    end
    SDK ==> V1
    WEB --> ROOT
    WEB --> API
    ROOT --> UI["ui<br/>React, static files"]
    API --> BE["backend :3000<br/>NestJS"]
    V1 ==> MS
    subgraph GPU["GPU services"]
        MS["model-service :8000<br/>tier S · tier M · swarm · flows"]
        PS["perception-service :8001<br/>speech · OCR · image tags"]
        TW["trainer-worker<br/>trains specialists"]
    end
    MS ==> PS
    MS --> PL["gRPC plugins<br/>e.g. plugin-policy :50051"]
    BE -- "playground · flows · batch" --> MS
    BE --> PG[("postgres 16<br/>users · api_keys")]
    BE <--> RD[("redis 7<br/>shared state")]
    MS <--> RD
    TW <--> RD
    MS --- RUNS[("./runs<br/>checkpoints · specialists")]
    TW --- RUNS
```

**Thick arrows are the hot path.** A `/v1` request crosses only nginx and model-service, plus perception-service when
the state holds images or audio. The backend is never on it.

| Service | Code | Job |
|---|---|---|
| nginx | `nginx/` | one origin: `/v1` → model-service, `/api` → backend, `/` → ui; `least_conn` across model-service replicas |
| model-service | `model-service/` | `/v1/systemone` and the rest of `/v1`: keys, media, plugins, cache, models |
| perception-service | `perception-service/` | images and audio → text; internal, reached through model-service |
| trainer-worker | `model-service/` (`dragonfly-worker`) | trains the specialists people upload in the UI |
| backend | `backend/` | accounts, API keys, usage, and proxies for the playground, flows, batch, review and specialists |
| ui | `ui/` | Playground, Media, Specialists, Flows, Batch, Review, API keys, Usage, Model & plugins, Docs |
| postgres | | users and API keys (digests only) |
| redis | | everything the services share (section 3) |

Optional compose profiles:
- `plugins`: the example gRPC plugin;
- `train`, `train-m`: the trainers;
- `llm`, `kev`, `laya`, `bench`: benchmark opponents;
- `monitoring` (production only): Prometheus and Grafana.

## 2. One request, file by file

[ALGORITHM.md](ALGORITHM.md#2-what-happens-to-one-request) shows the steps. Here is the file in
`model-service/src/dragonfly/` that does each one:

```mermaid
flowchart LR
    subgraph BEFORE["1 · before the model"]
        direction TB
        AUTH["auth.py<br/>key check: in-process cache → Redis"] --> MEDIA["media.py<br/>images · audio → perception-service"]
        MEDIA --> PRE["plugins/host.py<br/>on_request"]
        PRE --> TWO["twostage.py<br/>more than 255 options: prune"]
        TWO --> REC["schema.py<br/>every question → a list of options"]
    end
    subgraph MODEL["2 · the model (skipped when cache.py has the answer)"]
        direction TB
        BATCH["batching.py<br/>one model thread, dynamic batches"] --> SWARM["swarm.py<br/>general model or a specialist"]
        SWARM --> CASC["engine.py: Cascade<br/>tier S first, tier M only if unsure"]
        CASC --> TIERS["models/encoder.py · decoder.py<br/>tier S · tier M"]
        TIERS --> GR["models/graphs.py<br/>CUDA graph replay"]
    end
    subgraph AFTER["3 · after the model"]
        direction TB
        RISK["risk.py<br/>max_error → decided · set"] --> POST["plugins/host.py<br/>on_decision · on_low_confidence"]
        POST --> USE["auth.py<br/>usage counters, after the response"]
    end
    BEFORE --> MODEL --> AFTER
```

The HTTP routes live in `api/app.py`, and the settings come from the environment in `api/serve.py`. A repeated
request skips column 2: `cache.py` keys the answer by everything the model would see.

## 3. What the services share through Redis

The services never call each other for state; they meet in Redis. Writers are on the left, readers on the right:

```mermaid
flowchart LR
    BE1["backend"]
    MS1["model-service<br/>every replica"]
    HR1["human-review plugin<br/>inside model-service"]
    TW1["trainer-worker"]
    K[("dragonfly:keys<br/>digests of active keys")]
    F[("dragonfly:flows<br/>saved flows")]
    J[("dragonfly:train-jobs<br/>job queue")]
    U[("dragonfly:usage:{digest}:{day}<br/>requests · questions · tokens")]
    RP[("dragonfly:review:pending<br/>unsure answers")]
    JS[("dragonfly:train-job:{id}<br/>progress")]
    SP[["dragonfly:specialists<br/>pub/sub channel"]]
    MS2["model-service"]
    TW2["trainer-worker"]
    BE2["backend"]
    BE1 -- "SADD · SREM" --> K -- "SISMEMBER" --> MS2
    BE1 -- "HSET" --> F -- "HGET" --> MS2
    BE1 -- "LPUSH" --> J -- "BRPOP" --> TW2
    MS1 -- "HINCRBY" --> U -- "HGETALL" --> BE2
    HR1 -- "LPUSH" --> RP -- "LRANGE" --> BE2
    TW1 -- "HSET" --> JS -- "HGETALL" --> BE2
    TW1 -- "PUBLISH" --> SP -- "reload" --> MS2
```

**Also in Redis, when enabled:**
- With `DRAGONFLY_CACHE=redis`, the answer cache (`dragonfly:answer:*`) is shared by every replica. By default it
  lives in each process.
- Reviewed items move to `dragonfly:review:done`, and the backend exports them as training JSONL.

**Not in Redis:** batch jobs (`/v1/batch/jobs`) stay in the memory of the replica that runs them, which keeps the
last 20.

## 4. The life of an API key

```mermaid
sequenceDiagram
    actor P as person
    participant B as backend
    participant DB as postgres
    participant R as redis
    participant M as model-service
    participant C as client app
    P->>B: POST /api/keys (Keys page)
    B->>DB: insert api_keys row with the SHA-256 digest only
    B->>R: SADD dragonfly:keys {digest}
    B-->>P: the key, shown once
    C->>M: POST /v1/systemone with Authorization: Bearer {key}
    M->>R: SISMEMBER dragonfly:keys (then cached in-process for 30 s)
    M-->>C: answers and probabilities
    M-)R: HINCRBY dragonfly:usage:{digest}:{day} (after the response)
    P->>B: GET /api/usage (Usage page)
    B->>R: HGETALL per key and day
    B-->>P: requests · questions · tokens
```

**What this means in practice:**
- Revoking a key removes its digest from the set; replicas stop accepting it within the 30-second cache.
- A static key in `DRAGONFLY_API_KEYS` works with no Redis at all. The backend's own `MODEL_SERVICE_API_KEY` must be
  one of them.

## 5. From data to a served model

```mermaid
flowchart LR
    subgraph DATA["1 · data (data/, gitignored)"]
        direction TB
        RAW["fetch_data.py · convert_public.py<br/>public sets, capped per source"] --> MIX["build_mix.py<br/>dedupe, screen out test documents"]
        REV["Review page<br/>labelled production data"] --> MIX
    end
    subgraph TRAIN["2 · train (Docker trainer service)"]
        direction TB
        TM["dragonfly-train --tier M<br/>Qwen3-4B + LoRA"] --> DIS["distill_targets.py<br/>soft targets from tier M"]
        DIS --> TS["dragonfly-train<br/>tier S, ModernBERT"]
        TS --> CAS["tune_cascade.py<br/>threshold on calibration data"]
        CAS --> RK["fit_risk.py<br/>risk table for max_error"]
    end
    subgraph SERVE["3 · serve (model-service settings, docker/.env)"]
        direction TB
        E2["DRAGONFLY_CHECKPOINT_M<br/>runs/dragonfly-m*"] ~~~ E1["DRAGONFLY_CHECKPOINT<br/>runs/dragonfly-s*"]
        E1 ~~~ E3["DRAGONFLY_CASCADE_THRESHOLD<br/>from tune_cascade.py"]
        E3 ~~~ E4["DRAGONFLY_RISK<br/>runs/risk-*.json"]
    end
    DATA --> TRAIN --> SERVE
```

**How it runs:**
- Every training step is one command of `scripts/train_recipe.sh`, run in the Docker `trainer` service.
- Training fits each checkpoint's temperature on the calibration split.
- A new checkpoint is adopted only when it measures better ([TRAINING.md](TRAINING.md)).

## 6. Training a specialist from the UI

```mermaid
sequenceDiagram
    actor P as person
    participant UI as ui (Specialists page)
    participant B as backend
    participant R as redis
    participant W as trainer-worker
    participant M as model-service
    P->>UI: upload labelled CSV or JSONL
    UI->>B: POST /api/specialists
    B->>B: validate, write runs/uploads/{id}.jsonl
    B->>R: LPUSH dragonfly:train-jobs
    R->>W: BRPOP dragonfly:train-jobs
    W->>W: split 70 / 10 / 20, warm-start from the general model, train, fit temperature, test
    W->>R: HSET dragonfly:train-job:{id} (progress, then metrics)
    UI->>B: poll the job (shown as a progress bar)
    W->>W: write runs/specialists/{name}
    W->>R: PUBLISH dragonfly:specialists
    R-->>M: every replica reloads
    P->>M: POST /v1/systemone with model {name} or auto
```

Details, limits and GPU sharing are in [SWARM.md](SWARM.md#train-your-own-ui--specialist-in-minutes).

## 7. From a commit to production

```mermaid
flowchart LR
    PUSH["git push to main"] --> CI["CI: model-service-ci ·<br/>perception-service-ci · web-ci<br/>tests · lint · build"]
    PUSH --> PUB["publish.yml<br/>one image per service"]
    PUB --> GHCR[("GHCR<br/>dragonfly-*:{sha} · :latest")]
    GHCR --> DEP["ops/deploy.sh {service} {image:sha}<br/>on the server<br/>(backend: pg_dump first)"]
    DEP --> OK{"healthy and<br/>smoke check passes?"}
    OK -- "yes" --> LIVE(["live"])
    OK -- "no" --> RB["roll back to<br/>the previous image"]
```

**On the server:**
- **TLS:** certbot issues and renews the certificates for nginx.
- **Monitoring:** Prometheus scrapes model-service `/metrics`, and Grafana shows it (the `monitoring` profile).
- **Traceability:** deploys accept only full commit-SHA tags, so every running image maps to a commit.

See [DEPLOYMENT.md](DEPLOYMENT.md).

## 8. The repository

The [optional local assistant](ARCHITECTURE.md#optional-local-assistant) includes
[Unified Chat](LOCAL_DEVELOPMENT.md#unified-chat) and separate tools for coding,
benchmarks and vision training. See the
[local demo](LOCAL_DEVELOPMENT.md#local-coding-model-demo) and
[vision dashboard](LOCAL_DEVELOPMENT.md#vision-training-dashboard) setup guides.

```mermaid
mindmap
  root((dragonfly))
    agent
      coding worker and clients
      Gemma adapter training and benchmarks
      vision training dashboard
    model-service
      api: FastAPI app and settings
      models: tier S, tier M, CUDA graphs
      engine · batching · cache · auth
      swarm · flows · risk · twostage
      plugins and essentials
      training: train · evaluate · calibrate
    perception-service
      audio: CTC speech
      ocr: PP-OCR
      tags: SigLIP-2
    backend
      auth · keys · usage
      flows · review · specialists · batch
      migrations
    ui
      Playground · Media · Specialists
      Flows · Batch · Review
      Keys · Usage · Model · Docs
    plugins
      example-python
      example-grpc
    sdk
      python
      typescript
    proto
    bench and scripts
    ops · nginx · docker
    docs
```

## 9. The database

Postgres holds only accounts and keys:

```mermaid
erDiagram
    users ||--o{ api_keys : owns
    users {
        uuid id PK
        varchar email UK
        varchar password_hash
        varchar role "admin or member"
        timestamptz created_at
    }
    api_keys {
        uuid id PK
        varchar name
        varchar prefix "first characters, for display"
        varchar digest UK "SHA-256 of the key"
        uuid user_id FK
        timestamptz created_at
        timestamptz revoked_at "null while active"
    }
```

Everything else lives in Redis (section 3) or on disk in `runs/`. Schema changes go through TypeORM migrations in
`backend/src/migrations/`.

## 10. Where to read next

| To learn | Read |
|---|---|
| how one pass answers every question | [ALGORITHM](ALGORITHM.md) |
| the services and the model design, in words | [ARCHITECTURE](ARCHITECTURE.md) |
| every endpoint, request and response | [API](API.md) |
| the tiers, metrics and results | [MODEL](MODEL.md) |
| how to train the models again | [TRAINING](TRAINING.md) |
| specialists, `model: "auto"` and flows | [SWARM](SWARM.md) |
| images and audio | [PERCEPTION](PERCEPTION.md) |
| writing a plugin | [PLUGINS](PLUGINS.md) |
| running it on your machine | [LOCAL_DEVELOPMENT](LOCAL_DEVELOPMENT.md) |
| running it in production | [DEPLOYMENT](DEPLOYMENT.md) |
