# AI Transaction Anomaly Detection System

An analyst workbench for synthetic payment snapshots. It ranks unusual activity, shows the evidence behind an alert and records an analyst's disposition. The demo measures the extra review work introduced by adding policy rules to an Isolation Forest. It never moves money or makes account decisions.

**Demo in two minutes.** Click **Score** in the sidebar with the sample values. Inspect the forest contribution, individual rule points and explanation. Record a dismissal. The original alert stays in the total while the pending count falls. Try an amount of 75, median of 80, one prior transaction, zero failed logins and both toggles off.

## Architecture

```mermaid
flowchart TD
    S[Seeded simulator] --> T[Earlier training window]
    S --> C[Calibration window]
    S --> E[Held-out test window]
    T --> F[Isolation Forest]
    F --> P[Anomaly percentile]
    C --> P
    UI[Streamlit monitor] --> API[FastAPI input validation]
    API --> X[Context features]
    X --> P
    X --> R[Rule points]
    P --> D[Risk score and review decision]
    R --> D
    D --> L[Validated summary or local template]
    L --> DB[(SQL store)]
    DB --> UI
    E --> B[Offline comparison]
    D --> B
```

| Component | Responsibility |
| --- | --- |
| [Simulator](risk/data.py) | NumPy and Pandas generation, fixed seed and calendar windows |
| [Detector](risk/model.py) | Feature engineering, scikit-learn Isolation Forest, percentile mapping and review rules |
| [Evaluation](risk/evaluate.py) | Chronological holdout, baseline comparison and row-level predictions |
| [Explanation](risk/explain.py) and [HTTP adapter](risk/llm.py) | Optional chat-completions provider with a strict evidence check |
| [FastAPI service](risk/api.py) and [storage](risk/store.py) | Validation, duplicate prevention, human review, PostgreSQL or local SQLite |
| [Dashboard](dashboard.py) | Streamlit event entry, queue filters, risk distribution and review history |
| [Design notes](docs/design.md) | Build sequence, scope and acceptance criteria |

## Scoring mechanics

The [synthetic CSV](data/transactions.csv) contains 10,500 events generated with seed 2907. Each row is an independent snapshot. The 30-day median, prior-hour count and failed-login count represent information assumed to be available at scoring time. These values are simulated directly. No future account history is used.

1. Train 160 isolation trees with samples of 256 on the earliest 6,000 events, including some unusual cases. Features are log amount, log relative amount, log prior-hour count, failed logins, two boolean flags and an indicator for hours before 06:00 UTC. The event ID, label, scenario and split are excluded.
2. Compute the negative of `score_samples` so that larger values are more unusual. Compare each new score against 2,000 later calibration scores. The percentile is the fraction of those scores at or below the observed score, multiplied by 100.
3. Compute `forest_points = max(0, 10 × (percentile − 90))`. Add applicable points below and cap the total at 100. A score of at least 75 enters review. With rules disabled, the equivalent threshold is the 97.5th percentile. Scores indicate priority, not a calibrated probability of wrongdoing.

| Rule | Condition | Points |
| --- | --- | ---: |
| Amount spike | At least 8 times the median and at least 200 units | 18 |
| High velocity | At least 8 earlier transactions in an hour | 18 |
| Login failures | At least 3 failed logins | 20 |
| New device abroad | Both new device and cross-border flags set | 12 |

4. Optional language generation receives only approved introductions, evidence sentences and triggered rule weights. The response must contain one valid introduction and every evidence sentence exactly once. Any added claim, omitted evidence or provider failure selects the deterministic template. Neither path can change the score.

## Evaluation

The most recent 2,500 events contain 82 labeled synthetic anomalies (3.28%). Both configurations use the same model, calibration window and held-out events.

| Method | Precision | Recall | F1 | TP | FP | FN | TN | Alerts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest only | 83.64% | 56.10% | 0.6715 | 46 | 9 | 36 | 2,409 | 55 |
| Forest + rules | 70.27% | 63.41% | 0.6667 | 52 | 22 | 30 | 2,396 | 74 |

**The extra 19 reviews recovered six anomalies and added 13 false positives.** The forest alone produced the higher F1. An analyst team would need to weigh the cost of missed events against its available capacity. The hybrid caught 15/15 takeover scenarios, 23/31 spikes, 13/29 bursts and 1/7 subtle cases.

**Trace two decisions.** In `sim-09236`, percentile 97.3 gives 73 points. Ten prior transactions add 18, and four failed logins add 20. The total caps at 100 and catches a simulated burst. In `sim-08022`, 72.5 points plus 12 for a cross-border purchase on a new device yield 84.5. That routine event is a false positive.

[Exact metrics](reports/metrics.json) · [All held-out predictions](reports/predictions.csv)

## Run the demo

Use only synthetic inputs. The demo has no authentication. Keep it on your computer. Its two services can run alongside the companion portfolio project.

### Python 3.12

From the project root on macOS or Linux, create a virtual environment and start the API. Windows users can activate with `.venv\Scripts\activate` in a terminal.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m uvicorn risk.api:app --host 127.0.0.1 --port 8001
```

In a second terminal from the same directory, activate the environment and start the dashboard.

```bash
source .venv/bin/activate
python -m streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8502
```

Open the [dashboard](http://127.0.0.1:8502) and [interactive API documentation](http://127.0.0.1:8001/docs). The first startup trains the model from the included CSV. The default database is `monitor.db` in the working directory. To use an existing PostgreSQL instance, export `DATABASE_URL` with a PostgreSQL connection URL before starting the API. The database role needs permission to create the demo table and index. `API_URL` overrides the dashboard's backend address.

### Docker Compose with PostgreSQL

Install Docker with Compose v2. From a fresh checkout create a private `.env` file once. This command refuses to overwrite an existing file.

```bash
python3 -c 'import secrets; from pathlib import Path; p=Path(".env"); p.touch(mode=0o600,exist_ok=False); p.write_text(Path(".env.example").read_text().replace("POSTGRES_PASSWORD=", "POSTGRES_PASSWORD="+secrets.token_urlsafe(24)))'
docker compose up --build
```

Use the same links as above. The SQL port stays inside the Compose network. Run `docker compose down` to stop the stack. A named volume keeps records across restarts. Keep the original password for that volume. Run one copy of each service at a time to avoid host-port conflicts.

### Optional LLM

With all three settings empty, the application works offline after installation. To enable constrained generation, set `LLM_URL` to a full HTTPS chat-completions endpoint, `LLM_MODEL` to a model on that endpoint, and `LLM_API_KEY` to its private API key if required. Use the Compose `.env` file or export variables directly for Python. The Python server does not read `.env` automatically. Restart the API after changes. External providers may retain inputs and incur charges.

The HTTP client sends system and user messages, requests a single JSON object with a `text` field and limits output to 180 tokens. The transport uses a six-second timeout per HTTP operation. Invalid JSON, missing fields, timeouts, unexpected status codes and unsupported claims are tested with a simulated provider. A paid endpoint was not used for the reported results.

## API

| Method and path | Behavior |
| --- | --- |
| `GET /health` | Readiness, threshold and explanation mode |
| `POST /transactions` | Validate and score one snapshot. Return 201 with percentile, points, rules, decision, explanation, source and review state |
| `GET /transactions` | Newest first. Optional `status`, `limit` (1–500) and `offset` |
| `GET /transactions/{id}` | Retrieve original inputs and any recorded disposition |
| `POST /transactions/{id}/review` | Accept `confirmed` or `dismissed` only while pending. Preserve original suspicion and score |
| `GET /analytics` | Counts by state, all original alerts and alert rate across stored transactions |

Provide a unique ID (1–64 alphanumeric characters, hyphens or underscores, starting with an alphanumeric character), ISO time with an offset (years 2000–2100), amount and median between 0.01 and 1 billion units, integer prior-hour count (0–10,000), integer failed logins (0–1,000) and two booleans. The server rejects extra fields. Initial states are `clear` or `pending`. Invalid data returns 422, unknown IDs 404 and duplicate submissions or invalid transitions 409.

```bash
curl -s http://127.0.0.1:8001/transactions -H 'Content-Type: application/json' \
  -d '{"id":"sim-09236","timestamp":"2025-07-04T18:49:52Z","amount":71.44,"median_30d":118,"prior_hour":10,"failed_logins":4,"new_device":false,"cross_border":false}'
curl -s 'http://127.0.0.1:8001/transactions?status=pending'
curl -s http://127.0.0.1:8001/transactions/sim-09236/review -H 'Content-Type: application/json' \
  -d '{"decision":"confirmed"}'
curl -s http://127.0.0.1:8001/analytics
```

## Reproduce and test

```bash
python -m risk.data
python -m risk.evaluate
python -m pytest -q
ruff check .
ruff format --check .
```

The first two commands rewrite the generated dataset and reports. Set `TEST_DATABASE_URL` to a disposable PostgreSQL URL before pytest to run the database variants. Tests create and remove a unique schema per case. Without that setting, only the PostgreSQL variants skip. The suite exercises the live workflow, malformed requests, concurrent writes, provider failures, Streamlit interactions against a local Uvicorn server and metric reproduction.

Local verification used Python 3.12, SQLite and PostgreSQL 16.2. **30 tests passed** with both backends enabled. Both the API and Streamlit health checks returned HTTP 200. Compose configuration was validated locally. Container startup is covered by the CI job and was not run locally. The [Actions workflow](.github/workflows/test.yml) triggers on pushes, pull requests and manual dispatch. It checks formatting, runs the tests, detects changes to regenerated outputs, then builds and probes the Compose stack.

## Interview questions and next steps

**Why Isolation Forest?** Random feature splits isolate rare combinations in fewer steps on average. It can train without labels. Synthetic labels are reserved for reporting how often unusual activity matches a simulated scenario.

**Why evaluate with precision, recall and F1?** Flagging nothing would be 96.72% accurate here while recovering zero anomalies. Precision is the fraction of alerts that match labels. Recall is the fraction of labeled events caught. F1 is their harmonic mean. Choosing a threshold also requires a realistic cost model.

**Why can rules reduce F1?** Review points can push ordinary behavior above the cutoff. The forest already uses correlated evidence. Adding fixed weights can count the same signal again. Compare approaches at equal review budgets in a separate validation window.

**What would change before real use?** Replace generated history with time-correct rolling aggregates. Handle delayed events, account-level variation, drift and inconsistent labels. Use authenticated analyst roles, traceable review edits, model versioning, a separate untouched evaluation period and monitoring of review capacity. The small synthetic benchmark cannot establish real fraud detection performance.
