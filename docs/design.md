# Monitoring system design

## Contract

Validate a synthetic transaction snapshot and score it for analyst review. Return the anomaly percentile, policy flags, risk score and a grounded explanation. Deduplicate by event ID. An analyst can record a disposition without changing the original alert. Never authorize, block or reverse payments.

## Build order and boundaries

1. Simulate time-ordered training, calibration and evaluation windows with rare events and legitimate outliers. Preserve the label separately from the numeric feature matrix.
2. Engineer contextual features, fit an unsupervised Isolation Forest on the first window and estimate the score distribution on the second. Combine tail percentile and transparent rules at a fixed threshold. Keep the third window for evaluation.
3. Explain scores using a controlled vocabulary. An optional language model may express verified evidence. A timeout or new claim must fall back to the local explanation without changing the decision.
4. Add a FastAPI ingestion and review API, SQL storage for snapshots and decisions, and a Streamlit monitor. Exercise both storage engines and compare the two model configurations.

## Checks decided before evaluation

Report precision, recall, F1 and confusion counts for the forest baseline and the hybrid. Verify score bounds, deterministic feature order, timestamp handling, monotonic rule contributions, invalid input rejection, duplicate handling and explanation failures. Thresholds are illustrative. No real financial records, delivery guarantees or production performance claims are in scope.
