import os
from datetime import UTC, datetime
from uuid import uuid4

import httpx
import pandas as pd
import streamlit as st

BASE = os.getenv("API_URL", "http://127.0.0.1:8001").rstrip("/")


def request(path, body=None):
    try:
        response = httpx.request(
            "GET" if body is None else "POST",
            BASE + path,
            json=body,
            timeout=18,
            trust_env=False,
        )
        if response.is_error:
            st.error(response.json()["detail"])
            st.stop()
        return response.json()
    except (httpx.HTTPError, ValueError, KeyError):
        st.error("The API is unavailable. Start the backend and check API_URL.")
        st.stop()


def flash(message):
    st.session_state["notice"] = message
    st.rerun()


def session():
    health = request("/health")
    mode = health["generation"]
    st.sidebar.subheader("Demo environment")
    st.sidebar.info("Synthetic inputs only. No real accounts or payments.")
    st.sidebar.caption(f"Response mode · {mode.replace('_', ' ').upper()}")
    if mode == "llm":
        st.sidebar.warning("The API can send selected context to a language model.")
    st.sidebar.button("Refresh data")
    if "notice" in st.session_state:
        st.success(st.session_state.pop("notice"))
    return health


st.set_page_config(page_title="Transaction monitor", page_icon="◈", layout="wide")
st.title("Transaction monitor")
config = session()
st.caption(
    f"Flag at {config['threshold']} points or above. Scores indicate review priority. They are not probabilities."
)
with st.sidebar.form("score"):
    st.subheader("Score a transaction")
    amount = st.number_input("Amount", min_value=0.01, max_value=1e9, value=1800.0)
    median = st.number_input("30-day median", min_value=0.01, max_value=1e9, value=80.0)
    recent = st.number_input("Prior transactions in one hour", 0, 10000, 9)
    failures = st.number_input("Failed logins", 0, 1000, 3)
    new = st.checkbox("New device", True)
    cross = st.checkbox("Cross-border", True)
    if st.form_submit_button("Score", type="primary"):
        event = {
            "id": "demo-" + uuid4().hex[:12],
            "timestamp": datetime.now(UTC).isoformat(),
            "amount": amount,
            "median_30d": median,
            "prior_hour": recent,
            "failed_logins": failures,
            "new_device": new,
            "cross_border": cross,
        }
        item = request("/transactions", event)
        flash(item["id"] + " · " + item["explanation"])

stats = request("/analytics")
for col, key, label in zip(
    st.columns(4),
    ["total", "alerts", "pending", "alert_rate"],
    ["Transactions", "All alerts", "Awaiting review", "Alert rate"],
):
    col.metric(label, f"{stats[key]:.1%}" if key == "alert_rate" else stats[key])

choice = st.selectbox("Queue", ["All", "pending", "clear", "confirmed", "dismissed"])
page = st.number_input(
    "Page (100 transactions per page)",
    min_value=1,
    value=1,
    step=1,
    key="page_" + choice,
)
rows = request(
    f"/transactions?offset={(page - 1) * 100}"
    + ("&status=" + choice if choice != "All" else "")
)
if not rows:
    st.info(
        "No transactions on this page. Score a sample from the sidebar or select another queue."
    )
else:
    frame = pd.DataFrame(rows)
    st.caption("Current page · risk distribution and event details")
    bands = pd.cut(
        frame.risk_score,
        [-1, 24.99, 49.99, 74.99, 100],
        labels=["0–24", "25–49", "50–74", "75–100"],
    )
    st.bar_chart(bands.value_counts(sort=False).rename("Events"), color="#167D76", height=175)
    st.dataframe(
        frame[
            [
                "id",
                "timestamp",
                "amount",
                "percentile",
                "risk_score",
                "status",
                "source",
            ]
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "risk_score": st.column_config.ProgressColumn(
                "Risk", min_value=0, max_value=100, format="%.1f"
            )
        },
    )
    by_id = {r["id"]: r for r in rows}
    selected = by_id[st.selectbox("Inspect transaction", list(by_id))]
    st.subheader("Decision details")
    st.write(selected["explanation"])
    st.caption(
        f"Forest points · {selected['forest_points']:g}  |  Rule points before cap · {sum(selected['rules'].values())}"
    )
    if selected["rules"]:
        st.table(
            [
                {"Triggered rule": k.replace("_", " "), "Points": v}
                for k, v in selected["rules"].items()
            ]
        )
    with st.expander("Snapshot and audit trail"):
        st.json(selected)
    if selected["status"] == "pending":
        with st.form("review_" + selected["id"]):
            decision = st.radio(
                "Analyst disposition", ["dismissed", "confirmed"], horizontal=True
            )
            if st.form_submit_button("Record review", type="primary"):
                request(
                    "/transactions/" + selected["id"] + "/review",
                    {"decision": decision},
                )
                flash("Review recorded. Original score preserved.")
