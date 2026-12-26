"""Streamlit frontend for the Phase 1 WR acceleration predictor.

Calls the FastAPI backend only (API_URL, default http://127.0.0.1:8000).
No models are loaded in the frontend.

Run from the submission folder:
    streamlit run app/frontend/app.py
"""

from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[2]
API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")

CONVENTIONAL_FEATURES = [
    "combine_height",
    "combine_weight",
    "arm_length",
    "hand_size",
    "forty",
    "ten_yd_split",
    "vertical",
    "broad_jump",
    "three_cone",
    "short_shuttle",
]
TRACKING_FEATURES = ["peak_speed", "a_p95", "t_to_90pct_peak"]
ALL_FEATURES = CONVENTIONAL_FEATURES + TRACKING_FEATURES

API_TO_MODEL = {
    "height_inches": "combine_height",
    "weight_lb": "combine_weight",
    "arm_length_inches": "arm_length",
    "hand_size_inches": "hand_size",
    "forty_yard_dash_seconds": "forty",
    "ten_yard_split_seconds": "ten_yd_split",
    "vertical_inches": "vertical",
    "broad_jump_inches": "broad_jump",
    "three_cone_seconds": "three_cone",
    "short_shuttle_seconds": "short_shuttle",
}
TRACKING_API_TO_MODEL = {
    "peak_speed": "peak_speed",
    "a_p95": "a_p95",
    "t_to_90pct_peak": "t_to_90pct_peak",
}
FIELD_ORDER = list(API_TO_MODEL) + list(TRACKING_API_TO_MODEL)

FIELD_LABEL = {
    "height_inches": "Height (inches)",
    "weight_lb": "Weight (lb)",
    "arm_length_inches": "Arm length (inches)",
    "hand_size_inches": "Hand size (inches)",
    "forty_yard_dash_seconds": "Forty-yard dash (seconds)",
    "ten_yard_split_seconds": "Ten-yard split (seconds)",
    "vertical_inches": "Vertical jump (inches)",
    "broad_jump_inches": "Broad jump (inches)",
    "three_cone_seconds": "Three-cone drill (seconds)",
    "short_shuttle_seconds": "Short shuttle (seconds)",
    "peak_speed": "Tracking peak speed (yd/s)",
    "a_p95": "Tracking 95th pct acceleration (yd/s^2)",
    "t_to_90pct_peak": "Tracking time to 90% of peak (s)",
}
FIELD_GROUP = {
    "height_inches": "Body measurements",
    "weight_lb": "Body measurements",
    "arm_length_inches": "Body measurements",
    "hand_size_inches": "Body measurements",
    "forty_yard_dash_seconds": "Athletic tests",
    "ten_yard_split_seconds": "Athletic tests",
    "vertical_inches": "Athletic tests",
    "broad_jump_inches": "Athletic tests",
    "three_cone_seconds": "Athletic tests",
    "short_shuttle_seconds": "Athletic tests",
    "peak_speed": "Tracking (forty-yard dash)",
    "a_p95": "Tracking (forty-yard dash)",
    "t_to_90pct_peak": "Tracking (forty-yard dash)",
}
MODEL_LABEL = {
    "ridge_conventional": "Conventional combine model",
    "ridge_tracking": "Tracking model (combine + forty)",
}

REQUIRED_FIELDS = ["height_inches", "weight_lb"]
OPTIONAL_FIELDS = [f for f in FIELD_ORDER if f not in REQUIRED_FIELDS]

# Time-based measurements: lower is better.
LOWER_IS_BETTER = {
    "forty_yard_dash_seconds",
    "ten_yard_split_seconds",
    "three_cone_seconds",
    "short_shuttle_seconds",
    "t_to_90pct_peak",
}

CUSTOM_CSS = """
<style>
.result-card {
    border: 1px solid #d0d5dd;
    border-radius: 8px;
    padding: 16px;
    background: #ffffff;
    animation: fadeIn 350ms ease-in-out;
}
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(6px); }
    to { opacity: 1; transform: translateY(0); }
}
.card {
    border: 1px solid #d0d5dd;
    border-radius: 8px;
    padding: 12px 16px;
    background: #ffffff;
    transition: transform 180ms ease, box-shadow 180ms ease;
}
.card:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(31,58,95,0.10);
}
button {
    transition: transform 150ms ease, box-shadow 150ms ease;
}
button:hover {
    transform: translateY(-1px);
}
@media (prefers-reduced-motion: reduce) {
    .result-card, .card, button {
        transition: none;
        animation: none;
    }
    .result-card {
        transform: none;
    }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _json_get(path: str, timeout: float = 10.0):
    with urllib.request.urlopen(API_URL + path, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _json_post(path: str, payload: dict, timeout: float = 15.0):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        API_URL + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode()
        try:
            details = json.loads(body).get("details", [body])
        except Exception:
            details = [body]
        raise RuntimeError("; ".join(details)) from exc


@st.cache_data(ttl=300)
def fetch_json(path: str):
    return _json_get(path)


def backend_ok() -> bool:
    try:
        _json_get("/health", timeout=5.0)
        return True
    except Exception:
        return False


def init_state() -> None:
    st.session_state.setdefault("_last_sample", None)
    st.session_state.setdefault("loaded_sample", None)
    for field in FIELD_ORDER:
        st.session_state.setdefault(field, "")


def load_sample_into_state(sample: dict) -> None:
    features = sample["features"]
    for api_name, model_name in {**API_TO_MODEL, **TRACKING_API_TO_MODEL}.items():
        value = features.get(model_name)
        st.session_state[api_name] = "" if value is None else str(value)
    st.session_state["loaded_sample"] = sample


def parse_inputs() -> tuple[dict | None, list[str]]:
    values: dict = {}
    errors: list[str] = []
    for field in REQUIRED_FIELDS:
        raw = st.session_state.get(field, "").strip()
        if raw == "":
            errors.append(f"{FIELD_LABEL[field]} is required.")
            continue
        try:
            values[field] = float(raw)
        except ValueError:
            errors.append(f"{FIELD_LABEL[field]} must be a number.")
    for field in OPTIONAL_FIELDS:
        raw = st.session_state.get(field, "").strip()
        try:
            values[field] = float(raw) if raw != "" else None
        except ValueError:
            errors.append(f"{FIELD_LABEL[field]} must be a number.")
    if errors:
        return None, errors
    return values, []


def build_payload(values: dict) -> dict:
    payload = {field: values[field] for field in FIELD_ORDER}
    tracking_values = {
        field: values[field]
        for field in TRACKING_API_TO_MODEL
        if values.get(field) is not None
    }
    if tracking_values:
        payload["tracking"] = tracking_values
    return payload


def friendly_model(model_key: str) -> str:
    return MODEL_LABEL.get(model_key, model_key)


# ----------------------------- charts -----------------------------

def chart_distribution(prediction_yds2: float, add_back_mean: float,
                       hist: list[dict]) -> alt.Chart:
    """Chart 1: where the prediction falls in the rookie WR distribution."""
    rows = []
    for b in hist:
        rows.append({
            "bin_left": b["bin_left"] + add_back_mean,
            "bin_right": b["bin_right"] + add_back_mean,
            "count": b["count"],
        })
    df = pd.DataFrame(rows)
    df["bin_mid"] = (df["bin_left"] + df["bin_right"]) / 2
    source = alt.Chart(df).mark_bar().encode(
        x=alt.X("bin_left:Q", title="Predicted peak post-snap acceleration (yd/s^2)"),
        x2="bin_right:Q",
        y=alt.Y("count:Q", title="Rookie WRs"),
        tooltip=[
            alt.Tooltip("bin_left:Q", title="bin left (yd/s^2)", format=".2f"),
            alt.Tooltip("bin_right:Q", title="bin right (yd/s^2)", format=".2f"),
            alt.Tooltip("count:Q", title="players"),
        ],
    ).properties(
        title="Where the prediction falls among rookie WRs",
        height=260,
    )
    rule = alt.Chart(pd.DataFrame({"x": [prediction_yds2]})).mark_rule(
        color="#1f3a5f", strokeWidth=3
    ).encode(x="x:Q")
    return source + rule


def chart_percentiles(values: dict, percentiles: list[dict],
                      add_back_mean: float) -> alt.Chart:
    """Chart 2: entered measurements as percentiles among WRs."""
    pct_map = {p["feature"]: p for p in percentiles}
    rows = []
    for field, value in values.items():
        model_field = API_TO_MODEL.get(field, TRACKING_API_TO_MODEL.get(field, field))
        if value is None or model_field not in pct_map:
            continue
        pct = pct_map[model_field]
        rows.append({
            "feature": field,
            "label": FIELD_LABEL.get(field, field),
            "value": value,
            "p50": pct["p50"],
        })
    if not rows:
        return None
    df = pd.DataFrame(rows)
    chart = alt.Chart(df).mark_point(filled=True, size=120, color="#1f3a5f").encode(
        x=alt.X("value:Q", title="Entered value"),
        y=alt.Y("label:N", title=None, sort="-x"),
        tooltip=[
            alt.Tooltip("label:N", title="Measurement"),
            alt.Tooltip("value:Q", title="Entered", format=".2f"),
            alt.Tooltip("p50:Q", title="WR median", format=".2f"),
        ],
    ).properties(
        title="Entered measurements vs rookie WR medians",
        height=260,
    )
    median_rule = alt.Chart(df).mark_rule(color="#8a9bb4", strokeDash=[4, 4]).encode(
        x="p50:Q"
    )
    return chart + median_rule


def chart_model_comparison(cv_results: list[dict]) -> alt.Chart:
    """Chart 3: MAE with spread, including the baseline."""
    rows = []
    for r in cv_results:
        rows.append({
            "model": r["model"],
            "MAE": r["MAE_mean"],
            "MAE_std": r["MAE_std"],
        })
    df = pd.DataFrame(rows)
    order = ["class_mean_baseline", "ridge_conventional", "ridge_tracking"]
    df["order"] = df["model"].map({m: i for i, m in enumerate(order)})
    df = df.sort_values("order")
    bars = alt.Chart(df).mark_bar().encode(
        x=alt.X("MAE:Q", title="Mean absolute error (yd/s^2, adjusted target)"),
        y=alt.Y("model:N", title="Model", sort=order),
        color=alt.Color("model:N", legend=None,
                        scale=alt.Scale(domain=order, range=["#6a8caf", "#1f3a5f", "#2e6da4"])),
        tooltip=[
            alt.Tooltip("model:N", title="Model"),
            alt.Tooltip("MAE:Q", title="MAE", format=".4f"),
            alt.Tooltip("MAE_std:Q", title="MAE std", format=".4f"),
        ],
    ).properties(title="Model comparison: MAE with spread", height=220)
    error = alt.Chart(df).mark_errorbar(extent="stdev").encode(
        x="MAE:Q",
        y=alt.Y("model:N", sort=order),
    )
    return bars + error


def chart_oof(oof_payload: dict, model_key: str, add_back_mean: float) -> alt.Chart:
    """Chart 4: out-of-fold actual vs predicted with diagonal line."""
    rows = oof_payload.get(model_key, [])
    if not rows:
        return None
    df = pd.DataFrame(rows)
    # shift to yd/s^2
    df["actual"] = df["actual_adjusted"] + add_back_mean
    df["predicted"] = df["predicted_adjusted"] + add_back_mean
    lo = min(df["actual"].min(), df["predicted"].min())
    hi = max(df["actual"].max(), df["predicted"].max())
    diag = pd.DataFrame({"x": [lo, hi], "y": [lo, hi]})
    line = alt.Chart(diag).mark_line(color="#9aa5b1", strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
    pts = alt.Chart(df).mark_circle(size=60, opacity=0.7, color="#1f3a5f").encode(
        x=alt.X("actual:Q", title="Actual (yd/s^2, adjusted)"),
        y=alt.Y("predicted:Q", title="Predicted (yd/s^2, adjusted)"),
        tooltip=[
            alt.Tooltip("nfl_id:Q", title="Player"),
            alt.Tooltip("actual:Q", title="Actual", format=".3f"),
            alt.Tooltip("predicted:Q", title="Predicted", format=".3f"),
        ],
    ).properties(title="Out-of-fold actual vs predicted", height=300)
    return line + pts


def chart_coefficients(coefs: list[dict]) -> alt.Chart:
    """Chart 5: Ridge coefficients, labelled as associations not causes."""
    rows = []
    for r in coefs:
        rows.append({
            "model": r["model"],
            "feature": r["feature"],
            "coef": r["coef_original_scale"] if r["coef_original_scale"] is not None else r["coef_standardized"],
        })
    df = pd.DataFrame(rows)
    df["abs_coef"] = df["coef"].abs()
    df = df.sort_values("abs_coef", ascending=True)
    chart = alt.Chart(df).mark_bar().encode(
        x=alt.X("coef:Q", title="Ridge coefficient (association, not cause)"),
        y=alt.Y("feature:N", title="Feature", sort="-x"),
        color=alt.Color("model:N", legend=None,
                        scale=alt.Scale(
                            domain=["ridge_conventional", "ridge_tracking"],
                            range=["#1f3a5f", "#2e6da4"],
                        )),
        tooltip=[
            alt.Tooltip("model:N", title="Model"),
            alt.Tooltip("feature:N", title="Feature"),
            alt.Tooltip("coef:Q", title="Coefficient", format=".3f"),
        ],
    ).properties(title="Ridge coefficients (associations, not causes)", height=300)
    return chart


# ----------------------------- page -----------------------------

def main() -> None:
    st.set_page_config(page_title="WR Acceleration Predictor", page_icon=None)
    st.title("Opportunity-Aware Prediction of WR Movement")
    st.caption(
        "Predict how hard a rookie wide receiver accelerates right after the snap, "
        "from pre-draft Combine measurements. The model adjusts for a season-level "
        "measurement shift (cause unknown) so draft classes are not mixed; results "
        "are shown in yd/s^2. The 510 supplied players were drafted or signed, so "
        "results do not apply to all Combine prospects."
    )

    if not backend_ok():
        st.error(
            "Backend not running at " + API_URL + ". Start it first with:\n\n"
            "`uvicorn app.backend.main:app --port 8000`\n\n"
            "from the submission folder."
        )
        st.stop()

    try:
        samples = fetch_json("/samples")["samples"]
        insights = fetch_json("/insights")
    except Exception as exc:
        st.error(f"Could not load data from the backend: {exc}")
        st.stop()

    metadata = insights  # insights.json carries class_means and add_back_mean
    class_means = metadata.get("class_means", {})
    add_back_class = metadata.get("add_back_class", 2025)
    add_back_mean = float(class_means.get(str(add_back_class), 0.0))

    init_state()

    tab_predict, tab_insights = st.tabs(["Predict", "Model insights"])

    with tab_predict:
        st.subheader("Enter a prospect")
        choice = st.selectbox(
            "Load a sample prospect",
            ["<load a sample prospect>"]
            + [f"{s['display_name']} ({s['nfl_id']})" for s in samples],
            key="sample_choice",
        )
        if choice != "<load a sample prospect>" and st.session_state.get("_last_sample") != choice:
            idx = ["<load a sample prospect>"]
            idx += [f"{s['display_name']} ({s['nfl_id']})" for s in samples]
            sel_idx = idx.index(choice) - 1
            load_sample_into_state(samples[sel_idx])
            st.session_state["_last_sample"] = choice
            st.rerun()

        with st.form("prediction_form", border=False):
            body_fields = [f for f in FIELD_ORDER if FIELD_GROUP[f] == "Body measurements"]
            athletic_fields = [f for f in FIELD_ORDER if FIELD_GROUP[f] == "Athletic tests"]
            tracking_fields = [f for f in FIELD_ORDER if FIELD_GROUP[f] == "Tracking (forty-yard dash)"]

            st.markdown("**Body measurements**")
            cols = st.columns(2)
            for i, field in enumerate(body_fields):
                with cols[i % 2]:
                    st.text_input(FIELD_LABEL[field], key=field)
            st.markdown("**Athletic tests**")
            cols = st.columns(2)
            for i, field in enumerate(athletic_fields):
                with cols[i % 2]:
                    st.text_input(FIELD_LABEL[field], key=field)
            st.markdown("**Tracking (forty-yard dash, optional)**")
            cols = st.columns(3)
            for i, field in enumerate(tracking_fields):
                with cols[i % 3]:
                    st.text_input(FIELD_LABEL[field], key=field)
            submitted = st.form_submit_button("Predict", type="primary")

        if submitted:
            values, errors = parse_inputs()
            if errors:
                for error in errors:
                    st.error(error)
            else:
                payload = build_payload(values)
                try:
                    result = _json_post("/predict", payload)
                except RuntimeError as exc:
                    st.error("API validation error: " + str(exc))
                    result = None
                except Exception as exc:
                    st.error(
                        "Could not reach the backend at " + API_URL + ". "
                        "Start it with `uvicorn app.backend.main:app --port 8000`."
                    )
                    result = None

                if result is not None:
                    st.markdown('<div class="result-card">', unsafe_allow_html=True)
                    st.subheader("Result")
                    st.metric(
                        "Predicted peak post-snap acceleration",
                        f"{result['prediction']:.3f} {result['unit']}",
                    )
                    st.write(
                        f"**Typical error:** ±{result['typical_error']:.3f} "
                        f"{result['unit']} (not a confidence interval)"
                    )
                    st.write(f"**Model used:** {friendly_model(result['model_used'])}")
                    if result.get("imputed_fields"):
                        st.write("**Imputed fields:** " + ", ".join(result["imputed_fields"]))
                    else:
                        st.write("**Imputed fields:** none")
                    for warning in result.get("warnings", []):
                        st.caption(f"Note: {warning}")
                    st.markdown("</div>", unsafe_allow_html=True)

                    # Charts 1 and 2
                    st.divider()
                    st.subheader("Context")
                    c1, c2 = st.columns(2)
                    with c1:
                        dist = chart_distribution(
                            result["prediction"], add_back_mean,
                            insights.get("target_histogram", []),
                        )
                        st.altair_chart(dist, use_container_width=True)
                        st.caption(
                            "The navy line marks your prediction against the "
                            "distribution of rookie WR adjusted outcomes (shifted "
                            "back to yd/s^2 using the 2025 class mean)."
                        )
                    with c2:
                        perc = chart_percentiles(values, insights.get("measurement_percentiles", []), add_back_mean)
                        if perc is not None:
                            st.altair_chart(perc, use_container_width=True)
                            st.caption(
                                "Dots are your entered values; dashed lines are "
                                "rookie WR medians. For timed tests, lower is faster."
                            )

                    loaded = st.session_state.get("loaded_sample")
                    if loaded:
                        st.divider()
                        st.write(
                            "Sample comparison (this player was held out during cross-validation):"
                        )
                        st.write(f"- Actual outcome: {loaded['actual_outcome_unadjusted']:.3f} yd/s^2 (unadjusted)")
                        oof_adj = loaded["oof_prediction_adjusted"]
                        st.write(
                            f"- Out-of-fold prediction: "
                            f"{oof_adj + add_back_mean:.3f} yd/s^2 "
                            f"({loaded['model_used_for_oof']}, adjusted + 2025 class mean)"
                        )
                        st.caption(
                            "The out-of-fold prediction was made while this player "
                            "was in the test fold; it is not an in-sample prediction."
                        )

    with tab_insights:
        st.subheader("Model insights")
        st.caption("All values are aggregated and out-of-fold only; no player names are shown.")

        st.markdown("### 3. Model comparison: MAE with spread")
        comp = chart_model_comparison(insights.get("cv_results", []))
        st.altair_chart(comp, use_container_width=True)
        st.caption(
            "Lower MAE is better. The class-mean baseline predicts each player's "
            "rookie class mean. Neither Ridge model beats it on these data."
        )

        st.markdown("### 4. Out-of-fold actual vs predicted")
        oof_payload = insights.get("oof_actual_vs_predicted", {})
        c4a, c4b = st.columns(2)
        with c4a:
            ch = chart_oof(oof_payload, "ridge_conventional", add_back_mean)
            if ch:
                st.altair_chart(ch, use_container_width=True)
                st.caption("Conventional model: out-of-fold predictions vs actual.")
        with c4b:
            ch = chart_oof(oof_payload, "ridge_tracking", add_back_mean)
            if ch:
                st.altair_chart(ch, use_container_width=True)
                st.caption("Tracking model: out-of-fold predictions vs actual.")

        st.markdown("### 5. Ridge coefficients (associations, not causes)")
        coefs = insights.get("ridge_coefficients", [])
        if coefs:
            ch = chart_coefficients(coefs)
            st.altair_chart(ch, use_container_width=True)
            st.caption(
                "Coefficients describe statistical associations in this sample; "
                "they are not causal effects."
            )


if __name__ == "__main__":
    main()