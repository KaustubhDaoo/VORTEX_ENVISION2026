import json
import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="PS06 — Geomagnetic Storm Risk Estimator",
    layout="wide",
)

LABEL_MAP = {0: "Low / Normal", 1: "Moderate Risk", 2: "High / Severe Risk"}
COLOR_MAP = {0: "#22c55e", 1: "#f59e0b", 2: "#ef4444"}
SEV_ORDER = [
    "Normal (> -50)",
    "Moderate (-100 to -50)",
    "Strong (-200 to -100)",
    "Severe (<= -200)",
]

def add_derived_columns(df_in):
    d = df_in.copy()
    if "year" not in d.columns:
        d["year"] = d["datetime"].dt.year
    if "severity_band" not in d.columns:
        d["severity_band"] = np.select(
            [d["dst_nt"] <= -200, d["dst_nt"] <= -100, d["dst_nt"] <= -50],
            ["Severe (<= -200)", "Strong (-200 to -100)", "Moderate (-100 to -50)"],
            default="Normal (> -50)",
        )
    return d

@st.cache_resource
def load_model():
    return joblib.load("rf_best_pipeline.joblib")

@st.cache_data
def load_metadata():
    with open("dst_feature_cols.json") as f:
        feature_cols = json.load(f)
    with open("alert_threshold.json") as f:
        alert_cfg = json.load(f)
    with open("model_meta.json") as f:
        meta = json.load(f)
    return feature_cols, float(alert_cfg["storm_alert_threshold"]), meta

@st.cache_data
def load_test_data():
    df_t = pd.read_csv("ps06_test_features.csv")
    df_t["datetime"] = pd.to_datetime(df_t["datetime"], utc=True)
    return df_t

@st.cache_data
def load_history_data():
    for fname, label in [
        ("geomagnetic_dst_features.csv", "Full WDC Kyoto Dst (2020–2026 UTC)"),
        ("ps06_hist_compact.csv", "Compact ML-ready Dst series (2020–2026 UTC)"),
        ("ps06_test_features.csv", "Held-out Dst window (2025–2026 UTC)"),
    ]:
        if os.path.exists(fname):
            cols = ["datetime", "dst_nt", "quality", "year", "severity_band"]
            avail = pd.read_csv(fname, nrows=0).columns.tolist()
            use = [c for c in cols if c in avail]
            df_h = pd.read_csv(fname, usecols=use)
            df_h["datetime"] = pd.to_datetime(df_h["datetime"], utc=True)
            return add_derived_columns(df_h), label
    return None, None

@st.cache_data
def load_optional_csv(path, dt_col=None):
    if not os.path.exists(path):
        return None
    df_opt = pd.read_csv(path)
    if dt_col and dt_col in df_opt.columns:
        df_opt[dt_col] = pd.to_datetime(df_opt[dt_col], utc=True)
    return df_opt

def compute_sensitivity(model, row_df, feature_cols, quiet_medians):
    """Single-feature occlusion sensitivity vs. quiet-period median baseline."""
    base_probs = model.predict_proba(row_df[feature_cols])[0]
    base_p_storm = float(base_probs[1] + base_probs[2])

    pert_df = pd.concat([row_df[feature_cols]] * len(feature_cols), ignore_index=True)
    for idx, col in enumerate(feature_cols):
        pert_df.loc[idx, col] = quiet_medians[col]
    pert_probs = model.predict_proba(pert_df)
    deltas = (base_p_storm - (pert_probs[:, 1] + pert_probs[:, 2])) * 100.0

    sens_df = pd.DataFrame({
        "Feature": feature_cols,
        "Input Value": [round(float(row_df[c].iloc[0]), 2) for c in feature_cols],
        "Quiet Median": [round(float(quiet_medians[c]), 2) for c in feature_cols],
        "Delta P(storm) pp": np.round(deltas, 2),
    })
    sens_df["abs_delta"] = sens_df["Delta P(storm) pp"].abs()
    top_df = sens_df.sort_values("abs_delta", ascending=False).head(8).drop(columns=["abs_delta"])
    return base_probs, base_p_storm, top_df

model = load_model()
feature_cols, alert_thr, meta = load_metadata()
test_df = load_test_data()
hist_df, hist_source_label = load_history_data()
storms_df = load_optional_csv("storms_classified_clean_2020_2025.csv", "start_time")

st.title("PS06 — Geomagnetic Storm Intelligence & 6-Hour Risk Estimator")
st.caption(
    "ENVISION 2K26 (Round 3 Prototype) • Non-Kaggle Open Science: WDC Kyoto Dst & SuperMAG (Zenodo) • "
    "Estimates geomagnetic disturbance risk only — not guaranteed infrastructure failure."
)

tab1, tab2, tab3 = st.tabs([
    "1. Historical Overview",
    "2. Live 6-Hour Risk Estimator",
    "3. Model Performance & Limits",
])

# ---------------- TAB 1: HISTORICAL OVERVIEW ----------------
with tab1:
    st.subheader(f"Historical Geomagnetic Dst Activity — {hist_source_label}")
    if hist_df is not None:
        yr_min, yr_max = int(hist_df["year"].min()), int(hist_df["year"].max())
        if yr_min < yr_max:
            yr_range = st.slider("Select year range", yr_min, yr_max, (yr_min, yr_max))
            sub = hist_df[(hist_df["year"] >= yr_range[0]) & (hist_df["year"] <= yr_range[1])].copy()
        else:
            sub = hist_df.copy()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Valid Hourly Readings", f"{len(sub):,}")
        c2.metric("Peak (Deepest) Dst", f"{sub['dst_nt'].min():.0f} nT")
        storm_hrs = int((sub["dst_nt"] <= -50).sum())
        c3.metric("Storm Hours (<= -50 nT)", f"{storm_hrs:,}")
        c4.metric("Storm Share", f"{100 * storm_hrs / max(len(sub), 1):.2f}%")

        plot_df = sub if len(sub) <= 12000 else sub.iloc[::2]
        fig_ts = go.Figure()
        fig_ts.add_trace(go.Scatter(
            x=plot_df["datetime"], y=plot_df["dst_nt"],
            mode="lines", name="Dst (nT)", line=dict(color="#38bdf8", width=1.2),
        ))
        fig_ts.add_hline(y=-50, line_dash="dash", line_color="#f59e0b", annotation_text="Storm (-50 nT)")
        fig_ts.add_hline(y=-100, line_dash="dash", line_color="#ef4444", annotation_text="High (-100 nT)")
        fig_ts.update_layout(
            height=380, xaxis_title="Time (UTC)", yaxis_title="Dst Index (nT)",
            margin=dict(l=20, r=20, t=25, b=20),
        )
        st.plotly_chart(fig_ts, width="stretch")

        col_l, col_r = st.columns(2)
        with col_l:
            sev = sub["severity_band"].value_counts().reindex(SEV_ORDER, fill_value=0).reset_index()
            sev.columns = ["Severity Band", "Hours"]
            fig_sev = px.bar(
                sev, x="Severity Band", y="Hours", log_y=True,
                title="Hourly Counts by Severity Band (log scale)",
                color="Severity Band",
                color_discrete_sequence=["#22c55e", "#f59e0b", "#f97316", "#ef4444"],
            )
            fig_sev.update_layout(showlegend=False, height=320, margin=dict(l=15, r=15, t=40, b=15))
            st.plotly_chart(fig_sev, width="stretch")

        with col_r:
            qual = sub["quality"].value_counts().reset_index()
            qual.columns = ["Quality Flag", "Hours"]
            fig_q = px.bar(
                qual, x="Quality Flag", y="Hours",
                title="Data Quality Flag Mix (WDC Kyoto)",
                color="Quality Flag",
                color_discrete_sequence=["#3b82f6", "#a855f7", "#14b8a6"],
            )
            fig_q.update_layout(showlegend=False, height=320, margin=dict(l=15, r=15, t=40, b=15))
            st.plotly_chart(fig_q, width="stretch")

        st.info(
            "Real observation gaps are preserved without interpolation. "
            "Major gaps in the WDC Kyoto Dst file: Jul–Oct 2025 (2,952 hrs) and Jan–Oct 2026 (7,296 hrs)."
        )

    if storms_df is not None:
        st.markdown("### SuperMAG Classified Storm Phases (2020–2024)")
        show_cols = [c for c in ["event_index", "start_time", "end_time", "min_SMR", "period", "duration"] if c in storms_df.columns]
        st.caption("Reference catalogue (SuperMAG SMR <= -50 nT; 99 unique storm IDs across 278 phase rows).")
        st.dataframe(
            storms_df[show_cols].sort_values("min_SMR").head(25),
            width="stretch",
            hide_index=True,
        )

# ---------------- TAB 2: LIVE 6-HOUR RISK ESTIMATOR ----------------
with tab2:
    st.subheader("Estimate Worst Geomagnetic Risk Over the Next 6 Hours")
    st.caption(
        f"Active model: Random Forest (unweighted), trained on 2020–2023 UTC. "
        f"Early Storm Alert fires when P(Moderate) + P(High/Severe) >= **{alert_thr:.3f}** (tuned on 2024 validation only)."
    )

    mode = st.radio(
        "Choose input mode",
        ["Replay a held-out test hour (2025–2026)", "Manual scenario (custom sliders)"],
        horizontal=True,
    )

    actual_target = None
    if mode.startswith("Replay"):
        p1, p2, p3 = st.columns(3)
        dt_options = test_df["datetime"].dt.strftime("%Y-%m-%d %H:%M UTC").tolist()
        if "selected_label" not in st.session_state:
            st.session_state["selected_label"] = "2025-11-12 04:00 UTC"
        if p1.button("Peak Storm (12 Nov 2025 04:00 UTC)"):
            st.session_state["selected_label"] = "2025-11-12 04:00 UTC"
        if p2.button("Caught Onset (13 Nov 2025 14:00 UTC)"):
            st.session_state["selected_label"] = "2025-11-13 14:00 UTC"
        if p3.button("Quiet Day (10 Nov 2025 00:00 UTC)"):
            st.session_state["selected_label"] = "2025-11-10 00:00 UTC"

        cur_label = st.session_state["selected_label"]
        cur_idx = dt_options.index(cur_label) if cur_label in dt_options else 0
        chosen_label = st.selectbox("Select test timestamp (UTC)", dt_options, index=cur_idx)
        st.session_state["selected_label"] = chosen_label
        row_df = test_df.iloc[[dt_options.index(chosen_label)]].copy()
        actual_target = int(row_df["target"].iloc[0])
        st.caption(f"Current Dst: **{row_df['dst_nt'].iloc[0]:.0f} nT** | Quality flag: **{row_df['quality'].iloc[0]}**")
    else:
        st.write("Adjust recent Dst values; unspecified context features use quiet-period training medians.")
        base = {c: float(meta["quiet_medians"][c]) for c in feature_cols}
        s1, s2, s3 = st.columns(3)
        dst_now = s1.slider("Current Dst (nT)", -350, 50, -35)
        dst_1h = s1.slider("Dst 1h ago (nT)", -350, 50, -22)
        dst_2h = s2.slider("Dst 2h ago (nT)", -350, 50, -15)
        dst_3h = s2.slider("Dst 3h ago (nT)", -350, 50, -10)
        dst_6h = s3.slider("Dst 6h ago (nT)", -350, 50, -8)
        dst_min_24h = s3.slider("Lowest Dst past 24h (nT)", -350, 50, min(dst_now, dst_1h, dst_2h, dst_3h, dst_6h))

        window6 = [dst_now, dst_1h, dst_2h, dst_3h, dst_6h]
        base["dst_nt"] = dst_now
        base["dst_lag_1h"] = dst_1h
        base["dst_lag_2h"] = dst_2h
        base["dst_lag_3h"] = dst_3h
        base["dst_lag_6h"] = dst_6h
        base["dst_change_1h"] = dst_now - dst_1h
        base["dst_change_3h"] = dst_now - dst_3h
        base["dst_change_6h"] = dst_now - dst_6h
        base["dst_min_6h"] = min(window6)
        base["dst_mean_6h"] = float(np.mean(window6))
        base["dst_std_6h"] = float(np.std(window6, ddof=1))
        base["dst_min_24h"] = min(dst_min_24h, min(window6))
        base["dst_mean_24h"] = float(np.mean([dst_min_24h] + window6))
        row_df = pd.DataFrame([base])

    probs, p_storm, sens_df = compute_sensitivity(model, row_df, feature_cols, meta["quiet_medians"])
    pred_cls = int(np.argmax(probs))
    alert_on = p_storm >= alert_thr

    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted 6h Risk Class", LABEL_MAP[pred_cls])
    m2.metric("Storm Prob (Mod + High)", f"{p_storm * 100:.1f}%")
    if actual_target is not None:
        m3.metric("Actual Next-6h Outcome", LABEL_MAP[actual_target])
    else:
        m3.metric("Early Alert Threshold", f"{alert_thr * 100:.1f}%")

    if alert_on:
        st.warning(
            f"**Elevated Geomagnetic Alert Active** — Combined storm probability ({p_storm * 100:.1f}%) "
            f"meets or exceeds the {alert_thr * 100:.1f}% threshold. "
            "Indicates elevated disturbance risk, not guaranteed infrastructure failure."
        )
    else:
        st.success(
            f"**No Early Alert Triggered** — Combined storm probability ({p_storm * 100:.1f}%) "
            f"is below the {alert_thr * 100:.1f}% threshold."
        )

    left_p, right_p = st.columns(2)
    with left_p:
        prob_df = pd.DataFrame({
            "Risk Category": [LABEL_MAP[0], LABEL_MAP[1], LABEL_MAP[2]],
            "Probability (%)": [round(float(p) * 100, 1) for p in probs],
        })
        fig_prob = px.bar(
            prob_df, x="Risk Category", y="Probability (%)",
            color="Risk Category",
            color_discrete_map={LABEL_MAP[k]: v for k, v in COLOR_MAP.items()},
            range_y=[0, 105],
            title="Class Probabilities (Uncertainty Display)",
            text="Probability (%)",
        )
        fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_prob.update_layout(showlegend=False, height=330, margin=dict(l=15, r=15, t=40, b=15))
        st.plotly_chart(fig_prob, width="stretch")

    with right_p:
        sens_plot = sens_df.sort_values("Delta P(storm) pp")
        fig_s = px.bar(
            sens_plot, x="Delta P(storm) pp", y="Feature", orientation="h",
            title="Top Feature Sensitivity vs. Quiet Baseline (ΔP storm, pp)",
            color="Delta P(storm) pp",
            color_continuous_scale=["#3b82f6", "#e2e8f0", "#ef4444"],
            color_continuous_midpoint=0,
        )
        fig_s.update_layout(height=330, margin=dict(l=15, r=15, t=40, b=15), coloraxis_showscale=False)
        st.plotly_chart(fig_s, width="stretch")

    with st.expander("View exact feature values driving this prediction"):
        st.dataframe(sens_df, width="stretch", hide_index=True)

# ---------------- TAB 3: MODEL PERFORMANCE & LIMITS ----------------
with tab3:
    st.subheader("Held-Out Test Evaluation (2025–2026, n = 6,882 hours)")
    st.dataframe(pd.DataFrame(meta["comparison_table"]), width="stretch", hide_index=True)

    st.markdown(
        f"**Why threshold tuning matters:** Default argmax on Random Forest (unweighted) beat Persistence "
        f"on Macro F1 (**0.7657** vs 0.7603) and High/Severe F1 (**0.6772** vs 0.6484). Lowering the binary "
        f"storm alert threshold to **{alert_thr:.3f}** (chosen strictly on 2024 validation) lifted caught "
        f"new storm onsets from **14/230 (6.1%)** to **80/230 (34.8%)** and overall storm recall to "
        f"**455/605 (75.2%)**, with **156/6,277 (2.49%)** false alarms."
    )

    for img_path, caption in [
        ("eval_confusion_matrices.png", "Confusion matrices on held-out Test (2025–2026)"),
        ("eval_pr_and_features.png", "Precision-Recall curves & top-10 global feature importances"),
        ("eval_storm_timeline_nov2025.png", "Peak Test storm window (12 Nov 2025 UTC): actual Dst vs. predicted storm probability"),
    ]:
        if os.path.exists(img_path):
            st.image(img_path, caption=caption, width="stretch")

    st.markdown("### Data Provenance, Uncertainty & Honest Limitations")
    st.markdown(
        """
- **Solar-cycle distribution shift:** Training years (2020–2023) had ~3.1% Moderate+ storm hours (109 High/Severe hours), whereas 2024 validation had ~9.1% and 2025–2026 test had ~8.8%. Heavy `balanced` class weighting therefore over-fired false alarms.
- **Dst-only baseline limitation:** This prototype uses historical WDC Kyoto `Dst` lag/rolling features and UTC time cycles only — no incoming solar-wind `IMF Bz` / speed / pressure (NASA OMNI) yet. Sudden storm onsets starting from quiet `Dst` remain harder to catch 6 hours early.
- **Quality flags & gaps:** In the 2025–2026 test set, all 605 storm-target hours are `provisional` (2025); the 1,116 `realtime` hours (Nov–Dec 2026) had 0 storm hours. Large data gaps (Jul–Oct 2025, Jan–Oct 2026) were left blank and never bridged.
- **Operational caveat:** Predicted storm categories and probabilities indicate **elevated geomagnetic disturbance risk only** and should **not** be interpreted as guaranteed power-grid, satellite, or communication failure.
- **Open-science sources (non-Kaggle):** WDC Kyoto Dst (`juliensimon/dst-index`, CC-BY-NC-4.0) • SuperMAG Classified Storms via Zenodo (`doi:10.5281/zenodo.15127938`).
        """
    )
