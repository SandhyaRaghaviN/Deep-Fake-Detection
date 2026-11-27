"""Robustness Analysis: degradation types, severities, fixed vs adaptive, models, abstention."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from research import config
from research import degradations as D

from . import common as C

PIPE_COLORS = {"none": "#8c959f", "fixed": "#0072B2", "adaptive": "#D55E00"}
METRICS = {"accuracy": "Accuracy", "f1": "F1", "roc_auc": "ROC-AUC", "recall": "Recall (FAKE)",
           "specificity": "Specificity (REAL)", "sel_abstention_rate": "Abstention rate",
           "sel_selective_accuracy": "Selective accuracy", "sel_coverage": "Coverage",
           "sel_effective_accuracy": "Effective accuracy (UNCERTAIN = miss)", "mean_confidence": "Mean confidence"}


def render() -> None:
    C.page_header("Robustness Analysis",
                  "Test-set results for conditions A-D. Every model sees exactly the same images.")
    C.interim_controls()
    rdir, summ = C.phase6_dir()
    if rdir is None:
        C.missing_note("experiments", "Robustness analysis")  # shows the pipeline panel itself
        return
    C.pipeline_panel(expanded=False)
    C.interim_banner(summ)
    m = C.load_csv(rdir / "metrics_by_condition.csv")
    comp = C.load_csv(rdir / "comparisons.csv")
    models = [x for x in C.MODEL_NAMES if x in m.model.unique()]
    c1, c2 = st.columns(2)
    model = c1.selectbox("Model", models, format_func=C.MODEL_NAMES.get,
                         index=models.index("mesonet_finetuned") if "mesonet_finetuned" in models else 0)
    metric = c2.selectbox("Metric", list(METRICS), format_func=METRICS.get)
    d = m[m.model == model]
    clean = d[(d.degradation == "original") & (d.pipeline == "none")][metric].iloc[0]
    st.caption(f"Clean test {METRICS[metric]}: **{clean:.4f}** (dashed line). n = {int(d['n'].iloc[0])} images per condition.")

    tab1, tab2, tab3, tab4 = st.tabs(["By degradation type", "By severity", "Fixed vs adaptive (paired)",
                                      "MesoNet vs ViT"])
    with tab1:
        fig = go.Figure()
        for pipe in ("none", "fixed", "adaptive"):
            g = d[(d.degradation != "original") & (d.pipeline == pipe)].groupby("degradation")[metric].mean()
            g = g.reindex(D.TYPES)
            fig.add_bar(name=C.PIPE_NAMES[pipe], x=[D.SPECS[k].name for k in g.index], y=g.values,
                        marker_color=PIPE_COLORS[pipe], hovertemplate="%{x}<br>%{y:.4f}<extra>" + C.PIPE_NAMES[pipe] + "</extra>")
        fig.add_hline(y=clean, line_dash="dash", line_color="#1f2328", annotation_text="clean")
        fig.update_layout(barmode="group", height=400, yaxis_title=METRICS[metric] + " (mean of 3 severities)",
                          legend_orientation="h", margin=dict(t=30))
        st.plotly_chart(fig, use_container_width=True)
        piv = d.pivot_table(index=["degradation", "level"], columns="pipeline", values=metric).reindex(
            columns=["none", "fixed", "adaptive"])
        st.dataframe(piv.round(4), use_container_width=True)
    with tab2:
        fig = go.Figure()
        for pipe in ("none", "fixed", "adaptive"):
            g = d[(d.degradation != "original") & (d.pipeline == pipe)].groupby("level")[metric].mean().reindex(D.LEVELS)
            fig.add_scatter(x=["clean"] + list(D.LEVELS), y=[clean] + list(g.values), name=C.PIPE_NAMES[pipe],
                            mode="lines+markers", line=dict(color=PIPE_COLORS[pipe], width=2))
        fig.update_layout(height=380, yaxis_title=METRICS[metric] + " (mean of 6 degradations)",
                          legend_orientation="h", margin=dict(t=30))
        st.plotly_chart(fig, use_container_width=True)
    with tab3:
        if comp is None:
            st.info("comparisons.csv missing: run scripts/phase6_analyze.py")
        else:
            cc = comp[(comp.model == model) & (comp.comparison.isin(["fixed_vs_none", "adaptive_vs_none", "adaptive_vs_fixed"]))]
            st.caption("Accuracy difference on identical images (b - a), 95% bootstrap CI over REAL/FAKE pairs, "
                       "exact McNemar p-value. Positive = the second pipeline is better.")
            show = cc[["degradation", "level", "comparison", "acc_a", "acc_b", "diff", "ci_low", "ci_high",
                       "mcnemar_p", "significant_0.05"]].round(4)
            st.dataframe(show, hide_index=True, use_container_width=True)
            C.df_download(show, f"paired_comparisons_{model}.csv")
            for name in ("fixed_vs_none", "adaptive_vs_none", "adaptive_vs_fixed"):
                x = cc[(cc.comparison == name) & (cc.degradation != "original")]
                up = int(((x["diff"] > 0) & x["significant_0.05"]).sum())
                down = int(((x["diff"] < 0) & x["significant_0.05"]).sum())
                st.markdown(f"- **{name.replace('_', ' ')}**: significant improvement in {up}/18 conditions, "
                            f"significant harm in {down}/18, mean change {x['diff'].mean():+.4f}")
    with tab4:
        fig = go.Figure()
        for mod in models:
            g = m[(m.model == mod) & (m.degradation != "original")].groupby("pipeline")[metric].mean().reindex(
                ["none", "fixed", "adaptive"])
            fig.add_bar(name=C.MODEL_NAMES[mod], x=[C.PIPE_NAMES[p] for p in g.index], y=g.values)
        fig.update_layout(barmode="group", height=380, yaxis_title=METRICS[metric] + " (mean of 18 conditions)",
                          legend_orientation="h", margin=dict(t=30))
        st.plotly_chart(fig, use_container_width=True)

    sysm = C.load_csv(rdir / "system_metrics.csv")
    if sysm is not None and len(sysm):
        st.subheader("System rule (MesoNet + ViT, agreement + confidence + quality gate)")
        rule = st.radio("Rule", sysm.rule.unique(), horizontal=True)
        s = sysm[sysm.rule == rule]
        st.dataframe(s[["degradation", "level", "pipeline", "coverage", "selective_accuracy", "abstention_rate",
                        "n_incorrect", "share_disagree", "share_low_confidence", "share_quality_flagged"]].round(4),
                     hide_index=True, use_container_width=True)
