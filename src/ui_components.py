"""Reusable HTML/CSS UI components for the Neonatal Mortality Risk Streamlit app."""

from __future__ import annotations

import html
import streamlit as st


CUSTOM_CSS = """
<style>
    /* Global layout & typography refinements */
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 3rem;
        max-width: 1220px;
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #FFFFFF 0%, #F1F5F9 100%);
        border-right: 1px solid #E2E8F0;
    }

    /* Hero banner */
    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #134E4A 58%, #0F766E 100%);
        border-radius: 18px;
        padding: 1.75rem 2rem;
        color: #FFFFFF;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.12);
        margin-bottom: 1.25rem;
        position: relative;
        overflow: hidden;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.24);
        color: #CCFBF1;
        padding: 0.24rem 0.72rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        margin-bottom: 0.65rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        line-height: 1.2;
        margin: 0 0 0.45rem 0;
        color: #FFFFFF;
    }
    .hero-sub {
        font-size: 0.98rem;
        line-height: 1.55;
        color: #E2E8F0;
        margin: 0;
        max-width: 860px;
    }

    /* Metric KPI card */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.3rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.15;
    }
    .kpi-note {
        font-size: 0.8rem;
        color: #475569;
        margin-top: 0.3rem;
    }

    /* Section & explanation cards */
    .info-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
        margin-bottom: 0.9rem;
    }
    .info-card h4 {
        margin: 0 0 0.45rem 0;
        font-size: 1.02rem;
        font-weight: 700;
        color: #0F172A;
    }
    .info-card p, .info-card li {
        font-size: 0.91rem;
        line-height: 1.55;
        color: #334155;
        margin-bottom: 0.35rem;
    }

    /* Pipeline step box */
    .pipe-step {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-top: 4px solid #0F766E;
        border-radius: 12px;
        padding: 0.9rem 0.95rem;
        height: 100%;
    }
    .pipe-num {
        font-size: 0.72rem;
        font-weight: 700;
        color: #0F766E;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .pipe-title {
        font-size: 0.96rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0.2rem 0 0.35rem 0;
    }
    .pipe-desc {
        font-size: 0.82rem;
        color: #475569;
        line-height: 1.45;
    }

    /* Prediction result panel */
    .pred-panel {
        border-radius: 16px;
        padding: 1.35rem 1.5rem;
        border: 1px solid;
        margin-bottom: 1rem;
    }
    .pred-low {
        background: linear-gradient(135deg, #ECFDF5 0%, #FFFFFF 100%);
        border-color: #A7F3D0;
    }
    .pred-med {
        background: linear-gradient(135deg, #FFFBEB 0%, #FFFFFF 100%);
        border-color: #FDE68A;
    }
    .pred-high {
        background: linear-gradient(135deg, #FEF2F2 0%, #FFFFFF 100%);
        border-color: #FECACA;
    }
    .pred-pill {
        display: inline-block;
        font-size: 0.76rem;
        font-weight: 700;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .pill-low { background: #D1FAE5; color: #065F46; }
    .pill-med { background: #FEF3C7; color: #92400E; }
    .pill-high { background: #FEE2E2; color: #991B1B; }

    /* Risk bar */
    .risk-track {
        width: 100%;
        height: 12px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
        margin: 0.65rem 0 0.35rem 0;
    }
    .risk-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.3s ease;
    }

    /* Factor callout item */
    .factor-row {
        border-left: 4px solid #94A3B8;
        background: #F8FAFC;
        padding: 0.7rem 0.9rem;
        border-radius: 0 10px 10px 0;
        margin-bottom: 0.55rem;
    }
    .factor-high { border-left-color: #DC2626; background: #FEF2F2; }
    .factor-warn { border-left-color: #D97706; background: #FFFBEB; }
    .factor-low { border-left-color: #059669; background: #ECFDF5; }
    .factor-info { border-left-color: #0284C7; background: #F0F9FF; }
    .factor-title {
        font-weight: 700;
        font-size: 0.9rem;
        color: #0F172A;
        margin-bottom: 0.15rem;
    }
    .factor-detail {
        font-size: 0.84rem;
        color: #334155;
        line-height: 1.45;
    }

    /* Disclaimer banner */
    .disclaimer-box {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 5px solid #D97706;
        border-radius: 12px;
        padding: 0.85rem 1.1rem;
        font-size: 0.86rem;
        color: #78350F;
        line-height: 1.5;
        margin-bottom: 1rem;
    }

    /* Tab bar polish */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: #E2E8F0;
        padding: 4px;
        border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 9px;
        padding: 8px 16px;
        font-weight: 600;
        color: #334155;
    }
    .stTabs [aria-selected="true"] {
        background: #FFFFFF !important;
        color: #0F766E !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
    }
</style>
"""


def inject_css() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_hero(badge: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-badge">{html.escape(badge)}</div>
            <div class="hero-title">{html.escape(title)}</div>
            <p class="hero-sub">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, note: str = "") -> None:
    note_html = f'<div class="kpi-note">{html.escape(note)}</div>' if note else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pipeline_step(step_num: str, title: str, desc: str) -> None:
    st.markdown(
        f"""
        <div class="pipe-step">
            <div class="pipe-num">{html.escape(step_num)}</div>
            <div class="pipe-title">{html.escape(title)}</div>
            <div class="pipe-desc">{html.escape(desc)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_card(prob_died: float, pred_label: str, lr_prob_died: float) -> None:
    pct = prob_died * 100.0
    if prob_died >= 0.50:
        panel_cls, pill_cls, tier, bar_color = (
            "pred-high",
            "pill-high",
            "Risiko Tinggi (Prediksi: Died)",
            "#DC2626",
        )
    elif prob_died >= 0.25:
        panel_cls, pill_cls, tier, bar_color = (
            "pred-med",
            "pill-med",
            "Risiko Sedang — Perlu Kewaspadaan (Prediksi: Alive)",
            "#D97706",
        )
    else:
        panel_cls, pill_cls, tier, bar_color = (
            "pred-low",
            "pill-low",
            "Risiko Rendah (Prediksi: Alive)",
            "#059669",
        )

    st.markdown(
        f"""
        <div class="pred-panel {panel_cls}">
            <span class="pred-pill {pill_cls}">{html.escape(tier)}</span>
            <div style="display:flex; justify-content:space-between; align-items:baseline; margin-top:0.75rem;">
                <div>
                    <div style="font-size:0.82rem; color:#475569; font-weight:600;">Probabilitas Risiko Kematian (Random Forest)</div>
                    <div style="font-size:2.35rem; font-weight:800; color:#0F172A; line-height:1.1;">{pct:.1f}%</div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:0.8rem; color:#64748B;">Kelas Prediksi</div>
                    <div style="font-size:1.25rem; font-weight:800; color:{bar_color};">{html.escape(pred_label)}</div>
                    <div style="font-size:0.78rem; color:#64748B;">Pembanding Logistic Regression: {lr_prob_died*100:.1f}%</div>
                </div>
            </div>
            <div class="risk-track">
                <div class="risk-fill" style="width:{min(max(pct, 2.0), 100.0):.1f}%; background:{bar_color};"></div>
            </div>
            <div style="display:flex; justify-content:space-between; font-size:0.74rem; color:#64748B;">
                <span>0% (Rendah)</span>
                <span>25% (Sedang)</span>
                <span>50% (Ambang Klasifikasi)</span>
                <span>100% (Kritis)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_factor_list(factors: list[dict[str, str]]) -> None:
    level_map = {
        "high": "factor-high",
        "warn": "factor-warn",
        "low": "factor-low",
        "info": "factor-info",
    }
    for item in factors:
        cls = level_map.get(item.get("level", "info"), "factor-info")
        st.markdown(
            f"""
            <div class="factor-row {cls}">
                <div class="factor-title">{html.escape(item['title'])}</div>
                <div class="factor-detail">{html.escape(item['detail'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
