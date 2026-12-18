"""
Terminal d'analyse financière
Application Streamlit : profil financier et profil de risque d'une société cotée,
avec comparaison à ses concurrents. Données : Yahoo Finance (via yfinance).

Interface revue avec la méthode unslop de Damir Sokolovsky (@heydamir), CC BY 4.0.
"""

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf

# ---------------------------------------------------------------------------
# Configuration et charte (thème sombre bleu nuit)
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Terminal d'analyse financière", layout="wide")

# ---------------------------------------------------------------------------
# Thèmes de couleur : chaque palette de graphiques est validée avec le skill dataviz
# ---------------------------------------------------------------------------
_DARK_COMMON = dict(GOOD="#4cc38a", BAD="#e5484d", WARN="#e0a33a", LIGHT=False)
THEMES = {
    "Bleu nuit": dict(
        _DARK_COMMON, BG="#0D1520", SIDEBAR="#0A1119", CARD="#131C29", RAISED="#1A2636", HERO="#16263D",
        HAIRLINE="rgba(214,226,242,0.08)", HAIRLINE_HOVER="rgba(214,226,242,0.18)", GRID="rgba(214,226,242,0.06)",
        TEXT="#E8EEF6", TEXT_2="#A6B3C5", MUTED="#7C8AA0", ACCENT="#4FA3DB",
        SERIES=["#4FA3DB", "#e76624", "#00a888", "#d28e05", "#e24d8b"],
        NEUTRAL="#3A4A60", NEUTRAL_LINE="#7C8AA0", HEAT_NEG="#c23b3f", HEAT_POS="#2E8FD0"),
    "Émeraude": dict(
        _DARK_COMMON, BG="#0B1714", SIDEBAR="#08120F", CARD="#10201C", RAISED="#173029", HERO="#123029",
        HAIRLINE="rgba(220,240,232,0.08)", HAIRLINE_HOVER="rgba(220,240,232,0.18)", GRID="rgba(220,240,232,0.06)",
        TEXT="#E6F2EE", TEXT_2="#A3BDB5", MUTED="#7A968D", ACCENT="#22A87C",
        SERIES=["#22A87C", "#4a98d6", "#c8913a", "#e24d8b", "#9887ef"],
        NEUTRAL="#2C443D", NEUTRAL_LINE="#7A968D", HEAT_NEG="#c23b3f", HEAT_POS="#22A87C"),
    "Graphite et or": dict(
        _DARK_COMMON, BG="#141414", SIDEBAR="#0F0F0F", CARD="#1B1B1B", RAISED="#262626", HERO="#242019",
        HAIRLINE="rgba(240,236,228,0.08)", HAIRLINE_HOVER="rgba(240,236,228,0.18)", GRID="rgba(240,236,228,0.06)",
        TEXT="#F0ECE4", TEXT_2="#B8B1A5", MUTED="#8C867C", ACCENT="#C29640",
        SERIES=["#C29640", "#4f8ee0", "#d0604f", "#00a888", "#9887ef"],
        NEUTRAL="#3A3631", NEUTRAL_LINE="#8C867C", HEAT_NEG="#c0504a", HEAT_POS="#4f8ee0"),
    "Clair": dict(
        GOOD="#16a34a", BAD="#dc2626", WARN="#d97706", LIGHT=True,
        BG="#F3F6FA", SIDEBAR="#FFFFFF", CARD="#FFFFFF", RAISED="#EEF2F7", HERO="#1F3A5F",
        HAIRLINE="rgba(15,27,43,0.09)", HAIRLINE_HOVER="rgba(15,27,43,0.20)", GRID="rgba(15,27,43,0.06)",
        TEXT="#0F1B2B", TEXT_2="#55627A", MUTED="#6B7487", ACCENT="#2E86C1",
        SERIES=["#2E86C1", "#f47230", "#00a383", "#d99500", "#e24d8b"],
        NEUTRAL="#CBD2DA", NEUTRAL_LINE="#8A95A8", HEAT_NEG="#dc4b4b", HEAT_POS="#2E86C1",
        HERO_TEXT="#FFFFFF", HERO_TEXT_2="#C9D8EA", HERO_MUTED="#9FB4CE", HERO_LINE="rgba(255,255,255,0.14)",
        HERO_GOOD="#4cc38a", HERO_BAD="#ff7b7f", BTN_TEXT="#FFFFFF"),
}
THEME_NAME = st.session_state.get("theme", "Bleu nuit")
if THEME_NAME not in THEMES:
    THEME_NAME = "Bleu nuit"
T = THEMES[THEME_NAME]

BG, SIDEBAR, CARD, RAISED, HERO = T["BG"], T["SIDEBAR"], T["CARD"], T["RAISED"], T["HERO"]
HAIRLINE, HAIRLINE_HOVER, GRID = T["HAIRLINE"], T["HAIRLINE_HOVER"], T["GRID"]
TEXT, TEXT_2, MUTED = T["TEXT"], T["TEXT_2"], T["MUTED"]
SKY = T["ACCENT"]                 # couleur d'accent et de l'entreprise analysée
SERIES = T["SERIES"]              # ordre fixe : entreprise puis concurrents
NEUTRAL, NEUTRAL_LINE = T["NEUTRAL"], T["NEUTRAL_LINE"]
GOOD, BAD, WARN = T["GOOD"], T["BAD"], T["WARN"]
HEAT_NEG, HEAT_POS = T["HEAT_NEG"], T["HEAT_POS"]
HERO_TEXT = T.get("HERO_TEXT", TEXT)
HERO_TEXT_2 = T.get("HERO_TEXT_2", TEXT_2)
HERO_MUTED = T.get("HERO_MUTED", MUTED)
HERO_LINE = T.get("HERO_LINE", HAIRLINE)
HERO_GOOD = T.get("HERO_GOOD", GOOD)
HERO_BAD = T.get("HERO_BAD", BAD)
BTN_TEXT = T.get("BTN_TEXT", BG)

FONT = "IBM Plex Sans, -apple-system, Segoe UI, sans-serif"   # texte courant
FONT_NUM = "Sora, IBM Plex Sans, sans-serif"                    # chiffres, titres et graphiques
TRADING_DAYS = 252

BENCHMARKS = {
    "CAC 40 (France)": "^FCHI",
    "Euro Stoxx 50 (Zone euro)": "^STOXX50E",
    "DAX (Allemagne)": "^GDAXI",
    "FTSE 100 (Royaume-Uni)": "^FTSE",
    "S&P 500 (États-Unis)": "^GSPC",
}

def _soft(hex_color: str, alpha: float = 0.22) -> str:
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


ACCENT_SOFT = _soft(SKY)
_HEART = "M12 20.5s-7.5-4.6-7.5-10.2A4.3 4.3 0 0 1 12 7.6a4.3 4.3 0 0 1 7.5 2.7c0 5.6-7.5 10.2-7.5 10.2z"


def _heart(stroke: str, fill: str = "none") -> str:
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path d='{_HEART}' fill='{fill}' "
           f"stroke='{stroke}' stroke-width='1.8' stroke-linejoin='round'/></svg>")
    return "data:image/svg+xml," + svg.replace("#", "%23").replace("<", "%3C").replace(">", "%3E")


HEART_OUTLINE = _heart(HERO_TEXT_2)
HEART_HOVER = _heart(HERO_BAD)
HEART_FILLED = _heart(HERO_BAD, HERO_BAD)
MUTED_ENC = MUTED.replace("#", "%23")
SKY_ENC = SKY.replace("#", "%23")

SWATCH_CSS = "".join(
    f'    .st-key-theme [role="radiogroup"] > div:nth-child({i + 1}) label::before '
    f'{{ background: linear-gradient(135deg, {t["HERO"]} 50%, {t["ACCENT"]} 50%); }}\n'
    for i, t in enumerate(THEMES.values())
)

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Sora:wght@400;500;600&display=swap');

    .stApp p, .stApp li, .stApp label, .stApp td, .stApp th, .stApp input, .stApp textarea,
    .stApp h1, .stApp h2, .stApp h3, .stApp button p, .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricDelta"], .hero, .note, .guide {{
        font-family: {FONT};
        font-variant-numeric: tabular-nums;
    }}
    .stApp {{ background: {BG}; }}
    [data-testid="stSidebar"] {{ background: {SIDEBAR}; border-right: 1px solid {HAIRLINE}; }}
    [data-testid="stHeader"] {{ background: transparent; }}
    .block-container {{ padding-top: 48px; padding-bottom: 48px; max-width: 1440px; }}

    .stApp h1 {{ font-size: 28px; line-height: 1.15; font-weight: 600; color: {TEXT}; padding: 0; letter-spacing: -0.01em; }}
    .stApp h3 {{ font-size: 15px; font-weight: 500; color: {SKY}; padding: 24px 0 8px 0; letter-spacing: 0; }}
    .stApp p, .stApp li {{ font-size: 14px; line-height: 22px; color: {TEXT}; }}
    [data-testid="stCaptionContainer"] p {{ font-size: 13px; color: {MUTED}; }}

    .stApp h1, .stApp h3, .hero-name, .hero-price, .hero-stat .v, .brand-name,
    .stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricValue"] * {{ font-family: {FONT_NUM} !important; }}
    [data-testid="stSegmentedControl"] button p {{ font-size: 13px; }}

    /* Marque dans la barre latérale */
    .brand {{ display: flex; align-items: center; gap: 10px; margin: 0 0 24px 0; }}
    .brand-mark {{ width: 22px; height: 22px; border-radius: 6px; background: {SKY}; position: relative; flex: none; }}
    .brand-mark::after {{
        content: ""; position: absolute; left: 5px; right: 5px; bottom: 5px; height: 8px;
        border-left: 2px solid {SIDEBAR}; border-bottom: 2px solid {SIDEBAR};
    }}
    .brand-name {{ font-size: 15px; font-weight: 600; color: {TEXT}; }}
    .brand-sub {{ font-size: 12px; color: {MUTED}; }}

    /* Bandeau de l'entreprise : le moment fort de l'écran */
    .st-key-hero_box {{
        background: {HERO}; border: 1px solid {HAIRLINE}; border-radius: 16px; padding: 28px 24px 28px 32px;
        margin: 8px 0 16px 0; box-shadow: inset 0 1px 0 rgba(255,255,255,0.06);
        animation: rise 480ms cubic-bezier(0.22, 1, 0.36, 1) both;
    }}
    .st-key-hero_box [data-testid="stHorizontalBlock"] {{ align-items: flex-start; }}
    .hero {{ display: grid; grid-template-columns: 1.3fr 1fr; gap: 32px; align-items: end; }}
    .hero-top {{ display: flex; align-items: center; gap: 12px; margin-bottom: 4px; }}
    .ticker {{
        font-size: 12px; font-weight: 500; color: {HERO_TEXT_2}; border: 1px solid {HERO_LINE};
        border-radius: 6px; padding: 2px 8px;
    }}
    .hero-name {{ font-size: 22px; font-weight: 500; color: {HERO_TEXT}; }}
    .hero-meta {{ font-size: 13px; color: {HERO_MUTED}; margin-bottom: 20px; }}
    .hero-price {{ font-size: 48px; line-height: 1; font-weight: 500; color: {HERO_TEXT}; letter-spacing: -0.02em; }}
    .hero-price .cur {{ font-size: 18px; color: {HERO_TEXT_2}; letter-spacing: 0; margin-left: 6px; }}
    .hero-change {{ display: flex; flex-wrap: wrap; gap: 8px 20px; margin-top: 12px; font-size: 14px; color: {HERO_TEXT_2}; }}
    .hero-change b {{ font-weight: 500; }}
    .hero .up {{ color: {HERO_GOOD}; }}
    .hero .down {{ color: {HERO_BAD}; }}
    .up {{ color: {GOOD}; }}
    .down {{ color: {BAD}; }}
    .hero-stats {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1px; background: {HERO_LINE};
                   border-radius: 12px; overflow: hidden; }}
    .hero-stat {{ background: {HERO}; padding: 12px 16px; }}
    .hero-stat .l {{ font-size: 12px; color: {HERO_MUTED}; }}
    .hero-stat .v {{ font-size: 18px; font-weight: 500; color: {HERO_TEXT}; margin-top: 2px; }}

    /* Cartes de chiffres */
    [data-testid="stMetric"] {{
        background: {CARD}; border: 1px solid {HAIRLINE}; border-radius: 12px; padding: 16px 20px;
        transition: border-color 160ms cubic-bezier(0.22, 1, 0.36, 1);
    }}
    [data-testid="stMetric"]:hover {{ border-color: {HAIRLINE_HOVER}; }}
    [data-testid="stMetricLabel"] p {{ font-size: 13px; color: {TEXT_2}; }}
    .stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricValue"] * {{
        font-size: 28px !important; line-height: 34px !important; font-weight: 500 !important; color: {TEXT} !important;
    }}
    [data-testid="stMetricDelta"] {{ font-size: 13px; }}

    /* Onglets */
    [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {HAIRLINE}; }}
    button[data-baseweb="tab"] p {{ font-size: 14px; font-weight: 500; color: {TEXT_2}; transition: color 160ms; }}
    button[data-baseweb="tab"][aria-selected="true"] p {{ color: {TEXT}; }}
    button[data-baseweb="tab"]:hover p {{ color: {TEXT}; }}
    [data-baseweb="tab-highlight"] {{ background-color: {SKY}; }}
    [data-baseweb="tab-panel"] {{ animation: fade 260ms cubic-bezier(0.22, 1, 0.36, 1) both; }}

    /* Blocs graphiques */
    [data-testid="stPlotlyChart"] {{ background: {CARD}; border: 1px solid {HAIRLINE}; border-radius: 12px; overflow: hidden; }}
    .stApp button[kind*="primary"] p {{ color: {BTN_TEXT} !important; font-weight: 500; }}

    /* Note de synthèse */
    .note {{ background: {CARD}; border: 1px solid {HAIRLINE}; border-radius: 12px; padding: 20px; }}
    .note-title {{ font-size: 13px; color: {MUTED}; margin-bottom: 8px; }}
    .note-line {{
        display: flex; gap: 12px; align-items: baseline; padding: 10px 0;
        border-top: 1px solid {HAIRLINE}; font-size: 14px; line-height: 22px; color: {TEXT};
    }}
    .note-line:first-of-type {{ border-top: none; }}
    .note-foot {{ font-size: 12px; color: {MUTED}; margin-top: 12px; }}

    .dot {{ width: 8px; height: 8px; border-radius: 4px; flex: none; display: inline-block; transform: translateY(-1px); }}
    .dot.good {{ background: {GOOD}; }}
    .dot.warn {{ background: {WARN}; }}
    .dot.bad {{ background: {BAD}; }}
    .dot.neutral {{ background: {MUTED}; }}
    .status {{ display: inline-flex; align-items: center; gap: 8px; white-space: nowrap; }}

    /* Tableau de diagnostic */
    .diag-wrap {{ background: {CARD}; border: 1px solid {HAIRLINE}; border-radius: 12px; padding: 4px 8px; }}
    table.diag {{ width: 100%; border-collapse: collapse; border: none; }}
    table.diag th, table.diag td {{ border-left: none !important; border-right: none !important; border-top: none !important; }}
    table.diag th {{ text-align: left; font-weight: 500; font-size: 13px; color: {MUTED};
                     padding: 10px 12px; border-bottom: 1px solid {HAIRLINE} !important; }}
    table.diag td {{ padding: 12px; border-bottom: 1px solid {HAIRLINE} !important; font-size: 14px; color: {TEXT}; vertical-align: top; }}
    table.diag tr:last-child td {{ border-bottom: none !important; }}
    table.diag td.num {{ text-align: right; white-space: nowrap; }}
    table.diag td.desc {{ color: {TEXT_2}; }}

    .guide {{ background: {CARD}; border: 1px solid {HAIRLINE}; border-radius: 12px; padding: 16px 20px; }}
    .guide p {{ font-size: 13px !important; line-height: 20px !important; color: {TEXT_2} !important; margin: 0 0 8px 0; }}
    .guide b {{ font-weight: 500; color: {TEXT}; }}

    /* Composants natifs de Streamlit, adaptés au thème choisi */
    .stApp [data-testid="stWidgetLabel"] p {{ color: {TEXT}; }}
    .stApp [data-testid="stTextInputRootElement"], .stApp [data-testid="stSelectbox"] [role="group"],
    .stApp [data-baseweb="input"], .stApp [data-baseweb="select"] > div {{
        background: {CARD} !important; border-color: {HAIRLINE_HOVER} !important;
    }}
    .stApp [data-testid="stTextInputRootElement"]:focus-within, .stApp [data-testid="stSelectbox"] [role="group"]:focus-within {{
        border-color: {SKY} !important;
    }}
    .stApp input {{ color: {TEXT} !important; -webkit-text-fill-color: {TEXT}; background: transparent !important; }}
    .stApp [data-testid="stSelectbox"] svg {{ fill: {TEXT_2}; color: {TEXT_2}; }}
    [role="listbox"] {{ background: {CARD} !important; border-color: {HAIRLINE_HOVER} !important; }}
    [role="listbox"] [role="option"], [role="listbox"] [role="option"] * {{ color: {TEXT} !important; background: transparent; }}
    [role="listbox"] [role="option"][data-focused="true"], [role="listbox"] [role="option"][aria-selected="true"],
    [role="listbox"] [role="option"]:hover {{ background: {RAISED} !important; }}
    .stApp button[kind*="primary"] {{ background: {SKY} !important; border-color: {SKY} !important; }}
    .stApp button[kind*="primary"]:hover {{ filter: brightness(1.08); }}
    .stApp button[kind="secondary"] {{ background: {CARD} !important; border-color: {HAIRLINE_HOVER} !important; }}
    .stApp button[kind="secondary"] p {{ color: {TEXT} !important; }}
    .stApp button[kind="secondary"]:hover {{ border-color: {SKY} !important; }}
    .stApp [data-testid="stMultiSelect"] [role="group"], .stApp [data-testid="stMultiSelect"] > div > div {{
        background: {CARD} !important; border-color: {HAIRLINE_HOVER} !important;
    }}
    .stApp [data-testid="stMultiSelectTagsContainer"] [role="group"] > span {{
        background: {RAISED} !important; border: 1px solid {HAIRLINE_HOVER} !important; color: {TEXT} !important;
    }}
    .stApp [data-testid="stMultiSelectTagsContainer"] [role="group"] > span * {{ color: {TEXT} !important; fill: {TEXT_2} !important; }}
    .stApp [data-testid="stSlider"] [role="group"] > div > div:first-child {{ background: {SKY} !important; }}
    .stApp [data-testid="stSlider"] [role="group"] > div > div:nth-child(2) {{ background: {SKY} !important; border-color: {SKY} !important; }}
    .stApp [data-testid="stExpander"] details {{ background: {CARD}; border-color: {HAIRLINE}; }}
    .stApp [data-testid="stExpander"] summary p, .stApp [data-testid="stExpander"] summary svg {{ color: {TEXT}; fill: {TEXT}; }}
    .stApp [data-testid="stSliderThumbValue"], .stApp [data-testid="stSliderTickBarMin"], .stApp [data-testid="stSliderTickBarMax"] {{ color: {TEXT_2}; }}
    .stApp [data-testid="stHeader"] button, .stApp [data-testid="stHeader"] span {{ color: {TEXT_2}; }}
    .stApp hr {{ border-color: {HAIRLINE}; }}
    .stApp [data-testid="stSegmentedControl"] button, .stApp button[data-variant="segmented_control"] {{ background: {CARD} !important; border-color: {HAIRLINE_HOVER} !important; }}
    .stApp [data-testid="stSegmentedControl"] button p {{ color: {TEXT_2}; }}
    .stApp button[data-variant="segmented_control"][aria-checked="true"] {{ border-color: {SKY} !important; background: {RAISED} !important; }}
    .stApp button[data-variant="segmented_control"] p {{ color: {TEXT_2} !important; }}
    .stApp button[data-variant="segmented_control"][aria-checked="true"] p {{ color: {TEXT} !important; }}
    .stApp [data-testid="stSegmentedControl"] button[aria-checked="true"] p {{ color: {TEXT}; }}
    .stApp [data-testid="stTooltipIcon"] svg, .stApp [data-testid="stMetricLabel"] svg {{ color: {MUTED}; stroke: {MUTED}; }}

    /* Sélecteur de thème : des pastilles de couleur */
    .st-key-theme [role="radiogroup"] {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; }}
    .st-key-theme [role="radiogroup"] > div {{ width: auto; margin: 0; padding: 0; }}
    .st-key-theme label[data-testid="stRadioOption"] {{
        display: flex; flex-direction: column; align-items: center; gap: 6px; margin: 0; padding: 4px 0; cursor: pointer;
    }}
    .st-key-theme label[data-testid="stRadioOption"] > div {{ display: flex; flex-direction: column; align-items: center; }}
    .st-key-theme label[data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
    .st-key-theme label[data-testid="stRadioOption"]::before {{
        content: ""; width: 34px; height: 34px; border-radius: 17px; box-shadow: 0 0 0 1px {HAIRLINE_HOVER};
        transition: box-shadow 160ms cubic-bezier(0.22, 1, 0.36, 1);
    }}
    .st-key-theme label[data-testid="stRadioOption"]:hover::before {{ box-shadow: 0 0 0 2px {HAIRLINE_HOVER}; }}
    .st-key-theme [role="radiogroup"] > div[data-selected="true"] label::before {{ box-shadow: 0 0 0 2px {SIDEBAR}, 0 0 0 4px {SKY}; }}
    .st-key-theme label[data-testid="stRadioOption"] p {{ font-size: 11px; line-height: 14px; color: {TEXT_2}; text-align: center; }}
    .st-key-theme [role="radiogroup"] > div[data-selected="true"] p {{ color: {TEXT}; font-weight: 500; }}
{SWATCH_CSS}
    /* Tableaux faits maison (suivent le thème) */
    .tbl-wrap {{ background: {CARD}; border: 1px solid {HAIRLINE}; border-radius: 12px; padding: 4px 8px; overflow-x: auto; }}
    table.tbl {{ width: 100%; border-collapse: collapse; border: none; }}
    table.tbl th, table.tbl td {{ border-left: none !important; border-right: none !important; border-top: none !important; white-space: nowrap; }}
    table.tbl th {{ text-align: right; font-weight: 500; font-size: 12px; color: {MUTED}; padding: 10px 8px;
                    border-bottom: 1px solid {HAIRLINE} !important; }}
    table.tbl td {{ text-align: right; padding: 9px 8px; font-size: 13px; color: {TEXT}; border-bottom: 1px solid {HAIRLINE} !important; }}
    table.tbl th:first-child, table.tbl td:first-child {{ text-align: left; color: {TEXT_2}; }}
    table.tbl tr:last-child td {{ border-bottom: none !important; }}
    table.tbl tr.me td {{ color: {TEXT}; font-weight: 500; }}
    table.tbl tr.me td:first-child {{ box-shadow: inset 3px 0 0 {SKY}; color: {TEXT}; }}


    /* Pendant un chargement, l'ancienne analyse disparaît au profit du squelette */
    [data-testid="stMain"] .st-key-hero_box:has([data-stale="true"]),
    [data-testid="stMain"] [data-stale="true"] {{ display: none !important; }}
    /* Squelette de chargement */
    .skel {{ display: grid; gap: 16px; margin-top: 8px; }}
    .sk {{
        border: 1px solid {HAIRLINE}; border-radius: 12px;
        background: linear-gradient(90deg, {CARD} 0%, {RAISED} 50%, {CARD} 100%); background-size: 200% 100%;
        animation: shimmer 1.3s linear infinite;
    }}
    .sk-hero {{ height: 220px; border-radius: 16px; }}
    .sk-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }}
    .sk-card {{ height: 96px; }}
    .sk-chart {{ height: 360px; }}
    @keyframes shimmer {{ from {{ background-position: 100% 0; }} to {{ background-position: -100% 0; }} }}
    .stApp [data-testid="stProgress"] [role="progressbar"] > div > div > div {{ background: {SKY} !important; }}
    .stApp [data-testid="stProgress"] [role="progressbar"] > div > div {{ background: {RAISED} !important; }}
    .stApp [data-testid="stProgress"] p {{ color: {TEXT_2}; font-size: 13px; }}

    /* Pastille qui glisse sous l'option choisie */
    .st-key-price_view .stButtonGroup > div {{
        position: relative; display: inline-grid; grid-template-columns: 1fr 1fr; gap: 0;
        background: {CARD}; border: 1px solid {HAIRLINE_HOVER}; border-radius: 10px; padding: 3px;
    }}
    .st-key-price_view .stButtonGroup > div::before {{
        content: ""; position: absolute; top: 3px; bottom: 3px; left: 3px; width: calc(50% - 3px);
        background: {RAISED}; border: 1px solid {SKY}; border-radius: 8px;
        transition: transform 320ms cubic-bezier(0.22, 1, 0.36, 1);
    }}
    .st-key-price_view .stButtonGroup > div:has(button:nth-child(2)[aria-checked="true"])::before {{ transform: translateX(100%); }}
    .stApp .st-key-price_view button[data-variant="segmented_control"],
    .stApp .st-key-price_view button[data-variant="segmented_control"][aria-checked="true"] {{
        background: transparent !important; border: none !important; position: relative; z-index: 1; border-radius: 8px;
    }}
    .stApp .st-key-price_view button[data-variant="segmented_control"] p {{ transition: color 200ms; }}

    /* Menus qui s'ouvrent depuis leur champ */
    [role="listbox"] {{ transform-origin: top center; animation: menu-in 200ms cubic-bezier(0.22, 1, 0.36, 1) both; }}
    @keyframes menu-in {{ from {{ opacity: 0; transform: scale(0.96) translateY(-6px); }} to {{ opacity: 1; transform: none; }} }}

    /* Champs de recherche qui s'illuminent */
    .st-key-q_main [data-testid="stTextInputRootElement"], .st-key-q_peer [data-testid="stTextInputRootElement"] {{
        padding-left: 30px; transition: box-shadow 220ms cubic-bezier(0.22, 1, 0.36, 1), border-color 220ms;
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='{MUTED_ENC}' stroke-width='2' stroke-linecap='round'%3E%3Ccircle cx='11' cy='11' r='7'/%3E%3Cpath d='m20 20-3.5-3.5'/%3E%3C/svg%3E") !important;
        background-repeat: no-repeat !important; background-position: 10px center !important;
    }}
    .st-key-q_main [data-testid="stTextInputRootElement"]:focus-within,
    .st-key-q_peer [data-testid="stTextInputRootElement"]:focus-within {{
        box-shadow: 0 0 0 4px {ACCENT_SOFT}; border-color: {SKY} !important;
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='{SKY_ENC}' stroke-width='2' stroke-linecap='round'%3E%3Ccircle cx='11' cy='11' r='7'/%3E%3Cpath d='m20 20-3.5-3.5'/%3E%3C/svg%3E") !important;
    }}

    /* Cœur des favoris */
    .st-key-fav_on button, .st-key-fav_off button {{
        background: transparent !important; border: 1px solid {HERO_LINE} !important; border-radius: 20px !important;
        min-height: 40px; width: 40px; padding: 0 !important;
    }}
    .st-key-fav_on button p, .st-key-fav_off button p,
    .st-key-fav_on button span[data-testid="stIconMaterial"], .st-key-fav_off button span[data-testid="stIconMaterial"] {{ display: none; }}
    .st-key-fav_on button, .st-key-fav_off button {{ position: relative; }}
    .st-key-fav_on button::after, .st-key-fav_off button::after {{
        content: ""; position: absolute; inset: 0; background-repeat: no-repeat; background-position: center; background-size: 20px;
    }}
    .st-key-fav_off button::after {{ background-image: url("{HEART_OUTLINE}"); transition: transform 160ms; }}
    .st-key-fav_off button:hover::after {{ background-image: url("{HEART_HOVER}"); transform: scale(1.08); }}
    .st-key-fav_on button {{ border-color: {HERO_BAD} !important; }}
    .st-key-fav_on button::after {{ background-image: url("{HEART_FILLED}"); animation: liquid 560ms cubic-bezier(0.22, 1, 0.36, 1) both; }}
    @keyframes liquid {{
        0% {{ transform: scale(0.4); opacity: 0.4; }}
        45% {{ transform: scale(1.25); opacity: 1; }}
        70% {{ transform: scale(0.92); }}
        100% {{ transform: scale(1); }}
    }}
    .st-key-fav_list button {{ justify-content: flex-start; }}
    .st-key-fav_list button p {{ font-size: 13px; }}

    @keyframes rise {{ from {{ opacity: 0; transform: translateY(8px); }} to {{ opacity: 1; transform: none; }} }}
    @keyframes fade {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
    @media (prefers-reduced-motion: reduce) {{
        .st-key-hero_box, [data-baseweb="tab-panel"], .sk, [role="listbox"], .st-key-fav_on button {{ animation: none !important; }}
        .st-key-price_view .stButtonGroup > div::before {{ transition: none !important; }}
    }}
    @media (max-width: 900px) {{
        .hero {{ grid-template-columns: 1fr; }}
        .st-key-hero_box {{ padding: 20px; }}
        .hero-price {{ font-size: 36px; }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Chargement des données (mis en cache 1 h)
# ---------------------------------------------------------------------------
def _clean_index(series: pd.Series) -> pd.Series:
    """Retire le fuseau horaire pour pouvoir aligner des marchés différents."""
    idx = pd.to_datetime(series.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    series.index = idx.normalize()
    return series[~series.index.duplicated(keep="last")]


@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(ticker: str, period: str = "5y") -> pd.Series:
    hist = yf.Ticker(ticker).history(period=period, auto_adjust=True)
    if hist.empty:
        return pd.Series(dtype=float)
    return _clean_index(hist["Close"].astype(float))


@st.cache_data(ttl=3600, show_spinner=False)
def load_company(ticker: str):
    t = yf.Ticker(ticker)
    try:
        info = t.info or {}
    except Exception:
        info = {}
    try:
        inc, bs, cf = t.income_stmt, t.balance_sheet, t.cashflow
    except Exception:
        inc = bs = cf = pd.DataFrame()
    return info, inc, bs, cf


@st.cache_data(ttl=3600, show_spinner=False)
def load_ohlc(ticker: str, period: str = "6mo") -> pd.DataFrame:
    """Cours d'ouverture, plus haut, plus bas, clôture et volumes, pour les chandeliers."""
    hist = yf.Ticker(ticker).history(period=period, auto_adjust=False)
    if hist.empty:
        return pd.DataFrame()
    idx = pd.to_datetime(hist.index)
    hist.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    return hist[["Open", "High", "Low", "Close", "Volume"]].dropna()


# ---------------------------------------------------------------------------
# Calculs
# ---------------------------------------------------------------------------
def get_row(df: pd.DataFrame, *names: str):
    """Renvoie la première ligne disponible parmi `names`, indexée par année."""
    if df is None or df.empty:
        return None
    for name in names:
        if name in df.index:
            s = pd.to_numeric(df.loc[name], errors="coerce").dropna()
            if not s.empty:
                s.index = pd.to_datetime(s.index).year
                return s.groupby(level=0).last().sort_index()
    return None


def safe_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    return out.replace([np.inf, -np.inf], np.nan) if isinstance(out, pd.Series) else out


def build_financials(inc, bs, cf) -> pd.DataFrame:
    rows = {
        "Chiffre d'affaires": get_row(inc, "Total Revenue", "Operating Revenue"),
        "Marge brute": get_row(inc, "Gross Profit"),
        "Résultat opérationnel": get_row(inc, "Operating Income", "EBIT"),
        "EBITDA": get_row(inc, "EBITDA", "Normalized EBITDA"),
        "Résultat net": get_row(inc, "Net Income", "Net Income Common Stockholders"),
        "Dette totale": get_row(bs, "Total Debt"),
        "Trésorerie": get_row(
            bs, "Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"
        ),
        "Capitaux propres": get_row(bs, "Stockholders Equity", "Common Stock Equity"),
        "Actifs courants": get_row(bs, "Current Assets"),
        "Passifs courants": get_row(bs, "Current Liabilities"),
        "Free cash flow": get_row(cf, "Free Cash Flow"),
    }
    fin = pd.DataFrame({k: v for k, v in rows.items() if v is not None})
    if fin.empty:
        return fin

    def col(name):
        return fin[name] if name in fin else pd.Series(np.nan, index=fin.index)

    fin["Marge brute %"] = safe_div(col("Marge brute"), col("Chiffre d'affaires"))
    fin["Marge opérationnelle %"] = safe_div(col("Résultat opérationnel"), col("Chiffre d'affaires"))
    fin["Marge nette %"] = safe_div(col("Résultat net"), col("Chiffre d'affaires"))
    fin["ROE %"] = safe_div(col("Résultat net"), col("Capitaux propres"))
    fin["Dette nette"] = col("Dette totale") - col("Trésorerie")
    fin["Dette nette / EBITDA"] = safe_div(fin["Dette nette"], col("EBITDA"))
    fin["Dette / Capitaux propres"] = safe_div(col("Dette totale"), col("Capitaux propres"))
    fin["Ratio de liquidité"] = safe_div(col("Actifs courants"), col("Passifs courants"))
    return fin.sort_index()


def income_bridge(inc: pd.DataFrame):
    """Étapes de la cascade du dernier exercice : du chiffre d'affaires au résultat net."""
    rev = get_row(inc, "Total Revenue", "Operating Revenue")
    gp = get_row(inc, "Gross Profit")
    op = get_row(inc, "Operating Income", "EBIT")
    pre = get_row(inc, "Pretax Income")
    tax = get_row(inc, "Tax Provision")
    ni = get_row(inc, "Net Income", "Net Income Common Stockholders")
    if rev is None or op is None or ni is None:
        return None
    year = rev.index[-1]
    val = lambda s: s.get(year) if s is not None and year in s.index else None
    R, GP, OP, PRE, TAX, NI = (val(x) for x in (rev, gp, op, pre, tax, ni))
    if None in (R, OP, NI):
        return None
    steps = [("Chiffre<br>d'affaires", R, "absolute")]
    if GP is not None:
        steps += [("Coût<br>des ventes", GP - R, "relative"), ("Autres<br>charges", OP - GP, "relative")]
    else:
        steps += [("Charges<br>d'exploitation", OP - R, "relative")]
    steps.append(("Résultat<br>d'exploit.", OP, "total"))
    if PRE is not None and TAX is not None:
        steps += [("Résultat<br>financier", PRE - OP, "relative"), ("Impôts", -TAX, "relative")]
        other = NI - (PRE - TAX)
    else:
        other = NI - OP
    if abs(other) > 0.005 * abs(R):
        steps.append(("Minoritaires<br>et autres", other, "relative"))
    steps.append(("Résultat<br>net", NI, "total"))
    return year, steps


def monthly_returns(prices: pd.Series) -> pd.DataFrame:
    """Rendement de chaque mois, en %, sous forme d'un tableau années x mois."""
    m = prices.resample("ME").last().pct_change().dropna() * 100
    if len(m) < 3:
        return pd.DataFrame()
    df = pd.DataFrame({"y": m.index.year, "m": m.index.month, "r": m.values})
    return df.pivot(index="y", columns="m", values="r").reindex(columns=range(1, 13))


def risk_metrics(prices: pd.Series, bench: pd.Series):
    r = prices.pct_change().dropna()
    if len(r) < 30:
        return None, None
    cum = (1 + r).cumprod()
    drawdown = cum / cum.cummax() - 1
    var95 = -np.percentile(r, 5)
    tail = r[r <= -var95]

    beta = np.nan
    if bench is not None and not bench.empty:
        both = pd.concat([r, bench.pct_change()], axis=1, join="inner").dropna()
        if len(both) > 30 and both.iloc[:, 1].var() > 0:
            beta = both.cov().iloc[0, 1] / both.iloc[:, 1].var()

    metrics = {
        "Rendement annualisé": cum.iloc[-1] ** (TRADING_DAYS / len(r)) - 1,
        "Volatilité annualisée": r.std() * np.sqrt(TRADING_DAYS),
        "Bêta": beta,
        "Perte max. historique": drawdown.min(),
        "VaR 95 % (1 jour)": var95,
        "Expected Shortfall 95 %": -tail.mean() if not tail.empty else np.nan,
    }
    return metrics, drawdown


def cagr(series: pd.Series):
    s = series.dropna()
    if len(s) < 2 or s.iloc[0] <= 0 or s.iloc[-1] <= 0:
        return np.nan
    years = s.index[-1] - s.index[0]
    return (s.iloc[-1] / s.iloc[0]) ** (1 / years) - 1 if years > 0 else np.nan


def default_benchmark(ticker: str) -> str:
    t = ticker.upper()
    if t.endswith(".PA"):
        return "CAC 40 (France)"
    if t.endswith((".DE", ".F")):
        return "DAX (Allemagne)"
    if t.endswith(".L"):
        return "FTSE 100 (Royaume-Uni)"
    if t.endswith((".AS", ".MI", ".MC", ".BR")):
        return "Euro Stoxx 50 (Zone euro)"
    return "S&P 500 (États-Unis)"


# ---------------------------------------------------------------------------
# Mise en forme
# ---------------------------------------------------------------------------
def fmt_money(x, cur=""):
    if x is None or pd.isna(x):
        return "n.d."
    sign = "-" if x < 0 else ""
    x = abs(x)
    for div, unit in ((1e12, "Bn"), (1e9, "Md"), (1e6, "M"), (1e3, "k")):
        if x >= div:
            return f"{sign}{x / div:,.1f} {unit} {cur}".replace(",", " ").replace(".", ",").strip()
    return f"{sign}{x:,.2f} {cur}".replace(",", " ").replace(".", ",").strip()


def fmt_pct(x):
    return "n.d." if x is None or pd.isna(x) else f"{x * 100:,.1f} %".replace(".", ",")


def fmt_num(x, dec=2):
    return "n.d." if x is None or pd.isna(x) else f"{x:,.{dec}f}".replace(",", " ").replace(".", ",")


def fmt_mult(x):
    return "n.d." if x is None or pd.isna(x) else fmt_num(x, 1) + "x"




def style_fig(fig, height=320, legend=True):
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=28, t=20, b=20),
        font=dict(family=FONT_NUM, size=12, color=TEXT_2),
        showlegend=legend,
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font=dict(size=12, color=TEXT_2),
                    bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=RAISED, bordercolor=HAIRLINE_HOVER, font=dict(family=FONT_NUM, size=12, color=TEXT)),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        bargap=0.35,
        hovermode="x unified",
    )
    axis = dict(gridcolor=GRID, linecolor=GRID, zeroline=False, showline=False,
                tickfont=dict(size=12, color=MUTED), title_font=dict(size=12, color=MUTED))
    fig.update_xaxes(**axis, showgrid=False, showspikes=True, spikecolor=HAIRLINE_HOVER, spikethickness=1,
                     spikedash="solid", spikemode="across")
    fig.update_yaxes(**axis)
    return fig


def area_fill(hex_color: str, top: float = 0.30, invert: bool = False):
    """Dégradé vertical sous une courbe, de la couleur vers la transparence."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    stops = [f"rgba({r},{g},{b},0)", f"rgba({r},{g},{b},{top})"]
    if invert:
        stops.reverse()
    return dict(type="vertical", colorscale=[[0, stops[0]], [1, stops[1]]])

def money_scale(values) -> tuple[float, str]:
    """Choisit l'unité d'affichage des montants dans les graphiques."""
    m = np.nanmax(np.abs(pd.concat(values).astype(float))) if values else 0
    if m >= 1e9:
        return 1e9, "milliards"
    if m >= 1e6:
        return 1e6, "millions"
    return 1, ""


def html_table(df: pd.DataFrame, index: bool = True, highlight: str | None = None) -> str:
    """Tableau HTML aux couleurs du thème (les tableaux natifs de Streamlit ne suivent pas le thème)."""
    cols = ([""] if index else []) + [str(c) for c in df.columns]
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    rows = ""
    for idx, row in df.iterrows():
        cells = ([str(idx)] if index else []) + ["" if pd.isna(v) else str(v) for v in row.values]
        cls = ' class="me"' if highlight is not None and highlight in cells else ""
        rows += f"<tr{cls}>" + "".join(f"<td>{html.escape(c)}</td>" for c in cells) + "</tr>"
    return f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>'


def status_html(cls: str, label: str) -> str:
    return f'<span class="status"><span class="dot {cls}"></span>{label}</span>'


def key_points(fin: pd.DataFrame, risk: dict | None):
    """Synthèse automatique : liste de (statut, texte)."""
    pts = []
    if not fin.empty:
        if "Chiffre d'affaires" in fin:
            g = cagr(fin["Chiffre d'affaires"])
            if not pd.isna(g):
                if g > 0.05:
                    pts.append(("good", f"Chiffre d'affaires en croissance soutenue, {fmt_pct(g)} par an"))
                elif g < 0:
                    pts.append(("warn", f"Chiffre d'affaires en recul, {fmt_pct(g)} par an"))
                else:
                    pts.append(("neutral", f"Chiffre d'affaires en croissance modérée, {fmt_pct(g)} par an"))
        nm = fin["Marge nette %"].dropna()
        if not nm.empty:
            if nm.iloc[-1] > 0.15:
                pts.append(("good", f"Rentabilité élevée, marge nette de {fmt_pct(nm.iloc[-1])}"))
            elif nm.iloc[-1] < 0.05:
                pts.append(("warn", f"Rentabilité faible, marge nette de {fmt_pct(nm.iloc[-1])}"))
        nd = fin["Dette nette"].dropna()
        lev = fin["Dette nette / EBITDA"].dropna()
        if not nd.empty and nd.iloc[-1] < 0:
            pts.append(("good", "Trésorerie supérieure à la dette, trésorerie nette positive"))
        elif not lev.empty:
            if lev.iloc[-1] > 3:
                pts.append(("warn", f"Endettement élevé, dette nette / EBITDA de {fmt_mult(lev.iloc[-1])}"))
            elif lev.iloc[-1] < 1.5:
                pts.append(("good", f"Endettement maîtrisé, dette nette / EBITDA de {fmt_mult(lev.iloc[-1])}"))
    if risk:
        if risk["Volatilité annualisée"] > 0.35:
            pts.append(("warn", f"Action très volatile, {fmt_pct(risk['Volatilité annualisée'])} par an"))
        b = risk["Bêta"]
        if not pd.isna(b):
            if b > 1.2:
                pts.append(("warn", f"Plus sensible que son indice de référence, bêta de {fmt_num(b)}"))
            elif b < 0.8:
                pts.append(("good", f"Moins sensible que son indice de référence, bêta de {fmt_num(b)}"))
        if risk["Perte max. historique"] < -0.5:
            pts.append(("warn", f"Jusqu'à {fmt_pct(-risk['Perte max. historique'])} de baisse sur la période"))
    return pts


def signal(value, good, bad, higher_is_better=True):
    if value is None or pd.isna(value):
        return "neutral", "n.d."
    if higher_is_better:
        if value >= good:
            return "good", "Solide"
        return ("bad", "Fragile") if value < bad else ("warn", "À surveiller")
    if value <= good:
        return "good", "Solide"
    return ("bad", "Fragile") if value > bad else ("warn", "À surveiller")




# ---------------------------------------------------------------------------
# Recherche d'entreprises par leur nom (moteur de recherche de Yahoo Finance)
# ---------------------------------------------------------------------------
MAIN_EXCHANGES = {"Paris", "NYSE", "NASDAQ", "XETRA", "London", "Amsterdam", "Milan", "Madrid", "Brussels",
                  "Swiss", "Tokyo", "Toronto", "Lisbon", "Dublin", "Stockholm", "Oslo", "Copenhagen", "Helsinki"}


@st.cache_data(ttl=86400, show_spinner=False)
def search_companies(query: str) -> list[dict]:
    """Sociétés cotées dont le nom ou le code correspond à la recherche, places principales en premier."""
    query = query.strip()
    if len(query) < 2:
        return []
    try:
        quotes = yf.Search(query, max_results=12, news_count=0, lists_count=0, recommended=0,
                           raise_errors=False).quotes or []
    except Exception:
        return []
    found = []
    for q in quotes:
        if q.get("quoteType") != "EQUITY" or not q.get("symbol"):
            continue
        found.append({
            "symbol": q["symbol"],
            "name": q.get("longname") or q.get("shortname") or q["symbol"],
            "exchange": q.get("exchDisp", ""),
        })
    found.sort(key=lambda c: 0 if c["exchange"] in MAIN_EXCHANGES else 1)
    return found


def short_label(c: dict) -> str:
    """Libellé court pour les étiquettes de concurrents."""
    name = c["name"].replace("L'", "").split(",")[0]
    for suffix in (" S.A.", " SA", " SE", " plc", " Inc.", " Inc", " AG", " N.V.", " Corporation", " Holdings"):
        name = name.replace(suffix, "")
    name = name.strip()
    return f"{name[:18].rstrip()}{'…' if len(name) > 18 else ''} ({c['symbol']})"


def company_label(c: dict) -> str:
    place = f", {c['exchange']}" if c.get("exchange") else ""
    return f"{c['name']} ({c['symbol']}{place})"


# Paramètres appliqués à l'analyse, conservés pendant la visite
DEFAULT_PEERS = {"RMS.PA": "Hermès (RMS.PA)", "KER.PA": "Kering (KER.PA)", "OR.PA": "L'Oréal (OR.PA)"}
ss = st.session_state
ss.setdefault("applied", dict(ticker="MC.PA", label="LVMH Moët Hennessy (MC.PA, Paris)",
                              peers=list(DEFAULT_PEERS), bench="Automatique", period="5y"))
ss.setdefault("peer_labels", dict(DEFAULT_PEERS))
ss.setdefault("peers_sel", list(DEFAULT_PEERS))
ss.setdefault("favs", {})  # sociétés suivies pendant la visite : code -> nom


def toggle_fav(symbol: str, label: str):
    if symbol in ss.favs:
        del ss.favs[symbol]
    else:
        ss.favs[symbol] = label


def open_fav(symbol: str, label: str):
    ss.applied = dict(ss.applied, ticker=symbol, label=label)


@st.fragment
def params_panel():
    """Fragment : taper une recherche ne recharge que la barre latérale. L'analyse se relance au clic sur Analyser."""
    q = st.text_input("Entreprise", key="q_main", placeholder="Nom ou code, par exemple Air Liquide",
                      help="Tape le nom de la société, puis choisis-la dans la liste")
    choice = None
    if q.strip():
        res = search_companies(q)
        if res:
            choice = st.selectbox("Confirmer la société", res, format_func=company_label, key="main_pick")
        else:
            st.caption("Aucune société trouvée. Essaie un autre nom ou son code boursier")
    else:
        st.caption(f"Analyse en cours : {ss.applied['label']}")

    pq = st.text_input("Ajouter un concurrent", key="q_peer", placeholder="Nom, par exemple Linde")
    if pq.strip():
        pres = search_companies(pq)
        if pres:
            pick = st.selectbox("Résultat de la recherche", pres, format_func=company_label, key="peer_pick")
            if st.button("Ajouter aux concurrents", width="stretch"):
                ss.peer_labels[pick["symbol"]] = short_label(pick)
                if pick["symbol"] not in ss.peers_sel and len(ss.peers_sel) < 4:
                    ss.peers_sel = ss.peers_sel + [pick["symbol"]]
        else:
            st.caption("Aucune société trouvée pour ce nom")
    st.multiselect("Concurrents retenus, 4 au maximum", options=list(ss.peer_labels), key="peers_sel",
                   format_func=lambda s: ss.peer_labels.get(s, s), max_selections=4)

    bench = st.selectbox(
        "Indice de référence", ["Automatique"] + list(BENCHMARKS), key="bench_sel",
        help="Sert au calcul du bêta et à la comparaison du cours. Automatique : selon la place de cotation",
    )
    per = st.select_slider("Période d'analyse boursière", ["1y", "2y", "3y", "5y"], value="5y", key="period_sel",
                           format_func=lambda p: "1 an" if p == "1y" else p.replace("y", " ans"))
    if st.button("Analyser", type="primary", width="stretch"):
        new = dict(ss.applied, bench=bench, period=per, peers=list(ss.peers_sel))
        if choice:
            new.update(ticker=choice["symbol"], label=company_label(choice))
        ss.applied = new
        st.rerun(scope="app")


with st.sidebar:
    st.markdown(
        '<div class="brand"><span class="brand-mark"></span><div>'
        '<div class="brand-name">Terminal d\'analyse</div>'
        '<div class="brand-sub">Sociétés cotées, profil financier et risque</div></div></div>',
        unsafe_allow_html=True,
    )
    params_panel()
    if ss.favs:
        with st.container(key="fav_list"):
            st.markdown("<p style='font-size:14px;margin:8px 0 4px'>Mes sociétés</p>", unsafe_allow_html=True)
            for sym, lab in ss.favs.items():
                st.button(lab, key=f"fav_go_{sym}", icon=":material/favorite:", width="stretch",
                          on_click=open_fav, args=(sym, lab))
    st.radio("Thème de l'interface", list(THEMES), key="theme", horizontal=True)
    st.caption("Données Yahoo Finance, mises en cache 1 heure")

ticker = ss.applied["ticker"]
period = ss.applied["period"]
bench_name = ss.applied["bench"]
if bench_name == "Automatique":
    bench_name = default_benchmark(ticker)
peers = [p for p in ss.applied["peers"] if p != ticker][:4]

# ---------------------------------------------------------------------------
# Chargement
# ---------------------------------------------------------------------------
if not ticker:
    st.info("Saisis le code d'une entreprise dans la barre latérale, puis clique sur Analyser")
    st.stop()

loading = st.empty()
with loading.container():
    bar = st.progress(0.05, text=f"Chargement des cours de {ticker}")
    st.markdown('<div class="skel"><div class="sk sk-hero"></div><div class="sk-row">'
                + '<div class="sk sk-card"></div>' * 4 + '</div><div class="sk sk-chart"></div></div>',
                unsafe_allow_html=True)
prices = load_prices(ticker, period)
bar.progress(0.4, text="Chargement des états financiers")
info, inc, bs, cf = load_company(ticker)
bar.progress(0.75, text=f"Chargement de l'indice {bench_name.split(' (')[0]}")
bench = load_prices(BENCHMARKS[bench_name], period)
bar.progress(1.0, text="Calcul des indicateurs")
loading.empty()

if prices.empty:
    st.title("Terminal d'analyse financière")
    st.error(
        f"Aucune donnée de cours trouvée pour « {ticker} ». Choisis une autre ligne dans la liste de "
        "recherche, de préférence la cotation principale (par exemple Paris pour une société française)."
    )
    st.stop()

name = info.get("longName") or info.get("shortName") or ticker
bench_short = bench_name.split(" (")[0]
price_cur = info.get("currency", "")
fin_cur = info.get("financialCurrency", price_cur)
fin = build_financials(inc, bs, cf)
risk, drawdown = risk_metrics(prices, bench)

# ---------------------------------------------------------------------------
# Bandeau de l'entreprise
# ---------------------------------------------------------------------------
day_chg = prices.iloc[-1] / prices.iloc[-2] - 1 if len(prices) > 1 else np.nan
per_chg = prices.iloc[-1] / prices.iloc[0] - 1
period_label = "1 an" if period == "1y" else period.replace("y", " ans")
dy = info.get("dividendYield")
if dy is not None and dy > 0.2:  # selon la version de yfinance, la valeur est en % ou en fraction
    dy = dy / 100


def change_html(value, label):
    if value is None or pd.isna(value):
        return f"<span>n.d. {label}</span>"
    cls, sign = ("up", "+") if value >= 0 else ("down", "")
    return f'<span><b class="{cls}">{sign}{fmt_pct(value)}</b> {label}</span>'


meta = ", ".join(x for x in [info.get("industry"), info.get("country")] if x)
price_txt = fmt_num(prices.iloc[-1], 2)
stats = [
    ("Capitalisation", fmt_money(info.get("marketCap"), price_cur)),
    ("PER, 12 derniers mois", fmt_num(info.get("trailingPE"), 1)),
    ("Rendement du dividende", fmt_pct(dy)),
    (f"Bêta face au {bench_short}", fmt_num(risk["Bêta"]) if risk else "n.d."),
]
stats_html = "".join(f'<div class="hero-stat"><div class="l">{l}</div><div class="v">{v}</div></div>' for l, v in stats)
hero_html = (
    f"""
    <div class="hero">
      <div>
        <div class="hero-top"><span class="hero-name">{html.escape(name)}</span><span class="ticker">{html.escape(ticker)}</span></div>
        <div class="hero-meta">{html.escape(meta)}</div>
        <div class="hero-price">{price_txt}<span class="cur">{html.escape(price_cur)}</span></div>
        <div class="hero-change">{change_html(day_chg, "sur la dernière séance")}{change_html(per_chg, "sur " + period_label)}</div>
      </div>
      <div class="hero-stats">{stats_html}</div>
    </div>
    """
)
with st.container(key="hero_box"):
    h_main, h_fav = st.columns([20, 1], gap="small")
    h_main.markdown(hero_html, unsafe_allow_html=True)
    is_fav = ticker in ss.favs
    fav_label = f"{(info.get('shortName') or name)[:24]} ({ticker})"
    h_fav.button("Retirer des favoris" if is_fav else "Ajouter aux favoris", key="fav_on" if is_fav else "fav_off",
                 icon=":material/favorite:", help="Retirer de Mes sociétés" if is_fav else "Ajouter à Mes sociétés",
                 on_click=toggle_fav, args=(ticker, fav_label))

tab_over, tab_perf, tab_solid, tab_risk, tab_peers = st.tabs(
    ["Vue d'ensemble", "Performance", "Solidité financière", "Risque boursier", "Comparaison"]
)

# ---------------------------------------------------------------------------
# 1. Vue d'ensemble
# ---------------------------------------------------------------------------
@st.fragment
def price_panel():
    """Fragment : changer d'affichage ne recharge que ce graphique."""
    views = ["Chandeliers, 6 mois", f"Comparé au {bench_short}"]
    view = st.segmented_control("Affichage du cours", views, default=views[0], label_visibility="collapsed",
                                key="price_view") or views[0]
    if view == views[0]:
        ohlc = load_ohlc(ticker, "6mo")
        if ohlc.empty:
            st.info("Cours détaillés indisponibles pour cette période")
            return
        st.markdown(f"### Séances des 6 derniers mois, en {price_cur}")
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.03)
        fig.add_trace(go.Candlestick(
            x=ohlc.index, open=ohlc["Open"], high=ohlc["High"], low=ohlc["Low"], close=ohlc["Close"], name="Cours",
            increasing=dict(line=dict(color=GOOD, width=1), fillcolor=GOOD),
            decreasing=dict(line=dict(color=BAD, width=1), fillcolor=BAD)), 1, 1)
        ma = ohlc["Close"].rolling(20).mean()
        fig.add_trace(go.Scatter(x=ohlc.index, y=ma, name="Moyenne mobile 20 jours", line=dict(color=SKY, width=1.8),
                                 hovertemplate="%{y:.2f}"), 1, 1)
        up = ohlc["Close"] >= ohlc["Open"]
        fig.add_trace(go.Bar(x=ohlc.index, y=ohlc["Volume"], name="Volume", marker_color=np.where(up, GOOD, BAD),
                             opacity=0.45, marker_line_width=0, hovertemplate="%{y:,.0f}"), 2, 1)
        fig = style_fig(fig, 420)
        fig.update_layout(xaxis_rangeslider_visible=False, bargap=0.25, hovermode="x unified")
        fig.update_xaxes(tickformat="%d/%m")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption("Bougie verte : clôture au-dessus de l'ouverture. Bougie rouge : clôture en dessous")
    else:
        st.markdown(f"### Cours comparé au {bench_short}, base 100")
        fig = go.Figure()
        rb = None
        if not bench.empty:
            b = bench[bench.index >= prices.index[0]]
            if not b.empty:
                rb = b / b.iloc[0] * 100
                fig.add_trace(go.Scatter(x=rb.index, y=rb, name=bench_short, line=dict(color=NEUTRAL_LINE, width=1.5),
                                         hovertemplate="%{y:.1f}"))
                fig.add_annotation(x=rb.index[-1], y=rb.iloc[-1], text=f"{rb.iloc[-1]:.0f}", xanchor="left", xshift=6,
                                   showarrow=False, font=dict(size=12, color=TEXT_2))
        rp = prices / prices.iloc[0] * 100
        fig.add_trace(go.Scatter(x=rp.index, y=rp, name=name, line=dict(color=SKY, width=2),
                                 fill="tozeroy", fillgradient=area_fill(SKY, 0.28), hovertemplate="%{y:.1f}"))
        fig.add_annotation(x=rp.index[-1], y=rp.iloc[-1], text=f"{rp.iloc[-1]:.0f}", xanchor="left", xshift=6,
                           showarrow=False, font=dict(size=12, color=TEXT))
        lo = min(rp.min(), rb.min()) if rb is not None else rp.min()
        hi = max(rp.max(), rb.max()) if rb is not None else rp.max()
        fig.update_yaxes(range=[lo * 0.92, hi * 1.04])
        st.plotly_chart(style_fig(fig, 420), width="stretch", config={"displayModeBar": False})


with tab_over:
    left, right = st.columns([2, 1], gap="medium")
    with left:
        price_panel()
    with right:
        st.markdown("### Note de synthèse")
        pts = key_points(fin, risk)
        if pts:
            lines = "".join(f'<div class="note-line"><span class="dot {c}"></span><span>{t}</span></div>' for c, t in pts)
        else:
            lines = '<div class="note-line">Pas assez de données pour établir une synthèse</div>'
        st.markdown(
            f'<div class="note"><div class="note-title">Points forts et points de vigilance</div>{lines}'
            f'<div class="note-foot">Établie automatiquement à partir de seuils indicatifs</div></div>',
            unsafe_allow_html=True,
        )

    if info.get("longBusinessSummary"):
        with st.expander("Description de l'activité, en anglais"):
            st.write(info["longBusinessSummary"])


def delta_pts(series: pd.Series):
    """Écart en points entre les deux derniers exercices, pour st.metric."""
    s = series.dropna()
    if len(s) < 2:
        return None
    d = (s.iloc[-1] - s.iloc[-2]) * 100
    return f"{'+' if d >= 0 else ''}{fmt_num(d, 1)} pt vs {s.index[-2]}"


# ---------------------------------------------------------------------------
# 2. Performance
# ---------------------------------------------------------------------------
with tab_perf:
    if fin.empty or "Chiffre d'affaires" not in fin:
        st.warning("États financiers indisponibles pour cette entreprise")
    else:
        years = [str(y) for y in fin.index]
        c1, c2, c3 = st.columns(3)
        c1.metric("Croissance annuelle moyenne du CA", fmt_pct(cagr(fin["Chiffre d'affaires"])),
                  help=f"De {years[0]} à {years[-1]}")
        c2.metric(f"Marge nette {years[-1]}", fmt_pct(fin["Marge nette %"].iloc[-1]), delta_pts(fin["Marge nette %"]))
        c3.metric(f"ROE {years[-1]}", fmt_pct(fin["ROE %"].iloc[-1]), delta_pts(fin["ROE %"]))

        bridge = income_bridge(inc)
        if bridge:
            b_year, steps = bridge
            div, unit = money_scale([pd.Series([v for _, v, _ in steps])])
            st.markdown(f"### Du chiffre d'affaires au résultat net en {b_year}, en {unit} de {fin_cur}".replace("en  de", "en"))
            labels = [fmt_num(v / div, 1) for _, v, _ in steps]
            fig = go.Figure(go.Waterfall(
                x=[n for n, _, _ in steps],
                y=[(0 if m == "total" else v / div) for _, v, m in steps],
                measure=[m for _, _, m in steps],
                text=labels, textposition="outside", textfont=dict(color=TEXT, size=12),
                increasing=dict(marker=dict(color=GOOD)), decreasing=dict(marker=dict(color=BAD)),
                totals=dict(marker=dict(color=SKY)),
                connector=dict(line=dict(color=HAIRLINE_HOVER, width=1, dash="dot")),
                hovertemplate="%{x}<br>%{text}<extra></extra>",
            ))
            fig = style_fig(fig, 360, legend=False)
            fig.update_layout(hovermode="closest", bargap=0.3)
            fig.update_xaxes(tickangle=0, showspikes=False)
            level, levels = 0.0, []
            for _, v, m in steps:
                level = v if m in ("absolute", "total") else level + v
                levels.append(level / div)
            fig.update_yaxes(range=[min(0, min(levels)) * 1.15, max(levels) * 1.14])
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            st.caption("En bleu les soldes, en rouge ce qui réduit le résultat, en vert ce qui l'augmente")

        left, right = st.columns([3, 2], gap="medium")
        with left:
            st.markdown("### Tableau détaillé")
            table = pd.DataFrame(index=years)
            for colname in ["Chiffre d'affaires", "Résultat opérationnel", "EBITDA", "Résultat net", "Free cash flow"]:
                if colname in fin:
                    table[colname] = [fmt_money(v, fin_cur) for v in fin[colname]]
            for colname in ["Marge brute %", "Marge opérationnelle %", "Marge nette %", "ROE %"]:
                table[colname.replace(" %", "")] = [fmt_pct(v) for v in fin[colname]]
            st.markdown(html_table(table.T), unsafe_allow_html=True)
        with right:
            st.markdown("### Évolution des marges, en %")
            fig = go.Figure()
            for colname, color, width in (("Marge brute %", NEUTRAL_LINE, 1.5),
                                          ("Marge opérationnelle %", SERIES[2], 2),
                                          ("Marge nette %", SKY, 2.5)):
                if fin[colname].notna().any():
                    fig.add_trace(go.Scatter(x=years, y=fin[colname] * 100, name=colname.replace(" %", ""),
                                             mode="lines+markers", line=dict(color=color, width=width, shape="spline"),
                                             marker=dict(size=8, line=dict(color=CARD, width=2)),
                                             hovertemplate="%{y:.1f} %"))
            st.plotly_chart(style_fig(fig, 300), width="stretch", config={"displayModeBar": False})

# ---------------------------------------------------------------------------
# 3. Solidité financière
# ---------------------------------------------------------------------------
with tab_solid:
    if fin.empty:
        st.warning("Bilan indisponible pour cette entreprise")
    else:
        last = fin.iloc[-1]
        last_year = fin.index[-1]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"Dette nette {last_year}", fmt_money(last.get("Dette nette"), fin_cur))
        c2.metric("Dette nette / EBITDA", fmt_mult(last.get("Dette nette / EBITDA")))
        c3.metric("Dette / capitaux propres", fmt_num(last.get("Dette / Capitaux propres")))
        c4.metric("Ratio de liquidité", fmt_num(last.get("Ratio de liquidité")))

        st.markdown("### Diagnostic")
        diag_rows = [
            ("Dette nette / EBITDA", fmt_mult(last.get("Dette nette / EBITDA")),
             signal(last.get("Dette nette / EBITDA"), 1.5, 3, higher_is_better=False),
             "Années de résultat d'exploitation nécessaires pour rembourser la dette"),
            ("Dette / capitaux propres", fmt_num(last.get("Dette / Capitaux propres")),
             signal(last.get("Dette / Capitaux propres"), 0.5, 1.5, higher_is_better=False),
             "Poids de la dette face aux fonds apportés par les actionnaires"),
            ("Ratio de liquidité", fmt_num(last.get("Ratio de liquidité")),
             signal(last.get("Ratio de liquidité"), 1.2, 1.0),
             "Capacité à payer les dettes à court terme avec les actifs à court terme"),
        ]
        body = "".join(
            f"<tr><td>{n}</td><td class='num'>{v}</td><td>{status_html(*s)}</td><td class='desc'>{d}</td></tr>"
            for n, v, s, d in diag_rows
        )
        st.markdown(
            "<div class='diag-wrap'><table class='diag'><thead><tr><th>Indicateur</th><th style='text-align:right'>Valeur</th>"
            f"<th>Lecture</th><th>Ce que ça mesure</th></tr></thead><tbody>{body}</tbody></table></div>",
            unsafe_allow_html=True,
        )
        st.caption("Seuils indicatifs, à adapter au secteur : une banque ou une foncière s'analyse autrement")

        years = [str(y) for y in fin.index]
        div, unit = money_scale([fin[c] for c in ("Dette totale", "Trésorerie", "Dette nette") if c in fin])
        st.markdown(f"### Dette, trésorerie et dette nette, en {unit} de {fin_cur}".replace("en  de", "en"))
        fig = go.Figure()
        if "Dette totale" in fin:
            fig.add_trace(go.Bar(x=years, y=fin["Dette totale"] / div, name="Dette totale", marker_color=SERIES[1],
                                 marker_cornerradius=4, hovertemplate="%{y:,.1f}"))
        if "Trésorerie" in fin:
            fig.add_trace(go.Bar(x=years, y=fin["Trésorerie"] / div, name="Trésorerie", marker_color=SERIES[2],
                                 marker_cornerradius=4, hovertemplate="%{y:,.1f}"))
        if fin["Dette nette"].notna().any():
            fig.add_trace(go.Scatter(x=years, y=fin["Dette nette"] / div, name="Dette nette", mode="lines+markers",
                                     line=dict(color=TEXT, width=2), marker=dict(size=8, line=dict(color=CARD, width=2)),
                                     hovertemplate="%{y:,.1f}"))
        fig.update_layout(barmode="group", bargroupgap=0.08)
        st.plotly_chart(style_fig(fig, 320), width="stretch", config={"displayModeBar": False})

# ---------------------------------------------------------------------------
# 4. Risque boursier
# ---------------------------------------------------------------------------
with tab_risk:
    if risk is None:
        st.warning("Historique de cours trop court pour calculer les indicateurs de risque")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Rendement annualisé", fmt_pct(risk["Rendement annualisé"]))
        c2.metric("Volatilité annualisée", fmt_pct(risk["Volatilité annualisée"]))
        c3.metric(f"Bêta face au {bench_short}", fmt_num(risk["Bêta"]))
        c4, c5, c6 = st.columns(3)
        c4.metric("Perte maximale historique", fmt_pct(risk["Perte max. historique"]))
        c5.metric("VaR 95 %, 1 jour", fmt_pct(risk["VaR 95 % (1 jour)"]))
        c6.metric("Expected Shortfall 95 %", fmt_pct(risk["Expected Shortfall 95 %"]))

        st.markdown("### Baisse depuis le dernier sommet, en %")
        fig = go.Figure(go.Scatter(x=drawdown.index, y=drawdown * 100, fill="tozeroy", name="Baisse",
                                   line=dict(color=BAD, width=1.5), fillgradient=area_fill(BAD, 0.35, invert=True),
                                   hovertemplate="%{y:.1f} %"))
        worst = drawdown.idxmin()
        fig.add_annotation(x=worst, y=drawdown.min() * 100, text=f"{fmt_pct(drawdown.min())}",
                           showarrow=False, yshift=-14, font=dict(size=12, color=TEXT))
        st.plotly_chart(style_fig(fig, 320, legend=False), width="stretch", config={"displayModeBar": False})

        left, right = st.columns([3, 2], gap="medium")
        with left:
            st.markdown("### Rendements mensuels, en %")
            mr = monthly_returns(prices)
            if mr.empty:
                st.info("Période trop courte pour un calendrier mensuel")
            else:
                months = ["Jan", "Fév", "Mar", "Avr", "Mai", "Juin", "Juil", "Août", "Sep", "Oct", "Nov", "Déc"]
                text = [[("" if pd.isna(v) else f"{'+' if v >= 0 else ''}{fmt_num(v, 1)}") for v in row] for row in mr.values]
                zmax = float(np.nanpercentile(np.abs(mr.values), 95)) or 1
                fig = go.Figure(go.Heatmap(
                    z=mr.values, x=months, y=[str(y) for y in mr.index], zmid=0, zmin=-zmax, zmax=zmax,
                    colorscale=[[0, HEAT_NEG], [0.5, RAISED], [1, HEAT_POS]], xgap=3, ygap=3, showscale=False,
                    text=text, texttemplate="%{text}", textfont=dict(size=11, color=TEXT),
                    hovertemplate="%{x} %{y} : %{text} %<extra></extra>"))
                fig = style_fig(fig, 60 + 46 * len(mr), legend=False)
                fig.update_layout(hovermode="closest")
                fig.update_xaxes(side="top", showgrid=False, showspikes=False)
                fig.update_yaxes(autorange="reversed", showgrid=False)
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
                st.caption("Bleu : mois de hausse. Rouge : mois de baisse")
        with right:
            st.markdown("### Comment lire ces indicateurs")
            st.markdown(
                f"""
<div class="guide">
<p><b>Volatilité</b> : amplitude moyenne des variations du cours sur un an</p>
<p><b>Bêta</b> : sensibilité au marché. À 1,3, l'action bouge en moyenne 30 % plus fort que le {bench_short}</p>
<p><b>Perte maximale</b> : plus forte baisse entre un sommet et un creux sur la période</p>
<p><b>VaR 95 %</b> : perte journalière dépassée seulement un jour sur vingt, méthode historique</p>
<p><b>Expected Shortfall 95 %</b> : perte moyenne ces jours-là, donc dans les pires scénarios</p>
<p><b>Calendrier</b> : repère les mois de crise et la régularité des performances</p>
</div>
""",
                unsafe_allow_html=True,
            )

# ---------------------------------------------------------------------------
# 5. Comparaison avec les concurrents
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def peer_row(tk: str, bench_tk: str, period: str):
    info, _, _, _ = load_company(tk)
    px_ = load_prices(tk, period)
    rk, _ = risk_metrics(px_, load_prices(bench_tk, period)) if not px_.empty else (None, None)
    dte = info.get("debtToEquity")
    return {
        "Entreprise": info.get("shortName") or tk,
        "Ticker": tk,
        "Capitalisation": info.get("marketCap"),
        "Devise": info.get("currency", ""),
        "PER": info.get("trailingPE"),
        "Marge nette": info.get("profitMargins"),
        "ROE": info.get("returnOnEquity"),
        "Dette / capitaux propres": dte / 100 if dte is not None else None,
        "Volatilité": rk["Volatilité annualisée"] if rk else None,
        "Rendement": rk["Rendement annualisé"] if rk else None,
        "Bêta": rk["Bêta"] if rk else None,
        "Perte max.": rk["Perte max. historique"] if rk else None,
    }


PCT_METRICS = {"Marge nette", "ROE", "Volatilité", "Perte max."}


@st.fragment
def comparison_chart(comp: pd.DataFrame):
    """Fragment : changer d'indicateur ne recharge que ce graphique, pas toute la page."""
    pick, _ = st.columns([1, 2])
    metric = pick.selectbox(
        "Indicateur à comparer",
        ["Marge nette", "ROE", "PER", "Dette / capitaux propres", "Volatilité", "Bêta", "Perte max."],
    )
    vals = comp[metric].astype(float) * (100 if metric in PCT_METRICS else 1)
    colors = SERIES[: len(comp)]  # couleur fixe par entreprise, dans l'ordre de saisie
    st.markdown(f"### {metric}{', en %' if metric in PCT_METRICS else ''}")
    fig = go.Figure(go.Bar(x=comp["Entreprise"], y=vals, marker_color=colors, marker_cornerradius=4,
                           text=[fmt_num(v, 1) for v in vals], textposition="outside", cliponaxis=False,
                           textfont=dict(size=13, color=TEXT), hovertemplate="%{y:.2f}<extra></extra>"))
    fig.update_layout(hovermode="closest")
    fig = style_fig(fig, 320, legend=False)
    fig.update_layout(bargap=0.55)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


with tab_peers:
    if not peers:
        st.info("Ajoute des concurrents dans la barre latérale pour les comparer")
    else:
        with st.spinner("Chargement des concurrents"):
            rows = [peer_row(tk, BENCHMARKS[bench_name], period) for tk in [ticker] + peers]
        comp = pd.DataFrame(rows)
        st.markdown(f"### Rendement et risque sur {period_label}")
        fig = go.Figure()
        bench_rk, _ = risk_metrics(bench, bench) if not bench.empty else (None, None)
        if bench_rk:
            bx, by = bench_rk["Volatilité annualisée"] * 100, bench_rk["Rendement annualisé"] * 100
            vols = [v * 100 for v in comp["Volatilité"].dropna()] + [bx]
            x0, x1 = min(vols) * 0.75, max(vols) * 1.2
            fig.add_trace(go.Scatter(x=[x0, x1], y=[by / bx * x0, by / bx * x1], mode="lines", hoverinfo="skip",
                                     line=dict(color=HAIRLINE_HOVER, width=1, dash="dot")))
            fig.update_xaxes(range=[x0, x1])
            fig.add_trace(go.Scatter(x=[bx], y=[by], mode="markers+text", text=[bench_short], textposition="bottom center",
                                     marker=dict(symbol="diamond", size=12, color=NEUTRAL_LINE),
                                     textfont=dict(color=TEXT_2), hovertemplate="%{text}<extra></extra>"))
        caps = comp["Capitalisation"].astype(float)
        cmax = caps.max() if caps.notna().any() else 1
        for i, row in comp.iterrows():
            if pd.isna(row["Volatilité"]) or pd.isna(row["Rendement"]):
                continue
            size = 14 + 34 * np.sqrt((row["Capitalisation"] or 0) / cmax) if cmax else 18
            fig.add_trace(go.Scatter(
                x=[row["Volatilité"] * 100], y=[row["Rendement"] * 100], mode="markers+text",
                text=[row["Entreprise"]], textposition="top center", textfont=dict(color=TEXT),
                marker=dict(size=size, color=SERIES[i % len(SERIES)], opacity=0.88, line=dict(color=BG, width=2)),
                hovertemplate="%{text}<br>Volatilité %{x:.1f} %<br>Rendement %{y:.1f} %<extra></extra>"))
        fig = style_fig(fig, 380, legend=False)
        fig.update_layout(hovermode="closest")
        fig.update_xaxes(title=dict(text="Volatilité annualisée, en %", font=dict(size=12, color=MUTED)), showspikes=False, showgrid=True, gridcolor=GRID)
        fig.update_yaxes(title=dict(text="Rendement annualisé, en %", font=dict(size=12, color=MUTED)), zeroline=True, zerolinecolor=HAIRLINE_HOVER)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption(f"Taille des bulles : capitalisation. Au-dessus de la ligne pointillée, l'entreprise a mieux "
                   f"rémunéré son risque que le {bench_short}")

        comparison_chart(comp)

        display = comp.copy()
        display["Capitalisation"] = [fmt_money(v, c) for v, c in zip(comp["Capitalisation"], comp["Devise"])]
        for c in ["Marge nette", "ROE", "Volatilité", "Rendement", "Perte max."]:
            display[c] = display[c].map(fmt_pct)
        for c in ["PER", "Dette / capitaux propres", "Bêta"]:
            display[c] = display[c].map(lambda v: fmt_num(v, 2))
        st.markdown("### Tableau comparatif")
        st.markdown(html_table(display.drop(columns=["Devise"]), index=False, highlight=ticker), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
st.divider()
st.caption(
    "Projet personnel à visée pédagogique. Données Yahoo Finance, pouvant être incomplètes ou retardées. "
    "Ne constitue pas un conseil en investissement."
)
