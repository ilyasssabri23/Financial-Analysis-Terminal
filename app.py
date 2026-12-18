"""
Terminal d'analyse financière
Application Streamlit : profil financier et profil de risque d'une société cotée,
avec comparaison à ses concurrents. Données : Yahoo Finance (via yfinance).

Interface revue avec la méthode unslop de Damir Sokolovsky (@heydamir), CC BY 4.0.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

# ---------------------------------------------------------------------------
# Configuration et charte
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Terminal d'analyse financière", layout="wide")

NAVY = "#1F3A5F"        # couleur d'accent : l'entreprise analysée, les titres principaux
SKY_DARK = "#2471A3"    # bleu ciel assombri pour rester lisible en texte (petits titres)
SKY = "#5DADE2"         # bleu ciel : réservé aux graphiques
INK = "#111827"         # texte principal
INK_2 = "#4B5565"       # texte secondaire
MUTED = "#6B7487"       # légendes, méta
NEUTRAL_1 = "#CBD2DA"   # séries secondaires des graphiques
NEUTRAL_2 = "#9AA5B1"
GRID = "rgba(17,24,39,0.06)"
FONT = "IBM Plex Sans, -apple-system, Segoe UI, sans-serif"
MONO = "IBM Plex Mono, ui-monospace, SFMono-Regular, monospace"
TRADING_DAYS = 252

BENCHMARKS = {
    "CAC 40 (France)": "^FCHI",
    "Euro Stoxx 50 (Zone euro)": "^STOXX50E",
    "DAX (Allemagne)": "^GDAXI",
    "FTSE 100 (Royaume-Uni)": "^FTSE",
    "S&P 500 (États-Unis)": "^GSPC",
}

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

    .stApp p, .stApp li, .stApp label, .stApp td, .stApp th, .stApp input,
    .stApp h1, .stApp h2, .stApp h3, .stApp button p, .stApp [data-testid="stCaptionContainer"] {{
        font-family: {FONT};
    }}
    .block-container {{ padding-top: 64px; padding-bottom: 48px; max-width: 1440px; }}

    .stApp h1 {{ font-size: 32px; line-height: 1.15; font-weight: 500; color: {NAVY}; letter-spacing: -0.01em; padding: 0; }}
    .stApp h2 {{ font-size: 20px; font-weight: 500; color: {NAVY}; padding: 0; }}
    .stApp h3 {{ font-size: 15px; font-weight: 500; color: {SKY_DARK}; padding: 24px 0 8px 0; letter-spacing: 0; }}
    .stApp p, .stApp li {{ font-size: 14px; line-height: 22px; color: {INK}; }}
    [data-testid="stCaptionContainer"] p {{ font-size: 13px; color: {MUTED}; }}

    [data-testid="stMetricLabel"] p {{ font-size: 13px; color: {INK_2}; }}
    .stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricValue"] * {{
        font-family: {MONO} !important; font-size: 26px !important; line-height: 32px !important;
        font-weight: 500 !important; color: {INK} !important;
        font-variant-numeric: tabular-nums; letter-spacing: 0;
    }}
    [data-testid="stMetric"] {{
        border: 1px solid rgba(17,24,39,0.08); border-radius: 12px; padding: 16px 20px; background: #fff;
    }}

    button[data-baseweb="tab"] p {{ font-size: 14px; font-weight: 500; }}

    .note {{ border: 1px solid rgba(17,24,39,0.08); border-radius: 12px; padding: 20px; background: #fff; }}
    .note-title {{ font-size: 13px; color: {MUTED}; margin-bottom: 8px; }}
    .note-line {{
        display: flex; gap: 12px; align-items: baseline; padding: 10px 0;
        border-top: 1px solid rgba(17,24,39,0.06); font-size: 14px; line-height: 22px; color: {INK};
    }}
    .note-line:first-of-type {{ border-top: none; }}
    .note-foot {{ font-size: 12px; color: {MUTED}; margin-top: 12px; }}

    .dot {{ width: 8px; height: 8px; border-radius: 4px; flex: none; display: inline-block; transform: translateY(-1px); }}
    .dot.good {{ background: #16a34a; }}
    .dot.warn {{ background: #d97706; }}
    .dot.bad {{ background: #dc2626; }}
    .dot.neutral {{ background: {NEUTRAL_2}; }}
    .status {{ display: inline-flex; align-items: center; gap: 8px; white-space: nowrap; }}

    table.diag {{ width: 100%; border-collapse: collapse; border: none; }}
    table.diag th, table.diag td {{ border-left: none !important; border-right: none !important; border-top: none !important; }}
    table.diag th {{
        text-align: left; font-weight: 500; font-size: 13px; color: {MUTED};
        padding: 8px 12px; border-bottom: 1px solid rgba(17,24,39,0.08);
    }}
    table.diag td {{
        padding: 12px; border-bottom: 1px solid rgba(17,24,39,0.06); font-size: 14px; color: {INK}; vertical-align: top;
    }}
    table.diag td.num {{ font-family: {MONO}; font-variant-numeric: tabular-nums; text-align: right; white-space: nowrap; }}
    table.diag td.desc {{ color: {INK_2}; }}

    .guide {{ font-size: 13px; line-height: 20px; color: {INK_2}; }}
    .guide b {{ font-weight: 500; color: {INK}; }}
    .guide p {{ font-size: 13px !important; line-height: 20px !important; color: {INK_2} !important; margin: 0 0 8px 0; }}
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
        template="plotly_white",
        height=height,
        margin=dict(l=8, r=8, t=8, b=8),
        font=dict(family=FONT, size=13, color=INK_2),
        showlegend=legend,
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font=dict(size=12, color=INK_2)),
        hoverlabel=dict(font_family=MONO, font_size=12),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        bargap=0.35,
    )
    axis = dict(gridcolor=GRID, linecolor=GRID, zeroline=False,
                tickfont=dict(family=MONO, size=12, color=MUTED), title_font=dict(size=12, color=MUTED))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def money_scale(values) -> tuple[float, str]:
    """Choisit l'unité d'affichage des montants dans les graphiques."""
    m = np.nanmax(np.abs(pd.concat(values).astype(float))) if values else 0
    if m >= 1e9:
        return 1e9, "milliards"
    if m >= 1e6:
        return 1e6, "millions"
    return 1, ""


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
# Barre latérale
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Paramètres")
    ticker = st.text_input(
        "Code de l'entreprise",
        value="MC.PA",
        help="Code Yahoo Finance. Exemples : MC.PA (LVMH), TTE.PA (TotalEnergies), AIR.PA (Airbus), "
             "BNP.PA (BNP Paribas), AAPL (Apple)",
    ).strip().upper()
    peers_raw = st.text_input("Concurrents, séparés par des virgules", value="RMS.PA, KER.PA, OR.PA")
    peers = [p.strip().upper() for p in peers_raw.split(",") if p.strip() and p.strip().upper() != ticker]
    bench_names = list(BENCHMARKS)
    bench_name = st.selectbox(
        "Indice de référence",
        bench_names,
        index=bench_names.index(default_benchmark(ticker)),
        help="Sert au calcul du bêta et à la comparaison du cours",
    )
    period = st.select_slider(
        "Période d'analyse boursière", ["1y", "2y", "3y", "5y"], value="5y",
        format_func=lambda p: "1 an" if p == "1y" else p.replace("y", " ans"),
    )
    st.caption("Données Yahoo Finance, mises en cache 1 heure")

# ---------------------------------------------------------------------------
# Chargement
# ---------------------------------------------------------------------------
st.title("Terminal d'analyse financière")
st.caption("Profil financier et profil de risque d'une société cotée, comparé à ses concurrents")

if not ticker:
    st.info("Saisis le code d'une entreprise dans la barre latérale")
    st.stop()

with st.spinner(f"Chargement des données de {ticker}"):
    prices = load_prices(ticker, period)
    info, inc, bs, cf = load_company(ticker)
    bench = load_prices(BENCHMARKS[bench_name], period)

if prices.empty:
    st.error(
        f"Aucune donnée trouvée pour « {ticker} ». Vérifie le code sur finance.yahoo.com : "
        "les actions françaises se terminent par .PA, par exemple MC.PA."
    )
    st.stop()

name = info.get("longName") or info.get("shortName") or ticker
bench_short = bench_name.split(" (")[0]
price_cur = info.get("currency", "")
fin_cur = info.get("financialCurrency", price_cur)
fin = build_financials(inc, bs, cf)
risk, drawdown = risk_metrics(prices, bench)

st.header(f"{name} · {ticker}")
meta = " · ".join(x for x in [info.get("sector"), info.get("industry"), info.get("country")] if x)
if meta:
    st.caption(meta)

tab_over, tab_perf, tab_solid, tab_risk, tab_peers = st.tabs(
    ["Vue d'ensemble", "Performance", "Solidité financière", "Risque boursier", "Comparaison"]
)

# ---------------------------------------------------------------------------
# 1. Vue d'ensemble
# ---------------------------------------------------------------------------
with tab_over:
    dy = info.get("dividendYield")
    if dy is not None and dy > 0.2:  # selon la version de yfinance, la valeur est en % ou en fraction
        dy = dy / 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cours", fmt_money(prices.iloc[-1], price_cur))
    c2.metric("Capitalisation", fmt_money(info.get("marketCap"), price_cur))
    c3.metric("PER, 12 derniers mois", fmt_num(info.get("trailingPE"), 1))
    c4.metric("Rendement du dividende", fmt_pct(dy))

    left, right = st.columns([2, 1], gap="medium")
    with left:
        st.markdown(f"### Cours comparé au {bench_short}, base 100")
        fig = go.Figure()
        series = [(prices, name, NAVY, 2.25)]
        if not bench.empty:
            b = bench[bench.index >= prices.index[0]]
            if not b.empty:
                series.insert(0, (b, bench_short, NEUTRAL_2, 1.5))
        for s, label, color, width in series:
            rebased = s / s.iloc[0] * 100
            fig.add_trace(go.Scatter(x=rebased.index, y=rebased, name=label, line=dict(color=color, width=width),
                                     hovertemplate="%{y:.1f}<extra>" + label + "</extra>"))
            fig.add_annotation(x=rebased.index[-1], y=rebased.iloc[-1], text=f"{rebased.iloc[-1]:.0f}",
                               xanchor="left", xshift=6, showarrow=False,
                               font=dict(family=MONO, size=12, color=color))
        st.plotly_chart(style_fig(fig, 400), width="stretch")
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

# ---------------------------------------------------------------------------
# 2. Performance
# ---------------------------------------------------------------------------
with tab_perf:
    if fin.empty or "Chiffre d'affaires" not in fin:
        st.warning("États financiers indisponibles pour cette entreprise")
    else:
        years = [str(y) for y in fin.index]
        c1, c2, c3 = st.columns(3)
        c1.metric("Croissance annuelle moyenne du CA", fmt_pct(cagr(fin["Chiffre d'affaires"])))
        c2.metric(f"Marge nette {years[-1]}", fmt_pct(fin["Marge nette %"].iloc[-1]))
        c3.metric(f"ROE {years[-1]}", fmt_pct(fin["ROE %"].iloc[-1]))

        div, unit = money_scale([fin[c] for c in ("Chiffre d'affaires", "Résultat net") if c in fin])
        st.markdown(f"### Chiffre d'affaires et résultat net, en {unit} de {fin_cur}".replace("en  de", "en"))
        fig = go.Figure()
        fig.add_trace(go.Bar(x=years, y=fin["Chiffre d'affaires"] / div, name="Chiffre d'affaires", marker_color=NEUTRAL_1))
        if "Résultat net" in fin:
            fig.add_trace(go.Bar(x=years, y=fin["Résultat net"] / div, name="Résultat net", marker_color=NAVY))
        fig.update_layout(barmode="group")
        st.plotly_chart(style_fig(fig, 340), width="stretch")

        left, right = st.columns([3, 2], gap="medium")
        with left:
            st.markdown("### Tableau détaillé")
            table = pd.DataFrame(index=years)
            for colname in ["Chiffre d'affaires", "Résultat opérationnel", "EBITDA", "Résultat net", "Free cash flow"]:
                if colname in fin:
                    table[colname] = [fmt_money(v, fin_cur) for v in fin[colname]]
            for colname in ["Marge brute %", "Marge opérationnelle %", "Marge nette %", "ROE %"]:
                table[colname.replace(" %", "")] = [fmt_pct(v) for v in fin[colname]]
            st.dataframe(table.T, width="stretch")
        with right:
            st.markdown("### Évolution des marges, en %")
            fig = go.Figure()
            for colname, color, width in (("Marge brute %", NEUTRAL_1, 1.5),
                                          ("Marge opérationnelle %", NEUTRAL_2, 1.5),
                                          ("Marge nette %", NAVY, 2.25)):
                if fin[colname].notna().any():
                    fig.add_trace(go.Scatter(x=years, y=fin[colname] * 100, name=colname.replace(" %", ""),
                                             mode="lines+markers", line=dict(color=color, width=width),
                                             marker=dict(size=6)))
            st.plotly_chart(style_fig(fig, 280), width="stretch")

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
            "<table class='diag'><thead><tr><th>Indicateur</th><th style='text-align:right'>Valeur</th>"
            f"<th>Lecture</th><th>Ce que ça mesure</th></tr></thead><tbody>{body}</tbody></table>",
            unsafe_allow_html=True,
        )
        st.caption("Seuils indicatifs, à adapter au secteur : une banque ou une foncière s'analyse autrement")

        years = [str(y) for y in fin.index]
        div, unit = money_scale([fin[c] for c in ("Dette totale", "Trésorerie", "Dette nette") if c in fin])
        st.markdown(f"### Dette, trésorerie et dette nette, en {unit} de {fin_cur}".replace("en  de", "en"))
        fig = go.Figure()
        if "Dette totale" in fin:
            fig.add_trace(go.Bar(x=years, y=fin["Dette totale"] / div, name="Dette totale", marker_color=NEUTRAL_1))
        if "Trésorerie" in fin:
            fig.add_trace(go.Bar(x=years, y=fin["Trésorerie"] / div, name="Trésorerie", marker_color=NEUTRAL_2))
        if fin["Dette nette"].notna().any():
            fig.add_trace(go.Scatter(x=years, y=fin["Dette nette"] / div, name="Dette nette", mode="lines+markers",
                                     line=dict(color=NAVY, width=2.25), marker=dict(size=7)))
        fig.update_layout(barmode="group")
        st.plotly_chart(style_fig(fig, 320), width="stretch")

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
        fig = go.Figure(go.Scatter(x=drawdown.index, y=drawdown * 100, fill="tozeroy", name="Drawdown",
                                   line=dict(color=NAVY, width=1.5), fillcolor="rgba(31,58,95,0.10)",
                                   hovertemplate="%{y:.1f} %<extra></extra>"))
        worst = drawdown.idxmin()
        fig.add_annotation(x=worst, y=drawdown.min() * 100, text=f"{fmt_pct(drawdown.min())}",
                           showarrow=False, yshift=-12, font=dict(family=MONO, size=12, color=NAVY))
        st.plotly_chart(style_fig(fig, 320, legend=False), width="stretch")

        left, right = st.columns([3, 2], gap="medium")
        with left:
            st.markdown("### Rendements journaliers, en %")
            r = prices.pct_change().dropna() * 100
            cut = -risk["VaR 95 % (1 jour)"] * 100
            fig = go.Figure()
            fig.add_trace(go.Histogram(x=r[r > cut], nbinsx=70, marker_color=NEUTRAL_1, name="Jours ordinaires"))
            fig.add_trace(go.Histogram(x=r[r <= cut], nbinsx=20, marker_color=NAVY, name="5 % des pires jours"))
            fig.update_layout(barmode="overlay", bargap=0.05)
            st.plotly_chart(style_fig(fig, 260), width="stretch")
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
        "Bêta": rk["Bêta"] if rk else None,
        "Perte max.": rk["Perte max. historique"] if rk else None,
    }


with tab_peers:
    if not peers:
        st.info("Ajoute des concurrents dans la barre latérale pour les comparer")
    else:
        with st.spinner("Chargement des concurrents"):
            rows = [peer_row(tk, BENCHMARKS[bench_name], period) for tk in [ticker] + peers]
        comp = pd.DataFrame(rows)

        pick, _ = st.columns([1, 2])
        metric = pick.selectbox(
            "Indicateur à comparer",
            ["Marge nette", "ROE", "PER", "Dette / capitaux propres", "Volatilité", "Bêta", "Perte max."],
        )
        pct_metrics = {"Marge nette", "ROE", "Volatilité", "Perte max."}
        vals = comp[metric].astype(float) * (100 if metric in pct_metrics else 1)
        colors = [NAVY if t == ticker else NEUTRAL_1 for t in comp["Ticker"]]
        unit = " %" if metric in pct_metrics else ""
        st.markdown(f"### {metric}{', en %' if unit else ''}")
        fig = go.Figure(go.Bar(x=comp["Entreprise"], y=vals, marker_color=colors,
                               text=[fmt_num(v, 1) for v in vals], textposition="outside",
                               textfont=dict(family=MONO, size=12, color=INK_2)))
        st.plotly_chart(style_fig(fig, 320, legend=False), width="stretch")
        st.caption(f"{name} en bleu marine, concurrents en gris")

        display = comp.copy()
        display["Capitalisation"] = [fmt_money(v, c) for v, c in zip(comp["Capitalisation"], comp["Devise"])]
        for c in ["Marge nette", "ROE", "Volatilité", "Perte max."]:
            display[c] = display[c].map(fmt_pct)
        for c in ["PER", "Dette / capitaux propres", "Bêta"]:
            display[c] = display[c].map(lambda v: fmt_num(v, 2))
        st.markdown("### Tableau comparatif")
        st.dataframe(display.drop(columns=["Devise"]), hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
st.divider()
st.caption(
    "Projet personnel à visée pédagogique. Données Yahoo Finance, pouvant être incomplètes ou retardées. "
    "Ne constitue pas un conseil en investissement."
)
