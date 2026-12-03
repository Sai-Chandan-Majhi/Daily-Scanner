"""
Chartink Live Scanner  -  add several strategies (Chartink links or scan clauses), see today's matches.
Run:  streamlit run chartink_app.py
"""
import html
import json
import os
import re
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from bs4 import BeautifulSoup
from plotly.subplots import make_subplots

BASE = "https://chartink.com"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}

st.set_page_config(page_title="Chartink Live Scanner", page_icon="📈", layout="wide")


# ----------------------------------------------------------------- Chartink
def _csrf(soup):
    tag = soup.find("meta", {"name": "csrf-token"})
    if not tag:
        raise RuntimeError("Could not find Chartink CSRF token (site layout may have changed).")
    return tag["content"]


def _balanced_from(text: str, start: int):
    """Return text from `start` up to the matching closing parenthesis."""
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def extract_clause(page_html: str) -> str:
    """Find the scan clause inside a Chartink screener page, whatever tag/attribute holds it."""
    soup = BeautifulSoup(page_html, "html.parser")

    # 1) attribute literally named scan_clause (plain, vue ':' form, or dashed)
    for el in soup.find_all(True):
        for key in ("scan_clause", ":scan_clause", "scan-clause", ":scan-clause"):
            if el.has_attr(key) and el[key]:
                val = el[key]
                val = val if isinstance(val, str) else " ".join(val)
                val = html.unescape(val).strip().strip("'\"")
                if "{" in val:
                    return val

    # 2) structure-based: decode the whole page and look for "( {cash} (" style openings,
    #    then take everything up to the matching closing bracket. Works for attributes,
    #    inline JSON and JS strings alike.
    txt = html.unescape(page_html)
    txt = (txt.replace("\\u0022", '"').replace("\\u0027", "'")
              .replace("\\u003C", "<").replace("\\u003E", ">")
              .replace("\\/", "/").replace('\\"', '"'))
    cands = []
    for m in re.finditer(r"\(\s*\{[^{}]{1,40}\}\s*\(", txt):
        c = _balanced_from(txt, m.start())
        if c and len(c) > 20:
            cands.append(c.strip())
    if cands:
        return max(cands, key=len)

    raise ValueError("clause not found in page")


@st.cache_data(ttl=300, show_spinner=False)
def run_chartink(link: str = "", clause: str = "") -> tuple[pd.DataFrame, str]:
    s = requests.Session()
    s.headers.update(HEADERS)

    page_url = link.strip() if link.strip() else f"{BASE}/screener"
    r = s.get(page_url, timeout=25)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")

    if link.strip():
        try:
            clause = extract_clause(r.text)
        except ValueError:
            blocked = any(k in r.text for k in ("Just a moment", "cf-chl", "Attention Required"))
            raise RuntimeError(
                f"Could not find the scan clause on that page (HTTP {r.status_code}, "
                f"{len(r.text)} chars, {r.text.lower().count('clause')} mentions of 'clause'"
                f"{', Cloudflare check page received' if blocked else ''}). "
                "Use the 'Scan clause' tab instead - see the how-to on that tab."
            )
    clause = clause.strip()
    if not clause:
        raise RuntimeError("Empty scan clause.")

    token = _csrf(soup)
    resp = s.post(
        f"{BASE}/screener/process",
        data={"scan_clause": clause, "debug_clause": ""},
        headers={"X-CSRF-TOKEN": token, "X-Requested-With": "XMLHttpRequest",
                 "Referer": page_url, "Origin": BASE},
        timeout=40,
    )
    resp.raise_for_status()
    payload = resp.json()
    if "data" not in payload:
        raise RuntimeError(f"Chartink returned: {str(payload)[:300]}")

    df = pd.DataFrame(payload["data"])
    if df.empty:
        return df, clause
    df = df.rename(columns={"nsecode": "Symbol", "name": "Name", "per_chg": "% Chg",
                            "close": "Close", "volume": "Volume", "bsecode": "BSE"})
    keep = [c for c in ["Symbol", "Name", "% Chg", "Close", "Volume"] if c in df.columns]
    return df[keep].reset_index(drop=True), clause


# --------------------------------------------------------------- Indicators
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    up, dn = h.diff(), -l.diff()
    plus = np.where((up > dn) & (up > 0), up, 0.0)
    minus = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * pd.Series(plus, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / atr
    mdi = 100 * pd.Series(minus, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


FIB_RATIOS = (0, 0.236, 0.382, 0.5, 0.618, 0.786, 1)
FIB_COLORS = ["#ef4444", "#f97316", "#eab308", "#22c55e", "#14b8a6", "#3b82f6", "#a855f7"]


def fib_levels(df: pd.DataFrame, lookback: int = 90) -> dict:
    """Fibonacci retracement of the last `lookback` bars; direction = which swing came last."""
    w = df.tail(lookback)
    hi, lo = float(w["High"].max()), float(w["Low"].min())
    hi_dt, lo_dt = w["High"].idxmax(), w["Low"].idxmin()
    diff = hi - lo
    up = lo_dt < hi_dt  # low first, then high -> uptrend, retracement measured down from the high
    levels = {r: (hi - diff * r) if up else (lo + diff * r) for r in FIB_RATIOS}
    return {"levels": levels, "up": up, "hi": hi, "lo": lo, "hi_dt": hi_dt, "lo_dt": lo_dt,
            "start": w.index[0]}


@st.cache_data(ttl=900, show_spinner=False)
def price_history(symbol: str, period: str = "1y") -> pd.DataFrame:
    df = yf.download(f"{symbol}.NS", period=period, interval="1d",
                     auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def add_indicators(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    out = df.copy()
    out["RSI"], out["ADX"], out["vs 20DMA %"] = np.nan, np.nan, np.nan
    bar = st.progress(0.0, text="Fetching indicators...")
    n = min(limit, len(out))
    for i in range(n):
        try:
            h = price_history(out.at[i, "Symbol"])
            if len(h) > 30:
                out.at[i, "RSI"] = round(rsi(h["Close"]).iloc[-1], 1)
                out.at[i, "ADX"] = round(adx(h).iloc[-1], 1)
                out.at[i, "vs 20DMA %"] = round(
                    (h["Close"].iloc[-1] / h["Close"].rolling(20).mean().iloc[-1] - 1) * 100, 1)
        except Exception:
            pass
        bar.progress((i + 1) / n, text=f"Fetching indicators... {i + 1}/{n}")
    bar.empty()
    return out


def stock_chart(symbol: str, show_fib: bool, lookback: int = 90):
    full = price_history(symbol)
    h = full.tail(max(lookback + 20, 120))
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26],
                        vertical_spacing=0.04)
    fig.add_trace(go.Candlestick(x=h.index, open=h["Open"], high=h["High"], low=h["Low"],
                                 close=h["Close"], name=symbol), row=1, col=1)
    fig.add_trace(go.Scatter(x=h.index, y=h["Close"].rolling(20).mean(), name="20 DMA",
                             line=dict(width=1.2, color="#38bdf8")), row=1, col=1)
    fig.add_trace(go.Scatter(x=h.index, y=h["Close"].rolling(50).mean(), name="50 DMA",
                             line=dict(width=1.2, color="#f59e0b")), row=1, col=1)

    fib_df = None
    if show_fib:
        f = fib_levels(full, lookback)
        lv = f["levels"]
        x0, x1 = f["start"], h.index[-1]
        ratios = list(FIB_RATIOS)

        # shaded bands between consecutive levels
        for i in range(len(ratios) - 1):
            fig.add_shape(type="rect", xref="x", yref="y", x0=x0, x1=x1,
                          y0=lv[ratios[i]], y1=lv[ratios[i + 1]],
                          fillcolor=FIB_COLORS[i], opacity=0.07, line_width=0, layer="below")

        # solid coloured lines + readable labels at the right edge
        for r, col in zip(ratios, FIB_COLORS):
            fig.add_shape(type="line", xref="x", yref="y", x0=x0, x1=x1, y0=lv[r], y1=lv[r],
                          line=dict(color=col, width=1.6, dash="solid" if r in (0, 0.5, 0.618, 1) else "dash"))
            fig.add_annotation(xref="paper", yref="y", x=1.0, y=lv[r], xanchor="left", showarrow=False,
                               text=f"<b>{r * 100:.1f}%</b>  {lv[r]:,.1f}",
                               font=dict(color="white", size=12), bgcolor=col, borderpad=3,
                               opacity=0.95)

        # swing high / low markers
        fig.add_trace(go.Scatter(x=[f["hi_dt"], f["lo_dt"]], y=[f["hi"], f["lo"]], mode="markers+text",
                                 text=["Swing high", "Swing low"], textposition=["top center", "bottom center"],
                                 marker=dict(size=10, symbol=["triangle-down", "triangle-up"],
                                             color=["#ef4444", "#22c55e"], line=dict(width=1, color="white")),
                                 showlegend=False), row=1, col=1)

        cmp_ = float(full["Close"].iloc[-1])
        fib_df = pd.DataFrame({
            "Level": [f"{r * 100:.1f}%" for r in ratios],
            "Price": [round(lv[r], 2) for r in ratios],
            "vs CMP %": [round((lv[r] / cmp_ - 1) * 100, 2) for r in ratios],
        })
        fib_df.attrs["note"] = (f"{'Uptrend' if f['up'] else 'Downtrend'} swing: "
                                f"high {f['hi']:,.1f} / low {f['lo']:,.1f}  |  CMP {cmp_:,.1f}")

    fig.add_trace(go.Scatter(x=h.index, y=rsi(h["Close"]), name="RSI 14",
                             line=dict(color="#a78bfa")), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_width=0.8, opacity=0.6, row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_width=0.8, opacity=0.6, row=2, col=1)
    fig.update_layout(height=700, xaxis_rangeslider_visible=False,
                      margin=dict(l=10, r=120 if show_fib else 20, t=30, b=10),
                      legend=dict(orientation="h", y=1.05))
    fig.update_yaxes(tickformat=",.0f", row=1, col=1)
    return fig, fib_df


# ------------------------------------------------------------- Multi-strategy
STRAT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "strategies.json")
COLS = ["Run", "Name", "Link or clause"]


def load_strats() -> pd.DataFrame:
    try:
        with open(STRAT_FILE, encoding="utf-8") as f:
            df = pd.DataFrame(json.load(f))
        for c in COLS:
            if c not in df.columns:
                df[c] = True if c == "Run" else ""
        df["Run"] = df["Run"].fillna(True).astype(bool)
        return df[COLS]
    except Exception:
        return pd.DataFrame([{"Run": True, "Name": "Strategy 1", "Link or clause": ""}])


def save_strats(df: pd.DataFrame):
    with open(STRAT_FILE, "w", encoding="utf-8") as f:
        json.dump(df[COLS].fillna("").to_dict("records"), f, indent=2, ensure_ascii=False)


def run_all(rows: pd.DataFrame):
    results, errors, seen = {}, {}, {}
    bar = st.progress(0.0, text="Running strategies...")
    for i, (_, r) in enumerate(rows.iterrows()):
        name = (str(r["Name"]).strip() or f"Strategy {i + 1}")
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            name = f"{name} ({seen[name]})"
        val = str(r["Link or clause"]).strip()
        bar.progress(i / len(rows), text=f"Running {name}...")
        try:
            if val.lower().startswith("http"):
                df, used = run_chartink(link=val)
            else:
                df, used = run_chartink(clause=val)
            results[name] = (df, used)
        except Exception as e:
            errors[name] = str(e)
        time.sleep(0.6)  # be gentle with Chartink
    bar.empty()
    return results, errors


def combine(results: dict) -> pd.DataFrame:
    frames = []
    for name, (df, _) in results.items():
        if not df.empty:
            d = df.copy()
            d["Strategy"] = name
            frames.append(d)
    if not frames:
        return pd.DataFrame()
    all_ = pd.concat(frames, ignore_index=True)
    base = all_.drop_duplicates("Symbol").drop(columns="Strategy")
    grp = all_.groupby("Symbol", sort=False)["Strategy"]
    info = pd.DataFrame({"Strategies": grp.agg(", ".join), "Count": grp.nunique()}).reset_index()
    out = base.merge(info, on="Symbol")
    return out.sort_values(["Count", "Symbol"], ascending=[False, True]).reset_index(drop=True)


# ---------------------------------------------------------------------- UI
st.title("📈 Chartink Live Scanner")
st.caption("Add as many strategies as you like (Chartink link or scan clause) → run them all at once.")

with st.sidebar:
    st.header("Options")
    with_ind = st.checkbox("Add RSI / ADX / 20DMA columns", value=True)
    max_ind = st.slider("Max stocks to fetch indicators for", 5, 100, 40, 5)
    show_fib = st.checkbox("Fibonacci levels on chart", value=True)
    fib_lookback = st.slider("Fibonacci lookback (days)", 30, 250, 90, 10)
    st.markdown("---")
    if st.button("🔄 Clear cache / refresh"):
        st.cache_data.clear()
        st.rerun()

if "strats" not in st.session_state:
    st.session_state["strats"] = load_strats()

st.subheader("Strategies")
st.caption("Paste a Chartink link (starts with http) **or** a scan clause in the last column. "
           "Add rows with the empty row at the bottom; select a row and press Delete to remove it.")
edited = st.data_editor(
    st.session_state["strats"],
    num_rows="dynamic", use_container_width=True, hide_index=True, key="strat_editor",
    column_config={
        "Run": st.column_config.CheckboxColumn("Run", default=True, width="small"),
        "Name": st.column_config.TextColumn("Name", width="medium"),
        "Link or clause": st.column_config.TextColumn("Link or clause", width="large"),
    },
)
with st.expander("How to get a scan clause from Chartink (30 seconds)"):
    st.markdown(
        "1. Open your scan on chartink.com and click **Run Scan**.\n"
        "2. Press **F12** → **Network** tab → filter **Fetch/XHR**.\n"
        "3. Click **Run Scan** again → click the request named **process**.\n"
        "4. Open **Payload** → copy the whole **scan_clause** value and paste it in the table."
    )

c1, c2, _ = st.columns([1, 1, 4])
run_clicked = c1.button("🚀 Run all", type="primary")
if c2.button("💾 Save list"):
    st.session_state["strats"] = edited.reset_index(drop=True)
    save_strats(edited)
    st.toast(f"Saved to {os.path.basename(STRAT_FILE)}")

if run_clicked:
    edited = edited.fillna({"Run": True, "Name": "", "Link or clause": ""})
    rows = edited[(edited["Run"] == True) & (edited["Link or clause"].astype(str).str.strip() != "")]  # noqa: E712
    if rows.empty:
        st.warning("Tick at least one strategy that has a link or clause.")
    else:
        st.session_state["strats"] = edited.reset_index(drop=True)
        st.session_state["multi"] = run_all(rows)
        st.session_state.pop("enriched", None)

if "multi" in st.session_state:
    results, errors = st.session_state["multi"]

    for name, msg in errors.items():
        st.error(f"**{name}** failed: {msg}")

    combined = combine(results)
    if not results:
        st.stop()

    m1, m2, m3 = st.columns(3)
    m1.metric("Strategies run", len(results))
    m2.metric("Unique stocks", len(combined))
    m3.metric("In 2+ strategies", int((combined["Count"] > 1).sum()) if len(combined) else 0)

    if combined.empty:
        st.info("No stocks match any of the strategies right now.")
        st.stop()

    if with_ind and "enriched" not in st.session_state:
        st.session_state["enriched"] = add_indicators(combined, max_ind)
    comb_view = st.session_state.get("enriched", combined) if with_ind else combined
    ind_cols = [c for c in ["RSI", "ADX", "vs 20DMA %"] if c in comb_view.columns]

    tabs = st.tabs(["🧩 Combined"] + list(results.keys()))

    with tabs[0]:
        only_multi = st.checkbox("Only stocks in 2+ strategies", value=False)
        show = comb_view[comb_view["Count"] > 1] if only_multi else comb_view
        st.dataframe(show, use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download combined CSV", show.to_csv(index=False).encode(),
                           "chartink_combined.csv", "text/csv")

    for tab, (name, (df, used)) in zip(tabs[1:], results.items()):
        with tab:
            with st.expander("Scan clause used"):
                st.code(used, language="text")
            if df.empty:
                st.info("No stocks match this strategy right now.")
            else:
                v = df.merge(comb_view[["Symbol"] + ind_cols], on="Symbol", how="left") if ind_cols else df
                st.success(f"{len(df)} stocks matched")
                st.dataframe(v, use_container_width=True, hide_index=True)
                st.download_button("⬇️ Download CSV", v.to_csv(index=False).encode(),
                                   f"chartink_{re.sub(r'[^A-Za-z0-9]+', '_', name)}.csv", "text/csv",
                                   key=f"dl_{name}")

    st.subheader("Chart")
    sym = st.selectbox("Pick a stock", comb_view["Symbol"].tolist())
    try:
        fig, fib_df = stock_chart(sym, show_fib, fib_lookback)
        st.plotly_chart(fig, use_container_width=True)
        if fib_df is not None:
            st.caption(fib_df.attrs.get("note", ""))
            st.dataframe(fib_df, use_container_width=True, hide_index=True)
    except Exception as e:
        st.warning(f"Could not load chart for {sym}: {e}")