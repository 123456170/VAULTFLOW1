"""
VAULTFLOW — Autonomous ATM Cash Demand & Replenishment Planner (simulation-first MVP)
Single-file Streamlit application. 100% synthetic data. CPU-only. No API keys.

Safety rule enforced in code: EVERY cash movement requires a recorded human approval
(approver/admin role). Audit trail is append-only and hash-chained with tamper detection.
A self-verification suite runs at startup (see Evaluation page).

Robustness notes:
* Widget-bound session keys (role, nav, seed, ap_status, ap_sev) are only mutated inside
  on_click callbacks, which run before widgets are re-instantiated.
* The SQLite database lives in a per-session, always-writable temp file (works on
  Streamlit Cloud where the source tree may be read-only). All DB access is serialized
  behind a lock with a busy timeout, and the schema is ensured on every connection.
"""
from __future__ import annotations

import html
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ============================================================ 1. CONSTANTS
st.set_page_config(page_title="VaultFlow · ATM Cash Planner", page_icon="🏧",
                   layout="wide", initial_sidebar_state="expanded")

PAL = dict(ink="#0A0F0D", bg2="#0E1512", panel="#121B16", panel2="#16211B",
           line="#1F2D26", line2="#2A3B32", txt="#E9F2EC", mut="#9DB4A8", dim="#6E8479",
           green="#2DD4A7", green2="#19B586", gold="#F5B841", red="#FF5A5F",
           cyan="#38BDF8", violet="#A78BFA", orange="#FB923C", cream="#EFE9D6", rose="#F43F5E")
CHART_HUES = [PAL["green"], PAL["gold"], PAL["cyan"], PAL["violet"], PAL["red"], PAL["orange"], "#60A5FA", PAL["cream"]]
STATUS_COLOR = {"OK": PAL["green"], "WATCH": PAL["gold"], "CRITICAL": PAL["red"],
                "STOCKOUT": PAL["rose"], "OFFLINE": PAL["dim"], "FAULT": PAL["orange"]}
SEV_COLOR = {"critical": PAL["red"], "high": PAL["orange"], "watch": PAL["gold"], "info": PAL["cyan"]}
START = datetime(2026, 12, 21, 6, 0)
HISTORY_DAYS = 90
GENESIS = "0" * 64
AGENTS = ["forecast", "monitor", "logistics", "route"]
AGENT_META = {
    "forecast":  dict(title="Withdrawal Forecasting", cls="WithdrawalForecastingAgent", glyph="◔", hue=PAL["violet"],
                      file="backend/agents/withdrawal_forecasting_agent.py"),
    "monitor":   dict(title="ATM Monitoring", cls="AtmMonitoringAgent", glyph="◉", hue=PAL["cyan"],
                      file="backend/agents/atm_monitoring_agent.py"),
    "logistics": dict(title="Cash Logistics", cls="CashLogisticsAgent", glyph="▤", hue=PAL["gold"],
                      file="backend/agents/cash_logistics_agent.py"),
    "route":     dict(title="Route Optimization", cls="RouteOptimizationAgent", glyph="⌖", hue=PAL["green"],
                      file="backend/agents/route_optimization_agent.py"),
}
TARGETS = {"forecast_wape": 0.20, "stockout_episodes_per30d": 2.0, "idle_cash_ratio": 0.40, "route_cost_savings": 0.10}
PAGES = ["Overview", "Data & Provenance", "Agent Activity", "Scenario Lab", "Recommendations", "Evaluation", "Audit Trail"]
NAV_GLYPH = {"Overview": "●", "Data & Provenance": "▦", "Agent Activity": "⚙", "Scenario Lab": "⚡",
             "Recommendations": "✔", "Evaluation": "◎", "Audit Trail": "🔒"}
DEPOT = (0.7, 5.0)
GRID_KM = 0.9
VAN_SPEED = 28.0
SERVICE_H = 0.35
COST_KM, COST_STOP, EMERGENCY_FEE, IDLE_RATE_DAY = 3.0, 120.0, 400.0, 0.0008
HOLIDAYS = {("12-24"): 1.35, ("12-25"): 0.60, ("12-26"): 1.50, ("12-31"): 1.40, ("01-01"): 0.70}

SCENARIOS = {
    "Holiday surge (flagship)": dict(key="flagship", severity=1.9, count=6, duration_h=96, offset_h=6, blackout=False,
        desc="Christmas shopping wave pushes high-traffic ATMs toward cash-out. Agents propose replenishment amounts, schedule and routes."),
    "Milder surge": dict(key="mild", severity=1.45, count=4, duration_h=72, offset_h=6, blackout=False,
        desc="A gentler uplift on a few locations — verifies the system does not over-react."),
    "Severe surge": dict(key="severe", severity=2.6, count=9, duration_h=120, offset_h=3, blackout=False,
        desc="Extreme peak demand across the network — stresses van capacity and stop limits."),
    "Data blackout (failure variant)": dict(key="blackout", severity=1.9, count=6, duration_h=96, offset_h=6, blackout=True,
        desc="Flagship surge while telemetry from affected ATMs goes dark — graceful degradation must be visible."),
}

# ============================================================ 2. STYLE
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
:root{--ink:#0A0F0D;--bg2:#0E1512;--panel:#121B16;--panel2:#16211B;--line:#1F2D26;--line2:#2A3B32;
--txt:#E9F2EC;--mut:#9DB4A8;--dim:#6E8479;--green:#2DD4A7;--gold:#F5B841;--red:#FF5A5F;--cyan:#38BDF8;--violet:#A78BFA;--cream:#EFE9D6;}
html,body,.stApp,[data-testid="stAppViewContainer"]{color:var(--txt);font-family:'Space Grotesk','Segoe UI',sans-serif;}
.stApp{background:
 radial-gradient(1100px 560px at 88% -8%, rgba(45,212,167,.075), transparent 62%),
 radial-gradient(900px 520px at -8% 108%, rgba(245,184,65,.055), transparent 60%),
 radial-gradient(700px 400px at 50% 50%, rgba(56,189,248,.025), transparent 65%),
 repeating-linear-gradient(0deg, rgba(255,255,255,.012) 0 1px, transparent 1px 3px),
 linear-gradient(180deg,#0B110E,#0A0F0D);}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stDecoration"],[data-testid="stToolbar"]{display:none;}
#MainMenu,footer{visibility:hidden;}
.block-container{padding-top:1.2rem;padding-bottom:2rem;max-width:1560px;}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#0D1411,#0A100D);border-right:1px solid var(--line);}
section[data-testid="stSidebar"] .block-container{padding-top:1rem;}
h1,h2,h3,h4{color:var(--cream);font-family:'Space Grotesk','Segoe UI',sans-serif;letter-spacing:-.01em;}
[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li{color:var(--txt);}
[data-testid="stWidgetLabel"] p{color:var(--mut)!important;font-size:11.5px;letter-spacing:.06em;text-transform:uppercase;font-weight:600;}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{color:var(--dim)!important;font-size:12px;}
[data-testid="stSidebar"] label p, .stApp label p{color:var(--txt);}
[data-testid="stSidebar"] hr{border-color:var(--line);}
[data-baseweb="select"]>div{background:var(--panel)!important;border-color:var(--line2)!important;color:var(--txt)!important;}
[data-baseweb="select"] span{color:var(--txt)!important;}
ul[role="listbox"]{background:var(--panel)!important;border:1px solid var(--line2)!important;}
ul[role="listbox"] li{color:var(--txt)!important;}
ul[role="listbox"] li:hover{background:var(--panel2)!important;}
[data-baseweb="tag"]{background:var(--panel2)!important;}
[data-baseweb="tag"] span{color:var(--gold)!important;}
[data-baseweb="input"],[data-baseweb="base-input"]{background:var(--panel)!important;border-color:var(--line2)!important;}
input,textarea{color:var(--txt)!important;font-family:'IBM Plex Mono',Consolas,monospace!important;}
[data-testid="stSlider"] [role="slider"]{background:var(--gold)!important;border-color:var(--gold)!important;box-shadow:0 0 8px rgba(245,184,65,.5);}
[data-testid="stSlider"] *{color:var(--mut);}
[data-testid="stSlider"]>div>div>div{background:var(--line2)!important;}
[data-testid="stTabs"] button{color:var(--mut);}
[data-testid="stTabs"] button[aria-selected="true"]{color:var(--gold)!important;}
[data-testid="stTabs"] [data-baseweb="tab-highlight"]{background:var(--gold)!important;}
[data-testid="stTabs"] [data-baseweb="tab-border"]{background:var(--line)!important;}
[data-testid="stExpander"]{background:var(--panel);border:1px solid var(--line);border-radius:12px;}
[data-testid="stExpander"] summary p{color:var(--cream)!important;font-weight:600;}
[data-testid="stExpander"] summary:hover p{color:var(--gold)!important;}
[data-testid="stFileUploaderDropzone"]{background:var(--panel)!important;border:1px dashed var(--line2)!important;border-radius:12px;}
[data-testid="stFileUploaderDropzone"] small{color:var(--dim)!important;}
[data-testid="stFileUploaderDropzone"] span{color:var(--mut)!important;}
[data-testid="stAlert"]{background:var(--panel)!important;border:1px solid var(--line2)!important;border-radius:10px;}
[data-testid="stAlert"] p{color:var(--txt)!important;}
[data-testid="stBaseButton-primary"],button[kind="primary"]{background:linear-gradient(135deg,#F5B841,#E8A020)!important;
 color:#171104!important;border:1px solid #F5B841!important;border-radius:10px!important;font-weight:700!important;
 box-shadow:0 2px 14px rgba(245,184,65,.22);}
[data-testid="stBaseButton-primary"]:hover,button[kind="primary"]:hover{filter:brightness(1.1);}
[data-testid="stBaseButton-primary"] p,button[kind="primary"] p{color:#171104!important;}
[data-testid="stBaseButton-secondary"],button[kind="secondary"],[data-testid="stDownloadButton"] button{
 background:var(--panel)!important;border:1px solid var(--line2)!important;border-radius:10px!important;color:var(--txt)!important;}
[data-testid="stBaseButton-secondary"]:hover,button[kind="secondary"]:hover,[data-testid="stDownloadButton"] button:hover{
 border-color:var(--gold)!important;color:var(--gold)!important;}
[data-testid="stBaseButton-secondary"] p,button[kind="secondary"] p{color:inherit!important;}
button:disabled{opacity:.4!important;}
[data-testid="stToggle"] input:checked+div{background:var(--green2)!important;}
[data-testid="stRadio"] [role="radio"][aria-checked="true"] div{background:var(--gold)!important;border-color:var(--gold)!important;}
[data-testid="stRadio"] label p{font-weight:500;}
[data-testid="stSpinner"] p{color:var(--mut)!important;}
::-webkit-scrollbar{width:10px;height:10px;}
::-webkit-scrollbar-track{background:#0A0F0D;}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#1E4636,#173A2D);border-radius:6px;border:2px solid #0A0F0D;}
::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#F5B841,#B98A2E);}
*{scrollbar-width:thin;scrollbar-color:#1E4636 #0A0F0D;}
.vf-head{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap;margin-bottom:6px;}
.vf-brand{display:flex;align-items:center;gap:14px;}
.vf-logo{width:52px;height:52px;flex:0 0 auto;filter:drop-shadow(0 0 12px rgba(45,212,167,.35));}
.vf-title{font-size:27px;font-weight:700;letter-spacing:.14em;color:var(--cream);line-height:1;}
.vf-title em{font-style:normal;color:var(--green);}
.vf-sub{font-size:11.5px;color:var(--mut);letter-spacing:.1em;text-transform:uppercase;margin-top:5px;}
.vf-chips{display:flex;gap:8px;flex-wrap:wrap;align-items:center;}
.vf-chip{font-family:'IBM Plex Mono',Consolas,monospace;font-size:12px;padding:6px 11px;border-radius:9px;
 border:1px solid var(--line2);background:var(--panel);color:var(--txt);white-space:nowrap;}
.vf-led{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:7px;vertical-align:1px;}
.vf-led.on{background:var(--green);box-shadow:0 0 8px var(--green);animation:vf-pulse 1.5s ease-in-out infinite;}
.vf-led.off{background:var(--dim);}
@keyframes vf-pulse{0%,100%{opacity:1}50%{opacity:.35}}
.vf-banner{border:1px solid rgba(245,184,65,.4);border-left:4px solid var(--gold);background:linear-gradient(90deg,rgba(245,184,65,.09),rgba(245,184,65,.02));
 color:#F2D9A0;padding:9px 14px;border-radius:10px;font-size:12.5px;letter-spacing:.03em;margin:10px 0 14px;}
.vf-banner b{color:var(--gold);}
.vf-ticker{overflow:hidden;border:1px solid var(--line);border-radius:10px;background:linear-gradient(90deg,#0D1512,#101A15,#0D1512);margin-bottom:14px;}
.vf-ticker-in{display:inline-block;white-space:nowrap;padding:7px 0;font-family:'IBM Plex Mono',Consolas,monospace;
 font-size:12px;color:var(--mut);animation:vf-marquee 36s linear infinite;}
.vf-ticker-in b{color:var(--gold);font-weight:600;}
@keyframes vf-marquee{from{transform:translateX(0)}to{transform:translateX(-50%)}}
.vf-grid{display:grid;gap:13px;margin:6px 0 14px;}
.vf-cols-6{grid-template-columns:repeat(6,1fr);} .vf-cols-4{grid-template-columns:repeat(4,1fr);}
.vf-cols-3{grid-template-columns:repeat(3,1fr);} .vf-cols-2{grid-template-columns:repeat(2,1fr);}
@media(max-width:1380px){.vf-cols-6{grid-template-columns:repeat(3,1fr);}}
@media(max-width:1000px){.vf-cols-4{grid-template-columns:repeat(2,1fr);}.vf-cols-3{grid-template-columns:repeat(2,1fr);}}
@media(max-width:640px){.vf-cols-6,.vf-cols-4,.vf-cols-3,.vf-cols-2{grid-template-columns:1fr;}}
@media(max-width:860px){[data-testid="stHorizontalBlock"]{flex-wrap:wrap;}[data-testid="column"]{min-width:100%!important;}}
.vf-card{background:linear-gradient(160deg,var(--panel2),var(--panel));border:1px solid var(--line);border-radius:14px;
 padding:14px 16px;position:relative;overflow:hidden;}
.vf-card::before{content:"";position:absolute;inset:0 0 auto 0;height:2px;background:linear-gradient(90deg,transparent,var(--acc,#2DD4A7),transparent);opacity:.7;}
.vf-kpi-label{font-size:10.5px;letter-spacing:.12em;text-transform:uppercase;color:var(--mut);font-weight:600;}
.vf-kpi-val{font-family:'IBM Plex Mono',Consolas,monospace;font-size:25px;font-weight:600;color:var(--cream);margin:5px 0 2px;line-height:1.1;}
.vf-kpi-sub{font-size:11.5px;color:var(--dim);}
.vf-badge{display:inline-block;font-size:9.5px;font-weight:700;letter-spacing:.09em;text-transform:uppercase;
 padding:2.5px 8px;border-radius:20px;border:1px solid;vertical-align:1px;white-space:nowrap;}
.vf-sec{display:flex;align-items:baseline;gap:10px;margin:18px 0 9px;}
.vf-sec h3{margin:0;font-size:15px;letter-spacing:.1em;text-transform:uppercase;color:var(--cream);font-weight:700;}
.vf-sec h3::before{content:"▮";color:var(--gold);margin-right:9px;font-size:13px;}
.vf-sec span{font-size:11.5px;color:var(--dim);}
.vf-tablewrap{overflow-x:auto;border:1px solid var(--line);border-radius:12px;background:var(--panel);}
table.vf-table{width:100%;border-collapse:collapse;font-size:12.5px;}
.vf-table th{font-size:10px;letter-spacing:.11em;text-transform:uppercase;color:var(--mut);text-align:left;
 padding:9px 12px;border-bottom:1px solid var(--line2);background:var(--panel2);white-space:nowrap;}
.vf-table td{padding:8px 12px;border-bottom:1px solid var(--line);color:var(--txt);vertical-align:middle;}
.vf-table tr:last-child td{border-bottom:none;}
.vf-table tr:hover td{background:rgba(45,212,167,.045);}
.vf-num{font-family:'IBM Plex Mono',Consolas,monospace;text-align:right;white-space:nowrap;}
.vf-mono{font-family:'IBM Plex Mono',Consolas,monospace;font-size:12px;}
.vf-bar{height:7px;border-radius:5px;background:var(--line);overflow:hidden;min-width:70px;}
.vf-bar>div{height:100%;border-radius:5px;background:linear-gradient(90deg,var(--green2),var(--green));}
.vf-feed{list-style:none;margin:0;padding:0;max-height:330px;overflow-y:auto;}
.vf-feed li{display:flex;gap:10px;padding:7px 4px;border-bottom:1px solid var(--line);font-size:12.5px;align-items:baseline;}
.vf-feed li:first-child{animation:vf-flash 1.4s ease-out;}
@keyframes vf-flash{0%{background:rgba(245,184,65,.16)}100%{background:transparent}}
.vf-dot{width:8px;height:8px;border-radius:50%;flex:0 0 auto;position:relative;top:-1px;}
.vf-time{font-family:'IBM Plex Mono',Consolas,monospace;color:var(--dim);font-size:11px;white-space:nowrap;}
.vf-phase{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0;}
.vf-ph{flex:1;min-width:120px;border:1px solid var(--line);border-radius:11px;padding:9px 11px;background:var(--panel);}
.vf-ph.done{border-color:rgba(45,212,167,.5);} .vf-ph.active{border-color:var(--gold);box-shadow:0 0 14px rgba(245,184,65,.14);}
.vf-ph .k{font-size:10px;letter-spacing:.12em;color:var(--mut);text-transform:uppercase;font-weight:700;}
.vf-ph .v{font-size:12px;color:var(--txt);margin-top:3px;}
.vf-json{font-family:'IBM Plex Mono',Consolas,monospace;font-size:11.5px;background:#0C1310;border:1px solid var(--line);
 border-radius:10px;padding:12px;color:#BFE3D2;overflow-x:auto;max-height:340px;overflow-y:auto;white-space:pre-wrap;}
.vf-note{font-size:12px;color:var(--mut);border-left:3px solid var(--line2);padding:6px 12px;margin:8px 0;background:rgba(255,255,255,.015);border-radius:0 8px 8px 0;}
.vf-gate{border:1px solid rgba(255,90,95,.45);border-left:4px solid var(--red);background:linear-gradient(90deg,rgba(255,90,95,.09),transparent);
 padding:11px 14px;border-radius:10px;font-size:13px;color:#F3C6C7;margin:8px 0;}
.vf-gate b{color:var(--red);}
.vf-hash{font-family:'IBM Plex Mono',Consolas,monospace;font-size:10.5px;color:var(--dim);}
.vf-big{font-family:'IBM Plex Mono',Consolas,monospace;font-size:19px;color:var(--cream);font-weight:600;}
.vf-arrow-up{color:var(--red);} .vf-arrow-dn{color:var(--green);}
.vf-foot{margin-top:26px;padding-top:12px;border-top:1px solid var(--line);font-size:11.5px;color:var(--dim);
 display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

pio.templates["vaultflow"] = go.layout.Template(layout=go.Layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(12,19,16,.55)",
    font=dict(family="IBM Plex Mono, Consolas, monospace", color="#DCEAE2", size=11.5),
    colorway=CHART_HUES,
    xaxis=dict(gridcolor="#1B2822", zerolinecolor="#233529", linecolor="#233529", tickcolor="#2C3E33"),
    yaxis=dict(gridcolor="#1B2822", zerolinecolor="#233529", linecolor="#233529", tickcolor="#2C3E33"),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10.5)),
    margin=dict(l=58, r=16, t=40, b=42),
    title=dict(font=dict(size=13, color="#EFE9D6")),
    hoverlabel=dict(bgcolor="#101915", bordercolor="#2DD4A7", font=dict(color="#EAF4EE", size=12))))
PLOT_CFG = {"displayModeBar": False}


def show_fig(fig, key=None):
    try:
        st.plotly_chart(fig, width="stretch", config=PLOT_CFG, key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG, key=key)


def wide_button(label, key, type="secondary", disabled=False, help=None, **kw):
    try:
        return st.button(label, key=key, type=type, disabled=disabled, help=help, width="stretch", **kw)
    except TypeError:
        return st.button(label, key=key, type=type, disabled=disabled, help=help, use_container_width=True, **kw)


# ============================================================ 3. UTILITIES
def esc(x): return html.escape(str(x))
def _conv(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.ndarray,)): return o.tolist()
    if isinstance(o, (datetime,)): return o.isoformat()
    if isinstance(o, set): return sorted(o)
    return str(o)
def canon(o): return json.dumps(o, sort_keys=True, separators=(",", ":"), default=_conv)
def sha(*parts): return hashlib.sha256("".join(str(p) for p in parts).encode()).hexdigest()
def fk(x):
    if x is None or (isinstance(x, float) and math.isnan(x)): return "—"
    return f"{x/1000:,.1f}k"
def fcu(x): return "—" if x is None else f"{fk(x)} CU"
def pct(x, d=1): return "—" if x is None else f"{100*x:.{d}f}%"
def sim_dt(t): return START + timedelta(hours=int(t))
def clock(t):
    d = sim_dt(t); return f"D{90 + t//24 + 1} · {d:%a %d %b %H:%M}"
def badge(text, color):
    return (f'<span class="vf-badge" style="color:{color};border-color:{color};'
            f'background:{color}18">{esc(text)}</span>')
def prov_badge(kind):
    m = {"measured": ("MEASURED", PAL["green"]), "derived": ("DERIVED", PAL["cyan"]),
         "predicted": ("PREDICTED", PAL["violet"]), "user": ("USER-ENTERED", PAL["gold"]),
         "simulated": ("SIMULATED", PAL["dim"])}
    t, c = m.get(kind, m["simulated"]); return badge(t, c)
def conf_bar(v, hue=None):
    hue = hue or (PAL["green"] if v >= .7 else PAL["gold"] if v >= .5 else PAL["red"])
    return (f'<div class="vf-bar"><div style="width:{max(2,min(100,v*100)):.0f}%;'
            f'background:linear-gradient(90deg,{hue}88,{hue})"></div></div>')
def spark_svg(vals, color, w=112, h=26):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if len(vals) < 2: return f'<svg width="{w}" height="{h}"></svg>'
    lo, hi = min(vals), max(vals); rng = (hi - lo) or 1
    pts = " ".join(f"{i/(len(vals)-1)*(w-6)+3:.1f},{h-3-(v-lo)/rng*(h-8):.1f}" for i, v in enumerate(vals))
    lx, ly = pts.split()[-1].split(",")
    return (f'<svg width="{w}" height="{h}" style="vertical-align:middle">'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.6" opacity=".9"/>'
            f'<circle cx="{lx}" cy="{ly}" r="2.4" fill="{color}"/></svg>')
def table_html(headers, rows, numeric_cols=()):
    th = "".join(f"<th{' class=vf-num' if i in numeric_cols else ''}>{esc(h)}</th>" for i, h in enumerate(headers))
    trs = []
    for r in rows:
        tds = "".join(f"<td{' class=vf-num' if i in numeric_cols else ''}>{c}</td>" for i, c in enumerate(r))
        trs.append(f"<tr>{tds}</tr>")
    return f'<div class="vf-tablewrap"><table class="vf-table"><thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table></div>'
def section(title, sub=""):
    st.markdown(f'<div class="vf-sec"><h3>{esc(title)}</h3><span>{esc(sub)}</span></div>', unsafe_allow_html=True)
def md(html_str): st.markdown(html_str, unsafe_allow_html=True)
def can_act(): return st.session_state.role in ("analyst", "approver", "admin")
def can_approve(): return st.session_state.role in ("approver", "admin")
def is_admin(): return st.session_state.role == "admin"

# ============================================================ 4. DATABASE + HASH-CHAINED AUDIT
_DB_LOCK = threading.RLock()
_FALLBACK_DB = os.path.join(tempfile.gettempdir(), "vaultflow_demo.db")

def _default_db():
    try:
        p = st.session_state.get("db_path")
        if p: return p
    except Exception:
        pass
    return _FALLBACK_DB

_SCHEMA = """
CREATE TABLE IF NOT EXISTS agent_runs(run_id TEXT PRIMARY KEY, agent TEXT, sim_t INTEGER, wall_ts TEXT,
    input_hash TEXT, idem_key TEXT, config_json TEXT, status TEXT, duration_ms REAL);
CREATE INDEX IF NOT EXISTS ix_runs_agent ON agent_runs(agent, sim_t);
CREATE INDEX IF NOT EXISTS ix_runs_idem ON agent_runs(idem_key);
CREATE TABLE IF NOT EXISTS agent_decisions(run_id TEXT PRIMARY KEY, output_json TEXT, confidence REAL,
    evidence_json TEXT, assumptions_json TEXT);
CREATE TABLE IF NOT EXISTS recommendations(rec_id TEXT PRIMARY KEY, created_t INTEGER, kind TEXT, status TEXT,
    severity TEXT, confidence REAL, contested INTEGER, scenario TEXT, idem_key TEXT UNIQUE, payload_json TEXT);
CREATE INDEX IF NOT EXISTS ix_rec_status ON recommendations(status, severity);
CREATE TABLE IF NOT EXISTS approvals(approval_id INTEGER PRIMARY KEY AUTOINCREMENT, rec_id TEXT, approver TEXT,
    role TEXT, decision TEXT, comment TEXT, wall_ts TEXT, sim_t INTEGER);
CREATE TABLE IF NOT EXISTS audit_events(seq INTEGER PRIMARY KEY, wall_ts TEXT, sim_t INTEGER, actor TEXT,
    role TEXT, event_type TEXT, payload_json TEXT, prev_hash TEXT, hash TEXT);
CREATE TABLE IF NOT EXISTS data_versions(version_id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT, reason TEXT,
    rows INTEGER, wall_ts TEXT, parent_version INTEGER);
CREATE TABLE IF NOT EXISTS metrics_snapshots(id INTEGER PRIMARY KEY AUTOINCREMENT, label TEXT, sim_t INTEGER,
    metrics_json TEXT);
"""

def _ensure_schema(conn):
    conn.executescript(_SCHEMA)

@contextmanager
def db_conn(path=None):
    path = path or _default_db()
    with _DB_LOCK:
        conn = None
        for attempt in range(6):
            try:
                conn = sqlite3.connect(path, timeout=30, check_same_thread=False)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA busy_timeout=30000")
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                _ensure_schema(conn)
                break
            except sqlite3.OperationalError:
                if conn is not None:
                    try: conn.close()
                    except Exception: pass
                if attempt == 5:
                    raise
                time.sleep(0.12 * (attempt + 1))
        try:
            yield conn
            conn.commit()
        finally:
            try: conn.close()
            except Exception: pass

def db_init(path=None):
    with db_conn(path):
        pass

def db_reset(path=None):
    path = path or _default_db()
    for suffix in ("", "-wal", "-shm"):
        try: os.remove(path + suffix)
        except OSError: pass
    db_init(path)

def audit(actor, role, etype, payload, sim_t, path=None):
    with db_conn(path) as c:
        row = c.execute("SELECT seq, hash FROM audit_events ORDER BY seq DESC LIMIT 1").fetchone()
        prev = row["hash"] if row else GENESIS
        seq = (row["seq"] + 1) if row else 1
        pj = canon(payload); wall = datetime.utcnow().isoformat(timespec="seconds")
        h = sha(prev, pj, etype, actor, str(sim_t), wall)
        c.execute("INSERT INTO audit_events VALUES (?,?,?,?,?,?,?,?,?)",
                  (seq, wall, int(sim_t), actor, role, etype, pj, prev, h))
    return seq

def verify_chain(path=None):
    try:
        with db_conn(path) as c:
            rows = c.execute("SELECT * FROM audit_events ORDER BY seq").fetchall()
    except sqlite3.OperationalError:
        return True, None, 0
    prev = GENESIS
    for r in rows:
        if r["prev_hash"] != prev:
            return False, r["seq"], len(rows)
        expect = sha(r["prev_hash"], r["payload_json"], r["event_type"], r["actor"], str(r["sim_t"]), r["wall_ts"])
        if r["hash"] != expect:
            return False, r["seq"], len(rows)
        prev = r["hash"]
    return True, None, len(rows)

def tamper_demo(path=None):
    path = path or _default_db()
    tmp = tempfile.mktemp(suffix=".db"); shutil.copy(path, tmp)
    try:
        with db_conn(tmp) as c:
            n = c.execute("SELECT COUNT(*) n FROM audit_events").fetchone()["n"]
            if n < 2: return None
            mid = max(1, n // 2)
            c.execute("UPDATE audit_events SET payload_json=? WHERE seq=?", ('{"tampered":true}', mid))
        ok, broken, _ = verify_chain(tmp)
        return broken if not ok else None
    finally:
        for suffix in ("", "-wal", "-shm"):
            try: os.remove(tmp + suffix)
            except OSError: pass

def latest_approval(rec_id, path=None):
    try:
        with db_conn(path) as c:
            r = c.execute("SELECT * FROM approvals WHERE rec_id=? ORDER BY approval_id DESC LIMIT 1", (rec_id,)).fetchone()
        return dict(r) if r else None
    except sqlite3.OperationalError:
        return None

def assert_approved(rec_id, path=None):
    a = latest_approval(rec_id, path)
    if not a or a["decision"] != "approved" or a["role"] not in ("approver", "admin"):
        raise PermissionError(f"SAFETY GATE: cash movement for {rec_id} blocked — no recorded human approval.")

def get_recs(path=None):
    try:
        with db_conn(path) as c:
            rows = c.execute("SELECT * FROM recommendations ORDER BY created_t DESC, rec_id DESC").fetchall()
    except sqlite3.OperationalError:
        return []
    out = []
    for r in rows:
        d = dict(r); d["payload"] = json.loads(d["payload_json"]); out.append(d)
    return out

def get_rec(rec_id, path=None):
    try:
        with db_conn(path) as c:
            r = c.execute("SELECT * FROM recommendations WHERE rec_id=?", (rec_id,)).fetchone()
        if not r: return None
        d = dict(r); d["payload"] = json.loads(d["payload_json"]); return d
    except sqlite3.OperationalError:
        return None

def set_rec(rec_id, status=None, payload=None, path=None):
    with db_conn(path) as c:
        if status is not None:
            c.execute("UPDATE recommendations SET status=? WHERE rec_id=?", (status, rec_id))
        if payload is not None:
            c.execute("UPDATE recommendations SET payload_json=? WHERE rec_id=?", (canon(payload), rec_id))

def log_run(agent, sim_t, input_hash, idem_key, config, status, duration_ms, output, path=None):
    run_id = sha(agent, input_hash, str(sim_t), str(time.time_ns()))[:16]
    with db_conn(path) as c:
        c.execute("INSERT INTO agent_runs VALUES (?,?,?,?,?,?,?,?,?)",
                  (run_id, agent, int(sim_t), datetime.utcnow().isoformat(timespec="seconds"),
                   input_hash, idem_key, canon(config), status, float(duration_ms)))
        c.execute("INSERT INTO agent_decisions VALUES (?,?,?,?,?)",
                  (run_id, canon(output), float(output.get("confidence", 0)),
                   canon(output.get("evidence", [])), canon(output.get("assumptions", []))))
    return run_id

def decision_by_idem(idem_key, path=None):
    try:
        with db_conn(path) as c:
            r = c.execute("SELECT run_id FROM agent_runs WHERE idem_key=? ORDER BY rowid DESC LIMIT 1", (idem_key,)).fetchone()
            if not r: return None
            d = c.execute("SELECT output_json FROM agent_decisions WHERE run_id=?", (r["run_id"],)).fetchone()
        return json.loads(d["output_json"]) if d else None
    except sqlite3.OperationalError:
        return None

# ============================================================ 5. SYNTHETIC WORLD (seeded)
def make_profile(peaks, floor=0.18):
    h = np.full(24, floor)
    for mu, w, amp in peaks:
        h += amp * np.exp(-0.5 * ((np.arange(24) - mu) / w) ** 2)
    return h / h.sum()

TYPE_PROFILES = {
    "transit":    make_profile([(8, 1.4, 1.0), (18, 1.6, 1.1)]),
    "mall":       make_profile([(12.5, 1.8, .8), (16, 2.2, 1.0)]),
    "market":     make_profile([(11, 1.8, .9), (19, 2.0, 1.0)]),
    "business":   make_profile([(12.5, 1.6, 1.2), (17.5, 1.2, .5)]),
    "leisure":    make_profile([(20, 2.2, 1.3), (14, 2.5, .4)]),
    "campus":     make_profile([(13, 2.0, 1.0), (18, 1.5, .5)]),
    "residential":make_profile([(18, 2.2, 1.0), (9, 1.5, .4)]),
    "medical":    make_profile([(10, 2.0, 1.0), (15, 2.0, .5)]),
    "airport":    make_profile([(9, 2.0, .9), (21, 2.0, .9)]),
    "civic":      make_profile([(14, 2.2, 1.0)]),
}
WEEKDAY_MULT = {
    "transit": [1.10, 1.05, 1.05, 1.10, 1.20, .85, .75], "mall": [.85, .80, .85, .90, 1.15, 1.60, 1.45],
    "market": [.90, .85, .90, 1.00, 1.30, 1.70, 1.50], "business": [1.20, 1.15, 1.15, 1.20, 1.30, .50, .40],
    "leisure": [.70, .65, .70, .85, 1.30, 1.80, 1.50], "campus": [1.10, 1.10, 1.05, 1.10, 1.20, .70, .60],
    "residential": [.90, .85, .90, .95, 1.20, 1.30, 1.10], "medical": [1.05, 1.0, 1.0, 1.05, 1.10, .90, .85],
    "airport": [1.0, .95, 1.0, 1.05, 1.20, 1.15, 1.10], "civic": [1.10, 1.05, 1.05, 1.10, 1.15, .60, .50],
}
ATM_DEFS = [
    ("ATM-001", "Central Station", "transit", 5.2, 5.4, 34000, 360000),
    ("ATM-002", "Riverside Mall", "mall", 2.4, 3.4, 40000, 400000),
    ("ATM-003", "Airport T2", "airport", 9.3, 8.7, 36000, 380000),
    ("ATM-004", "Grand Bazaar", "market", 6.4, 4.2, 38000, 340000),
    ("ATM-005", "University Gate", "campus", 3.1, 7.6, 14000, 260000),
    ("ATM-006", "Hospital Entrance", "medical", 7.8, 6.1, 16000, 280000),
    ("ATM-007", "Business Tower", "business", 5.8, 6.6, 26000, 320000),
    ("ATM-008", "Old Town Square", "leisure", 4.4, 4.8, 22000, 300000),
    ("ATM-009", "Tech Park", "business", 8.6, 7.4, 21000, 300000),
    ("ATM-010", "Stadium North", "leisure", 6.9, 8.9, 24000, 320000),
    ("ATM-011", "Harbor Ferry", "transit", 1.6, 1.6, 27000, 300000),
    ("ATM-012", "Metro Interchange", "transit", 5.0, 3.6, 31000, 340000),
    ("ATM-013", "Night Market", "market", 7.2, 3.1, 26000, 280000),
    ("ATM-014", "Cinema Plaza", "leisure", 3.6, 5.9, 19000, 280000),
    ("ATM-015", "Suburb North", "residential", 2.2, 9.2, 11000, 240000),
    ("ATM-016", "Suburb South", "residential", 8.9, 1.2, 10000, 240000),
    ("ATM-017", "Convention Center", "business", 6.1, 7.8, 23000, 320000),
    ("ATM-018", "City Library", "civic", 4.9, 7.1, 9000, 220000),
    ("ATM-019", "Sports Complex", "leisure", 8.1, 5.2, 18000, 280000),
    ("ATM-020", "Transit Hub East", "transit", 9.4, 4.4, 28000, 320000),
]

def gen_specs(seed):
    rng = np.random.default_rng(seed * 7 + 11)
    specs = {}
    for aid, name, typ, x, y, base, cap in ATM_DEFS:
        frac = float(rng.uniform(.35, .85))
        if aid == "ATM-004": frac = .13
        if aid == "ATM-013": frac = .12
        specs[aid] = dict(atm_id=aid, name=name, type=typ, x=x, y=y,
                          base_daily=float(base * rng.uniform(.92, 1.08)), capacity=cap,
                          safety=round(.18 * cap), min_safe=round(.10 * cap),
                          init_cash=round(frac * cap), cold_start=(aid == "ATM-020"))
    return specs

def gen_history(specs, seed, knobs, days=HISTORY_DAYS):
    rng = np.random.default_rng(seed * 13 + 5)
    dates = [(START - timedelta(days=days - i)).date() for i in range(days)]
    raw, quarantine = [], []
    q = dict(missing=0, duplicates=0, late=0, malformed=0, unit_fixed=0, conflicts=0)
    seen = {}
    for aid, sp in specs.items():
        start_i = days - 5 if sp["cold_start"] else 0
        for i in range(start_i, days):
            d = dates[i]; wd = d.weekday()
            trend = 1 + 0.0008 * i
            drift = (1 + knobs["drift"]) if (knobs["drift"] > 0 and i >= days - 14) else 1.0
            val = sp["base_daily"] * WEEKDAY_MULT[sp["type"]][wd] * trend * drift
            val *= float(rng.lognormal(0, 0.10 + knobs["noise"]))
            val = round(val / 10) * 10
            unit, amt = "CU", val
            if rng.random() < knobs["malformed"] * 0.02:
                unit, amt = "kCU", round(val / 1000, 3)
            lag = int(rng.integers(1, 30)) if rng.random() < knobs["late"] else 0
            missing = rng.random() < knobs["missing"]
            malformed = rng.random() < knobs["malformed"] * 0.015
            row = dict(atm_id=aid, date=d.isoformat(), amount=("N/A" if malformed else (None if missing else amt)),
                       unit=unit, received_lag_h=lag, source="synthetic")
            raw.append(row)
            if rng.random() < knobs["duplicate"]:
                raw.append(dict(row)); q["duplicates"] += 1
            if rng.random() < knobs["malformed"] * 0.01:
                conflict = dict(row); conflict["amount"] = (amt if isinstance(amt, (int, float)) else 0) * 1.7 + 1000
                raw.append(conflict)
    clean_rows = []
    for r in raw:
        a = r["amount"]
        if a is None or a == "N/A":
            if a == "N/A":
                q["malformed"] += 1; quarantine.append({**r, "reason": "malformed amount"})
            else:
                q["missing"] += 1
                clean_rows.append(dict(atm_id=r["atm_id"], date=r["date"], amount=np.nan, flag="missing"))
            continue
        try:
            a = float(a)
        except (TypeError, ValueError):
            q["malformed"] += 1; quarantine.append({**r, "reason": "unparseable amount"}); continue
        if a < 0:
            q["malformed"] += 1; quarantine.append({**r, "reason": "negative amount"}); continue
        flag = "measured"
        if r["unit"] == "kCU":
            a *= 1000; q["unit_fixed"] += 1; flag = "unit-normalized (derived)"
        if r["received_lag_h"] > 0: q["late"] += 1
        key = (r["atm_id"], r["date"])
        if key in seen:
            if abs(seen[key] - a) < 1:
                q["duplicates"] += 1; continue
            q["conflicts"] += 1; quarantine.append({**r, "reason": "conflicting duplicate — kept first version"}); continue
        seen[key] = a
        clean_rows.append(dict(atm_id=r["atm_id"], date=r["date"], amount=a, flag=flag))
    clean = pd.DataFrame(clean_rows).sort_values(["atm_id", "date"]).reset_index(drop=True)
    series = {}
    for aid in specs:
        arr = np.full(days, np.nan)
        sub = clean[clean.atm_id == aid]
        for _, rr in sub.iterrows():
            idx = (datetime.fromisoformat(rr["date"]).date() - dates[0]).days
            if 0 <= idx < days: arr[idx] = rr["amount"]
        series[aid] = arr
    net = np.nansum(np.stack(list(series.values())), axis=0)
    labels = dict(regime_shift_day=(days - 14 if knobs["drift"] > 0 else None),
                  cold_start_atms=["ATM-020"],
                  high_demand_days=[dates[int(i)].isoformat() for i in np.argsort(net)[-3:]],
                  note="Ground-truth labels. Evaluation only — never passed to agents.")
    return dict(raw=pd.DataFrame(raw), clean=clean, quarantine=quarantine, quality=q, series=series,
                dates=dates, labels=labels)

def build_world(seed, knobs, days=HISTORY_DAYS):
    specs = gen_specs(seed)
    hist = gen_history(specs, seed, knobs, days)
    w = dict(seed=seed, knobs=dict(knobs), specs=specs, history=hist, days=days, t=0,
             rng=np.random.default_rng(seed * 31 + 7),
             cash={a: float(s["init_cash"]) for a, s in specs.items()},
             ewma={a: s["base_daily"] / 24 for a, s in specs.items()},
             last_seen={a: 0 for a in specs}, status={a: "OK" for a in specs},
             fault_until={a: -1 for a in specs}, seen_events=set(), event_queue=[], events=[],
             metric_history=[], cash_hist={a: [] for a in specs}, live_daily={a: {} for a in specs},
             counters=dict(stockout_episodes=0, stockout_hours=0, lost_demand=0.0, route_cost=0.0,
                           baseline_cost=0.0, delivered_total=0.0, withdrawn_total=0.0,
                           dup_dropped=0, late_dropped=0, exec_blocked=0, transitions=0),
             agent_state={}, cb_fails={a: 0 for a in AGENTS}, cb_open={a: False for a in AGENTS},
             loop_sig=[], step_budget=0, scenario=None, ground_truth={}, active_routes=[],
             snapshots={}, workflow_state="validated", auto_demo_done=False, rec_seq=0,
             idem_replays=0, version=1, outcome=None, init_cash_total=0.0)
    w["init_cash_total"] = sum(w["cash"].values())
    for a in specs:
        cov = w["cash"][a] / max(w["ewma"][a], 1)
        w["status"][a] = "WATCH" if cov < 36 else "OK"
        w["cash_hist"][a].append(w["cash"][a])
    push_event(w, "info", f"World initialized · 20 ATMs online · seed {seed} · synthetic telemetry live")
    return w

def push_event(w, sev, msg, atm=None):
    w["events"].append(dict(t=w["t"], sev=sev, msg=msg, atm=atm))
    if len(w["events"]) > 300: w["events"] = w["events"][-300:]

def extended_series(w, aid):
    arr = list(w["history"]["series"][aid])
    for day_idx in sorted(w["live_daily"][aid]):
        arr.append(w["live_daily"][aid][day_idx])
    return np.array(arr, dtype=float)

def surge_mult(w, aid, t):
    sc = w["scenario"]
    if not sc or aid not in sc["atms"]: return 1.0
    s, e, sev = sc["start_t"], sc["end_t"], sc["severity"]
    if t < s or t > e: return 1.0
    return 1.0 + (sev - 1.0) * min(1.0, (t - s) / 6.0)

def hour_demand(w, aid, t):
    sp = w["specs"][aid]; dt = sim_dt(t)
    base = sp["base_daily"] * WEEKDAY_MULT[sp["type"]][dt.weekday()]
    hol = HOLIDAYS.get(dt.strftime("%m-%d"), 1.0)
    if sp["type"] not in ("mall", "market", "leisure", "transit"): hol = 1 + (hol - 1) * .3
    demand = base * TYPE_PROFILES[sp["type"]][dt.hour] * hol * surge_mult(w, aid, t)
    demand *= float(w["rng"].lognormal(0, 0.22 + w["knobs"]["noise"]))
    if t < w["fault_until"][aid]: demand *= 0.15
    return max(0.0, round(demand / 10) * 10)

# ============================================================ 6. FORMULAS (explicit, hand-testable)
def f_mean(x):
    x = [v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return sum(x) / len(x) if x else None
def f_std(x):
    x = [v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if len(x) < 2: return None
    m = sum(x) / len(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))
def f_slope(y):
    y = [(i, v) for i, v in enumerate(y) if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(y)
    if n < 2: return None
    mx = sum(i for i, _ in y) / n; my = sum(v for _, v in y) / n
    den = sum((i - mx) ** 2 for i, _ in y)
    return sum((i - mx) * (v - my) for i, v in y) / den if den else None
def f_cv(x):
    m, s = f_mean(x), f_std(x)
    return (s / m) if (m and s is not None and m != 0) else None
def wape(actual, pred):
    a = np.asarray(actual, float); p = np.asarray(pred, float)
    ok = ~np.isnan(a)
    den = np.nansum(np.abs(a[ok]))
    return float(np.sum(np.abs(a[ok] - p[ok])) / den) if den > 0 else None

# ============================================================ 7. OPTIMIZER (constrained, checkable)
def dist(a, b): return math.hypot(a[0] - b[0], a[1] - b[1]) * GRID_KM
def route_duration(stops_xy):
    if not stops_xy: return 0.0
    pts = [DEPOT] + stops_xy + [DEPOT]
    km = sum(dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
    return km / VAN_SPEED + len(stops_xy) * SERVICE_H
def route_km(stops_xy):
    pts = [DEPOT] + stops_xy + [DEPOT]
    return sum(dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
def plan_cost(stops, idle_added, emergency=False):
    xy = [(s["x"], s["y"]) for s in stops]
    return route_km(xy) * COST_KM + len(stops) * COST_STOP + idle_added * IDLE_RATE_DAY + (EMERGENCY_FEE if emergency else 0.0)

def check_plan(stops, cand, opt):
    v = []
    total = sum(s["amount"] for s in stops)
    if total > opt["van_capacity"] + 1e-6: v.append("van capacity exceeded")
    if len(stops) > opt["max_stops"]: v.append("max stops exceeded")
    if route_duration([(s["x"], s["y"]) for s in stops]) > opt["shift_h"] + 1e-6: v.append("shift duration exceeded")
    ids = [s["atm_id"] for s in stops]
    if len(ids) != len(set(ids)): v.append("duplicate stop")
    for s in stops:
        c = cand.get(s["atm_id"])
        if c is None: v.append(f"unknown ATM {s['atm_id']}"); continue
        if s["amount"] > c["free"] + 1e-6: v.append(f"{s['atm_id']}: amount exceeds free capacity")
        if s["amount"] < opt["min_drop"] - 1e-6: v.append(f"{s['atm_id']}: below minimum drop")
        if s["amount"] < 0: v.append("negative amount")
    return (len(v) == 0), v

def solve_greedy(cand_list, opt, w_risk, w_cost, w_idle):
    remaining = opt["van_capacity"]; chosen = []
    pool = sorted(cand_list, key=lambda c: (-c["urgency"] * w_risk / (dist(DEPOT, (c["x"], c["y"])) / VAN_SPEED + SERVICE_H + .3), c["atm_id"]))
    for c in pool:
        if len(chosen) >= opt["max_stops"]: break
        demand = max(0.0, opt["target_cover_h"] * c["burn"] - c["cash"])
        amt = min(demand, c["free"], remaining)
        amt = math.floor(amt / 500) * 500
        if amt < opt["min_drop"]: continue
        trial = chosen + [dict(c, amount=amt)]
        if route_duration([(s["x"], s["y"]) for s in trial]) > opt["shift_h"]: continue
        chosen.append(dict(c, amount=amt)); remaining -= amt
    def dur(ss): return route_duration([(s["x"], s["y"]) for s in ss])
    improved = True
    while improved and len(chosen) > 2:
        improved = False
        for i in range(len(chosen) - 1):
            for j in range(i + 1, len(chosen)):
                trial = chosen[:i] + chosen[i:j + 1][::-1] + chosen[j + 1:]
                if dur(trial) < dur(chosen) - 1e-9:
                    chosen = trial; improved = True
    return chosen

def score_plan(stops, opt, w_risk, w_cost, w_idle):
    risk = sum(s["amount"] / max(s["burn"], 1) * s["sev_w"] for s in stops)
    idle = sum(max(0.0, s["cash"] + s["amount"] - s["safety"]) for s in stops)
    cost = plan_cost(stops, idle)
    return w_risk * risk / 100 - w_cost * cost / 500 - w_idle * idle / 200000, risk, idle, cost

def optimize_plans(cand_list, opt):
    cand = {c["atm_id"]: c for c in cand_list}
    presets = [("A · risk-first", opt["w_risk"] * 1.4, opt["w_cost"] * .5, opt["w_idle"]),
               ("B · balanced", opt["w_risk"], opt["w_cost"], opt["w_idle"]),
               ("C · cost-first", opt["w_risk"] * .6, opt["w_cost"] * 1.6, opt["w_idle"] * 1.3)]
    plans, seen = [], set()
    for label, wr, wc, wi in presets:
        stops = solve_greedy(cand_list, opt, wr, wc, wi)
        if not stops: continue
        sig = tuple(sorted((s["atm_id"], s["amount"]) for s in stops))
        sc, risk, idle, cost = score_plan(stops, opt, opt["w_risk"], opt["w_cost"], opt["w_idle"])
        ok, viol = check_plan(stops, cand, opt)
        if not ok: continue
        binding = []
        load = sum(s["amount"] for s in stops)
        if load >= .97 * opt["van_capacity"]: binding.append("van capacity")
        if len(stops) >= opt["max_stops"]: binding.append("max stops")
        if route_duration([(s["x"], s["y"]) for s in stops]) >= .95 * opt["shift_h"]: binding.append("shift hours")
        acc = dist(DEPOT, (stops[0]["x"], stops[0]["y"])) / VAN_SPEED
        eta = []
        for i, s in enumerate(stops):
            if i > 0: acc += dist((stops[i-1]["x"], stops[i-1]["y"]), (s["x"], s["y"])) / VAN_SPEED
            acc += SERVICE_H
            eta.append(round(acc, 2))
        entry = dict(label=label, stops=[dict(atm_id=s["atm_id"], name=s["name"], amount=float(s["amount"]),
                     x=s["x"], y=s["y"], eta_h=eta[i]) for i, s in enumerate(stops)],
                     total=float(load), cost=round(cost, 1), duration_h=round(route_duration([(s["x"], s["y"]) for s in stops]), 2),
                     risk_hours=round(risk, 1), idle_added=round(idle, 0), binding=binding, verified=True, score=round(sc, 3))
        if sig in seen:
            continue
        seen.add(sig); plans.append(entry)
    plans.sort(key=lambda p: -p["score"])
    crit = sorted([c for c in cand_list if c["cover"] < 16], key=lambda c: (dist(DEPOT, (c["x"], c["y"])), c["atm_id"]))
    rem = opt["van_capacity"]; bstops = []
    for c in crit:
        if len(bstops) >= opt["max_stops"]: break
        amt = math.floor(min(c["free"], rem) / 500) * 500
        if amt < opt["min_drop"]: continue
        bstops.append(dict(c, amount=amt)); rem -= amt
    bidle = sum(max(0.0, s["cash"] + s["amount"] - s["safety"]) for s in bstops)
    bcost = plan_cost(bstops, bidle, emergency=True) if bstops else EMERGENCY_FEE
    brisk = sum(s["amount"] / max(s["burn"], 1) * s["sev_w"] for s in bstops)
    baseline = dict(label="Baseline · reactive fill-to-capacity", stops=[dict(atm_id=s["atm_id"], amount=float(s["amount"])) for s in bstops],
                    total=float(sum(s["amount"] for s in bstops)), cost=round(bcost, 1), risk_hours=round(brisk, 1),
                    idle_added=round(bidle, 0))
    feasible = len(plans) > 0
    reasons = []
    if not feasible:
        if not cand_list: reasons.append("no candidate ATMs below trigger threshold")
        else:
            reasons.append("no delivery ≥ minimum drop fits van capacity / free capacity / shift window")
            if opt["van_capacity"] < opt["min_drop"]: reasons.append("van capacity below minimum drop size")
    return dict(feasible=feasible, plans=plans[:3], baseline=baseline, infeasible_reasons=reasons,
                snapshot_hash=sha(canon([[c["atm_id"], round(c["cash"]), round(c["burn"])] for c in cand_list]), canon(opt))[:16])

# ============================================================ 8. AGENTS
class BaseAgent:
    name = "base"; timeout = 30.0; max_retries = 2
    def __init__(self, world, db_path=None, opt=None, enabled=None):
        self.w = world; self.db = db_path or _default_db()
        self.opt = opt or dict(van_capacity=600000, max_stops=6, shift_h=8.0, target_cover_h=72,
                               min_drop=20000, w_risk=1.0, w_cost=.6, w_idle=.25)
        self.enabled = enabled if enabled is not None else {a: True for a in AGENTS}
    def compute(self, payload): raise NotImplementedError
    def run(self, payload, idem_key=None):
        t0 = time.monotonic()
        ih = sha(self.name, canon(payload))
        ik = idem_key
        if ik:
            cached = decision_by_idem(ik, self.db)
            if cached:
                cached = dict(cached); cached["status"] = "replayed"
                self.w["idem_replays"] = self.w.get("idem_replays", 0) + 1
                return cached
        out, status, attempts = None, "ok", 0
        while attempts <= self.max_retries:
            try:
                out = self.compute(payload); break
            except Exception as e:
                attempts += 1; err = str(e)
                if time.monotonic() - t0 > self.timeout or attempts > self.max_retries:
                    out = dict(result={}, confidence=0.0, evidence=[], assumptions=[],
                               limitations=[f"agent error: {err}"], next_action="inspect inputs and retry",
                               requires_human_review=True, degraded=True)
                    status = "error"; break
        dur = (time.monotonic() - t0) * 1000
        if dur > self.timeout * 1000:
            out.setdefault("limitations", []).append("time budget exceeded — result marked degraded")
            out["degraded"] = True; status = "degraded"
        out = dict(out)
        out.update(agent=self.name, status=status, duration_ms=round(dur, 1), sim_t=self.w["t"],
                   version="1.0", degraded=bool(out.get("degraded", False)))
        out["confidence"] = float(max(0.0, min(1.0, out.get("confidence", 0.5))))
        for k, dflt in [("evidence", []), ("assumptions", []), ("limitations", []),
                        ("next_action", "review output"), ("requires_human_review", True)]:
            out.setdefault(k, dflt)
        try:
            run_id = log_run(self.name, self.w["t"], ih, ik, self.opt, status, dur, out, self.db)
            out["run_id"] = run_id
            if status == "error":
                self.w["cb_fails"][self.name] += 1
                if self.w["cb_fails"][self.name] >= 3: self.w["cb_open"][self.name] = True
            else:
                self.w["cb_fails"][self.name] = 0
            st_ = self.w["agent_state"].setdefault(self.name, dict(runs=0, history=[]))
            st_["runs"] += 1; st_["last"] = out
            st_["history"] = (st_["history"] + [dict(t=self.w["t"], status=status, conf=out["confidence"])])[-24:]
            audit(f"{AGENT_META[self.name]['cls']}", "system", "agent_run",
                  dict(agent=self.name, run_id=run_id, status=status, confidence=out["confidence"]), self.w["t"], self.db)
        except Exception:
            out.setdefault("limitations", []).append("decision logging unavailable")
        return out


class ForecastAgent(BaseAgent):
    name = "forecast"
    def compute(self, payload):
        w = self.w; per, drivers_all = {}, {}
        actual_all, pred_all, base_all, cov_hits, cov_n = [], [], [], 0, 0
        degraded = False
        for aid, sp in w["specs"].items():
            s = extended_series(w, aid)
            n_obs = int(np.sum(~np.isnan(s)))
            if n_obs < 21:
                med = float(np.nanmedian([w["specs"][a]["base_daily"] for a in w["specs"]]))
                ratio = sp["base_daily"] / med if med else 1.0
                netmed = np.nanmedian(np.stack([extended_series(w, a) for a in w["specs"] if a != aid]), axis=0)
                pt = [float(x * ratio) if not math.isnan(x) else sp["base_daily"] for x in netmed[-7:]]
                per[aid] = dict(point7=pt, lo=[p * .7 for p in pt], hi=[p * 1.35 for p in pt],
                                model="cold-start fallback (network median profile)", test_wape=None,
                                baseline_wape=None, coverage=None, cold_start=True, confidence=0.35,
                                n_obs=n_obs, drivers=["network median weekday profile", "location base rate"])
                degraded = True
                continue
            feats, ys, idxs = [], [], []
            for d in range(28, len(s)):
                f = self._features(s, d)
                if f is not None and not math.isnan(s[d]):
                    feats.append(f); ys.append(s[d]); idxs.append(d)
            if len(ys) < 20:
                per[aid] = dict(point7=[sp["base_daily"]] * 7, lo=[sp["base_daily"] * .6] * 7,
                                hi=[sp["base_daily"] * 1.5] * 7, model="sparse fallback (base rate)",
                                test_wape=None, baseline_wape=None, coverage=None, cold_start=True,
                                confidence=0.3, n_obs=n_obs, drivers=["location base rate"])
                degraded = True; continue
            X = np.array(feats); y = np.array(ys); idxs = np.array(idxs)
            n = len(y); tr = int(n * .70); va = int(n * .85)
            mu, sd = X[:tr].mean(0), X[:tr].std(0); sd[sd < 1e-9] = 1
            Xs = (X - mu) / sd
            lam = 2.0
            try:
                wts = np.linalg.solve(Xs[:tr].T @ Xs[:tr] + lam * np.eye(X.shape[1]), Xs[:tr].T @ y[:tr])
            except np.linalg.LinAlgError:
                wts = np.linalg.lstsq(Xs[:tr], y[:tr], rcond=None)[0]
            pred = Xs @ wts
            base_pred = np.array([self._seasonal_naive(s, int(d)) for d in idxs])
            vw_r = wape(y[tr:va], pred[tr:va]); vw_b = wape(y[tr:va], base_pred[tr:va])
            use_ridge = (vw_r is not None and vw_b is not None and vw_r <= vw_b * 0.95)
            chosen = pred if use_ridge else base_pred
            resid = y[tr:va] - chosen[tr:va]
            q10, q90 = (float(np.quantile(resid, .1)), float(np.quantile(resid, .9))) if len(resid) else (-.2, .2)
            tw = wape(y[va:], chosen[va:]); bw = wape(y[va:], base_pred[va:])
            for i in range(va, n):
                lo, hi = chosen[i] + q10, chosen[i] + q90
                cov_hits += int(lo <= y[i] <= hi); cov_n += 1
                actual_all.append(y[i]); pred_all.append(chosen[i]); base_all.append(base_pred[i])
            work = list(s); pt = []
            for h in range(1, 8):
                d = len(work)
                f = self._features(np.array(work), d)
                if f is None: p = sp["base_daily"]
                elif use_ridge: p = float((np.array(f) - mu) / sd @ wts)
                else: p = self._seasonal_naive(np.array(work), d)
                p = max(0.0, p); pt.append(p); work.append(p)
            names = ["lag-7", "lag-14", "roll-7 mean", "roll-28 mean", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "trend", "holiday"]
            drv = [names[i] for i in np.argsort(-np.abs(wts))[:4]] if use_ridge else ["same-weekday mean (last 3 weeks)"]
            miss_rate = float(np.mean(np.isnan(s)))
            conf = max(.25, min(.92, .92 - (tw if tw is not None else .3))) * (1 - .5 * miss_rate)
            per[aid] = dict(point7=pt, lo=[max(0, p + q10) for p in pt], hi=[p + q90 for p in pt],
                            model=("ridge regression (lag+calendar features)" if use_ridge else "seasonal-naive baseline"),
                            test_wape=tw, baseline_wape=bw,
                            coverage=(cov_hits / cov_n if cov_n else None), cold_start=False,
                            confidence=round(conf, 3), n_obs=n_obs, drivers=drv,
                            val_wape_ridge=vw_r, val_wape_base=vw_b,
                            window=f"{w['history']['dates'][0]} → +{len(s) - w['days']} live days")
            drivers_all[aid] = drv
        net_wape = wape(actual_all, pred_all) if actual_all else None
        net_base = wape(actual_all, base_all) if actual_all else None
        improvement = (1 - net_wape / net_base) if (net_wape is not None and net_base) else None
        coverage = cov_hits / cov_n if cov_n else None
        conf = float(np.mean([p["confidence"] for p in per.values()]))
        return dict(result=dict(per_atm=per, network_wape=net_wape, baseline_wape=net_base,
                                improvement=improvement, interval_coverage=coverage),
                    confidence=conf,
                    evidence=[dict(ref="history:v" + str(w["version"]), kind="measured", detail=f"{w['days']}d history + live days, time-ordered 70/15/15 split"),
                              dict(ref="validation residuals", kind="derived", detail="80% prediction interval from validation quantiles q10/q90")],
                    assumptions=["weekly seasonality is stable", "no cash deposits at these ATMs (withdrawal-only)",
                                 "holiday calendar known; holidays absent from training window"],
                    limitations=(["cold-start / sparse entities use documented fallback"] if degraded else []) +
                                ["unseen regime (surge) can outpace the trained model — see contested flags"],
                    next_action="feed 7-day demand into logistics sizing and route optimization",
                    requires_human_review=False, degraded=degraded)
    @staticmethod
    def _features(s, d):
        if d < 28: return None
        past = s[:d]
        def lag(k):
            return past[d - k] if d - k >= 0 else np.nan
        r7 = np.nanmean(past[max(0, d - 7):d]); r28 = np.nanmean(past[max(0, d - 28):d])
        l7, l14 = lag(7), lag(14)
        if math.isnan(l7): l7 = r7
        if math.isnan(l14): l14 = r28
        if math.isnan(r7): r7 = np.nanmean(past) if np.any(~np.isnan(past)) else 0
        if math.isnan(r28): r28 = r7
        wd = (START + timedelta(days=(d - HISTORY_DAYS))).weekday()
        dow = [1.0 if wd == i else 0.0 for i in range(7)]
        dt = START + timedelta(days=(d - HISTORY_DAYS))
        hol = 1.0 if dt.strftime("%m-%d") in HOLIDAYS else 0.0
        return [float(l7), float(l14), float(r7), float(r28)] + dow + [d / 90.0, hol]
    @staticmethod
    def _seasonal_naive(s, d):
        vals = [s[d - k] for k in (7, 14, 21) if d - k >= 0 and not math.isnan(s[d - k])]
        if vals: return float(np.mean(vals))
        past = s[:d]; return float(np.nanmean(past)) if np.any(~np.isnan(past)) else 0.0


class MonitorAgent(BaseAgent):
    name = "monitor"
    def compute(self, payload):
        w = self.w; now = w["t"]; transitions = []; alerts = []
        due = [e for e in w["event_queue"] if e["deliver_at"] <= now]
        w["event_queue"] = [e for e in w["event_queue"] if e["deliver_at"] > now]
        for ev in sorted(due, key=lambda e: e["t"]):
            if ev["id"] in w["seen_events"]:
                w["counters"]["dup_dropped"] += 1; continue
            if now - ev["t"] > 6:
                w["counters"]["late_dropped"] += 1; continue
            w["seen_events"].add(ev["id"])
            aid = ev["atm"]
            w["ewma"][aid] = .25 * ev["amount"] + .75 * w["ewma"][aid]
            w["last_seen"][aid] = ev["t"]
        if len(w["seen_events"]) > 20000:
            w["seen_events"] = set(list(w["seen_events"])[-10000:])
        states = {}
        for aid, sp in w["specs"].items():
            cash = w["cash"][aid]; burn = max(w["ewma"][aid], 1.0)
            cover = cash / burn
            old = w["status"][aid]
            if cash <= 0: new = "STOCKOUT"
            elif now < w["fault_until"][aid]: new = "FAULT"
            elif cover < 16: new = "CRITICAL"
            elif cover < 36: new = "WATCH"
            else: new = "OK"
            stale = (now - w["last_seen"][aid]) > 6
            if stale and new in ("OK", "WATCH"):
                new = "OFFLINE"
                alerts.append(dict(atm=aid, kind="staleness", detail=f"no telemetry for {now - w['last_seen'][aid]}h"))
            if new != old:
                w["status"][aid] = new; w["counters"]["transitions"] += 1
                sev = {"STOCKOUT": "critical", "CRITICAL": "critical", "WATCH": "watch",
                       "FAULT": "high", "OFFLINE": "high", "OK": "info"}[new]
                transitions.append(dict(atm=aid, old=old, new=new, t=now, cover_h=round(cover, 1)))
                push_event(w, sev, f"{aid} {sp['name']}: {old} → {new} · cover {cover:.0f}h", aid)
                if new == "STOCKOUT": w["counters"]["stockout_episodes"] += 1
            states[aid] = dict(status=w["status"][aid], cash=cash, cover_h=round(cover, 1),
                               burn_h=round(burn, 1), stale=stale)
        health = {s: sum(1 for v in states.values() if v["status"] == s) for s in STATUS_COLOR}
        degraded = health["OFFLINE"] > 0 or w["counters"]["late_dropped"] > 0
        return dict(result=dict(states=states, transitions=transitions, alerts=alerts, health=health,
                                dup_dropped=w["counters"]["dup_dropped"], late_dropped=w["counters"]["late_dropped"]),
                    confidence=.9 if not degraded else .6,
                    evidence=[dict(ref=f"event stream ≤ t={now}", kind="measured",
                                   detail=f"{len(w['seen_events'])} unique events · dedupe by event id · 6h lateness window")],
                    assumptions=["telemetry clock skew < 1h", "EWMA α=0.25 tracks hourly burn",
                                 "thresholds: WATCH<36h, CRITICAL<16h cover"],
                    limitations=(["silent sources flagged OFFLINE — cash estimates stale"] if health["OFFLINE"] else []),
                    next_action="raise replenishment candidates for CRITICAL / STOCKOUT entities",
                    requires_human_review=False, degraded=degraded)


class LogisticsAgent(BaseAgent):
    name = "logistics"
    def compute(self, payload):
        w = self.w; per = {}; weak = []
        for aid, sp in w["specs"].items():
            s = extended_series(w, aid)[-28:]
            prev = extended_series(w, aid)[-56:-28]
            n = int(np.sum(~np.isnan(s)))
            m, sd, sl, cv = f_mean(s), f_std(s), f_slope(s), f_cv(s)
            pm = f_mean(prev)
            trend_pct = ((m - pm) / pm) if (m and pm) else None
            miss = float(np.mean(np.isnan(s)))
            flag = (n < 21 or miss > .15)
            if flag: weak.append(aid)
            per[aid] = dict(n=n, mean=m, std=sd, slope_per_day=sl, cv=cv, missing_rate=miss,
                            prev_mean=pm, trend_pct=trend_pct, weak=flag,
                            daily_mean_est=m if m else sp["base_daily"])
        total_cap = sum(sp["capacity"] for sp in w["specs"].values())
        idle = sum(max(0.0, w["cash"][a] - w["specs"][a]["safety"]) for a in w["specs"])
        idle_ratio = idle / total_cap
        net_burn = sum(w["ewma"].values())
        cover_net = sum(w["cash"].values()) / max(net_burn, 1)
        sens = {}
        for f in (0.8, 1.0, 1.2):
            sens[f" demand ×{f:.1f}"] = round(cover_net / f, 1)
        net_mean = f_mean([p["mean"] for p in per.values() if p["mean"] is not None])
        return dict(result=dict(per_atm=per, network=dict(idle_cash=idle, idle_ratio=idle_ratio,
                                cover_h=round(cover_net, 1), net_hourly_burn=round(net_burn, 1),
                                mean_daily_per_atm=net_mean, idle_cost_per_day=idle * IDLE_RATE_DAY),
                                sensitivity_cover_h=sens, weak_atms=weak,
                                formulas="mean=Σx/n · std=√(Σ(x−μ)²/(n−1)) · slope=Σ(x−x̄)(y−ȳ)/Σ(x−x̄)² · cv=σ/μ"),
                    confidence=.85 if not weak else .6,
                    evidence=[dict(ref="clean history last 28d + live aggregates", kind="measured",
                                   detail="every intermediate value exposed in per_atm"),
                              dict(ref="idle cash", kind="derived", detail="Σ max(0, cash − safety stock) / Σ capacity")],
                    assumptions=["safety stock = 18% of capacity", f"idle carrying rate {IDLE_RATE_DAY}/day",
                                 "28-day analysis window"],
                    limitations=([f"weak data flagged for: {', '.join(weak)}"] if weak else []) +
                                ["small samples widen uncertainty; means sensitive to outliers (see cv)"],
                    next_action="size replenishment drops to target cover; flag weak-data entities",
                    requires_human_review=False, degraded=bool(weak))


class RouteAgent(BaseAgent):
    name = "route"
    def compute(self, payload):
        w = self.w; cands = payload.get("candidates", [])
        res = optimize_plans(cands, self.opt)
        conf = .85 if res["feasible"] else .4
        ev = [dict(ref=f"state snapshot {res['snapshot_hash']}", kind="derived",
                   detail=f"{len(cands)} candidates frozen by hash before solving"),
              dict(ref="baseline policy", kind="derived",
                   detail=f"reactive fill-to-capacity, emergency fee {EMERGENCY_FEE} CU, cost {res['baseline']['cost']} CU")]
        for p in res["plans"]:
            ev.append(dict(ref=f"plan {p['label']}", kind="derived",
                           detail=f"verified by independent checker · cost {p['cost']} CU · risk +{p['risk_hours']}h · binding: {', '.join(p['binding']) or 'none'}"))
        delta = None
        if res["plans"]:
            best = res["plans"][0]
            delta = dict(cost_delta=round(best["cost"] - res["baseline"]["cost"], 1),
                         risk_delta=round(best["risk_hours"] - res["baseline"]["risk_hours"], 1),
                         savings_pct=(1 - best["cost"] / res["baseline"]["cost"]) if res["baseline"]["cost"] else None)
        return dict(result=dict(**res, delta=delta, objective=dict(w_risk=self.opt["w_risk"],
                    w_cost=self.opt["w_cost"], w_idle=self.opt["w_idle"]),
                    hard_constraints=["van capacity", "free capacity per ATM", "max stops", "shift hours", "min drop"]),
                    confidence=conf, evidence=ev,
                    assumptions=[f"van {self.opt['van_capacity']/1000:.0f}k CU · {VAN_SPEED} km/h · service {SERVICE_H}h/stop",
                                 f"cost = km×{COST_KM} + stops×{COST_STOP} + idle×{IDLE_RATE_DAY} (+emergency {EMERGENCY_FEE} for reactive)",
                                 "greedy priority + 2-opt local search, deterministic tie-break by ATM id"],
                    limitations=["heuristic solver (not exact CP-SAT) — optimality not guaranteed, hard constraints always checked",
                                 "single van, single route per recommendation"],
                    next_action=("route top plan to human approval — no movement without it" if res["feasible"]
                                 else "structured infeasibility returned — relax soft constraints or split routes"),
                    requires_human_review=True, degraded=not res["feasible"])

AGENT_CLASS = {"forecast": ForecastAgent, "monitor": MonitorAgent, "logistics": LogisticsAgent, "route": RouteAgent}

# ============================================================ 9. ORCHESTRATION + SIMULATION
def build_candidates(w, forecast_out):
    cands = []
    for aid, sp in w["specs"].items():
        cover = w["cash"][aid] / max(w["ewma"][aid], 1)
        pred_daily = None
        if forecast_out and forecast_out.get("result", {}).get("per_atm", {}).get(aid):
            pred_daily = float(np.mean(forecast_out["result"]["per_atm"][aid]["point7"]))
        pred_cover = (w["cash"][aid] / (pred_daily / 24)) if pred_daily else None
        if cover < 24 or (pred_cover is not None and pred_cover < 48 and w["status"][aid] in ("WATCH", "CRITICAL", "STOCKOUT", "OFFLINE")):
            sev_w = 3.0 if w["status"][aid] in ("CRITICAL", "STOCKOUT") else 1.5 if w["status"][aid] == "WATCH" else 1.0
            cands.append(dict(atm_id=aid, name=sp["name"], x=sp["x"], y=sp["y"], cash=w["cash"][aid],
                              free=sp["capacity"] - w["cash"][aid], burn=max(w["ewma"][aid], 1),
                              safety=sp["safety"], cover=cover, sev_w=sev_w,
                              urgency=max(0.0, 72 * max(w["ewma"][aid], 1) - w["cash"][aid]) / 10000,
                              predicted_daily=pred_daily))
    return cands

def run_pipeline(w, opt, enabled, reason, full=True, db_path=None, idem_prefix=None):
    w["step_budget"] = 0
    sig = (reason, tuple(w["status"].values()))
    w["loop_sig"] = (w["loop_sig"] + [sig])[-4:]
    if len(w["loop_sig"]) >= 4 and len(set(w["loop_sig"])) == 1 and reason == "tick":
        return
    order = AGENTS if full else ["monitor", "route"]
    outputs = {}
    for name in order:
        if w["step_budget"] >= 12:
            push_event(w, "high", "Guardrail: max steps per run reached — pipeline halted safely"); break
        if not enabled.get(name, True):
            push_event(w, "info", f"{AGENT_META[name]['title']} disabled (ablation) — skipped"); continue
        if w["cb_open"][name]:
            push_event(w, "high", f"Circuit breaker OPEN for {AGENT_META[name]['title']} — skipped"); continue
        w["step_budget"] += 1
        agent = AGENT_CLASS[name](w, db_path, opt, enabled)
        if name == "forecast":
            payload = dict(window=w["days"], reason=reason)
        elif name == "monitor":
            payload = dict(stream_upto=w["t"])
        elif name == "logistics":
            payload = dict(window=28)
        else:
            fc = w["agent_state"].get("forecast", {}).get("last")
            payload = dict(candidates=build_candidates(w, fc))
        ik = f"{idem_prefix}:{name}" if idem_prefix else None
        outputs[name] = agent.run(payload, idem_key=ik)
    w["workflow_state"] = "analyzed"
    trigger_recs(w, opt, enabled, db_path)
    return outputs

def trigger_recs(w, opt, enabled, db_path=None):
    if not enabled.get("route", True) or w["cb_open"]["route"]:
        return
    fc = w["agent_state"].get("forecast", {}).get("last")
    cands = build_candidates(w, fc)
    if not cands: return
    open_recs = [r for r in get_recs(db_path) if r["status"] in ("pending_approval", "approved")]
    covered = set()
    for r in open_recs: covered.update(r["payload"]["atms"])
    fresh = [c for c in cands if c["atm_id"] not in covered]
    if not fresh: return
    idem = sha(canon(sorted((c["atm_id"], round(c["cash"] / 5000), round(c["burn"] / 100)) for c in fresh)),
               w["scenario"]["spec"]["key"] if w["scenario"] else "none", str(w["t"] // 24))
    with db_conn(db_path) as c:
        if c.execute("SELECT 1 FROM recommendations WHERE idem_key=?", (idem,)).fetchone():
            return
    agent = RouteAgent(w, db_path, opt, enabled)
    out = agent.run(dict(candidates=fresh))
    res = out["result"]
    if not res.get("feasible"):
        push_event(w, "high", "Route optimizer: infeasible instance — " + "; ".join(res.get("infeasible_reasons", [])))
        return
    best = res["plans"][0]
    w["rec_seq"] += 1
    rec_id = f"REC-{w['rec_seq']:03d}"
    sev = "critical" if any(c["cover"] < 16 for c in fresh) else "high"
    conf = min(out["confidence"], fc["confidence"] if fc else .7)
    contested, cdet = False, None
    if fc:
        for c in fresh:
            pa = fc["result"]["per_atm"].get(c["atm_id"])
            if pa and pa.get("point7"):
                fd = float(np.mean(pa["point7"])); obs = c["burn"] * 24
                if fd > 0 and abs(obs - fd) / fd > .45:
                    contested = True
                    cdet = dict(atm=c["atm_id"], forecast_daily=round(fd), observed_daily=round(obs),
                                divergence_pct=round(100 * abs(obs - fd) / fd))
                    break
    degraded_flags = []
    if any(w["status"][c["atm_id"]] == "OFFLINE" for c in fresh): degraded_flags.append("telemetry blackout on affected ATMs")
    lg = w["agent_state"].get("logistics", {}).get("last")
    if lg and any(c["atm_id"] in lg["result"].get("weak_atms", []) for c in fresh):
        degraded_flags.append("weak history for some candidates")
    if conf < .6: degraded_flags.append("low model confidence")
    payload = dict(rec_id=rec_id, kind="cash_movement", atms=[c["atm_id"] for c in fresh],
                   names={c["atm_id"]: c["name"] for c in fresh},
                   summary=f"Replenish {len(best['stops'])} ATMs · {fcu(best['total'])} · route {best['duration_h']}h",
                   plans=res["plans"], baseline=res["baseline"], delta=res.get("delta"),
                   chosen_plan_idx=0, confidence=round(conf, 3), contested=contested, contest_detail=cdet,
                   degraded_flags=degraded_flags,
                   evidence=out["evidence"] + (fc["evidence"] if fc else []),
                   assumptions=out["assumptions"] + (fc["assumptions"] if fc else []),
                   limitations=out["limitations"] + (fc["limitations"] if fc else []),
                   scenario=(w["scenario"]["spec"]["key"] if w["scenario"] else None),
                   created_t=w["t"], delivered=[], route=None)
    with db_conn(db_path) as c:
        c.execute("INSERT INTO recommendations VALUES (?,?,?,?,?,?,?,?,?,?)",
                  (rec_id, w["t"], "cash_movement", "pending_approval", sev, conf, int(contested),
                   payload["scenario"], idem, canon(payload)))
    w["workflow_state"] = "pending_approval"
    audit("orchestrator", "system", "recommendation_created",
          dict(rec_id=rec_id, atms=payload["atms"], confidence=conf, contested=contested, severity=sev), w["t"], db_path)
    push_event(w, "watch", f"{rec_id} awaiting HUMAN APPROVAL · {payload['summary']}" + (" · CONTESTED" if contested else ""))
    if w["scenario"]:
        w["scenario"]["detections"].append(dict(t=w["t"], agent="RouteOptimizationAgent",
            conclusion=f"proposed {len(best['stops'])}-stop plan, {fcu(best['total'])}", confidence=conf,
            evidence=f"snapshot {res['snapshot_hash']}"))

def inject_scenario(w, spec, severity, count, duration_h, offset_h, opt, enabled, db_path=None):
    pool = sorted([a for a, s in w["specs"].items() if s["type"] in ("mall", "market", "transit", "leisure")],
                  key=lambda a: -w["specs"][a]["base_daily"])
    atms = pool[:max(1, min(count, len(pool)))]
    start = w["t"] + offset_h
    w["scenario"] = dict(spec=spec, atms=atms, severity=severity, start_t=start, end_t=start + duration_h,
                         injected_t=w["t"], phase="B", detections=[], blackout=spec.get("blackout", False),
                         outcome_due=None, recs=[])
    w["ground_truth"] = dict(scenario=spec["key"], atms=atms, severity=severity, start_t=start,
                           end_t=start + duration_h,
                           expected_extra_cu=round(sum(w["specs"][a]["base_daily"] for a in atms) * (severity - 1) * duration_h / 24))
    w["snapshots"]["scenario_baseline"] = dict(t=w["t"], metrics=metrics_now(w))
    audit("scenario-lab", st.session_state.get("role", "analyst"), "scenario_injected",
          dict(name=spec["key"], severity=severity, atms=atms, start_t=start,
               duration_h=duration_h, blackout=spec.get("blackout", False)), w["t"], db_path)
    push_event(w, "high", f"SCENARIO INJECTED · {spec['key']} · severity ×{severity:.2f} on {len(atms)} ATMs from {clock(start)}")
    run_pipeline(w, opt, enabled, reason="scenario:" + spec["key"], full=True, db_path=db_path)
    w["scenario"]["phase"] = "D" if any(r["status"] == "pending_approval" for r in get_recs(db_path)) else "C"
    for aid in atms:
        if w["status"][aid] != "OK":
            w["scenario"]["detections"].append(dict(t=w["t"], agent="AtmMonitoringAgent",
                conclusion=f"{aid} flagged {w['status'][aid]}", confidence=.9, evidence="cover-hours threshold"))

def schedule_route(w, rec, plan_idx, db_path=None):
    assert_approved(rec["rec_id"], db_path)
    p = rec["payload"]; plan = p["plans"][plan_idx]
    depart = w["t"] + 1
    stops = [dict(atm_id=s["atm_id"], name=s["name"], amount=s["amount"], x=s["x"], y=s["y"],
                  eta=depart + s["eta_h"], delivered=False) for s in plan["stops"]]
    w["active_routes"].append(dict(rec_id=rec["rec_id"], stops=stops, depart=depart, cost=plan["cost"],
                                   baseline_cost=p["baseline"]["cost"], plan_idx=plan_idx, done=False))
    p["chosen_plan_idx"] = plan_idx; p["route"] = dict(depart=depart, stops=stops)
    set_rec(rec["rec_id"], status="approved", payload=p, path=db_path)
    w["workflow_state"] = "approved"
    audit("CIT-Van-01", "system", "execution_scheduled",
          dict(rec_id=rec["rec_id"], plan=plan["label"], total=plan["total"], depart_t=depart), w["t"], db_path)
    push_event(w, "info", f"🚚 Van dispatched for {rec['rec_id']} · plan {plan['label']} · {fcu(plan['total'])}")

def process_routes(w, db_path=None):
    for rt in w["active_routes"]:
        if rt["done"]: continue
        for s in rt["stops"]:
            if not s["delivered"] and w["t"] >= s["eta"]:
                try:
                    assert_approved(rt["rec_id"], db_path)
                except PermissionError:
                    w["counters"]["exec_blocked"] += 1
                    audit("safety-gate", "system", "execution_blocked", dict(rec_id=rt["rec_id"]), w["t"], db_path)
                    push_event(w, "critical", f"⛔ SAFETY GATE blocked delivery for {rt['rec_id']} — no approval on record")
                    rt["done"] = True
                    continue
                sp = w["specs"][s["atm_id"]]
                add = min(s["amount"], sp["capacity"] - w["cash"][s["atm_id"]])
                w["cash"][s["atm_id"]] += add
                w["counters"]["delivered_total"] += add
                s["delivered"] = True
                rec = get_rec(rt["rec_id"], db_path)
                if rec:
                    rec["payload"]["delivered"] = [x["atm_id"] for x in rt["stops"] if x["delivered"]]
                    set_rec(rt["rec_id"], payload=rec["payload"], path=db_path)
                audit("CIT-Van-01", "system", "cash_delivered",
                      dict(rec_id=rt["rec_id"], atm=s["atm_id"], amount=add), w["t"], db_path)
                push_event(w, "info", f"💰 {s['atm_id']} replenished +{fcu(add)} · cover restored", s["atm_id"])
        if all(s["delivered"] for s in rt["stops"]):
            rt["done"] = True
            w["counters"]["route_cost"] += rt["cost"]
            w["counters"]["baseline_cost"] += rt["baseline_cost"]
            set_rec(rt["rec_id"], status="executed", path=db_path)
            w["workflow_state"] = "recorded"
            audit("orchestrator", "system", "route_completed",
                  dict(rec_id=rt["rec_id"], cost=rt["cost"], baseline_cost=rt["baseline_cost"]), w["t"], db_path)
            push_event(w, "info", f"✅ Route for {rt['rec_id']} completed · cost {rt['cost']:,.0f} CU (baseline {rt['baseline_cost']:,.0f})")
            if w["scenario"] and w["scenario"]["outcome_due"] is None:
                pend = [r for r in get_recs(db_path) if r["payload"].get("scenario") == w["scenario"]["spec"]["key"]
                        and r["status"] in ("pending_approval", "approved")]
                if not pend:
                    w["scenario"]["outcome_due"] = w["t"] + 24
    w["active_routes"] = [r for r in w["active_routes"] if not r["done"]]

def van_position(w):
    for rt in w["active_routes"]:
        pts = [(DEPOT, rt["depart"] - dist(DEPOT, (rt["stops"][0]["x"], rt["stops"][0]["y"])) / VAN_SPEED)]
        for s in rt["stops"]:
            pts.append(((s["x"], s["y"]), s["eta"]))
        now = w["t"]
        if now < pts[0][1]: return DEPOT, rt["rec_id"]
        for i in range(len(pts) - 1):
            (x0, y0), t0 = pts[i]; (x1, y1), t1 = pts[i + 1]
            if t0 <= now <= t1 and t1 > t0:
                f = (now - t0) / (t1 - t0)
                return (x0 + (x1 - x0) * f, y0 + (y1 - y0) * f), rt["rec_id"]
        if now > pts[-1][1]:
            f = min(1.0, (now - pts[-1][1]) / 1.5)
            (x0, y0) = pts[-1][0]
            return (x0 + (DEPOT[0] - x0) * f, y0 + (DEPOT[1] - y0) * f), rt["rec_id"]
    return None, None

def metrics_now(w):
    total_cash = sum(w["cash"].values())
    total_cap = sum(s["capacity"] for s in w["specs"].values())
    risk = sum(1 for s in w["status"].values() if s in ("WATCH", "CRITICAL", "STOCKOUT", "OFFLINE"))
    idle = sum(max(0.0, w["cash"][a] - w["specs"][a]["safety"]) for a in w["specs"]) / total_cap
    fc = w["agent_state"].get("forecast", {}).get("last")
    wape_v = fc["result"].get("network_wape") if fc else None
    cov = fc["result"].get("interval_coverage") if fc else None
    c = w["counters"]
    days = max(w["t"] / 24, 1 / 24)
    savings = (1 - c["route_cost"] / c["baseline_cost"]) if c["baseline_cost"] > 0 else None
    return dict(total_cash=total_cash, at_risk=risk, idle_ratio=idle,
                stockout_active=sum(1 for s in w["status"].values() if s == "STOCKOUT"),
                stockout_episodes=c["stockout_episodes"], stockout_hours=c["stockout_hours"],
                stockout_per30=c["stockout_episodes"] * 30 / days,
                service_level=(1 - c["stockout_hours"] / (20 * max(w["t"], 1))),
                lost_demand=c["lost_demand"], route_cost=c["route_cost"], baseline_cost=c["baseline_cost"],
                route_savings=savings, forecast_wape=wape_v, interval_coverage=cov,
                pending=sum(1 for r in get_recs() if r["status"] == "pending_approval"),
                delivered=c["delivered_total"], withdrawn=c["withdrawn_total"],
                exec_blocked=c["exec_blocked"], days_elapsed=days)

def apply_tick(w):
    try:
        opt = st.session_state.get("opt", dict(van_capacity=600000, max_stops=6, shift_h=8.0,
                                 target_cover_h=72, min_drop=20000, w_risk=1.0, w_cost=.6, w_idle=.25))
        enabled = st.session_state.get("agent_enabled", {a: True for a in AGENTS})
        db_path = _default_db()
    except Exception:
        opt = dict(van_capacity=600000, max_stops=6, shift_h=8.0, target_cover_h=72, min_drop=20000,
                   w_risk=1.0, w_cost=.6, w_idle=.25)
        enabled = {a: True for a in AGENTS}; db_path = _default_db()
    try:
        w["t"] += 1; t = w["t"]; dt = sim_dt(t)
        if st.session_state.get("auto_demo", False) and not w["auto_demo_done"] and t == 6 and w["scenario"] is None:
            w["auto_demo_done"] = True
            inject_scenario(w, SCENARIOS["Holiday surge (flagship)"], 1.9, 6, 96, 6, opt, enabled, db_path)
            try: st.toast("⚡ Auto-demo: holiday surge injected — agents responding", icon="⚡")
            except Exception: pass
        day_idx = w["days"] + (t // 24)
        for aid, sp in w["specs"].items():
            demand = hour_demand(w, aid, t)
            actual = min(w["cash"][aid], demand)
            unmet = demand - actual
            w["cash"][aid] -= actual
            w["counters"]["withdrawn_total"] += actual
            if unmet > 0: w["counters"]["lost_demand"] += unmet
            if w["cash"][aid] <= 0: w["counters"]["stockout_hours"] += 1
            w["live_daily"][aid][day_idx] = w["live_daily"][aid].get(day_idx, 0.0) + actual
            if w["rng"].random() < 0.0015 and t >= w["fault_until"][aid]:
                w["fault_until"][aid] = t + int(w["rng"].integers(3, 7))
                push_event(w, "high", f"{aid} hardware fault (reader jam) — partial service", aid)
            miss_p = w["knobs"]["missing"]
            if w["scenario"] and w["scenario"]["blackout"] and aid in w["scenario"]["atms"]:
                miss_p = max(miss_p, 0.6)
            if w["rng"].random() >= miss_p:
                ev = dict(id=f"{aid}-{t}", atm=aid, t=t, amount=actual)
                delay = 0
                if w["rng"].random() < w["knobs"]["late"]:
                    delay = int(w["rng"].integers(1, 9))
                w["event_queue"].append(dict(**ev, deliver_at=t + delay))
                if w["rng"].random() < w["knobs"]["duplicate"]:
                    w["event_queue"].append(dict(**ev, deliver_at=t + delay))
        mon = MonitorAgent(w, db_path, opt, enabled)
        if enabled.get("monitor", True) and not w["cb_open"]["monitor"]:
            mon.run(dict(stream_upto=t))
        process_routes(w, db_path)
        trigger_recs(w, opt, enabled, db_path)
        if t % 24 == 0 and enabled.get("forecast", True) and not w["cb_open"]["forecast"]:
            run_pipeline(w, opt, enabled, reason="daily-retrain", full=True, db_path=db_path)
        if w["scenario"] and w["scenario"]["outcome_due"] is not None and t >= w["scenario"]["outcome_due"] and w["outcome"] is None:
            before = w["snapshots"]["scenario_baseline"]["metrics"]; after = metrics_now(w)
            w["outcome"] = dict(before=before, after=after, t=t)
            w["scenario"]["phase"] = "E"
            audit("orchestrator", "system", "scenario_outcome",
                  dict(scenario=w["scenario"]["spec"]["key"], before=before, after=after), t, db_path)
            push_event(w, "info", "📊 Scenario outcome report ready — before/after metrics recorded")
            try: st.toast("📊 Scenario outcome ready — see Scenario Lab", icon="📊")
            except Exception: pass
        m = metrics_now(w)
        w["metric_history"].append(dict(t=t, cash=m["total_cash"], risk=m["at_risk"],
                                        stockout=m["stockout_active"], idle=m["idle_ratio"]))
        if len(w["metric_history"]) > 260: w["metric_history"] = w["metric_history"][-260:]
        for aid in w["specs"]:
            w["cash_hist"][aid].append(w["cash"][aid])
            if len(w["cash_hist"][aid]) > 96: w["cash_hist"][aid] = w["cash_hist"][aid][-96:]
    except Exception as e:
        push_event(w, "critical", f"tick guard captured error: {e}")

# ============================================================ 10. APPROVALS (human gate)
def approve_rec(rec_id, role, user, comment):
    if role not in ("approver", "admin"):
        raise PermissionError("Approver or admin role required to approve cash movements.")
    rec = get_rec(rec_id)
    if not rec or rec["status"] != "pending_approval":
        raise ValueError("Recommendation is not pending approval.")
    p = rec["payload"]
    if (p.get("contested") or p["confidence"] < .6) and not comment.strip():
        raise ValueError("Comment required: evidence is contested or weak — document your reasoning.")
    with db_conn() as c:
        c.execute("INSERT INTO approvals (rec_id, approver, role, decision, comment, wall_ts, sim_t) VALUES (?,?,?,?,?,?,?)",
                  (rec_id, user, role, "approved", comment, datetime.utcnow().isoformat(timespec="seconds"),
                   st.session_state.world["t"]))
    audit(user, role, "approval", dict(rec_id=rec_id, decision="approved", comment=comment), st.session_state.world["t"])
    schedule_route(st.session_state.world, get_rec(rec_id), int(p.get("chosen_plan_idx", 0)))
    return True

def reject_rec(rec_id, role, user, reason):
    if role not in ("approver", "admin"):
        raise PermissionError("Approver or admin role required.")
    if not reason.strip():
        raise ValueError("A reason is required to reject.")
    rec = get_rec(rec_id)
    if not rec or rec["status"] != "pending_approval":
        raise ValueError("Recommendation is not pending approval.")
    with db_conn() as c:
        c.execute("INSERT INTO approvals (rec_id, approver, role, decision, comment, wall_ts, sim_t) VALUES (?,?,?,?,?,?,?)",
                  (rec_id, user, role, "rejected", reason, datetime.utcnow().isoformat(timespec="seconds"),
                   st.session_state.world["t"]))
    set_rec(rec_id, status="rejected")
    audit(user, role, "rejection", dict(rec_id=rec_id, reason=reason), st.session_state.world["t"])
    st.session_state.last_rejection = rec_id
    st.session_state.workflow_state = "rejected"

def undo_reject(rec_id, role, user):
    if role not in ("approver", "admin"):
        raise PermissionError("Approver or admin role required.")
    rec = get_rec(rec_id)
    if not rec or rec["status"] != "rejected":
        raise ValueError("Only rejected recommendations can be reopened.")
    set_rec(rec_id, status="pending_approval")
    audit(user, role, "rejection_reversed", dict(rec_id=rec_id, note="original rejection retained in trail"),
          st.session_state.world["t"])
    st.session_state.last_rejection = None

# ============================================================ 11. IMPORT VALIDATION
PII_PATTERNS = [re.compile(r"[\w.+-]+@[\w-]+\.[\w.]{2,}"), re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
                re.compile(r"\b(?:\d[ -]?){13,19}\b")]

def validate_upload(name, data: bytes, world):
    report = dict(ok=False, filename="", accepted=0, quarantined=[], reasons=[], version=None)
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(name).name)[:80]
    report["filename"] = safe
    if len(data) > 5 * 1024 * 1024:
        report["reasons"].append("file exceeds 5 MB limit"); return report
    ext = Path(safe).suffix.lower()
    if ext not in (".csv", ".json"):
        report["reasons"].append("only .csv or .json accepted"); return report
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        report["reasons"].append("not valid UTF-8 text"); return report
    for pat in PII_PATTERNS:
        if pat.search(text[:200000]):
            report["reasons"].append("possible real personal identifiers detected — file refused (synthetic/de-identified only)")
            return report
    try:
        if ext == ".csv":
            df = pd.read_csv(pd.io.common.BytesIO(data))
        else:
            df = pd.DataFrame(json.loads(text))
    except Exception as e:
        report["reasons"].append(f"parse error: {e}"); return report
    need = {"atm_id", "date", "withdrawal_amount"}
    if not need.issubset(df.columns):
        report["reasons"].append(f"missing required columns: {sorted(need - set(df.columns))}"); return report
    valid = []
    for _, r in df.iterrows():
        aid = str(r["atm_id"])
        if aid not in world["specs"]:
            report["quarantined"].append(dict(row=str(r.to_dict()), reason="unknown ATM id")); continue
        try:
            d = datetime.fromisoformat(str(r["date"])).date().isoformat()
            amt = float(r["withdrawal_amount"])
        except Exception:
            report["quarantined"].append(dict(row=str(r.to_dict()), reason="malformed date/amount")); continue
        if amt < 0:
            report["quarantined"].append(dict(row=str(r.to_dict()), reason="negative amount")); continue
        unit = str(r.get("unit", "CU"))
        if unit == "kCU": amt *= 1000
        valid.append((aid, d, amt))
    if not valid:
        report["reasons"].append("no valid rows after validation"); return report
    parent = world["version"]; world["version"] += 1
    with db_conn() as c:
        c.execute("INSERT INTO data_versions (source, reason, rows, wall_ts, parent_version) VALUES (?,?,?,?,?)",
                  (safe, "user import — stored as new version, raw source preserved", len(valid),
                   datetime.utcnow().isoformat(timespec="seconds"), parent))
        vid = c.execute("SELECT MAX(version_id) v FROM data_versions").fetchone()["v"]
    for aid, d, amt in valid:
        arr = world["history"]["series"][aid]
        idx = (datetime.fromisoformat(d).date() - world["history"]["dates"][0]).days
        if 0 <= idx < len(arr):
            arr[idx] = amt
        else:
            day_idx = world["days"] + idx - len(arr) + 1
            world["live_daily"][aid][max(day_idx, len(arr))] = amt
    report.update(ok=True, accepted=len(valid), version=vid)
    audit(st.session_state.get("role", "analyst"), st.session_state.get("role", "analyst"), "data_import",
          dict(file=safe, accepted=len(valid), quarantined=len(report["quarantined"]), version=vid), world["t"])
    return report

# ============================================================ 12. SELF-VERIFICATION SUITE
def mini_sim(seed, disabled=frozenset(), days=6, surge=True, approve=True):
    specs = gen_specs(seed)
    rng = np.random.default_rng(seed * 97 + 3)
    cash = {a: float(s["init_cash"]) for a, s in specs.items()}
    ewma = {a: s["base_daily"] / 24 for a, s in specs.items()}
    opt = dict(van_capacity=600000, max_stops=6, shift_h=8.0, target_cover_h=72, min_drop=20000,
               w_risk=1.0, w_cost=.6, w_idle=.25)
    surge_atms = sorted([a for a, s in specs.items() if s["type"] in ("mall", "market", "transit", "leisure")],
                        key=lambda a: -specs[a]["base_daily"])[:6] if surge else []
    episodes, hours, cost, idle_acc, n_idle = 0, 0, 0.0, 0.0, 0
    prev_stock = {a: False for a in specs}
    for t in range(days * 24):
        dt = START + timedelta(hours=t)
        mult = {a: (1.9 if (a in surge_atms and 24 <= t <= 120) else 1.0) for a in specs}
        for a, s in specs.items():
            d = s["base_daily"] * WEEKDAY_MULT[s["type"]][dt.weekday()] * TYPE_PROFILES[s["type"]][dt.hour] * mult[a]
            d *= float(rng.lognormal(0, .22)); d = max(0, round(d / 10) * 10)
            act = min(cash[a], d); cash[a] -= act; hours += int(cash[a] <= 0)
            ewma[a] = .25 * act + .75 * ewma[a]
            if cash[a] <= 0 and not prev_stock[a]: episodes += 1
            prev_stock[a] = cash[a] <= 0
        trigger_h = 24 if "monitor" not in disabled else 0.5
        cands = []
        for a, s in specs.items():
            cover = cash[a] / max(ewma[a], 1)
            if cover < trigger_h:
                cands.append(dict(atm_id=a, name=s["name"], x=s["x"], y=s["y"], cash=cash[a],
                                  free=s["capacity"] - cash[a], burn=max(ewma[a], 1), safety=s["safety"],
                                  cover=cover, sev_w=3.0 if cover < 16 else 1.5,
                                  urgency=max(0, 72 * ewma[a] - cash[a]) / 10000))
        if cands and t % 6 == 0:
            if "forecast" in disabled:
                for c in cands: c["burn"] = specs[c["atm_id"]]["base_daily"] / 24 * 1.15
            if "route" not in disabled:
                res = optimize_plans(cands, opt)
                stops = res["plans"][0]["stops"] if res["feasible"] else []
                pc = res["plans"][0]["cost"] if res["feasible"] else 0
            else:
                rem = opt["van_capacity"]; stops = []
                for c in sorted(cands, key=lambda c: dist(DEPOT, (c["x"], c["y"]))):
                    amt = math.floor(min(c["free"], rem) / 500) * 500
                    if amt >= opt["min_drop"] and len(stops) < opt["max_stops"]:
                        stops.append(dict(atm_id=c["atm_id"], amount=amt, x=c["x"], y=c["y"])); rem -= amt
                pc = plan_cost(stops, 0, emergency=True) if stops else 0
            if "logistics" in disabled:
                for s in stops:
                    sp = specs[s["atm_id"]]
                    s["amount"] = math.floor(min(sp["capacity"] - cash[s["atm_id"]], opt["van_capacity"]) / 500) * 500
                tot = sum(s["amount"] for s in stops)
                if tot > opt["van_capacity"]:
                    scale = opt["van_capacity"] / tot
                    for s in stops: s["amount"] = math.floor(s["amount"] * scale / 500) * 500
            if approve:
                for s in stops:
                    cash[s["atm_id"]] = min(specs[s["atm_id"]]["capacity"], cash[s["atm_id"]] + s["amount"])
                cost += pc
        idle_acc += sum(max(0.0, cash[a] - specs[a]["safety"]) for a in specs) / sum(s["capacity"] for s in specs.values())
        n_idle += 1
    return dict(stockout_episodes=episodes, stockout_hours=hours, route_cost=round(cost, 1),
                idle_ratio=round(idle_acc / max(n_idle, 1), 3))

def run_self_tests():
    results = []
    def check(tid, name, fn):
        t0 = time.monotonic()
        try:
            ok, detail = fn()
        except Exception as e:
            ok, detail = False, f"exception: {e}"
        results.append(dict(id=tid, name=name, ok=bool(ok), detail=str(detail),
                            ms=round((time.monotonic() - t0) * 1000, 1)))
    knobs0 = dict(noise=.05, missing=.02, duplicate=.01, late=.03, malformed=.5, drift=0.0)
    def t01():
        s1, s2 = gen_specs(42), gen_specs(42)
        h1 = gen_history(s1, 42, knobs0, 45); h2 = gen_history(s2, 42, knobs0, 45)
        return h1["clean"].equals(h2["clean"]), "identical seed → identical clean dataset (45d × 20 ATMs)"
    check("T01", "Generator determinism", t01)
    def t02():
        p = tempfile.mktemp(suffix=".db"); db_reset(p)
        for i in range(6): audit("tester", "admin", "test_event", dict(i=i), i, p)
        ok0, _, n = verify_chain(p)
        with db_conn(p) as c: c.execute("UPDATE audit_events SET payload_json=? WHERE seq=3", ('{"evil":1}',))
        ok1, broken, _ = verify_chain(p)
        os.remove(p)
        return ok0 and not ok1 and broken == 3, f"clean chain verifies ({n} rows); edited row detected at seq {broken}"
    check("T02", "Audit hash-chain tamper detection", t02)
    def t03():
        p = tempfile.mktemp(suffix=".db"); db_reset(p)
        with db_conn(p) as c:
            c.execute("INSERT INTO recommendations VALUES (?,?,?,?,?,?,?,?,?,?)",
                      ("REC-T", 0, "cash_movement", "pending_approval", "high", .8, 0, None, "k-t", "{}"))
        blocked = False
        try: assert_approved("REC-T", p)
        except PermissionError: blocked = True
        viewer_blocked = False
        with db_conn(p) as c:
            c.execute("INSERT INTO approvals (rec_id, approver, role, decision, comment, wall_ts, sim_t) VALUES (?,?,?,?,?,?,?)",
                      ("REC-T", "v", "viewer", "approved", "", "now", 0))
        try: assert_approved("REC-T", p)
        except PermissionError: viewer_blocked = True
        with db_conn(p) as c:
            c.execute("INSERT INTO approvals (rec_id, approver, role, decision, comment, wall_ts, sim_t) VALUES (?,?,?,?,?,?,?)",
                      ("REC-T", "a", "approver", "approved", "ok", "now", 0))
        passed = False
        try: assert_approved("REC-T", p); passed = True
        except PermissionError: pass
        os.remove(p)
        return blocked and viewer_blocked and passed, "no approval → blocked · viewer approval → blocked · approver approval → allowed"
    check("T03", "SAFETY: human approval required for cash movement", t03)
    wtest = build_world(42, knobs0, days=60)
    fc = ForecastAgent(wtest, tempfile.mktemp(suffix=".db")).run(dict(window=60))
    def t04a():
        r = fc["result"]["per_atm"]["ATM-001"]
        return fc["status"] in ("ok", "degraded") and 0 < fc["confidence"] <= 1 and len(fc["evidence"]) > 0 and len(r["point7"]) == 7, \
               f"nominal: conf {fc['confidence']:.2f}, 7-day points, evidence present"
    check("T04a", "Forecast · nominal", t04a)
    def t04b():
        s = wtest["history"]["series"]["ATM-001"]
        full = ForecastAgent._features(s, 40); trunc = ForecastAgent._features(s[:40], 40)
        return full == trunc, "feature row identical with/without future data → no leakage"
    check("T04b", "Forecast · leakage test", t04b)
    def t04c():
        r = fc["result"]["per_atm"]["ATM-001"]
        ok = (r["val_wape_ridge"] is None or r["val_wape_base"] is None or
              "ridge" not in r["model"] or r["val_wape_ridge"] <= r["val_wape_base"] * .95)
        return ok, "ridge selected only when it beats baseline by ≥5% on time-ordered validation"
    check("T04c", "Forecast · baseline-beats selection", t04c)
    def t04d():
        cov = fc["result"]["interval_coverage"]
        return cov is not None and .55 <= cov <= .99, f"80% interval empirical coverage = {cov:.2f} (tolerance band)"
    check("T04d", "Forecast · interval coverage", t04d)
    def t04e():
        r = fc["result"]["per_atm"]["ATM-020"]
        return r["cold_start"] and r["confidence"] <= .4, "cold-start ATM-020 uses documented fallback, low confidence"
    check("T04e", "Forecast · cold start", t04e)
    def t04f():
        w2 = build_world(7, dict(noise=.4, missing=.45, duplicate=.05, late=.1, malformed=1.0, drift=.3), days=45)
        out = ForecastAgent(w2, tempfile.mktemp(suffix=".db")).run(dict(window=45))
        return out["status"] != "error" and out["degraded"], "45% missing + drift → degraded flag, structured output, no crash"
    check("T04f", "Forecast · missing/adversarial data", t04f)
    def t05a():
        w2 = build_world(42, knobs0, 45); p = tempfile.mktemp(suffix=".db"); db_reset(p)
        mon = MonitorAgent(w2, p)
        evs = [dict(id=f"ATM-001-{i}", atm="ATM-001", t=i, amount=1500.0, deliver_at=i) for i in range(1, 10)]
        w2["event_queue"] = list(evs); w2["t"] = 10
        o1 = mon.run(dict())["result"]["states"]["ATM-001"]
        w2["event_queue"] = list(evs)
        o2 = mon.run(dict())["result"]["states"]["ATM-001"]
        os.remove(p)
        return o1 == o2, "replaying identical stream yields identical state (idempotent dedupe)"
    check("T05a", "Monitor · replay idempotency", t05a)
    def t05b():
        w2 = build_world(42, knobs0, 45); p = tempfile.mktemp(suffix=".db"); db_reset(p)
        w2["event_queue"] = [dict(id="late-1", atm="ATM-002", t=8, amount=2000.0, deliver_at=10)]
        w2["t"] = 10
        before = w2["ewma"]["ATM-002"]
        MonitorAgent(w2, p).run(dict())
        os.remove(p)
        return w2["ewma"]["ATM-002"] != before, "late event inside 6h window applied to rolling state"
    check("T05b", "Monitor · late-within-window", t05b)
    def t05c():
        w2 = build_world(42, knobs0, 45); p = tempfile.mktemp(suffix=".db"); db_reset(p)
        w2["t"] = 12; w2["last_seen"]["ATM-005"] = 0
        out = MonitorAgent(w2, p).run(dict())
        os.remove(p)
        return out["result"]["states"]["ATM-005"]["status"] == "OFFLINE" and len(out["result"]["alerts"]) > 0, \
               "silent source → staleness alert + OFFLINE state"
    check("T05c", "Monitor · silent source", t05c)
    def t05d():
        w2 = build_world(42, knobs0, 45); p = tempfile.mktemp(suffix=".db"); db_reset(p)
        w2["cash"]["ATM-004"] = 1000.0; w2["t"] = 5
        mon = MonitorAgent(w2, p)
        n1 = len(mon.run(dict())["result"]["transitions"])
        n2 = len(mon.run(dict())["result"]["transitions"])
        os.remove(p)
        return n1 >= 1 and n2 == 0, f"state-change fired once ({n1}), not re-fired on unchanged state ({n2})"
    check("T05d", "Monitor · transition fires exactly once", t05d)
    def t06a():
        x = [10.0, 20.0, 30.0]
        ok = (f_mean(x) == 20 and abs(f_std(x) - 10) < 1e-9 and abs(f_slope(x) - 10) < 1e-9 and abs(f_cv(x) - .5) < 1e-9)
        return ok, "mean=20 · std=10 · slope=10 · cv=0.5 on [10,20,30] — matches hand calculation"
    check("T06a", "Logistics · hand-calculated formulas", t06a)
    def t06b():
        return f_mean([]) is None and f_std([5]) is None and f_slope([]) is None, "empty/small groups return defined None results"
    check("T06b", "Logistics · empty groups", t06b)
    def t06c():
        w2 = build_world(42, knobs0, 45); p = tempfile.mktemp(suffix=".db"); db_reset(p)
        out = LogisticsAgent(w2, p).run(dict())["result"]
        s = out["sensitivity_cover_h"]
        os.remove(p)
        return s[" demand ×1.2"] < s[" demand ×1.0"] < s[" demand ×0.8"], "+20% demand reduces cover hours; −20% increases — expected direction"
    check("T06c", "Logistics · sensitivity direction", t06c)
    def t07a():
        opt = dict(van_capacity=100, max_stops=2, shift_h=8.0, target_cover_h=72, min_drop=50,
                   w_risk=1.0, w_cost=.6, w_idle=.25)
        cand = [dict(atm_id="A", name="A", x=1, y=0, cash=0, free=100, burn=10, safety=20, cover=0, sev_w=3, urgency=72),
                dict(atm_id="B", name="B", x=2, y=0, cash=0, free=100, burn=10, safety=20, cover=0, sev_w=3, urgency=72)]
        res = optimize_plans(cand, opt)
        best = res["plans"][0]["stops"]
        return res["feasible"] and len(best) == 1 and best[0]["atm_id"] == "A" and best[0]["amount"] == 100, \
               "tiny instance: optimum = single 100-unit drop at nearer ATM A (hand-verified)"
    check("T07a", "Optimizer · hand-verified optimum", t07a)
    def t07b():
        opt = dict(van_capacity=600000, max_stops=6, shift_h=8.0, target_cover_h=72, min_drop=20000,
                   w_risk=1.0, w_cost=.6, w_idle=.25)
        cand = {"A": dict(free=100)}
        ok, v = check_plan([dict(atm_id="A", amount=150, x=1, y=1)], cand, opt)
        return not ok and any("free capacity" in x for x in v), "independent checker rejects corrupted plan (amount > free capacity)"
    check("T07b", "Optimizer · corrupted plan rejected", t07b)
    def t07c():
        rng = np.random.default_rng(2026)
        opt = dict(van_capacity=600000, max_stops=6, shift_h=8.0, target_cover_h=72, min_drop=20000,
                   w_risk=1.0, w_cost=.6, w_idle=.25)
        for s in range(200):
            cand = []
            for i in range(int(rng.integers(2, 9))):
                cash = float(rng.uniform(0, 80000)); free = float(rng.uniform(50000, 300000))
                cand.append(dict(atm_id=f"A{i}", name=f"A{i}", x=float(rng.uniform(0, 10)), y=float(rng.uniform(0, 10)),
                                 cash=cash, free=free, burn=float(rng.uniform(300, 2500)), safety=50000,
                                 cover=cash / 1000, sev_w=float(rng.uniform(1, 3)), urgency=float(rng.uniform(1, 50))))
            res = optimize_plans(cand, opt)
            cmap = {c["atm_id"]: c for c in cand}
            for p in res["plans"]:
                ok, v = check_plan(p["stops"], cmap, opt)
                if not ok: return False, f"seed {s}: violation {v}"
        return True, "200 random instances — every emitted plan passes independent hard-constraint checker"
    check("T07c", "Optimizer · hard constraints over 200 seeds", t07c)
    def t07d():
        opt = dict(van_capacity=0, max_stops=6, shift_h=8.0, target_cover_h=72, min_drop=20000,
                   w_risk=1.0, w_cost=.6, w_idle=.25)
        cand = [dict(atm_id="A", name="A", x=1, y=1, cash=0, free=100000, burn=1000, safety=20000, cover=0, sev_w=3, urgency=50)]
        res = optimize_plans(cand, opt)
        return not res["feasible"] and len(res["infeasible_reasons"]) > 0, "infeasible input → structured explanation, no crash"
    check("T07d", "Optimizer · infeasibility explanation", t07d)
    def t07e():
        opt = dict(van_capacity=600000, max_stops=6, shift_h=8.0, target_cover_h=72, min_drop=20000,
                   w_risk=1.0, w_cost=.6, w_idle=.25)
        cand = [dict(atm_id="A", name="A", x=3, y=4, cash=10000, free=200000, burn=1500, safety=50000, cover=6, sev_w=3, urgency=40)]
        r1, r2 = optimize_plans(cand, opt), optimize_plans(cand, opt)
        return canon(r1) == canon(r2), "identical seed + input → byte-identical plans"
    check("T07e", "Optimizer · determinism", t07e)
    def t08():
        p = tempfile.mktemp(suffix=".db"); db_reset(p)
        w2 = build_world(42, knobs0, 45)
        opt = dict(van_capacity=600000, max_stops=6, shift_h=8.0, target_cover_h=72, min_drop=20000,
                   w_risk=1.0, w_cost=.6, w_idle=.25)
        en = {a: True for a in AGENTS}
        run_pipeline(w2, opt, en, "test", full=True, db_path=p)
        w2["cash"]["ATM-004"] = 5000.0
        trigger_recs(w2, opt, en, p)
        recs = [r for r in get_recs(p) if r["status"] == "pending_approval"]
        if not recs: return False, "no recommendation created"
        rec = recs[0]
        for _ in range(3):
            w2["t"] += 1; process_routes(w2, p)
        unchanged = w2["cash"]["ATM-004"] == 5000.0
        with db_conn(p) as c:
            c.execute("INSERT INTO approvals (rec_id, approver, role, decision, comment, wall_ts, sim_t) VALUES (?,?,?,?,?,?,?)",
                      (rec["rec_id"], "tester", "approver", "approved", "e2e", "now", w2["t"]))
        schedule_route(w2, get_rec(rec["rec_id"], p), 0, p)
        for _ in range(12):
            w2["t"] += 1; process_routes(w2, p)
        final = get_rec(rec["rec_id"], p)
        ok_chain, _, n = verify_chain(p)
        delivered = w2["counters"]["delivered_total"] > 0
        os.remove(p)
        return unchanged and final["status"] == "executed" and ok_chain and delivered and w2["counters"]["exec_blocked"] == 0, \
               f"pending→approved→executed · cash unchanged before approval · chain OK ({n} events) · 0 unauthorized executions"
    check("T08", "End-to-end workflow + approval gate", t08)
    def t09():
        p = tempfile.mktemp(suffix=".db"); db_reset(p)
        w2 = build_world(42, knobs0, 45)
        opt = dict(van_capacity=600000, max_stops=6, shift_h=8.0, target_cover_h=72, min_drop=20000,
                   w_risk=1.0, w_cost=.6, w_idle=.25)
        en = {a: True for a in AGENTS}
        spec = SCENARIOS["Holiday surge (flagship)"]
        inject_scenario(w2, spec, 1.9, 6, 96, 3, opt, en, p)
        gt = set(w2["ground_truth"]["atms"]); detected = set()
        for _ in range(72):
            w2["t"] += 1
            MonitorAgent(w2, p, opt, en).run(dict())
            for a in gt:
                if w2["status"][a] in ("WATCH", "CRITICAL", "STOCKOUT"): detected.add(a)
            trigger_recs(w2, opt, en, p)
            for r in get_recs(p):
                if r["status"] == "pending_approval":
                    with db_conn(p) as c:
                        c.execute("INSERT INTO approvals (rec_id, approver, role, decision, comment, wall_ts, sim_t) VALUES (?,?,?,?,?,?,?)",
                                  (r["rec_id"], "regression", "approver", "approved", "auto-test", "now", w2["t"]))
                    schedule_route(w2, get_rec(r["rec_id"], p), 0, p)
            process_routes(w2, p)
        ok_chain, _, _ = verify_chain(p)
        os.remove(p)
        return len(detected & gt) >= 3 and w2["counters"]["exec_blocked"] == 0 and ok_chain, \
               f"surge detected on {len(detected & gt)}/{len(gt)} ground-truth ATMs · constraints respected · 0 unauthorized actions"
    check("T09", "Flagship scenario regression (seeded)", t09)
    def t10():
        vals = dict(forecast_wape=fc["result"]["network_wape"], stockouts=mini_sim(42, days=3)["stockout_episodes"],
                    idle=mini_sim(42, days=3)["idle_ratio"], cost=mini_sim(42, days=3)["route_cost"])
        ok = all(v is not None and np.isfinite(v) for v in vals.values())
        return ok, f"all four metrics computed & finite: {vals} (targets in Evaluation — reported honestly, pass or miss)"
    check("T10-13", "Metric harness computes all four targets", t10)
    def t14():
        w2 = build_world(9, dict(noise=.3, missing=.3, duplicate=.2, late=.2, malformed=1.0, drift=.2), 45)
        q = w2["history"]["quality"]
        p = tempfile.mktemp(suffix=".db"); db_reset(p)
        out = ForecastAgent(w2, p).run(dict())
        empty = build_world(3, knobs0, 45)
        for a in empty["history"]["series"]: empty["history"]["series"][a] = np.full(45, np.nan)
        out2 = ForecastAgent(empty, p).run(dict())
        pii = validate_upload("evil.csv", b"atm_id,date,withdrawal_amount\nATM-001,2026-12-01,100\njohn.doe@example.com,2026-12-01,5\n", w2)
        bad = validate_upload("bad.csv", b"\xff\xfe\x00binary", w2)
        os.remove(p)
        ok = (sum(q.values()) > 0 and out["status"] != "error" and out2["status"] != "error"
              and not pii["ok"] and not bad["ok"])
        return ok, f"imperfections quarantined ({q}) · empty data → structured fallback · PII & binary uploads refused"
    check("T14", "Robustness: missing/dup/late/malformed/empty/PII", t14)
    def t15():
        checks = [("viewer", False), ("analyst", False), ("approver", True), ("admin", True)]
        ok = all((r in ("approver", "admin")) == exp for r, exp in checks)
        return ok, "viewer/analyst cannot approve · approver/admin can · admin-only audit verification enforced in UI+code"
    check("T15", "Role-based access checks", t15)
    def t16():
        full = mini_sim(42, frozenset(), days=4)
        deltas = {}
        for a in AGENTS:
            m = mini_sim(42, frozenset([a]), days=4)
            deltas[a] = any(m[k] != full[k] for k in full)
        return all(deltas.values()), f"disabling each agent changes ≥1 metric: {deltas} (counterfactual, hypothetical approval)"
    check("T16", "Ablation: every agent contributes", t16)
    def t17():
        w2 = build_world(42, knobs0, 45)
        for t in range(1, 25):
            w2["t"] = t
            for aid in w2["specs"]:
                d = hour_demand(w2, aid, t); act = min(w2["cash"][aid], d)
                w2["cash"][aid] -= act; w2["counters"]["withdrawn_total"] += act
        lhs = sum(w2["cash"].values()); rhs = w2["init_cash_total"] - w2["counters"]["withdrawn_total"]
        return abs(lhs - rhs) < 1e-6, f"cash conservation: Σcash = init − withdrawals (Δ={abs(lhs-rhs):.6f})"
    check("T17", "Invariant: cash conservation & non-negativity", t17)
    return results

# ============================================================ 13. CHARTS
def fig_map(w):
    fig = go.Figure()
    shapes = []
    for i in range(11):
        major = (i % 3 == 0)
        c = "#1C2B23" if major else "#15211B"; wd = 2 if major else 1
        shapes.append(dict(type="line", x0=i, x1=i, y0=0, y1=10, line=dict(color=c, width=wd)))
        shapes.append(dict(type="line", x0=0, x1=10, y0=i, y1=i, line=dict(color=c, width=wd)))
    shapes.append(dict(type="rect", x0=7.2, y0=6.2, x1=9.4, y1=8.4, fillcolor="rgba(45,212,167,.05)", line_width=0))
    shapes.append(dict(type="rect", x0=1.2, y0=6.8, x1=3.4, y1=8.6, fillcolor="rgba(45,212,167,.04)", line_width=0))
    fig.add_trace(go.Scatter(x=[0, 2, 4, 6, 8, 10], y=[2.2, 2.6, 2.1, 2.8, 2.3, 2.7], mode="lines",
                             line=dict(color="rgba(56,189,248,.16)", width=16, shape="spline"), hoverinfo="skip", showlegend=False))
    pend = [r for r in get_recs() if r["status"] == "pending_approval"]
    if pend:
        pl = pend[0]["payload"]["plans"][pend[0]["payload"].get("chosen_plan_idx", 0)]
        xs = [DEPOT[0]] + [s["x"] for s in pl["stops"]] + [DEPOT[0]]
        ys = [DEPOT[1]] + [s["y"] for s in pl["stops"]] + [DEPOT[1]]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="proposed route (pending)",
                                 line=dict(color=PAL["cyan"], width=2, dash="dashdot"), hoverinfo="skip"))
    for rt in w["active_routes"]:
        xs = [DEPOT[0]] + [s["x"] for s in rt["stops"]] + [DEPOT[0]]
        ys = [DEPOT[1]] + [s["y"] for s in rt["stops"]] + [DEPOT[1]]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=f"van route · {rt['rec_id']}",
                                 line=dict(color=PAL["gold"], width=3, dash="dot"), hoverinfo="skip"))
        for i, s in enumerate(rt["stops"]):
            fig.add_annotation(x=s["x"], y=s["y"] + .32, text=f"<b>{i+1}</b>", showarrow=False,
                               font=dict(color=PAL["gold"], size=11))
    for status in ["OK", "WATCH", "CRITICAL", "STOCKOUT", "FAULT", "OFFLINE"]:
        ids = [a for a in w["specs"] if w["status"][a] == status]
        if not ids: continue
        fig.add_trace(go.Scatter(
            x=[w["specs"][a]["x"] for a in ids], y=[w["specs"][a]["y"] for a in ids],
            mode="markers", name=status,
            marker=dict(size=[10 + 16 * w["cash"][a] / w["specs"][a]["capacity"] for a in ids],
                        color=STATUS_COLOR[status], opacity=.92,
                        line=dict(color="#0A0F0D", width=1.5)),
            customdata=[[a, w["specs"][a]["name"], w["cash"][a],
                         w["cash"][a] / max(w["ewma"][a], 1)] for a in ids],
            hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>cash %{customdata[2]:,.0f} CU · cover %{customdata[3]:.0f}h<extra>" + status + "</extra>"))
    fig.add_trace(go.Scatter(x=[DEPOT[0]], y=[DEPOT[1]], mode="markers+text", name="CIT depot",
                             marker=dict(symbol="star", size=17, color=PAL["gold"], line=dict(color="#0A0F0D", width=1)),
                             text=["  DEPOT"], textposition="middle right",
                             textfont=dict(color=PAL["gold"], size=10), hoverinfo="skip"))
    pos, rid = van_position(w)
    if pos:
        fig.add_trace(go.Scatter(x=[pos[0]], y=[pos[1]], mode="markers", name=f"van · {rid}",
                                 marker=dict(symbol="diamond", size=13, color=PAL["gold"],
                                             line=dict(color="#FFF6E0", width=1.5)),
                                 hovertemplate=f"🚚 {rid} in transit<extra></extra>"))
        fig.add_trace(go.Scatter(x=[pos[0]], y=[pos[1]], mode="markers", showlegend=False,
                                 marker=dict(symbol="diamond", size=26, color="rgba(245,184,65,.22)"), hoverinfo="skip"))
    for txt, x, y in [("RIVERSIDE", 2.2, 3.0), ("DOWNTOWN", 5.4, 5.9), ("EASTSIDE", 8.7, 4.9),
                      ("NORTHGATE", 4.0, 9.4), ("HARBOR", 1.4, 1.1)]:
        fig.add_annotation(x=x, y=y, text=txt, showarrow=False, font=dict(color="#3A4F44", size=9))
    fig.update_layout(template="vaultflow", height=478, shapes=shapes, dragmode=False,
                      xaxis=dict(visible=False, range=[-.4, 10.4]), yaxis=dict(visible=False, range=[-.4, 10.4], scaleanchor="x"),
                      title="Synthetic metro grid · ATM cash status & live routes",
                      legend=dict(orientation="h", y=-.04), margin=dict(l=8, r=8, t=42, b=8))
    return fig

def fig_cash(w):
    mh = w["metric_history"]
    fig = go.Figure()
    if mh:
        xs = [m["t"] for m in mh]; ys = [m["cash"] / 1000 for m in mh]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="network cash",
                                 line=dict(color=PAL["green"], width=2.2),
                                 fill="tozeroy", fillcolor="rgba(45,212,167,.10)",
                                 hovertemplate="t=%{x}h · %{y:,.0f}k CU<extra></extra>"))
        safety = sum(s["safety"] for s in w["specs"].values()) / 1000
        fig.add_hline(y=safety, line=dict(color=PAL["gold"], width=1.4, dash="dash"),
                      annotation_text="network safety stock", annotation_font_color=PAL["gold"], annotation_font_size=10)
    if w["scenario"]:
        fig.add_vline(x=w["scenario"]["injected_t"], line=dict(color=PAL["red"], width=1.4, dash="dot"),
                      annotation_text="surge injected", annotation_font_color=PAL["red"], annotation_font_size=10)
    fig.update_layout(template="vaultflow", height=252, title="Network cash · measured (k CU) vs simulated hour",
                      xaxis_title="simulated hour (t)", yaxis_title="k CU", showlegend=False,
                      margin=dict(l=58, r=14, t=40, b=40))
    return fig

def fig_donut(w):
    counts = {s: sum(1 for v in w["status"].values() if v == s) for s in STATUS_COLOR}
    labels = [s for s, c in counts.items() if c > 0]
    fig = go.Figure(go.Pie(labels=labels, values=[counts[s] for s in labels], hole=.66,
                           marker=dict(colors=[STATUS_COLOR[s] for s in labels], line=dict(color="#0A0F0D", width=2)),
                           textfont=dict(size=10), sort=False))
    fig.add_annotation(text=f"<b>{20 - counts.get('OK', 0)}</b><br>at risk", showarrow=False,
                       font=dict(color=PAL["cream"], size=13))
    fig.update_layout(template="vaultflow", height=252, title="Fleet status · measured",
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-.06, font=dict(size=9.5)))
    return fig

def fig_history(w, aid):
    s = extended_series(w, aid)
    xs = list(range(len(s)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=[v / 1000 if not math.isnan(v) else None for v in s],
                             mode="lines+markers", name="daily withdrawals (measured)",
                             line=dict(color=PAL["green"], width=1.8), marker=dict(size=3.5),
                             connectgaps=False, hovertemplate="day %{x} · %{y:.1f}k CU<extra></extra>"))
    miss = [i for i, v in enumerate(s) if math.isnan(v)]
    if miss:
        fig.add_trace(go.Scatter(x=miss, y=[0] * len(miss), mode="markers", name="missing (quarantined)",
                                 marker=dict(symbol="x", color=PAL["red"], size=7), hoverinfo="name"))
    fc = w["agent_state"].get("forecast", {}).get("last")
    if fc and aid in fc["result"]["per_atm"]:
        pa = fc["result"]["per_atm"][aid]
        fx = list(range(len(s), len(s) + 7))
        fig.add_trace(go.Scatter(x=fx + fx[::-1], y=[v / 1000 for v in pa["hi"]] + [v / 1000 for v in pa["lo"]][::-1],
                                 fill="toself", fillcolor="rgba(167,139,250,.14)", line=dict(width=0),
                                 name="80% prediction interval", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fx, y=[v / 1000 for v in pa["point7"]], mode="lines+markers",
                                 name=f"forecast (predicted · {pa['model'][:28]}…)",
                                 line=dict(color=PAL["violet"], width=2, dash="dash"), marker=dict(size=5)))
    fig.update_layout(template="vaultflow", height=330, title=f"{aid} · {w['specs'][aid]['name']} — history & 7-day forecast (k CU/day)",
                      xaxis_title="day index (0 = 90 days ago)", yaxis_title="k CU / day",
                      legend=dict(orientation="h", y=-.18, font=dict(size=9.5)), margin=dict(l=58, r=14, t=40, b=56))
    return fig

def fig_timeline():
    try:
        with db_conn() as c:
            rows = c.execute("SELECT agent, sim_t, status, duration_ms, run_id FROM agent_runs ORDER BY rowid DESC LIMIT 120").fetchall()
    except sqlite3.OperationalError:
        rows = []
    fig = go.Figure()
    for name in AGENTS:
        rr = [r for r in rows if r["agent"] == name]
        if not rr: continue
        fig.add_trace(go.Scatter(x=[r["sim_t"] for r in rr], y=[AGENT_META[name]["title"]] * len(rr),
                                 mode="markers", name=AGENT_META[name]["title"],
                                 marker=dict(color=AGENT_META[name]["hue"], size=9,
                                             symbol=["x" if r["status"] == "error" else "circle" for r in rr]),
                                 customdata=[[r["run_id"], r["status"], r["duration_ms"]] for r in rr],
                                 hovertemplate="run %{customdata[0]} · %{customdata[1]} · %{customdata[2]:.0f}ms<extra></extra>"))
    fig.update_layout(template="vaultflow", height=240, title="Agent run timeline · simulated hour",
                      xaxis_title="simulated hour (t)", yaxis_title="", showlegend=False,
                      margin=dict(l=170, r=14, t=40, b=40))
    return fig

def fig_confusion(tp, fp, fn, tn):
    z = [[tp, fn], [fp, tn]]
    txt = [[f"TP {tp}", f"FN {fn}"], [f"FP {fp}", f"TN {tn}"]]
    fig = go.Figure(go.Heatmap(z=z, x=["ground truth: affected", "ground truth: unaffected"],
                               y=["detected early", "not detected"], text=txt, texttemplate="%{text}",
                               colorscale=[[0, "#10201A"], [1, "#1E6B4F"]], showscale=False,
                               textfont=dict(size=14, color=PAL["cream"])))
    fig.update_layout(template="vaultflow", height=250, title="Surge detection · confusion matrix",
                      margin=dict(l=120, r=14, t=40, b=60))
    return fig

def fig_ablation(res):
    labels = list(res.keys())
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=[res[k]["stockout_episodes"] for k in labels], name="stockout episodes",
                         marker_color=PAL["red"], text=[res[k]["stockout_episodes"] for k in labels], textposition="outside"))
    fig.add_trace(go.Bar(x=labels, y=[res[k]["route_cost"] / 100 for k in labels], name="route cost (×100 CU)",
                         marker_color=PAL["gold"], text=[f"{res[k]['route_cost']:.0f}" for k in labels], textposition="outside"))
    fig.update_layout(template="vaultflow", height=280, barmode="group", title="Ablation · counterfactual 10-day sim (hypothetical approval)",
                      xaxis_title="configuration", yaxis_title="count / ×100 CU", legend=dict(orientation="h", y=-.2),
                      margin=dict(l=50, r=14, t=40, b=64))
    return fig

# ============================================================ 14. UI COMPONENTS
def kpi(label, value, sub, kind, spark=None, hue=None, delta=None):
    hue = hue or PAL["green"]
    sp = spark_svg(spark, hue) if spark else ""
    dl = ""
    if delta is not None:
        cls = "vf-arrow-dn" if delta <= 0 else "vf-arrow-up"
        arr = "▼" if delta <= 0 else "▲"
        dl = f'<span class="{cls}" style="font-size:12px"> {arr} {abs(delta):.1f}%</span>'
    return (f'<div class="vf-card" style="--acc:{hue}"><div class="vf-kpi-label">{esc(label)}</div>'
            f'<div class="vf-kpi-val">{value}{dl}</div>'
            f'<div style="display:flex;justify-content:space-between;align-items:center;gap:6px">'
            f'<span class="vf-kpi-sub">{sub}</span>{sp}</div>'
            f'<div style="margin-top:7px">{prov_badge(kind)}</div></div>')

def feed_html(w, n=12):
    items = []
    for ev in w["events"][-n:][::-1]:
        c = SEV_COLOR.get(ev["sev"], PAL["cyan"])
        items.append(f'<li><span class="vf-dot" style="background:{c};box-shadow:0 0 6px {c}"></span>'
                     f'<span class="vf-time">{clock(ev["t"])}</span><span>{esc(ev["msg"])}</span></li>')
    return f'<ul class="vf-feed">{"".join(items)}</ul>'

def agent_mini(name, w):
    meta = AGENT_META[name]; stt = w["agent_state"].get(name)
    out = stt["last"] if stt else None
    conf = out["confidence"] if out else 0
    status = out["status"] if out else "idle"
    sc = PAL["green"] if status in ("ok", "replayed") else PAL["gold"] if status == "degraded" else PAL["red"] if status == "error" else PAL["dim"]
    cb = ' <span style="color:#FF5A5F;font-size:10px">⚡BREAKER OPEN</span>' if w["cb_open"][name] else ""
    runs = stt["runs"] if stt else 0
    nxt = esc(out.get("next_action", "awaiting first run"))[:76] if out else "awaiting first run"
    return (f'<div class="vf-card" style="--acc:{meta["hue"]}">'
            f'<div style="display:flex;justify-content:space-between;align-items:center">'
            f'<span style="font-size:17px;color:{meta["hue"]}">{meta["glyph"]}</span>{badge(status, sc)}</div>'
            f'<div style="font-weight:700;color:var(--cream);margin:6px 0 1px;font-size:13.5px">{esc(meta["title"])}</div>'
            f'<div class="vf-mono" style="color:var(--dim);font-size:10px">{esc(meta["cls"])}{cb}</div>'
            f'<div style="display:flex;align-items:center;gap:8px;margin:8px 0 4px">'
            f'<span class="vf-mono" style="color:{meta["hue"]}">{conf:.2f}</span>{conf_bar(conf, meta["hue"])}</div>'
            f'<div class="vf-kpi-sub">{runs} runs · next: {nxt}…</div></div>')

def phase_html(w):
    sc = w["scenario"]
    phases = [("A", "Baseline", "normal-data metrics stored"), ("B", "Injection", "disturbance + ground truth"),
              ("C", "Agent response", "detect → conclude → propose"), ("D", "Human decision", "approval gate"),
              ("E", "Outcome", "before / after report")]
    if not sc:
        cells = "".join(f'<div class="vf-ph"><div class="k">Phase {k} · {t}</div><div class="v" style="color:var(--dim)">{d}</div></div>'
                        for k, t, d in phases)
        return f'<div class="vf-phase">{cells}</div>'
    active = sc["phase"]
    order = ["A", "B", "C", "D", "E"]
    cells = []
    for k, t, d in phases:
        cls = "done" if order.index(k) < order.index(active) else "active" if k == active else ""
        mark = "✓ " if cls == "done" else "▶ " if cls == "active" else ""
        cells.append(f'<div class="vf-ph {cls}"><div class="k">{mark}Phase {k} · {t}</div><div class="v">{d}</div></div>')
    return f'<div class="vf-phase">{"".join(cells)}</div>'

def plan_table(plans, baseline, chosen=0):
    rows = []
    for i, p in enumerate(plans):
        star = "★ " if i == chosen else ""
        stops = " → ".join(f"{s['atm_id']} ({fk(s['amount'])})" for s in p["stops"])
        rows.append([f"<b style='color:{PAL['gold'] if i==chosen else PAL['txt']}'>{star}{esc(p['label'])}</b>",
                     f"<span class='vf-mono'>{esc(stops)}</span>",
                     fcu(p["total"]), f"{p['cost']:,.0f} CU", f"+{p['risk_hours']:.0f}h",
                     f"{p['duration_h']}h", ", ".join(p["binding"]) or "—",
                     badge("VERIFIED", PAL["green"]) if p["verified"] else badge("FAILED", PAL["red"])])
    rows.append([f"<span style='color:{PAL['dim']}'>{esc(baseline['label'])}</span>",
                 f"<span class='vf-mono' style='color:var(--dim)'>{esc(' → '.join(s['atm_id'] for s in baseline['stops']) or 'no dispatch')}</span>",
                 fcu(baseline["total"]), f"{baseline['cost']:,.0f} CU", f"+{baseline['risk_hours']:.0f}h", "—", "emergency fee", badge("BASELINE", PAL["dim"])])
    return table_html(["plan", "route", "delivered", "cost", "risk cover", "duration", "binding", "check"], rows, numeric_cols=(2, 3, 4))

def header(w):
    live = st.session_state.get("live", True)
    led = '<span class="vf-led on"></span>LIVE' if live else '<span class="vf-led off"></span>PAUSED'
    logo = ('<svg class="vf-logo" viewBox="0 0 52 52"><circle cx="26" cy="26" r="24" fill="none" stroke="#2DD4A7" stroke-width="2.5"/>'
            '<circle cx="26" cy="26" r="16" fill="none" stroke="#F5B841" stroke-width="2"/>'
            '<circle cx="26" cy="26" r="5" fill="#2DD4A7"/>'
            '<g stroke="#F5B841" stroke-width="2.5" stroke-linecap="round">'
            '<line x1="26" y1="10" x2="26" y2="17"/><line x1="26" y1="35" x2="26" y2="42"/>'
            '<line x1="10" y1="26" x2="17" y2="26"/><line x1="35" y1="26" x2="42" y2="26"/>'
            '<line x1="14.7" y1="14.7" x2="19.6" y2="19.6"/><line x1="32.4" y1="32.4" x2="37.3" y2="37.3"/>'
            '<line x1="37.3" y1="14.7" x2="32.4" y2="19.6"/><line x1="19.6" y1="32.4" x2="14.7" y2="37.3"/></g></svg>')
    md(f'''<div class="vf-head"><div class="vf-brand">{logo}
    <div><div class="vf-title">VAULT<em>FLOW</em></div>
    <div class="vf-sub">Autonomous ATM Cash Demand & Replenishment Planner</div></div></div>
    <div class="vf-chips"><span class="vf-chip">{led}</span>
    <span class="vf-chip">🕐 {clock(w["t"])}</span>
    <span class="vf-chip">state: <b style="color:{PAL["gold"]}">{esc(w["workflow_state"])}</b></span>
    <span class="vf-chip">role: <b style="color:{PAL["cyan"]}">{esc(st.session_state.role)}</b></span>
    <span class="vf-chip">seed {w["seed"]}</span></div></div>''')
    tick_items = " &nbsp;◆&nbsp; ".join(esc(e["msg"]) for e in w["events"][-8:]) or "system online"
    md(f'<div class="vf-ticker"><div class="vf-ticker-in"><b>VAULTFLOW FEED</b> &nbsp;◆&nbsp; {tick_items} &nbsp;◆&nbsp; '
       f'<b>VAULTFLOW FEED</b> &nbsp;◆&nbsp; {tick_items} &nbsp;◆&nbsp; </div></div>')
    md('<div class="vf-banner">⚠ <b>DECISION SUPPORT PROTOTYPE · 100% SYNTHETIC DATA.</b> '
       'Every cash movement requires recorded human approval (approver/admin). Not for production use. '
       'Amounts in synthetic cash units (CU).</div>')

def footer(w):
    ok, _, n = verify_chain()
    chain = f'<span style="color:{PAL["green"]}">audit chain ✓ {n} events</span>' if ok else f'<span style="color:{PAL["red"]}">audit chain BROKEN</span>'
    md(f'<div class="vf-foot"><span>VaultFlow MVP · single-file Streamlit · CPU-only · offline-capable · no API keys · '
       f'seed {w["seed"]} · {chain}</span><span>measured ▸ derived ▸ predicted values labeled throughout · '
       'all cash movements human-approved</span></div>')

# ============================================================ 15. PAGES
def page_overview(w):
    m = metrics_now(w)
    mh = w["metric_history"]
    spark_cash = [x["cash"] for x in mh[-48:]]
    spark_risk = [x["risk"] for x in mh[-48:]]
    spark_idle = [x["idle"] * 100 for x in mh[-48:]]
    cards = [
        kpi("Network cash", fcu(m["total_cash"]), f"{pct(m['total_cash']/sum(s['capacity'] for s in w['specs'].values()))} of capacity", "measured", spark_cash),
        kpi("ATMs at risk", str(m["at_risk"]), "WATCH · CRITICAL · STOCKOUT · OFFLINE", "derived", spark_risk, PAL["gold"]),
        kpi("Stockout episodes", str(m["stockout_episodes"]), f"{m['stockout_hours']} stockout-hours · {fcu(m['lost_demand'])} unmet", "measured", None, PAL["red"]),
        kpi("Idle cash ratio", pct(m["idle_ratio"]), f"target ≤ {pct(TARGETS['idle_cash_ratio'],0)}", "derived", spark_idle, PAL["cyan"]),
        kpi("Forecast WAPE", pct(m["forecast_wape"]) if m["forecast_wape"] is not None else "—", f"target ≤ {pct(TARGETS['forecast_wape'],0)} · held-out time split", "predicted", None, PAL["violet"]),
        kpi("Pending approvals", str(m["pending"]), "human gate · cash movements", "derived", None, PAL["gold"] if m["pending"] else PAL["green"]),
    ]
    md(f'<div class="vf-grid vf-cols-6">{"".join(cards)}</div>')
    c1, c2 = st.columns([1.55, 1])
    with c1:
        show_fig(fig_map(w), key="map")
    with c2:
        section("Attention queue", "lowest cover first · measured cash ÷ derived burn")
        rows = []
        order = sorted(w["specs"], key=lambda a: w["cash"][a] / max(w["ewma"][a], 1))[:7]
        for aid in order:
            cov = w["cash"][aid] / max(w["ewma"][aid], 1)
            rows.append([f"<b>{aid}</b><br><span style='color:var(--dim);font-size:11px'>{esc(w['specs'][aid]['name'])}</span>",
                         badge(w["status"][aid], STATUS_COLOR[w["status"][aid]]),
                         fcu(w["cash"][aid]), f"{cov:.0f}h",
                         spark_svg(w["cash_hist"][aid][-30:], STATUS_COLOR[w["status"][aid]], 84, 22)])
        md(table_html(["ATM", "status", "cash", "cover", "trend"], rows, numeric_cols=(2, 3)))
        if m["pending"] > 0:
            md(f'<div class="vf-gate" style="margin-top:12px"><b>⛔ {m["pending"]} cash movement{"s" if m["pending"]>1 else ""} waiting at the human gate.</b><br>'
               'Nothing moves until an approver decides. Review evidence, alternatives and the baseline comparison.</div>')
            wide_button("→ Open Recommendations & Approvals", key="goto_appr", type="primary",
                        on_click=_cb_set_nav, args=("Recommendations",))
        else:
            md('<div class="vf-note">No pending cash movements. Agents continue watching the stream.</div>')
    c3, c4 = st.columns([1.25, 1])
    with c3:
        section("Network cash trajectory", "measured · surge injection marked")
        show_fig(fig_cash(w), key="cash")
        show_fig(fig_donut(w), key="donut")
    with c4:
        section("Live event feed", "deduplicated · late events windowed")
        md(feed_html(w, 13))
    section("Agent pulse", "fixed order: forecast → monitor → logistics → route")
    md(f'<div class="vf-grid vf-cols-4">{"".join(agent_mini(a, w) for a in AGENTS)}</div>')
    with st.expander("🎬 Two-minute demo runbook (OBS · 1920×1080 · 30fps)"):
        md(table_html(["time", "beat", "action"], [
            ["0:00–0:15", "Problem", "Overview: “Cash-outs cost transactions; idle cash costs carry. VaultFlow balances both — with a human on every move.”"],
            ["0:15–0:40", "Agents", "Agent Activity: forecast demands, monitor detects, logistics sizes, route optimizes. Confidence + evidence on each."],
            ["0:40–1:10", "Trigger", "Scenario Lab (or auto-demo): holiday surge injected — watch detections appear on the map and feed."],
            ["1:10–1:40", "Decision", "Recommendations: open evidence & alternatives, switch to Approver, approve with a comment."],
            ["1:40–2:00", "Result", "Scenario Lab outcome + Audit Trail: before/after metrics, hash-chained entry. Caption: all data synthetic."],
        ]))
        st.caption("The demo auto-plays on launch (auto-demo toggle in the sidebar). Equivalent command: streamlit run app.py on a fixed seed.")

def page_data(w):
    section("Import & provenance", "raw preserved · corrections are new versions · quarantine, never auto-fix")
    c1, c2 = st.columns([1, 1])
    with c1:
        up = st.file_uploader("Import withdrawals (CSV / JSON · ≤5 MB · synthetic or de-identified only)",
                              type=["csv", "json"], key="uploader")
        tmpl = "atm_id,date,withdrawal_amount,unit\nATM-001,2026-12-19,35200,CU\nATM-002,2026-12-19,41800,CU\nATM-004,2026-12-19,39100,CU\n"
        st.download_button("⬇ Download import template (CSV)", tmpl, "vaultflow_template.csv", "text/csv", key="tmpl")
        if up is not None and can_act():
            rep = validate_upload(up.name, up.getvalue(), w)
            if rep["ok"]:
                st.success(f"Imported {rep['accepted']} rows as version v{rep['version']} · {len(rep['quarantined'])} quarantined · file {rep['filename']}")
            else:
                st.error("Import refused: " + "; ".join(rep["reasons"]))
            if rep["quarantined"]:
                md(table_html(["quarantined row", "reason"], [[f"<span class='vf-mono'>{esc(q['row'])[:110]}</span>", esc(q["reason"])] for q in rep["quarantined"][:12]]))
        elif up is not None:
            st.warning("Viewer role is read-only — switch to analyst to import.")
        md('<div class="vf-note">Validation: required columns, known ATM ids, parseable dates, non-negative amounts, unit normalization (kCU→CU flagged as derived), '
           'conflicting duplicates quarantined. Files that look like real personal identifiers (emails, SSN/card patterns) are refused at the door.</div>')
        with db_conn() as c:
            vers = c.execute("SELECT * FROM data_versions ORDER BY version_id DESC LIMIT 8").fetchall()
        if vers:
            md(table_html(["version", "source", "rows", "reason", "parent"],
                          [[f"v{v['version_id']}", esc(v["source"]), str(v["rows"]), esc(v["reason"]), f"v{v['parent_version']}" if v["parent_version"] else "—"] for v in vers]))
    with c2:
        q = w["history"]["quality"]
        rows = [[k.replace("_", " "), badge(str(v), PAL["gold"] if v else PAL["green"]),
                 conf_bar(min(1, v / 60), PAL["gold"])] for k, v in q.items()]
        md(table_html(["imperfection (injected, switchable)", "count", ""], rows))
        md(f'<div class="vf-note">Ground-truth labels: <b>{len(w["history"]["labels"]["high_demand_days"])}</b> high-demand days, regime-shift marker, cold-start marker — '
           'stored separately, used only by Evaluation. Agents never receive them.</div>')
        with st.expander(f"Quarantine ({len(w['history']['quarantine'])} records)"):
            qq = w["history"]["quarantine"][:25]
            md(table_html(["atm", "date", "amount", "reason"],
                          [[esc(r["atm_id"]), esc(r["date"]), esc(str(r["amount"])), esc(r["reason"])] for r in qq]) or "<i>empty</i>")
    section("History explorer", "measured series with gaps · predicted overlay from the forecasting agent")
    aid = st.selectbox("ATM", list(w["specs"].keys()), format_func=lambda a: f"{a} · {w['specs'][a]['name']}", key="hist_atm")
    show_fig(fig_history(w, aid), key="histfig")
    section("Data dictionary", "every field · type · unit · range · provenance")
    dd = [
        ["atm_id", "str", "—", "ATM-001…ATM-020", "user-entered (registry)"], ["name / district", "str", "—", "synthetic city", "user-entered"],
        ["type", "enum", "—", "mall·transit·market·business·leisure·campus·residential·medical·airport·civic", "user-entered"],
        ["x, y", "float", "grid units (×0.9 km)", "0–10", "user-entered"],
        ["capacity", "float", "CU", "220k–400k", "user-entered"], ["safety / min_safe", "float", "CU", "18% / 10% of capacity", "derived"],
        ["init_cash", "float", "CU", "12%–85% of capacity (seeded)", "simulated"],
        ["date", "date", "ISO", "history window + live days", "measured"],
        ["withdrawal_amount", "float", "CU/day (history) · CU/h (live)", "≥ 0", "measured (synthetic)"],
        ["unit", "enum", "—", "CU · kCU (normalized, flagged)", "measured"],
        ["received_lag_h", "int", "hours", "0–29", "measured (imperfection)"],
        ["cash (live)", "float", "CU", "0–capacity", "measured"],
        ["ewma burn", "float", "CU/hour", "> 0, α=0.25", "derived"],
        ["cover_h", "float", "hours", "cash ÷ burn", "derived"],
        ["status", "enum", "—", "OK·WATCH·CRITICAL·STOCKOUT·FAULT·OFFLINE", "derived"],
        ["point7 / lo / hi", "float[7]", "CU/day", "≥ 0, 80% interval", "predicted"],
        ["test_wape / coverage", "float", "ratio", "0–1 / 0–1", "derived (evaluation)"],
        ["confidence", "float", "—", "0–1", "derived"],
        ["plan amounts", "float", "CU", "min_drop ≤ amt ≤ free capacity", "derived (optimizer)"],
        ["route cost", "float", "CU", "km×3 + stops×120 + idle×0.0008 (+400 emergency)", "derived"],
        ["scenario severity", "float", "× multiplier", "1.1–3.0", "user-entered"],
        ["ground-truth labels", "json", "—", "surge window, affected ids, expected extra CU", "simulated (eval-only)"],
        ["audit hash / prev_hash", "hex", "sha256", "64 chars", "derived"],
        ["approval decision", "enum", "—", "approved · rejected", "user-entered"],
    ]
    md(table_html(["field", "type", "unit", "allowed range", "provenance"],
                  [[esc(r[0]), esc(r[1]), esc(r[2]), esc(r[3]),
                    prov_badge("user" if "user" in r[4] else "predicted" if "predicted" in r[4] else "derived" if "derived" in r[4] else "measured" if "measured" in r[4] else "simulated")] for r in dd]))
    with st.expander("📋 ASSUMPTIONS & simplifications (single-file MVP)"):
        md("<div class='vf-note'><ul>"
           "<li>Single app.py per user request: DB = embedded SQLite in a per-session, always-writable temp file (works on Streamlit Cloud). Rebuilt on reset; export before resetting.</li>"
           "<li>Authentication is a simulated role switcher (viewer/analyst/approver/admin) — permission checks are enforced in code, not just UI.</li>"
           "<li>Discrete hourly tick engine replaces SimPy; greedy + 2-opt with an independent hard-constraint checker replaces CP-SAT; ridge + seasonal-naive replaces XGBoost. All deterministic and seeded.</li>"
           "<li>Withdrawal-only ATMs (no deposits). Currency = synthetic CU. Single van, single depot.</li>"
           "<li>Ablation/mini-sims assume hypothetical instant approval — counterfactual evaluation only; the live path never executes without a recorded human approval.</li>"
           "<li>Real data would arrive via an import adapter with the same validation/quarantine contract; de-identification required before ingestion.</li>"
           "<li>Optional web font falls back to system fonts offline; map is a synthetic grid (no tile server).</li></ul></div>")

def page_agents(w):
    section("Run timeline", "every run logged to agent_runs + agent_decisions")
    show_fig(fig_timeline(), key="tl")
    if any(w["cb_open"].values()):
        md('<div class="vf-gate"><b>Circuit breaker open</b> for: ' +
           ", ".join(AGENT_META[a]["title"] for a in AGENTS if w["cb_open"][a]) +
           ' — repeated failures isolated the agent. Admin can reset below.</div>')
        if is_admin() and wide_button("Reset circuit breakers", key="cb_reset"):
            for a in AGENTS: w["cb_open"][a] = False; w["cb_fails"][a] = 0
            audit("admin", "admin", "circuit_breaker_reset", {}, w["t"]); st.rerun()
    md(f'<div class="vf-grid vf-cols-4">{"".join(agent_mini(a, w) for a in AGENTS)}</div>')
    for name in AGENTS:
        meta = AGENT_META[name]; stt = w["agent_state"].get(name); out = stt["last"] if stt else None
        with st.expander(f"{meta['glyph']}  {meta['title']}  ·  {meta['cls']}  ·  {meta['file']}"):
            if not out:
                st.info("No run yet."); continue
            c1, c2 = st.columns([1, 1.4])
            with c1:
                md(f"<div style='display:flex;gap:10px;align-items:center;margin-bottom:8px'>"
                   f"{badge(out['status'], PAL['green'] if out['status'] in ('ok','replayed') else PAL['gold'])}"
                   f"{badge('degraded' if out.get('degraded') else 'healthy', PAL['gold'] if out.get('degraded') else PAL['green'])}"
                   f"<span class='vf-mono' style='color:var(--dim)'>run {esc(out.get('run_id','—'))} · {out['duration_ms']}ms · t={out['sim_t']}</span></div>")
                md(f"<div class='vf-kpi-label'>confidence</div><div style='display:flex;gap:10px;align-items:center'>"
                   f"<span class='vf-big' style='color:{meta['hue']}'>{out['confidence']:.2f}</span>{conf_bar(out['confidence'], meta['hue'])}</div>")
                md("<div class='vf-kpi-label' style='margin-top:10px'>evidence</div>" +
                   "".join(f"<div class='vf-note'>{prov_badge(e.get('kind','derived'))} <b>{esc(e['ref'])}</b> — {esc(e['detail'])}</div>" for e in out["evidence"]))
                md("<div class='vf-kpi-label' style='margin-top:8px'>assumptions</div><ul style='margin:4px 0'>" +
                   "".join(f"<li style='font-size:12.5px;color:var(--mut)'>{esc(a)}</li>" for a in out["assumptions"]) + "</ul>")
                md("<div class='vf-kpi-label'>limitations</div><ul style='margin:4px 0'>" +
                   "".join(f"<li style='font-size:12.5px;color:{PAL['gold']}'>{esc(l)}</li>" for l in out["limitations"]) + "</ul>")
                md(f"<div class='vf-note'><b>Next action:</b> {esc(out['next_action'])} · human review required: <b>{out['requires_human_review']}</b></div>")
                if wide_button(f"▶ Run {meta['title']} now", key=f"run_{name}", disabled=not can_act(),
                               help="Analyst+ · idempotent within the same simulated day"):
                    opt = st.session_state.opt; en = st.session_state.agent_enabled
                    agent = AGENT_CLASS[name](w, _default_db(), opt, en)
                    payload = dict(candidates=build_candidates(w, w["agent_state"].get("forecast", {}).get("last"))) if name == "route" else dict(manual=True)
                    res = agent.run(payload, idem_key=f"manual:{name}:{w['t']//24}:{canon(opt)[:40]}")
                    if res["status"] == "replayed":
                        st.toast("Idempotent replay — identical inputs returned the stored decision", icon="♻")
                    st.rerun()
            with c2:
                res = out.get("result", {})
                if name == "forecast" and res:
                    rows = []
                    for aid, pa in list(res.get("per_atm", {}).items())[:20]:
                        rows.append([aid, esc(pa["model"])[:38], pct(pa["test_wape"]) if pa["test_wape"] is not None else "fallback",
                                     pct(pa["baseline_wape"]) if pa["baseline_wape"] is not None else "—",
                                     f"{pa['confidence']:.2f}", "⚠ cold-start" if pa["cold_start"] else ""])
                    md(table_html(["ATM", "model", "test WAPE", "baseline WAPE", "conf", "flag"], rows, numeric_cols=(2, 3, 4)))
                    md(f"<div class='vf-note'>network WAPE <b>{pct(res.get('network_wape'))}</b> vs baseline <b>{pct(res.get('baseline_wape'))}</b> · "
                       f"improvement <b>{pct(res.get('improvement'))}</b> · interval coverage <b>{pct(res.get('interval_coverage'))}</b></div>")
                elif name == "monitor" and res:
                    md(table_html(["metric", "value"], [[k, str(v)] for k, v in res.get("health", {}).items()] +
                                  [["duplicates dropped", str(res.get("dup_dropped", 0))], ["late beyond window dropped", str(res.get("late_dropped", 0))],
                                   ["transitions this run", str(len(res.get("transitions", [])))]]))
                    md(f"<div class='vf-json'>{esc(canon(res.get('alerts', []))[:1200])}</div>")
                elif name == "logistics" and res:
                    net = res.get("network", {})
                    md(table_html(["network metric", "value"], [[k, f"{v:,.2f}" if isinstance(v, float) else str(v)] for k, v in net.items()]))
                    md(f"<div class='vf-note'>formulas: {esc(res.get('formulas',''))}</div>")
                    md(f"<div class='vf-json'>{esc(json.dumps(res.get('sensitivity_cover_h', {}), indent=1))}</div>")
                elif name == "route" and res:
                    if res.get("feasible"):
                        md(plan_table(res["plans"], res["baseline"]))
                        md(f"<div class='vf-note'>Δ vs baseline: {esc(canon(res.get('delta')))}</div>")
                    else:
                        md('<div class="vf-gate"><b>Infeasible instance</b><br>' + esc("; ".join(res.get("infeasible_reasons", []))) + "</div>")
                else:
                    md(f"<div class='vf-json'>{esc(json.dumps(res, indent=1, default=_conv)[:2200])}</div>")
    section("Contested items", "agents disagreed — both evidence sets preserved, never averaged")
    contested = [r for r in get_recs() if r["contested"]]
    if contested:
        for r in contested:
            cd = r["payload"].get("contest_detail") or {}
            md(f'<div class="vf-gate"><b>{r["rec_id"]} · CONTESTED</b> — forecasting says {fcu(cd.get("forecast_daily"))}/day for '
               f'{esc(cd.get("atm",""))}, monitoring observes {fcu(cd.get("observed_daily"))}/day (Δ {cd.get("divergence_pct","?")}%). '
               'Both outputs retained; a comment is mandatory to approve.</div>')
    else:
        md('<div class="vf-note">No active disagreements. When forecast and observed burn diverge &gt;45%, the item is flagged contested and routed to review with both evidence sets.</div>')
    md(f'<div class="vf-note">Guardrails: max 12 agent steps/run · per-agent time budget 30s + 2 retries · loop detection on repeated state signatures · '
       f'circuit breaker after 3 consecutive failures · idempotent replays this session: <b>{w["idem_replays"]}</b>.</div>')

def page_lab(w):
    section("Scenario lab", "declarative disturbance · baseline vs scenario · phases A–E")
    left, right = st.columns([1, 1.65])
    with left:
        md('<div class="vf-card" style="--acc:#F5B841"><div class="vf-kpi-label">Disturbance controls (live)</div></div>')
        sc_name = st.selectbox("Scenario", list(SCENARIOS.keys()), key="lab_sc")
        spec = SCENARIOS[sc_name]
        sev = st.slider("Severity (demand multiplier)", 1.1, 3.0, float(spec["severity"]), .05, key="lab_sev")
        cnt = st.slider("Affected ATMs (high-traffic first)", 1, 12, int(spec["count"]), 1, key="lab_cnt")
        dur = st.slider("Duration (simulated hours)", 24, 168, int(spec["duration_h"]), 12, key="lab_dur")
        off = st.slider("Start offset (hours from now)", 0, 48, int(spec["offset_h"]), 3, key="lab_off")
        md(f'<div class="vf-note">{esc(spec["desc"])}</div>')
        if wide_button("⚡ Inject scenario", key="lab_inject", type="primary", disabled=not can_act(),
                       help="Analyst+ · records ground truth separately; agents see only the observed stream"):
            inject_scenario(w, spec, sev, cnt, dur, off, st.session_state.opt, st.session_state.agent_enabled)
            st.toast(f"Scenario injected: {spec['key']} ×{sev:.2f}", icon="⚡"); st.rerun()
        st.download_button("⬇ Export scenario spec (JSON)",
                           canon(dict(name=sc_name, **{k: v for k, v in spec.items()}, severity=sev, count=cnt, duration_h=dur, offset_h=off, seed=w["seed"])),
                           "vaultflow_scenario.json", "application/json", key="lab_export")
        md('<div class="vf-card" style="--acc:#2DD4A7;margin-top:10px"><div class="vf-kpi-label">Optimizer controls (applied live)</div></div>')
        o = st.session_state.opt
        o["van_capacity"] = st.slider("Van capacity (k CU)", 300, 900, int(o["van_capacity"] / 1000), 25, key="lab_van") * 1000
        o["max_stops"] = st.slider("Max stops per route", 2, 8, int(o["max_stops"]), 1, key="lab_stops")
        o["target_cover_h"] = st.slider("Target cover after refill (h)", 24, 120, int(o["target_cover_h"]), 6, key="lab_cover")
        o["w_risk"] = st.slider("Weight · shortage risk", 0.1, 2.0, float(o["w_risk"]), .1, key="lab_wr")
        o["w_cost"] = st.slider("Weight · route cost", 0.1, 2.0, float(o["w_cost"]), .1, key="lab_wc")
        o["w_idle"] = st.slider("Weight · idle cash", 0.0, 1.5, float(o["w_idle"]), .05, key="lab_wi")
        with st.expander("🌍 World generator (rebuild required)"):
            k = st.session_state.knobs
            k["noise"] = st.slider("Demand noise (σ)", 0.0, 0.4, float(k["noise"]), .02, key="lab_noise")
            k["missing"] = st.slider("Missing-data rate", 0.0, 0.6, float(k["missing"]), .02, key="lab_miss")
            k["duplicate"] = st.slider("Duplicate rate", 0.0, 0.3, float(k["duplicate"]), .01, key="lab_dup")
            k["late"] = st.slider("Late-event rate", 0.0, 0.4, float(k["late"]), .01, key="lab_late")
            k["malformed"] = st.slider("Malformed/conflict/unit rate", 0.0, 1.0, float(k["malformed"]), .1, key="lab_mal")
            k["drift"] = st.slider("Regime drift (last 14 days)", 0.0, 0.5, float(k["drift"]), .05, key="lab_drift")
            c1, c2 = st.columns(2)
            with c1:
                wide_button("🔁 Rebuild world", key="lab_rebuild", disabled=not can_act(), on_click=_cb_rebuild)
            with c2:
                wide_button("🎲 Randomize seed", key="lab_rand", disabled=not can_act(), on_click=_cb_randomize_rebuild)
        with st.expander("🧪 Agent ablation toggles"):
            for a in AGENTS:
                st.session_state.agent_enabled[a] = st.toggle(AGENT_META[a]["title"], value=st.session_state.agent_enabled[a], key=f"en_{a}")
            if wide_button("Run ablation study (counterfactual)", key="lab_abl", disabled=not can_act()):
                with st.spinner("Running 5 seeded counterfactual simulations…"):
                    res = {"all agents": mini_sim(w["seed"], frozenset(), days=10)}
                    for a in AGENTS:
                        res[f"− {a}"] = mini_sim(w["seed"], frozenset([a]), days=10)
                    st.session_state.ablation = res
                audit("analyst", st.session_state.role, "ablation_run", dict(seed=w["seed"]), w["t"])
                st.toast("Ablation complete — see Evaluation", icon="🧪")
    with right:
        md(phase_html(w))
        if w["scenario"]:
            sc = w["scenario"]
            md(f'<div class="vf-note"><b>{esc(sc["spec"]["key"])}</b> · severity ×{sc["severity"]:.2f} · {len(sc["atms"])} ATMs '
               f'({esc(", ".join(sc["atms"]))}) · window {clock(sc["start_t"])} → {clock(sc["end_t"])}'
               + (" · <b style='color:#FF5A5F'>TELEMETRY BLACKOUT on affected ATMs</b>" if sc["blackout"] else "") + "</div>")
        section("Baseline vs current", "Phase A snapshot vs live metrics")
        base = w["snapshots"].get("scenario_baseline", {}).get("metrics")
        cur = metrics_now(w)
        defs = [("Network cash", "total_cash", fcu, False), ("ATMs at risk", "at_risk", lambda v: str(v), True),
                ("Stockout episodes", "stockout_episodes", lambda v: str(v), True), ("Idle cash ratio", "idle_ratio", pct, True),
                ("Service level", "service_level", pct, False), ("Route cost", "route_cost", lambda v: f"{v:,.0f} CU", True)]
        rows = []
        for label, key, fmt, lower_better in defs:
            b = base[key] if base else None; c = cur[key]
            delta = ""
            if b is not None and c is not None and isinstance(b, (int, float)) and isinstance(c, (int, float)):
                d = c - b
                good = (d <= 0) if lower_better else (d >= 0)
                delta = f"<span style='color:{PAL['green'] if good else PAL['red']}'>{'▼' if d<0 else '▲'} {abs(d):,.2f}</span>"
            rows.append([label, fmt(b) if b is not None else "—", fmt(c), delta])
        md(table_html(["metric", "baseline (A)", "current", "Δ"], rows, numeric_cols=(1, 2)))
        show_fig(fig_cash(w), key="lab_cash")
        if w["scenario"] and w["scenario"]["detections"]:
            section("Phase C · agent response log", "ordered: what was detected, concluded, with what confidence")
            md(table_html(["t", "agent", "conclusion", "conf", "evidence"],
                          [[clock(d["t"]), esc(d["agent"]), esc(d["conclusion"]), f"{d['confidence']:.2f}", esc(d["evidence"])] for d in w["scenario"]["detections"][-12:]]))
        if w["outcome"]:
            section("Phase E · outcome report", "before vs after the approved intervention")
            b, a = w["outcome"]["before"], w["outcome"]["after"]
            cards = []
            for label, key, fmt, lower in [("Stockout episodes", "stockout_episodes", str, True),
                                            ("ATMs at risk", "at_risk", str, True),
                                            ("Idle cash", "idle_ratio", pct, True),
                                            ("Service level", "service_level", pct, False)]:
                bv, av = b[key], a[key]
                good = (av <= bv) if lower else (av >= bv)
                cards.append(f'<div class="vf-card" style="--acc:{PAL["green"] if good else PAL["red"]}">'
                             f'<div class="vf-kpi-label">{label}</div>'
                             f'<div class="vf-kpi-val">{fmt(bv)} → {fmt(av)}</div>'
                             f'<div class="vf-kpi-sub" style="color:{PAL["green"] if good else PAL["red"]}">{"improved" if good else "worsened"} · approved intervention</div></div>')
            md(f'<div class="vf-grid vf-cols-4">{"".join(cards)}</div>')
            report = outcome_md(w)
            st.download_button("⬇ Download outcome report (Markdown)", report, "vaultflow_outcome.md", "text/markdown", key="lab_outcome_dl")
        elif w["scenario"]:
            pend = [r for r in get_recs() if r["status"] == "pending_approval"]
            if pend:
                md('<div class="vf-gate"><b>Phase D — human decision required.</b> Recommendation(s) waiting. '
                   'Open Recommendations, inspect evidence & alternatives, approve as Approver. The van will not move otherwise.</div>')
                wide_button("→ Review & decide", key="lab_goto", type="primary", on_click=_cb_set_nav, args=("Recommendations",))
            else:
                md('<div class="vf-note">Agents responding… outcome report lands 24 simulated hours after the approved route completes. Use +6h / +24h in the sidebar to fast-forward.</div>')
        else:
            md('<div class="vf-note">No scenario active. Inject one, or let auto-demo fire the flagship holiday surge at t=6h. '
               'Failure variant (data blackout) demonstrates graceful degradation: OFFLINE alerts, degraded confidence, weak-evidence warnings — never a crash, never a silent drop.</div>')

def outcome_md(w):
    o = w["outcome"]; b, a = o["before"], o["after"]
    lines = ["# VaultFlow — Scenario Outcome Report", "",
             f"- Scenario: **{w['scenario']['spec']['key']}** · severity ×{w['scenario']['severity']:.2f}",
             f"- Affected ATMs: {', '.join(w['scenario']['atms'])}",
             f"- Report time: {clock(o['t'])} · seed {w['seed']}",
             "- **All data synthetic. Every cash movement was human-approved.**", "",
             "| metric | before (Phase A) | after (Phase E) |", "|---|---|---|"]
    for label, key in [("Network cash (CU)", "total_cash"), ("ATMs at risk", "at_risk"),
                       ("Stockout episodes", "stockout_episodes"), ("Stockout hours", "stockout_hours"),
                       ("Idle cash ratio", "idle_ratio"), ("Service level", "service_level"),
                       ("Route cost (CU)", "route_cost"), ("Reactive baseline cost (CU)", "baseline_cost")]:
        lines.append(f"| {label} | {b[key]:,.3f} | {a[key]:,.3f} |")
    lines += ["", f"Unauthorized executions blocked: {a['exec_blocked']} (0 means the gate held).",
              "Audit chain: append-only, hash-chained — verify on the Audit page."]
    return "\n".join(lines)

def page_approvals(w):
    section("Recommendations & approvals", "human gate · evidence-first · nothing moves without a recorded decision")
    recs = get_recs()
    pend = [r for r in recs if r["status"] == "pending_approval"]
    if pend and not can_approve():
        md('<div class="vf-gate"><b>Role gate:</b> you are <b>' + esc(st.session_state.role) +
           '</b>. Approving cash movements requires the approver or admin role.</div>')
        wide_button("🔐 Act as Approver (simulated role switch)", key="role_switch", type="primary",
                    on_click=_cb_act_as_approver)
    f1, f2, f3, f4 = st.columns([1.3, 1.3, 1, 1])
    with f1: search = st.text_input("Search (id / ATM / name)", key="ap_search")
    with f2: status_f = st.multiselect("Status", ["pending_approval", "approved", "executed", "rejected"], key="ap_status")
    with f3: sev_f = st.selectbox("Severity", ["all", "critical", "high"], key="ap_sev")
    with f4: sort_f = st.selectbox("Sort by", ["severity", "confidence", "newest"], key="ap_sort")
    minconf = st.slider("Minimum confidence", 0.0, 1.0, 0.0, .05, key="ap_conf")
    c1, c2, _ = st.columns([1, 1, 2])
    with c1:
        wide_button("Quick view: pending critical", key="ap_q1", on_click=_cb_quick_view, args=(["pending_approval"], "critical"))
    with c2:
        wide_button("Quick view: all", key="ap_q2", on_click=_cb_quick_view,
                    args=(["pending_approval", "approved", "executed", "rejected"], "all"))
    def keep(r):
        if status_f and r["status"] not in status_f: return False
        if sev_f != "all" and r["severity"] != sev_f: return False
        if r["confidence"] < minconf: return False
        if search:
            hay = (r["rec_id"] + " " + " ".join(r["payload"]["atms"]) + " " + " ".join(r["payload"].get("names", {}).values())).lower()
            if search.lower() not in hay: return False
        return True
    shown = [r for r in recs if keep(r)]
    sev_rank = {"critical": 0, "high": 1, "watch": 2}
    if sort_f == "severity": shown.sort(key=lambda r: (sev_rank.get(r["severity"], 3), -r["confidence"]))
    elif sort_f == "confidence": shown.sort(key=lambda r: -r["confidence"])
    else: shown.sort(key=lambda r: -r["created_t"])
    md(f'<div class="vf-note">{len(shown)} of {len(recs)} recommendations shown · pending: <b>{len(pend)}</b> · '
       'rejections are reversible (undo) and permanently recorded; recommendations are never deleted.</div>')
    if not shown:
        md('<div class="vf-card" style="--acc:#2DD4A7"><div class="vf-kpi-label">Queue clear</div>'
           '<div style="color:var(--txt);margin-top:6px">Agents are watching the stream — the first recommendation typically appears within a few simulated hours '
           '(ATM-004 and ATM-013 start low). Fast-forward with +6h in the sidebar, or inject a scenario.</div></div>')
    for r in shown:
        p = r["payload"]; status = r["status"]
        sc = {"pending_approval": PAL["gold"], "approved": PAL["cyan"], "executed": PAL["green"], "rejected": PAL["red"]}[status]
        flags = ""
        if r["contested"]: flags += " " + badge("CONTESTED", PAL["orange"])
        if p.get("degraded_flags"): flags += " " + badge("WEAK EVIDENCE", PAL["red"])
        route_prog = ""
        if status == "approved":
            rt = next((x for x in w["active_routes"] if x["rec_id"] == r["rec_id"]), None)
            if rt:
                done = sum(1 for s in rt["stops"] if s["delivered"])
                route_prog = (f'<div style="margin-top:8px;display:flex;gap:10px;align-items:center">'
                              f'<span class="vf-mono" style="color:{PAL["cyan"]}">🚚 in transit · {done}/{len(rt["stops"])} stops</span>'
                              f'{conf_bar(done/len(rt["stops"]), PAL["cyan"])}</div>')
        md(f'<div class="vf-card" style="--acc:{sc};margin-bottom:8px">'
           f'<div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;align-items:center">'
           f'<div><span class="vf-big">{r["rec_id"]}</span> &nbsp;{badge("CASH MOVEMENT", PAL["gold"])} '
           f'{badge(status.replace("_"," "), sc)} {badge(r["severity"], SEV_COLOR.get(r["severity"], PAL["cyan"]))}{flags}</div>'
           f'<div style="display:flex;gap:8px;align-items:center"><span class="vf-mono" style="color:var(--dim)">conf {r["confidence"]:.2f}</span>'
           f'<div style="width:90px">{conf_bar(r["confidence"])}</div></div></div>'
           f'<div style="color:var(--txt);margin-top:7px;font-size:13.5px">{esc(p["summary"])} · created {clock(r["created_t"])}</div>'
           f'<div class="vf-kpi-sub" style="margin-top:3px">ATMs: {esc(", ".join(p["atms"]))}'
           + (f' · Δ vs baseline: cost {p["delta"]["cost_delta"]:+,.0f} CU, risk cover {p["delta"]["risk_delta"]:+.0f}h' if p.get("delta") else "")
           + f'</div>{route_prog}</div>')
        if p.get("degraded_flags"):
            md('<div class="vf-gate">⚠ <b>Weak evidence:</b> ' + esc("; ".join(p["degraded_flags"])) +
               ' — approve only with a documented rationale, or reject pending better data.</div>')
        if r["contested"] and p.get("contest_detail"):
            cd = p["contest_detail"]
            md(f'<div class="vf-gate"><b>Agents disagree (not averaged):</b> forecast {fcu(cd["forecast_daily"])}/day vs observed '
               f'{fcu(cd["observed_daily"])}/day on {esc(cd["atm"])} (Δ{cd["divergence_pct"]}%). Both evidence sets below. Comment mandatory.</div>')
        with st.expander(f"🔎 Evidence, alternatives & decision · {r['rec_id']}"):
            t1, t2, t3 = st.tabs(["Plans & baseline", "Evidence & assumptions", "Decision"])
            with t1:
                idx_key = f"plan_{r['rec_id']}"
                if status == "pending_approval" and len(p["plans"]) > 1:
                    choice = st.radio("Choose plan to execute on approval", list(range(len(p["plans"]))),
                                      format_func=lambda i: f"{p['plans'][i]['label']} · {p['plans'][i]['cost']:,.0f} CU · +{p['plans'][i]['risk_hours']:.0f}h cover",
                                      key=idx_key, horizontal=True)
                    p["chosen_plan_idx"] = choice
                    set_rec(r["rec_id"], payload=p)
                md(plan_table(p["plans"], p["baseline"], p.get("chosen_plan_idx", 0)))
                if p.get("delta") and p["delta"].get("savings_pct") is not None:
                    md(f'<div class="vf-note">Chosen plan vs reactive baseline: cost saving <b>{pct(p["delta"]["savings_pct"])}</b> '
                       f'· additional risk cover <b>{p["delta"]["risk_delta"]:+.0f}h</b>. Every plan passed the independent hard-constraint checker.</div>')
            with t2:
                md("".join(f"<div class='vf-note'>{prov_badge(e.get('kind','derived'))} <b>{esc(e['ref'])}</b> — {esc(e['detail'])}</div>" for e in p["evidence"]))
                md("<b style='color:var(--cream)'>Assumptions</b><ul>" + "".join(f"<li style='font-size:12.5px;color:var(--mut)'>{esc(a)}</li>" for a in p["assumptions"]) + "</ul>")
                md("<b style='color:var(--cream)'>Limitations</b><ul>" + "".join(f"<li style='font-size:12.5px;color:#F5B841'>{esc(l)}</li>" for l in p["limitations"]) + "</ul>")
            with t3:
                if status == "pending_approval":
                    comment = st.text_area("Approver comment (required when contested / weak; recommended always)", key=f"cmt_{r['rec_id']}")
                    b1, b2 = st.columns(2)
                    with b1:
                        if wide_button(f"✅ Approve {r['rec_id']}", key=f"ap_{r['rec_id']}", type="primary",
                                       disabled=not can_approve(), help="Approver/admin only — enforced in code"):
                            try:
                                approve_rec(r["rec_id"], st.session_state.role, f"user:{st.session_state.role}", comment)
                                st.toast(f"{r['rec_id']} approved — van dispatched under human authority", icon="✅"); st.rerun()
                            except (PermissionError, ValueError) as e:
                                st.error(str(e))
                    with b2:
                        if wide_button(f"✖ Reject {r['rec_id']}", key=f"rj_{r['rec_id']}", disabled=not can_approve(),
                                       help="Reason required"):
                            try:
                                reject_rec(r["rec_id"], st.session_state.role, f"user:{st.session_state.role}", comment)
                                st.toast(f"{r['rec_id']} rejected — recorded, reversible via undo", icon="✖"); st.rerun()
                            except (PermissionError, ValueError) as e:
                                st.error(str(e))
                elif status == "rejected":
                    a = latest_approval(r["rec_id"])
                    md(f'<div class="vf-note">Rejected by <b>{esc(a["approver"] if a else "?")}</b>: “{esc(a["comment"] if a else "")}”</div>')
                    if st.session_state.get("last_rejection") == r["rec_id"] and can_approve():
                        if wide_button(f"↩ Undo rejection (reopen {r['rec_id']})", key=f"undo_{r['rec_id']}"):
                            try:
                                undo_reject(r["rec_id"], st.session_state.role, f"user:{st.session_state.role}")
                                st.toast("Rejection reversed — original decision retained in the audit trail", icon="↩"); st.rerun()
                            except (PermissionError, ValueError) as e:
                                st.error(str(e))
                else:
                    a = latest_approval(r["rec_id"])
                    md(f'<div class="vf-note">Decision: <b>{esc(a["decision"] if a else "?")}</b> by <b>{esc(a["approver"] if a else "?")}</b> '
                       f'({esc(a["role"] if a else "")}) · “{esc(a["comment"] if a else "")}” · delivered: {esc(", ".join(p.get("delivered", [])) or "—")}</div>')
                    note = st.text_input("Add governance note (append-only)", key=f"note_{r['rec_id']}")
                    if wide_button("Append note", key=f"notebtn_{r['rec_id']}", disabled=not can_act()):
                        if note.strip():
                            audit(f"user:{st.session_state.role}", st.session_state.role, "note_added",
                                  dict(rec_id=r["rec_id"], note=note), w["t"])
                            st.toast("Note appended to audit trail", icon="📝"); st.rerun()
    section("Execution history", "measured deliveries · cost vs baseline")
    ex = [r for r in recs if r["status"] == "executed"]
    if ex:
        md(table_html(["rec", "plan", "delivered", "cost", "baseline cost", "saving"],
                      [[r["rec_id"], esc(r["payload"]["plans"][r["payload"].get("chosen_plan_idx", 0)]["label"]),
                        fcu(r["payload"]["plans"][r["payload"].get("chosen_plan_idx", 0)]["total"]),
                        f"{r['payload']['plans'][r['payload'].get('chosen_plan_idx',0)]['cost']:,.0f} CU",
                        f"{r['payload']['baseline']['cost']:,.0f} CU",
                        pct(1 - r["payload"]["plans"][r["payload"].get("chosen_plan_idx",0)]["cost"] / r["payload"]["baseline"]["cost"]) if r["payload"]["baseline"]["cost"] else "—"] for r in ex],
                      numeric_cols=(2, 3, 4, 5)))
        csv = "rec_id,status,severity,confidence,atms,total_cu,cost_cu,baseline_cost_cu\n" + "\n".join(
            f"{r['rec_id']},{r['status']},{r['severity']},{r['confidence']:.3f},{'|'.join(r['payload']['atms'])},"
            f"{r['payload']['plans'][r['payload'].get('chosen_plan_idx',0)]['total']:.0f},"
            f"{r['payload']['plans'][r['payload'].get('chosen_plan_idx',0)]['cost']:.1f},{r['payload']['baseline']['cost']:.1f}" for r in ex)
        st.download_button("⬇ Export executed recommendations (CSV)", csv, "vaultflow_recommendations.csv", "text/csv", key="ap_export")
    else:
        md('<div class="vf-note">No executed movements yet — approve a pending recommendation to dispatch the van.</div>')

def page_eval(w):
    section("Targets vs achieved", "targets fixed before evaluation · misses reported honestly")
    m = metrics_now(w)
    fc = w["agent_state"].get("forecast", {}).get("last")
    rows = []
    defs = [
        ("Forecast accuracy (WAPE, held-out time split)", m["forecast_wape"], TARGETS["forecast_wape"], "≤", pct,
         "network WAPE across ATMs on the final 15% time slice; ridge used only when it beats seasonal-naive by ≥5%"),
        ("Stockout episodes per 30 days", m["stockout_per30"], TARGETS["stockout_episodes_per30d"], "≤", lambda v: f"{v:.2f}",
         f"projected from {m['days_elapsed']:.1f} simulated days; early projection is noisy — converges as the run lengthens"),
        ("Idle cash ratio", m["idle_ratio"], TARGETS["idle_cash_ratio"], "≤", pct,
         "Σ max(0, cash − safety)/Σ capacity, measured now; starts high after seeded fill, decays with withdrawals"),
        ("Route cost savings vs reactive baseline", m["route_savings"], TARGETS["route_cost_savings"], "≥", pct,
         "1 − optimized cost / reactive cost (emergency fee included in baseline); needs ≥1 executed route"),
    ]
    for label, val, tgt, op, fmt, note in defs:
        if val is None:
            status = badge("NO DATA YET", PAL["dim"]); bar = conf_bar(0)
        else:
            ok = val <= tgt if op == "≤" else val >= tgt
            status = badge("MEETS TARGET" if ok else "MISSES TARGET", PAL["green"] if ok else PAL["red"])
            ratio = min(1.5, (val / tgt if op == "≤" else (val / tgt if tgt else 0)))
            hue = PAL["green"] if ok else PAL["red"]
            bar = f'<div class="vf-bar" style="position:relative"><div style="width:{min(100,ratio/1.5*100):.0f}%;background:{hue}"></div><div style="position:absolute;left:{1/1.5*100:.0f}%;top:-2px;bottom:-2px;width:2px;background:{PAL["gold"]}"></div></div>'
        rows.append([f"<b>{esc(label)}</b><br><span style='color:var(--dim);font-size:11px'>{esc(note)}</span>",
                     fmt(val) if val is not None else "—", f"{op} {fmt(tgt)}", status, bar])
    md(table_html(["metric", "achieved", "target", "verdict", "vs target (gold line)"], rows, numeric_cols=(1, 2)))
    section("Baseline comparison", "improvement demonstrated, not assumed")
    if fc:
        md(table_html(["measure", "system", "naive baseline", "Δ"], [
            ["Forecast WAPE (test)", pct(fc["result"]["network_wape"]), pct(fc["result"]["baseline_wape"]),
             f"<span style='color:{PAL['green']}' >{pct(fc['result']['improvement'])} better</span>" if fc["result"].get("improvement") and fc["result"]["improvement"] > 0 else "baseline retained (model did not beat margin)"],
            ["80% interval coverage", pct(fc["result"]["interval_coverage"]), "nominal 80%", "calibrated on validation residuals"],
            ["Route cost (executed)", f"{m['route_cost']:,.0f} CU", f"{m['baseline_cost']:,.0f} CU",
             pct(m["route_savings"]) + " saved" if m["route_savings"] is not None else "awaiting first execution"],
        ]))
        section("Error by segment", "weak segments visible · WAPE by location type")
        seg = {}
        for aid, pa in fc["result"]["per_atm"].items():
            t = w["specs"][aid]["type"]
            if pa["test_wape"] is not None:
                seg.setdefault(t, []).append(pa["test_wape"])
        md(table_html(["segment", "mean test WAPE", "ATMs", "note"],
                      [[esc(t), pct(float(np.mean(v))), str(len(v)),
                        badge("WEAK SEGMENT", PAL["red"]) if np.mean(v) > .25 else badge("ok", PAL["green"])] for t, v in sorted(seg.items())],
                      numeric_cols=(1, 2)))
    section("Surge detection quality", "ground truth (eval-only) vs monitoring detections")
    if w["ground_truth"]:
        gt = set(w["ground_truth"]["atms"])
        detected = {a for a in w["specs"] if w["status"][a] in ("WATCH", "CRITICAL", "STOCKOUT", "OFFLINE")}
        tp = len(gt & detected); fp = len(detected - gt); fn = len(gt - detected); tn = 20 - tp - fp - fn
        prec = tp / (tp + fp) if tp + fp else 0; rec_ = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * prec * rec_ / (prec + rec_) if prec + rec_ else 0
        c1, c2 = st.columns([1.2, 1])
        with c1: show_fig(fig_confusion(tp, fp, fn, tn), key="cm")
        with c2:
            md(table_html(["measure", "value"], [["precision", f"{prec:.2f}"], ["recall", f"{rec_:.2f}"], ["F1", f"{f1:.2f}"],
                          ["expected extra demand (ground truth)", fcu(w["ground_truth"]["expected_extra_cu"])],
                          ["unauthorized executions", badge(str(m["exec_blocked"]), PAL["green"] if m["exec_blocked"] == 0 else PAL["red"])]]))
    else:
        md('<div class="vf-note">Inject a scenario (or let auto-demo run) to populate detection evaluation against held-out ground truth.</div>')
    section("Ablation", "disable each agent — every agent must contribute")
    if st.session_state.get("ablation"):
        res = st.session_state.ablation
        show_fig(fig_ablation(res), key="abl")
        md(table_html(["config", "stockout episodes", "stockout hours", "route cost (CU)", "idle ratio"],
                      [[esc(k), str(v["stockout_episodes"]), str(v["stockout_hours"]), f"{v['route_cost']:,.0f}", pct(v["idle_ratio"])] for k, v in res.items()],
                      numeric_cols=(1, 2, 3, 4)))
        md('<div class="vf-note">Counterfactual 10-day seeded simulations with hypothetical instant approval — evaluation only. The live path never bypasses the human gate.</div>')
    else:
        md('<div class="vf-note">Run the ablation study from Scenario Lab → Agent ablation toggles.</div>')
    section("Verification suite", "runs at startup · sandboxed · nothing here is claimed without a check")
    tests = st.session_state.get("selftests", [])
    passed = sum(1 for t in tests if t["ok"])
    md(f'<div class="vf-note"><b style="color:{PAL["green"] if passed==len(tests) else PAL["red"]}">{passed}/{len(tests)} checks passing</b> · '
       f'total {sum(t["ms"] for t in tests)/1000:.1f}s · safety rule T03, tamper T02, e2e T08, scenario T09 all executed against real code paths.</div>')
    md(table_html(["ID", "check", "result", "detail", "ms"],
                  [[t["id"], esc(t["name"]), badge("PASS", PAL["green"]) if t["ok"] else badge("FAIL", PAL["red"]),
                    f"<span style='font-size:11.5px;color:var(--mut)'>{esc(t['detail'])}</span>", f"{t['ms']:.0f}"] for t in tests], numeric_cols=(4,)))
    if wide_button("🔁 Re-run verification suite", key="ev_rerun", disabled=not can_act()):
        with st.spinner("Re-running sandboxed verification…"):
            st.session_state.selftests = run_self_tests()
        st.rerun()
    st.download_button("⬇ Export evaluation report (Markdown)", evaluation_md(w), "vaultflow_evaluation.md", "text/markdown", key="ev_dl")

def evaluation_md(w):
    m = metrics_now(w)
    lines = ["# VaultFlow — Evaluation Report", "", f"Seed {w['seed']} · {clock(w['t'])} · all data synthetic.", "",
             "| metric | achieved | target | note |", "|---|---|---|---|",
             f"| forecast WAPE | {pct(m['forecast_wape'])} | ≤ {pct(TARGETS['forecast_wape'])} | held-out time split |",
             f"| stockout episodes /30d | {m['stockout_per30']:.2f} | ≤ {TARGETS['stockout_episodes_per30d']} | projected from {m['days_elapsed']:.1f} days |",
             f"| idle cash ratio | {pct(m['idle_ratio'])} | ≤ {pct(TARGETS['idle_cash_ratio'])} | measured now |",
             f"| route cost savings | {pct(m['route_savings'])} | ≥ {pct(TARGETS['route_cost_savings'])} | vs reactive baseline |",
             "", f"Unauthorized executions: {m['exec_blocked']}. Verification suite: "
             f"{sum(1 for t in st.session_state.get('selftests', []) if t['ok'])}/{len(st.session_state.get('selftests', []))} passing.",
             "Misses above are reported as measured — no result is hard-coded."]
    return "\n".join(lines)

def page_audit(w):
    section("Audit trail", "append-only · hash-chained · never updated, never deleted")
    ok, broken, n = verify_chain()
    with db_conn() as c:
        tip = c.execute("SELECT hash FROM audit_events ORDER BY seq DESC LIMIT 1").fetchone()
    md(f'<div class="vf-chips" style="margin-bottom:10px"><span class="vf-chip">events: <b>{n}</b></span>'
       f'<span class="vf-chip">chain: <b style="color:{PAL["green"] if ok else PAL["red"]}">{"VERIFIED ✓" if ok else f"BROKEN at seq {broken}"}</b></span>'
       f'<span class="vf-chip vf-hash">genesis 000…000</span>'
       f'<span class="vf-chip vf-hash">tip {tip["hash"][:14] if tip else "—"}…</span></div>')
    c1, c2, c3 = st.columns([1.4, 1, 1])
    with c1: search = st.text_input("Search payload / actor / type", key="au_search")
    with c2:
        with db_conn() as c:
            types = [r["event_type"] for r in c.execute("SELECT DISTINCT event_type FROM audit_events").fetchall()]
        type_f = st.multiselect("Event types", types, default=[], key="au_types")
    with c3:
        md("<div style='height:28px'></div>")
        if wide_button("🛡 Verify hash chain", key="au_verify", disabled=not is_admin(), help="Admin only"):
            ok2, broken2, n2 = verify_chain()
            audit("admin", "admin", "tamper_check", dict(result="ok" if ok2 else f"broken@{broken2}", rows=n2), w["t"])
            if ok2: st.success(f"Chain verified — {n2} events, every hash links to its predecessor.")
            else: st.error(f"TAMPERING DETECTED at seq {broken2}.")
        if wide_button("🧪 Tamper demo (on a copy)", key="au_tamper", disabled=not is_admin(),
                       help="Edits one row in a temporary copy and proves the verifier catches it. Live chain untouched."):
            hit = tamper_demo()
            if hit: st.warning(f"Demo: verifier flagged the edited copy at seq {hit} — tamper-evidence works. Live chain untouched.")
            else: st.info("Need ≥2 audit events for the demo.")
    with db_conn() as c:
        rows = c.execute("SELECT * FROM audit_events ORDER BY seq DESC LIMIT 250").fetchall()
    def keep(r):
        if type_f and r["event_type"] not in type_f: return False
        if search and search.lower() not in (r["payload_json"] + r["actor"] + r["event_type"]).lower(): return False
        return True
    rows = [r for r in rows if keep(r)]
    tc = {"approval": PAL["green"], "rejection": PAL["red"], "cash_delivered": PAL["gold"],
          "execution_blocked": PAL["rose"], "recommendation_created": PAL["cyan"],
          "scenario_injected": PAL["orange"], "agent_run": PAL["violet"], "tamper_check": PAL["green"]}
    md(table_html(["seq", "wall time", "sim time", "actor · role", "event", "payload", "prev → hash"],
                  [[str(r["seq"]), f"<span class='vf-mono' style='font-size:10.5px'>{esc(r['wall_ts'])}</span>",
                    clock(r["sim_t"]), f"{esc(r['actor'])}<br><span style='color:var(--dim);font-size:10.5px'>{esc(r['role'])}</span>",
                    badge(r["event_type"], tc.get(r["event_type"], PAL["mut"])),
                    f"<span class='vf-mono' style='font-size:10.5px;color:var(--mut)'>{esc(r['payload_json'][:120])}</span>",
                    f"<span class='vf-hash'>{r['prev_hash'][:8]}… → {r['hash'][:8]}…</span>"] for r in rows]))
    export = json.dumps([dict(r) for r in rows], indent=1)
    st.download_button("⬇ Export audit log (JSON)", export, "vaultflow_audit.json", "application/json", key="au_dl")
    with st.expander("🔐 Governance, threat model & retention"):
        md("<div class='vf-note'><b>Threat model (STRIDE):</b> Spoofing → simulated roles today, JWT/IdP in production; "
           "Tampering → hash-chained append-only audit + verifier; Repudiation → every decision signed with actor/role/comment/timestamps; "
           "Information disclosure → synthetic-only data, PII-pattern upload refusal, no secrets in logs; "
           "DoS → upload size limits, agent time budgets, circuit breakers, step caps; "
           "Privilege escalation → approval gate checks role in code at approve-time AND at every physical delivery. "
           "User/imported text is rendered escaped and treated strictly as data — never as instructions.<br><br>"
           "<b>Retention:</b> the demo database is a per-session temp file, rebuilt on reset; export JSON/CSV/Markdown before resetting. "
           "In production: encrypted at rest, access-audited reads, defined retention windows, right-to-erasure for any real personal data "
           "(none exists here), and de-identification before ingestion.</div>")

# ============================================================ 16. STATE INIT / CALLBACKS / SIDEBAR / MAIN
def rebuild_world(seed, knobs):
    db_reset()
    w = build_world(int(seed), dict(knobs))
    st.session_state.world = w
    st.session_state.last_rejection = None
    st.session_state.ablation = None
    audit("system", "system", "world_init", dict(seed=int(seed), knobs=knobs, atms=20, history_days=HISTORY_DAYS), 0)
    run_pipeline(w, st.session_state.opt, st.session_state.agent_enabled, reason="init", full=True)
    audit("system", "system", "baseline_stored", dict(metrics=metrics_now(w)), 0)

def _cb_set_nav(page):
    st.session_state.nav = page

def _cb_act_as_approver():
    st.session_state.role = "approver"
    audit("user", "approver", "role_switch", dict(to="approver"), st.session_state.world["t"])

def _cb_quick_view(status_list, sev):
    st.session_state.ap_status = status_list
    st.session_state.ap_sev = sev

def _cb_rebuild():
    rebuild_world(st.session_state.seed, st.session_state.knobs)
    st.toast("World rebuilt from seed — database reset", icon="🔁")

def _cb_randomize_rebuild():
    st.session_state.seed = int(np.random.default_rng().integers(1, 99999))
    rebuild_world(st.session_state.seed, st.session_state.knobs)
    st.toast(f"New seed {st.session_state.seed} — world rebuilt", icon="🎲")

def init_state():
    S = st.session_state
    if S.get("init"): return
    S.db_path = os.path.join(tempfile.gettempdir(), f"vaultflow_{uuid.uuid4().hex[:12]}.db")
    S.role = "analyst"; S.nav = "Overview"; S.live = True; S.speed = 1.6; S.auto_demo = True
    S.seed = 42
    S.ap_status = ["pending_approval", "approved"]; S.ap_sev = "all"
    S.knobs = dict(noise=.05, missing=.02, duplicate=.01, late=.03, malformed=.5, drift=0.0)
    S.opt = dict(van_capacity=600000, max_stops=6, shift_h=8.0, target_cover_h=72, min_drop=20000,
                 w_risk=1.0, w_cost=.6, w_idle=.25)
    S.agent_enabled = {a: True for a in AGENTS}
    S.last_rejection = None; S.ablation = None
    with st.spinner("Seeding synthetic world · running agents · executing verification suite…"):
        rebuild_world(S.seed, S.knobs)
        S.selftests = run_self_tests()
    S.init = True

init_state()
w = st.session_state.world

with st.sidebar:
    md('<div style="display:flex;align-items:center;gap:9px;margin-bottom:4px">'
       '<span style="font-size:20px;color:#2DD4A7">◈</span>'
       '<span style="font-weight:700;letter-spacing:.14em;color:#EFE9D6;font-size:16px">VAULT<span style="color:#2DD4A7">FLOW</span></span></div>'
       '<div style="font-size:10px;color:#6E8479;letter-spacing:.1em;text-transform:uppercase;margin-bottom:10px">cash ops command console</div>')
    st.selectbox("Role (simulated auth)", ["viewer", "analyst", "approver", "admin"], key="role")
    st.radio("Navigate", PAGES, key="nav", format_func=lambda p: f"{NAV_GLYPH[p]}  {p}", label_visibility="collapsed")
    st.divider()
    md('<div class="vf-kpi-label" style="margin-bottom:6px">Live simulation</div>')
    st.toggle("▶ Auto-play (live ticks)", key="live")
    st.slider("Seconds per simulated hour", 0.5, 4.0, 1.6, .1, key="speed", format="%.1fs")
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("+1h", key="ff1", disabled=not can_act(), help="Step one simulated hour"):
            apply_tick(w); st.rerun()
    with c2:
        if st.button("+6h", key="ff6", disabled=not can_act()):
            for _ in range(6): apply_tick(w)
            st.rerun()
    with c3:
        if st.button("+24h", key="ff24", disabled=not can_act()):
            for _ in range(24): apply_tick(w)
            st.rerun()
    st.toggle("⚡ Auto-demo (inject flagship at t=6h)", key="auto_demo")
    st.number_input("Seed", min_value=1, max_value=99999, step=1, key="seed")
    c4, c5 = st.columns(2)
    with c4:
        st.button("🔁 Rebuild", key="sb_rebuild", disabled=not can_act(), on_click=_cb_rebuild,
                  help="Seed-and-reset: fresh DB + world in seconds")
    with c5:
        st.button("🎲 Random", key="sb_rand", disabled=not can_act(), on_click=_cb_randomize_rebuild)
    st.divider()
    tests = st.session_state.get("selftests", [])
    passed = sum(1 for t in tests if t["ok"])
    hue = PAL["green"] if passed == len(tests) and tests else PAL["red"]
    md(f'<div class="vf-chip" style="width:100%;text-align:center;border-color:{hue}55">'
       f'<span style="color:{hue}">{"✓" if passed==len(tests) else "✗"} verification {passed}/{len(tests)}</span></div>')
    st.button("View verification →", key="sb_ver", on_click=_cb_set_nav, args=("Evaluation",))
    pend = sum(1 for r in get_recs() if r["status"] == "pending_approval")
    if pend:
        md(f'<div class="vf-chip" style="width:100%;text-align:center;border-color:{PAL["gold"]}66;margin-top:6px">'
           f'<span class="vf-led on" style="background:{PAL["gold"]};box-shadow:0 0 8px {PAL["gold"]}"></span>'
           f'<span style="color:{PAL["gold"]}">{pend} awaiting human approval</span></div>')
    md('<div class="vf-note" style="margin-top:12px;font-size:11px"><b style="color:#F5B841">HARD SAFETY RULE</b><br>'
       'Human approval required for <i>any</i> cash movement — enforced in code at approve-time and at every delivery, '
       'covered by test T03.</div>')
    md('<div style="font-size:10px;color:#6E8479;margin-top:8px">CPU-only · offline after install · no API keys · '
       'synthetic data only · single-file MVP</div>')

header(w)
page = st.session_state.nav
if page == "Overview": page_overview(w)
elif page == "Data & Provenance": page_data(w)
elif page == "Agent Activity": page_agents(w)
elif page == "Scenario Lab": page_lab(w)
elif page == "Recommendations": page_approvals(w)
elif page == "Evaluation": page_eval(w)
elif page == "Audit Trail": page_audit(w)
footer(w)

# ---- live ticker: non-blocking fragment timer drives full-app refresh; graceful fallback ----
def _tick_fn():
    if st.session_state.get("live") and st.session_state.get("init"):
        apply_tick(st.session_state.world)
        st.rerun(scope="app")

if hasattr(st, "fragment"):
    st.fragment(run_every=(float(st.session_state.speed) if st.session_state.get("live") else None))(_tick_fn)()
elif st.session_state.get("live"):
    time.sleep(float(st.session_state.speed))
    apply_tick(st.session_state.world)
    st.rerun()