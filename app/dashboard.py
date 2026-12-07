"""Advanced Streamlit dashboard for UrbanPulse AI."""
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import pydeck as pdk
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
CLEAN_PATH = ROOT / "data" / "processed" / "traffic_cleaned.csv"
RAW_PATH = ROOT / "data" / "raw" / "traffic_data.csv"
MODEL_PATH = ROOT / "models" / "traffic_model.joblib"
METRICS_PATH = ROOT / "models" / "traffic_model_metrics.json"
COMPARISON_PATH = ROOT / "models" / "model_comparison.csv"
REPORT_PATH = ROOT / "reports" / "traffic_report.pdf"

st.set_page_config(page_title="UrbanPulse AI | Smart City Intelligence", page_icon="🏙️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --ink:#e8f1f8; --muted:#9bb0c3; --teal:#36B58A; --blue:#5477b8; }
.stApp { background:radial-gradient(ellipse at 12% 0%,rgba(28,104,128,.25),transparent 35%),radial-gradient(ellipse at 90% 10%,rgba(46,87,155,.22),transparent 30%),#071522; color:var(--ink);font-family:'Times New Roman',Times,serif; }
[data-testid="stHeader"] {background:rgba(7,21,34,.75);}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#0d2435,#0a1a29);border-right:1px solid rgba(125,177,205,.15);}
[data-testid="stSidebar"] * {color:#dceaf4;}
.block-container {padding-top:2rem;padding-bottom:3rem;max-width:1500px;}
h1,h2,h3 {font-family:'Manrope',sans-serif;color:#f2f8fc;}
p,label,.stCaption {color:#b5c7d6;}
.hero {padding:1.7rem 1.9rem;border:1px solid rgba(91,190,204,.25);border-radius:22px;margin-bottom:1.2rem;background:linear-gradient(115deg,rgba(17,63,78,.92),rgba(17,40,66,.9));}
.eyebrow {color:#5ce0cf;text-transform:uppercase;font-size:.72rem;font-weight:800;letter-spacing:2px;}
.hero-title {font-family:'Manrope',sans-serif;color:#f5fbff;font-size:2.25rem;font-weight:700;margin:.3rem 0;}
.hero-copy {color:#b9d0df;font-size:1rem;max-width:850px;}
.kpi {background:linear-gradient(145deg,rgba(19,47,66,.98),rgba(12,32,49,.98));border:1px solid rgba(112,171,195,.2);border-radius:17px;padding:1rem 1.15rem;min-height:115px;}
.kpi-label {color:#9fb9ca;font-size:.8rem;font-weight:600;}
.kpi-value {color:#f2fbff;font-family:'Manrope',sans-serif;font-size:1.7rem;font-weight:700;margin-top:.45rem;}
.section-head {margin:1.8rem 0 .8rem;padding-bottom:.5rem;border-bottom:1px solid rgba(123,177,199,.18);}
.panel {background:rgba(14,35,52,.72);border:1px solid rgba(112,171,195,.18);border-radius:17px;padding:1rem 1.1rem;}
div[data-testid="stMetric"] {background:rgba(14,35,52,.75);border:1px solid rgba(112,171,195,.18);padding:14px 16px;border-radius:15px;}
.stButton>button,.stDownloadButton>button,.stFormSubmitButton>button {background:linear-gradient(100deg,#19a99d,#277dc5);color:white;border:0;border-radius:10px;font-weight:700;}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="admin-topline"><span>SMART CITY INTELLIGENCE / TRAFFIC MODULE</span><span class="admin-status">Analytics workspace</span></div>
<div class="hero">
 <div class="eyebrow">UrbanPulse AI · Traffic Intelligence</div>
 <div class="hero-title">See the city. Understand the flow.</div>
 <div class="hero-copy">Explore historical traffic, discover peak periods, compare weather patterns and estimate traffic volume with a fast Decision Tree model.</div>
</div>
""", unsafe_allow_html=True)
st.info("Historical-data prototype: observations are from I-94 in Minnesota (2012–2018), not live traffic or current Ludhiana measurements.")


st.markdown("""
<style>
/* London-inspired city operations dashboard refresh */
:root {
  --city-ink:#172b4d; --city-muted:#64748b; --city-blue:#2457d6;
  --city-cyan:#0ea5b7; --city-green:#0f9f83; --city-line:#e3eaf3;
}
.stApp {
  background:linear-gradient(180deg,#f4f7fb 0%,#eef3f9 100%);
  color:var(--city-ink); font-family:'Times New Roman',Times,serif;
}
[data-testid="stHeader"] {background:rgba(244,247,251,.92);}
.block-container {max-width:1540px;padding-top:1.15rem;padding-bottom:3rem;}
h1,h2,h3,h4 {color:#172b4d!important;font-family:'Manrope',sans-serif;}
p,label,.stCaption,[data-testid="stMarkdownContainer"] {color:#52647d;}
[data-testid="stSidebar"] {
  background:linear-gradient(180deg,#102746 0%,#173b63 100%);
  border-right:1px solid rgba(255,255,255,.08);
}
[data-testid="stSidebar"] * {color:#eaf2ff;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color:#c5d5eb;}
.admin-brand {border-bottom:1px solid rgba(255,255,255,.16);}
.admin-brand-icon {box-shadow:0 8px 22px rgba(14,165,183,.24);}
.admin-nav a {color:#d7e5f6!important;border-radius:10px;padding:10px 13px;}
.admin-nav a:hover {background:rgba(72,149,239,.18);color:#fff!important;border-left-color:#43d3d2;}
.admin-nav-title {color:#8faaca;}
.admin-topline {color:#64748b;border-bottom:1px solid #dce5f0;}
.admin-status {background:#e8f8f2;border:1px solid #b9ead7;color:#087e64;}
.admin-status:before {background:#12a77f;}
.hero {
  position:relative;overflow:hidden;padding:2rem 2.2rem;border:0;border-radius:22px;
  margin-bottom:1.1rem;background:linear-gradient(115deg,#153b68 0%,#205da0 58%,#087f91 100%);
  box-shadow:0 16px 38px rgba(25,65,112,.18);
}
.hero:after {
  content:'LONDON  ·  CITY INTELLIGENCE';position:absolute;right:2rem;bottom:1.1rem;
  color:rgba(255,255,255,.14);font:700 1rem 'Manrope',sans-serif;letter-spacing:2px;
}
.eyebrow {color:#75e2df;letter-spacing:2.1px;}
.hero-title {font-size:clamp(1.8rem,3vw,2.55rem);letter-spacing:-.8px;}
.hero-copy {color:#d8e9f8;max-width:760px;line-height:1.65;}
.kpi {
  background:#fff;border:1px solid #e1e9f2;border-radius:16px;padding:1.1rem 1.2rem;
  min-height:116px;box-shadow:0 7px 22px rgba(28,55,90,.055);
  transition:transform .18s ease,box-shadow .18s ease;
}
.kpi:hover {transform:translateY(-3px);box-shadow:0 13px 28px rgba(28,55,90,.11);border-color:#b8d4f3;}
.kpi-label {color:#65758b;font-size:.78rem;font-weight:700;letter-spacing:.15px;}
.kpi-value {color:#173b68;font-size:1.75rem;font-weight:700;}
.section-head {border-bottom:1px solid #dce5f0;padding-bottom:.7rem;margin-top:2rem;}
.section-head h2 {color:#1b3557!important;font-size:1.38rem;}
.panel,div[data-testid="stMetric"] {
  background:#fff;border:1px solid #e1e9f2;border-radius:16px;
  box-shadow:0 7px 22px rgba(28,55,90,.05);
}
div[data-testid="stMetric"] {padding:15px 17px;}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"] {
  border:1px solid #dce5f0;border-radius:15px;overflow:hidden;
  box-shadow:0 6px 18px rgba(28,55,90,.045);background:#fff;
}
.stTabs [data-baseweb="tab-list"] {gap:7px;}
.stTabs [data-baseweb="tab"] {background:#e7eef7;border-radius:9px 9px 0 0;color:#244568;}
.stButton>button,.stDownloadButton>button,.stFormSubmitButton>button {
  background:linear-gradient(100deg,#2457d6,#0e9daf);color:white;border:0;
  border-radius:10px;font-weight:700;box-shadow:0 5px 13px rgba(36,87,214,.17);
}
.stButton>button:hover,.stDownloadButton>button:hover {border:0;color:white;filter:brightness(1.06);}
[data-testid="stAlert"] {border-radius:12px;}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)


st.markdown("""<style>
# MainMenu {visibility:hidden;}
[data-testid="stSidebar"] {min-width: 285px;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.65rem;}
.admin-brand {display:flex;align-items:center;gap:12px;padding:14px 12px;margin:0 0 18px;border-bottom:1px solid rgba(148,163,184,.2);}
.admin-brand-icon {width:42px;height:42px;display:grid;place-items:center;border-radius:12px;background:linear-gradient(135deg,#0ea5a4,#2563eb);font-size:23px;}
.admin-brand-name {font-family:'Manrope',sans-serif;font-size:1.05rem;font-weight:800;color:#f8fafc;line-height:1.2;}
.admin-brand-sub {font-size:.68rem;letter-spacing:1.4px;color:#94a3b8;text-transform:uppercase;margin-top:4px;}
.admin-nav-title {font-size:.68rem;font-weight:800;letter-spacing:1.5px;color:#71869a;padding:10px 12px 4px;}
.admin-nav a {display:block;text-decoration:none!important;color:#cbd5e1!important;padding:9px 12px;margin:3px 0;border-radius:8px;font-size:.88rem;border-left:3px solid transparent;}
.admin-nav a:hover {background:rgba(45,212,191,.12);color:#5eead4!important;border-left-color:#2dd4bf;}
.admin-topline {display:flex;justify-content:space-between;align-items:center;padding:8px 2px 16px;margin-bottom:12px;border-bottom:1px solid rgba(148,163,184,.16);color:#94a3b8;font-size:.78rem;}
.admin-status {display:inline-flex;align-items:center;gap:7px;background:rgba(16,185,129,.12);border:1px solid rgba(16,185,129,.28);color:#6ee7b7;padding:5px 10px;border-radius:20px;font-weight:700;}
.admin-status:before {content:'';width:7px;height:7px;border-radius:50%;background:#34d399;}
.kpi {box-shadow:0 10px 28px rgba(0,0,0,.16);transition:transform .18s ease,border-color .18s ease;}
.kpi:hover {transform:translateY(-3px);border-color:rgba(45,212,191,.55);}
.section-head h2 {font-size:1.35rem;margin:.25rem 0 0;}
[data-testid="stDataFrame"],[data-testid="stPlotlyChart"] {border:1px solid rgba(112,171,195,.16);border-radius:14px;overflow:hidden;}
.stTabs [data-baseweb="tab-list"] {gap:8px;}
.stTabs [data-baseweb="tab"] {background:rgba(14,35,52,.8);border-radius:9px 9px 0 0;padding:9px 15px;}
</style>""", unsafe_allow_html=True)


st.markdown("""<style>
/* Final visual system: restrained editorial typography, less template-like UI */
/* Final visual system: restrained editorial typography, less template-like UI */
:root {
  --paper:#f5f4f0; --surface:#ffffff; --ink:#202d3a; --muted:#6e7882;
  --line:#e4e5e1; --navy:#172f46; --teal:#36B58A; --coral:#d47b63;
}
html, body, [class*="css"] { font-family:'Inter',sans-serif; }
.stApp { background:var(--paper)!important; color:var(--ink)!important; }
[data-testid="stHeader"] { background:rgba(245,244,240,.96)!important; }
.block-container { max-width:1480px; padding-top:1.35rem!important; }
h1,h2,h3,h4,.hero-title,.admin-brand-name,.kpi-value {
  font-family:'Times New Roman',Times,serif!important; letter-spacing:0;
}
h1,h2,h3,h4 { color:var(--ink)!important; }
p,label,.stCaption,[data-testid="stMarkdownContainer"] { color:var(--muted); }
[data-testid="stSidebar"] {
  background:#172f46!important; border-right:1px solid #294257!important;
}
[data-testid="stSidebar"] * { font-family:'Inter',sans-serif; }
[data-testid="stSidebar"] .admin-brand { padding:16px 10px 19px; }
.admin-brand-icon { border-radius:10px!important; background:#236b70!important; box-shadow:none!important; }
.admin-brand-name { font-size:1rem!important; letter-spacing:-.02em!important; }
.admin-brand-sub,.admin-nav-title { letter-spacing:1.25px!important; }
.admin-nav a { border-radius:6px!important; padding:9px 11px!important; font-size:.82rem!important; }
.admin-nav a:hover { background:rgba(255,255,255,.08)!important; border-left-color:#e1a18a!important; }
.admin-topline { color:#818b91!important; font-size:.7rem!important; letter-spacing:1.15px; text-transform:uppercase; }
.admin-status { border-radius:4px!important; background:#e7f1ec!important; color:#356c5a!important; border:1px solid #d2e3d9!important; }
.hero {
  border-radius:8px!important; padding:2.15rem 2.25rem!important;
  background:#1b3a53!important; box-shadow:none!important; margin-bottom:1.25rem!important;
}
.hero:after { color:rgba(255,255,255,.12)!important; font-size:.78rem!important; letter-spacing:2.5px!important; }
.eyebrow { color:#9bc8bc!important; font-size:.65rem!important; letter-spacing:1.8px!important; }
.hero-title { color:#fff!important; font-size:clamp(1.9rem,3vw,2.55rem)!important; font-weight:700!important; line-height:1.15!important; }
.hero-copy { color:#d2dedf!important; font-size:.94rem!important; line-height:1.75!important; }
.section-head { border-bottom:1px solid #d9dcd7!important; margin:2.1rem 0 .9rem!important; padding-bottom:.65rem!important; }
.section-head h2 { font-size:1.28rem!important; font-weight:700!important; letter-spacing:-.04em!important; }
.kpi {
  background:var(--surface)!important; border:1px solid var(--line)!important;
  border-radius:9px!important; box-shadow:none!important; min-height:108px!important;
  padding:1.05rem 1.1rem!important; transition:border-color .15s ease!important;
}
.kpi:hover { transform:none!important; border-color:#9bbdb4!important; box-shadow:none!important; }
.kpi-label { color:#727d84!important; font-size:.72rem!important; font-weight:600!important; }
.kpi-value { color:#203c53!important; font-size:1.65rem!important; font-weight:700!important; }
.panel,div[data-testid="stMetric"],[data-testid="stPlotlyChart"],[data-testid="stDataFrame"] {
  background:#fff!important; border:1px solid var(--line)!important;
  border-radius:9px!important; box-shadow:none!important;
}
div[data-testid="stMetric"] { padding:14px 16px!important; }
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"] { overflow:hidden!important; }
.stTabs [data-baseweb="tab"] { background:#ecece7!important; color:#44535e!important; border-radius:5px 5px 0 0!important; }
.stTabs [aria-selected="true"] { background:#fff!important; color:#1c756e!important; }
.stButton>button,.stDownloadButton>button,.stFormSubmitButton>button {
  background:#1d716d!important; border:1px solid #1d716d!important;
  border-radius:6px!important; box-shadow:none!important; font-weight:600!important;
}
.stButton>button:hover,.stDownloadButton>button:hover { background:#165c59!important; border-color:#165c59!important; }
[data-baseweb="select"]>div,[data-baseweb="input"]>div { border-radius:6px!important; }
[data-testid="stAlert"] { border-radius:7px!important; }
footer { visibility:hidden; }

/* Use a traditional editorial typeface consistently across the interface. */
*, *::before, *::after { font-family: 'Times New Roman', Times, serif !important; }
.hero:after { content: none !important; }
</style>""", unsafe_allow_html=True)


st.markdown("""
<style>
/* UrbanPulse Primary Teal theme */
:root {
  --up-teal: #36B58A;
  --up-teal-dark: #247A5C;
  --up-ink: #203449;
  --up-muted: #687987;
  --up-paper: #F4F7F8;
  --up-line: #DFE8E9;
}
.stApp { background:var(--up-paper)!important; color:var(--up-ink)!important; }
[data-testid="stHeader"] { background:rgba(244,247,248,.96)!important; }
.block-container { max-width:1500px; padding-top:1.25rem!important; }
h1,h2,h3,h4 { color:var(--up-ink)!important; }
p,label,.stCaption,[data-testid="stMarkdownContainer"] { color:var(--up-muted); }
[data-testid="stSidebar"] {
  background:linear-gradient(180deg,#17364A 0%,#102B3B 100%)!important;
  border-right:1px solid rgba(18,168,157,.22)!important;
}
[data-testid="stSidebar"] * { color:#EAF4F4; }
[data-testid="stSidebar"] .admin-nav a:hover {
  background:rgba(18,168,157,.16)!important;
  border-left-color:var(--up-teal)!important;
  color:#FFFFFF!important;
}
.admin-brand-icon {
  background:var(--up-teal)!important;
  box-shadow:0 7px 18px rgba(18,168,157,.24)!important;
}
.admin-status {
  background:#E5F6F3!important;
  border:1px solid #BCE7E1!important;
  color:#087D74!important;
}
.admin-status:before { background:var(--up-teal)!important; }
.hero {
  position:relative;
  background:linear-gradient(112deg,#173B52 0%,#20566A 72%,#147F7A 100%)!important;
  border:1px solid rgba(18,168,157,.28)!important;
  border-radius:13px!important;
  box-shadow:0 12px 28px rgba(27,67,79,.10)!important;
}
.hero:before {
  content:"";
  position:absolute;
  left:0; top:18px; bottom:18px;
  width:4px; border-radius:0 5px 5px 0;
  background:var(--up-teal);
}
.eyebrow { color:#75DED3!important; }
.hero-copy { color:#D8E8E9!important; }
.kpi {
  background:#FFFFFF!important;
  border:1px solid var(--up-line)!important;
  border-top:3px solid var(--up-teal)!important;
  border-radius:11px!important;
  box-shadow:0 5px 18px rgba(31,67,76,.045)!important;
}
.kpi-label { color:#6C7D86!important; }
.kpi-value { color:#173D4A!important; }
.section-head { border-bottom:1px solid var(--up-line)!important; }
.section-head .eyebrow { color:var(--up-teal-dark)!important; }
.panel, div[data-testid="stMetric"], [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
  background:#FFFFFF!important;
  border:1px solid var(--up-line)!important;
  border-radius:11px!important;
  box-shadow:0 5px 18px rgba(31,67,76,.04)!important;
}
.stButton>button,.stDownloadButton>button,.stFormSubmitButton>button {
  background:var(--up-teal)!important;
  border:1px solid var(--up-teal)!important;
  color:#FFFFFF!important;
  border-radius:7px!important;
  box-shadow:0 4px 11px rgba(18,168,157,.16)!important;
  font-weight:700!important;
}
.stButton>button:hover,.stDownloadButton>button:hover,.stFormSubmitButton>button:hover {
  background:var(--up-teal-dark)!important;
  border-color:var(--up-teal-dark)!important;
  color:#FFFFFF!important;
}
.stTabs [data-baseweb="tab"] { background:#E8F0F0!important; color:#405B61!important; }
.stTabs [aria-selected="true"] { background:#FFFFFF!important; color:var(--up-teal-dark)!important; border-bottom-color:var(--up-teal)!important; }
[data-baseweb="select"]>div,[data-baseweb="input"]>div { border-radius:7px!important; }
[data-testid="stAlert"] { border-radius:8px!important; }
</style>
""", unsafe_allow_html=True)


st.markdown(r"""
<style>
/* UrbanPulse Mint Green visual theme */
:root {
  --mint-primary:#36B58A; --mint-dark:#174B3C; --mint-deep:#123D32;
  --mint-soft:#EAF7F1; --mint-paper:#F4FAF7; --mint-line:#DCEDE4;
  --mint-text:#203B32; --mint-muted:#648276;
}
.stApp { background:var(--mint-paper)!important; color:var(--mint-text)!important; }
[data-testid="stHeader"] { background:rgba(244,250,247,.96)!important; }
h1,h2,h3,h4 { color:var(--mint-text)!important; }
p,label,.stCaption,[data-testid="stMarkdownContainer"] { color:var(--mint-muted); }
[data-testid="stSidebar"] {
  background:linear-gradient(180deg,#174B3C 0%,#123D32 100%)!important;
  border-right:1px solid rgba(54,181,138,.24)!important;
}
[data-testid="stSidebar"] * { color:#EAF7F1!important; }
[data-testid="stSidebar"] .admin-nav a:hover {
  background:rgba(54,181,138,.18)!important;border-left-color:#72D5AD!important;color:#fff!important;
}
.admin-brand-icon { background:#36B58A!important;box-shadow:0 6px 16px rgba(54,181,138,.2)!important; }
.admin-status { background:#EAF7F1!important;border:1px solid #C7E8D7!important;color:#176B4C!important; }
.admin-status:before { background:#36B58A!important; }
.hero {
  background:linear-gradient(112deg,#174B3C 0%,#236B52 68%,#36A77C 100%)!important;
  border:1px solid #A8DCC2!important;border-radius:13px!important;
  box-shadow:0 10px 26px rgba(23,75,60,.09)!important;
}
.hero:before { background:#8BE0B7!important; }
.eyebrow { color:#B5F0D0!important; }
.hero-copy { color:#E2F4E9!important; }
.kpi { background:#fff!important;border:1px solid var(--mint-line)!important;border-top:3px solid var(--mint-primary)!important;border-radius:11px!important;box-shadow:0 5px 18px rgba(31,67,49,.045)!important; }
.kpi-label { color:#648276!important; }
.kpi-value { color:#174B3C!important; }
.section-head { border-bottom:1px solid var(--mint-line)!important; }
.section-head .eyebrow { color:#247A5C!important; }
.panel,div[data-testid="stMetric"],[data-testid="stPlotlyChart"],[data-testid="stDataFrame"] {
  background:#fff!important;border:1px solid var(--mint-line)!important;border-radius:11px!important;
  box-shadow:0 5px 18px rgba(31,67,49,.04)!important;
}
.stButton>button,.stDownloadButton>button,.stFormSubmitButton>button {
  background:#36B58A!important;border:1px solid #36B58A!important;color:#fff!important;
  border-radius:7px!important;box-shadow:0 4px 11px rgba(54,181,138,.15)!important;
}
.stButton>button:hover,.stDownloadButton>button:hover,.stFormSubmitButton>button:hover {
  background:#247A5C!important;border-color:#247A5C!important;color:#fff!important;
}
.stTabs [data-baseweb="tab"] { background:#EAF7F1!important;color:#426B59!important; }
.stTabs [aria-selected="true"] { background:#fff!important;color:#174B3C!important;border-bottom-color:#36B58A!important; }
[data-baseweb="select"]>div,[data-baseweb="input"]>div { border-radius:7px!important; }
[data-testid="stAlert"] { border-radius:8px!important; }
</style>
""", unsafe_allow_html=True)



DATA_PATH = CLEAN_PATH if CLEAN_PATH.exists() else RAW_PATH
if not DATA_PATH.exists():
    st.warning("Traffic dataset is missing. Run the download command below.")
    st.code("python -m src.download_traffic", language="cmd")
    st.stop()

@st.cache_data
def load_data(path, modified):
    data = pd.read_csv(path)
    data["date_time"] = pd.to_datetime(data["date_time"], errors="coerce")
    data["traffic_volume"] = pd.to_numeric(data["traffic_volume"], errors="coerce")
    data = data.dropna(subset=["date_time", "traffic_volume"]).copy()
    data["hour"] = data["date_time"].dt.hour
    data["date"] = data["date_time"].dt.date
    data["day_name"] = data["date_time"].dt.day_name()
    data["day_of_week"] = data["date_time"].dt.dayofweek
    data["month_name"] = data["date_time"].dt.month_name()
    data["is_weekend"] = data["day_of_week"] >= 5
    data["temp_c"] = pd.to_numeric(data.get("temp"), errors="coerce") - 273.15
    return data

df = load_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)
if df.empty:
    st.error("No usable records found in the traffic dataset.")
    st.stop()

day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
with st.sidebar:
    st.markdown("""
    <div class="admin-brand">
      <div class="admin-brand-icon">🏙️</div>
      <div><div class="admin-brand-name">UrbanPulse AI</div><div class="admin-brand-sub">Smart City Control</div></div>
    </div>
    <div class="admin-nav-title">MAIN NAVIGATION</div>
    <nav class="admin-nav">
      <a href="#overview">▦ &nbsp; Dashboard Overview</a>
      <a href="#patterns">◷ &nbsp; Traffic Analytics</a>
      <a href="#heatmap">▥ &nbsp; Peak Hours Heatmap</a>
      <a href="#comparisons">☁ &nbsp; Weather Impact</a>
      <a href="#timeline">⌁ &nbsp; Traffic Timeline</a>
      <a href="#explore">☷ &nbsp; Peak Observations</a>
      <a href="#machine-learning">✧ &nbsp; ML Predictions</a>
      <a href="#reports">⇩ &nbsp; Reports & Export</a>
    </nav>
    <div class="admin-nav-title">DATA FILTERS</div>
    """, unsafe_allow_html=True)
    st.caption("Refine the historical traffic view")
    date_range = st.date_input("Observation period", value=(df["date"].min(), df["date"].max()), min_value=df["date"].min(), max_value=df["date"].max())
    weather_options = sorted(df["weather_main"].dropna().astype(str).unique()) if "weather_main" in df else []
    chosen_weather = st.multiselect("Weather conditions", weather_options, default=weather_options)
    day_options = day_order
    chosen_days = st.multiselect("Days of week", day_options, default=day_options)
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        filtered = df[df["date"].between(date_range[0], date_range[1])].copy()
    else:
        filtered = df.copy()
    if chosen_weather and "weather_main" in filtered:
        filtered = filtered[filtered["weather_main"].astype(str).isin(chosen_weather)]
    if chosen_days:
        filtered = filtered[filtered["day_name"].isin(chosen_days)]
    st.divider()
    st.caption("DATA SOURCE")
    st.markdown("**UCI Metro Interstate Traffic Volume**")
    st.caption("Historical observations · 2012–2018")

if filtered.empty:
    st.warning("No records match these filters. Change the date, weather or day selections.")
    st.stop()

def section(number, name):
    slug = {"01 / OVERVIEW":"overview","02 / PATTERNS":"patterns","03 / HEATMAP":"heatmap","04 / COMPARISONS":"comparisons","05 / TIMELINE":"timeline","06 / EXPLORE":"explore","07 / MACHINE LEARNING":"machine-learning","08 / REPORTS":"reports","09 / PROJECT SCOPE":"project-scope"}.get(number, "section")
    st.markdown(f'<div id="{slug}" class="section-head"><span class="eyebrow">{number}</span><h2>{name}</h2></div>', unsafe_allow_html=True)

section("01 / OVERVIEW", "Traffic at a glance")
avg = filtered["traffic_volume"].mean()
peak = filtered["traffic_volume"].max()
threshold = df["traffic_volume"].quantile(.90)
peak_row = filtered.loc[filtered["traffic_volume"].idxmax()]
busy_hour = int(filtered.groupby("hour")["traffic_volume"].mean().idxmax())
busy_day = filtered.groupby("day_name")["traffic_volume"].mean().idxmax()
cards = [
    ("🗂️", "Records in view", f"{len(filtered):,}"),
    ("↗️", "Average vehicles / hour", f"{avg:,.0f}"),
    ("🚦", "Peak hourly volume", f"{peak:,.0f}"),
    ("⏱️", "Busiest average hour", f"{busy_hour:02d}:00"),
    ("📅", "Busiest average day", str(busy_day)),
]
cols = st.columns(5)
for col, (emoji, label, value) in zip(cols, cards):
    with col:
        st.markdown(f'<div class="kpi"><div class="kpi-label">{emoji} {label}</div><div class="kpi-value">{value}</div></div>', unsafe_allow_html=True)
st.caption(f"High-volume observations (90th percentile or above): {(filtered['traffic_volume'] >= threshold).sum():,}. This is an analytical indicator, not a live congestion alert.")

section("02 / PATTERNS", "Discover traffic patterns")
c1, c2 = st.columns(2)
with c1:
    st.markdown("#### 🕒 Hourly traffic rhythm")
    hourly = filtered.groupby("hour", as_index=False)["traffic_volume"].mean()
    fig = px.line(hourly, x="hour", y="traffic_volume", markers=True, labels={"hour":"Hour of day","traffic_volume":"Average vehicles"})
    fig.update_traces(line_color="#36B58A")
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
with c2:
    st.markdown("#### 📊 Traffic volume distribution")
    hist = px.histogram(filtered, x="traffic_volume", nbins=20, labels={"traffic_volume":"Vehicles per hour"}, color_discrete_sequence=["#5477b8"])
    hist.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(hist, use_container_width=True)

section("03 / HEATMAP", "Find busy days and hours")
heat = filtered.pivot_table(index="day_name", columns="hour", values="traffic_volume", aggfunc="mean").reindex(day_order)
heat_fig = px.imshow(heat, aspect="auto", color_continuous_scale="Teal", labels={"x":"Hour of day","y":"Day of week","color":"Avg. vehicles"})
heat_fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
st.plotly_chart(heat_fig, use_container_width=True)
st.caption("Each cell shows the average hourly traffic for that weekday. Darker/lighter intensity follows the displayed colour scale.")

section("04 / COMPARISONS", "Weekday, weekend and weather impact")
c1, c2 = st.columns(2)
with c1:
    st.markdown("#### Weekday vs weekend")
    weekend = filtered.assign(day_type=filtered["is_weekend"].map({True:"Weekend",False:"Weekday"})).groupby("day_type",as_index=False)["traffic_volume"].mean()
    wfig = px.bar(weekend,x="day_type",y="traffic_volume",color="day_type",labels={"day_type":"Day type","traffic_volume":"Average vehicles"},color_discrete_sequence=["#36B58A","#5477b8"])
    wfig.update_layout(template="plotly_white",showlegend=False,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(wfig,use_container_width=True)
with c2:
    st.markdown("#### Average traffic by weather")
    if "weather_main" in filtered:
        weather = filtered.groupby("weather_main",as_index=False)["traffic_volume"].mean().sort_values("traffic_volume",ascending=False)
        wf = px.bar(weather,x="weather_main",y="traffic_volume",labels={"weather_main":"Weather","traffic_volume":"Average vehicles"},color_discrete_sequence=["#5477b8"])
        wf.update_layout(template="plotly_white",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(wf,use_container_width=True)
    else:
        st.info("Weather column is not available.")

if "rain_1h" in filtered:
    st.markdown("#### 🌧️ Rainfall and traffic")
    rain = filtered.copy()
    rain["rain_group"] = pd.cut(pd.to_numeric(rain["rain_1h"],errors="coerce").fillna(0), bins=[-0.001,0,1,5,1000], labels=["No rain","0–1 mm","1–5 mm","Above 5 mm"])
    rain_summary = rain.groupby("rain_group",observed=False)["traffic_volume"].mean().reset_index()
    rf = px.bar(rain_summary,x="rain_group",y="traffic_volume",labels={"rain_group":"Hourly rainfall","traffic_volume":"Average vehicles"},color_discrete_sequence=["#36B58A"])
    rf.update_layout(template="plotly_white",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(rf,use_container_width=True)

section("05 / TIMELINE", "Daily traffic trend")
daily = filtered.groupby("date",as_index=False)["traffic_volume"].mean()
df_daily = px.line(daily,x="date",y="traffic_volume",labels={"date":"Date","traffic_volume":"Average vehicles"})
df_daily.update_traces(line_color="#36B58A")
df_daily.update_layout(template="plotly_white",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
st.plotly_chart(df_daily,use_container_width=True)

section("06 / EXPLORE", "Peak traffic observations")
display_cols = [c for c in ["date_time","traffic_volume","weather_main","temp","rain_1h","snow_1h","clouds_all"] if c in filtered]
st.dataframe(filtered.nlargest(15,"traffic_volume")[display_cols],use_container_width=True,hide_index=True)
st.download_button("⬇️ Export filtered data (CSV)",data=filtered.to_csv(index=False).encode("utf-8"),file_name="urbanpulse_filtered_traffic.csv",mime="text/csv")

section("07 / MACHINE LEARNING", "Fast prediction model performance")
if METRICS_PATH.exists():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    a,b,c = st.columns(3)
    a.metric("MAE · lower is better",f"{metrics['mae']:,.1f}")
    b.metric("RMSE · lower is better",f"{metrics['rmse']:,.1f}")
    c.metric("R² score",f"{metrics['r2']:.3f}")
    st.caption(f"{metrics.get('model','Model')} · {metrics.get('train_rows',0):,} training rows · {metrics.get('test_rows',0):,} test rows")
else:
    st.info("Train the traffic model to display prediction metrics.")
    st.code("python -m src.train_traffic_model",language="cmd")
if COMPARISON_PATH.exists():
    st.markdown("#### Model comparison")
    comparison = pd.read_csv(COMPARISON_PATH)
    st.dataframe(comparison,use_container_width=True,hide_index=True)
    cmpfig = px.bar(comparison,x="model",y="rmse",color="model",labels={"model":"Algorithm","rmse":"RMSE (lower is better)"})
    cmpfig.update_layout(template="plotly_white",showlegend=False,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(cmpfig,use_container_width=True)
else:
    st.caption("Run python -m src.compare_models to compare Linear Regression and Decision Tree (Random Forest removed).")
if MODEL_PATH.exists():
    @st.cache_resource
    def load_model(path):
        return joblib.load(path)
    model = load_model(str(MODEL_PATH))
    st.markdown("#### Try a traffic-volume estimate")
    sample = filtered.iloc[0]
    sample_time = sample["date_time"]
    with st.form("prediction_form"):
        p1,p2,p3 = st.columns(3)
        with p1:
            hour = st.slider("Hour",0,23,int(sample_time.hour))
            day = st.selectbox("Day",list(range(7)),index=int(sample_time.dayofweek),format_func=lambda x:day_order[x])
            month = st.slider("Month",1,12,int(sample_time.month))
        with p2:
            temp = st.number_input("Temperature (Kelvin)",value=float(sample.get("temp",288.0)))
            rain_value = st.number_input("Rain (mm)",min_value=0.0,value=float(sample.get("rain_1h",0.0)))
            snow = st.number_input("Snow (mm)",min_value=0.0,value=float(sample.get("snow_1h",0.0)))
        with p3:
            clouds = st.slider("Cloud cover (%)",0,100,int(max(0,min(100,sample.get("clouds_all",0)))))
            weather_choice = st.selectbox("Weather",weather_options or ["Clear"])
            holidays = sorted(df.get("holiday",pd.Series(["Unknown"])).fillna("Unknown").astype(str).unique())
            holiday = st.selectbox("Holiday",holidays)
        weekend_flag = int(day >= 5)
        submitted = st.form_submit_button("✨ Predict traffic volume",use_container_width=True)
    if submitted:
        row = pd.DataFrame([{"hour":hour,"day_of_week":day,"month":month,"is_weekend":weekend_flag,"temp":temp,"rain_1h":rain_value,"snow_1h":snow,"clouds_all":clouds,"weather_main":weather_choice,"holiday":holiday}])
        estimate = max(0.0,float(model.predict(row)[0]))
        st.metric("Estimated vehicles in one hour",f"{estimate:,.0f}")
        st.caption("This is a model estimate based on historical data, not a live traffic count.")


section("07A / LUDHIANA", "Location-based traffic prediction")
st.markdown("Select a road in Ludhiana and request a forecast for a chosen time. This feature uses a separate Ludhiana API and will only return a prediction after a local model is trained.")
ROAD_OPTIONS = {
    "Ferozepur Road · South-west Ludhiana": "ferozepur_road",
    "GT Road · Central / east Ludhiana": "gt_road",
    "Pakhowal Road · South Ludhiana": "pakhowal_road",
    "Chandigarh Road · East Ludhiana": "chandigarh_road",
    "Jalandhar Bypass · North Ludhiana": "jalandhar_bypass",
    "Gill Road · South Ludhiana": "gill_road",
    "Dugri Road · South Ludhiana": "dugri_road",
}
with st.container(border=True):
    loc_col, time_col = st.columns(2)
    with loc_col:
        selected_road = st.selectbox("Select road / corridor", list(ROAD_OPTIONS.keys()), key="ludhiana_road")
        prediction_date = st.date_input("Prediction date", value=pd.Timestamp.now().date(), key="ludhiana_date")
    with time_col:
        prediction_clock = st.time_input("Prediction time", value=pd.Timestamp.now().time().replace(second=0, microsecond=0), key="ludhiana_time")
        local_temp = st.number_input("Expected temperature (°C)", min_value=-10.0, max_value=60.0, value=25.0, step=0.5, key="ludhiana_temp")
    weather_col, rain_col = st.columns(2)
    with weather_col:
        local_weather = st.selectbox("Weather condition", ["Clear", "Clouds", "Rain", "Drizzle", "Fog", "Haze", "Thunderstorm"], key="ludhiana_weather")
    with rain_col:
        local_rain = st.number_input("Expected rainfall (mm in 1 hour)", min_value=0.0, max_value=500.0, value=0.0, step=0.5, key="ludhiana_rain")
    api_url = st.text_input("FastAPI address", value="http://127.0.0.1:8000", help="Keep the FastAPI server running in a separate terminal.", key="ludhiana_api_url").rstrip("/")
    if st.button("Get location-based prediction", type="primary", use_container_width=True, key="ludhiana_predict"):
        request_body = {
            "location_id": ROAD_OPTIONS[selected_road],
            "prediction_time": f"{prediction_date.isoformat()}T{prediction_clock.isoformat()}",
            "temperature_c": local_temp,
            "rain_1h_mm": local_rain,
            "weather": local_weather,
        }
        try:
            response = requests.post(f"{api_url}/traffic/predict", json=request_body, timeout=12)
            if response.status_code == 200:
                result = response.json()
                st.success(f"Prediction for {result['location']['name']}")
                st.metric("Predicted vehicles per hour", f"{result['predicted_vehicles_per_hour']:,.0f}")
                st.caption(f"Forecast time: {result['prediction_time']}")
                st.info(result.get("congestion_note", "Congestion categories require local calibration."))
            elif response.status_code == 503:
                st.warning(response.json().get("detail", "The Ludhiana model is not ready yet."))
            else:
                st.error(response.json().get("detail", f"API returned HTTP {response.status_code}."))
        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to FastAPI. Start it in a second VS Code terminal with: py -m uvicorn api.main:app --reload")
        except requests.exceptions.RequestException as exc:
            st.error(f"API request failed: {exc}")

st.markdown("#### Ludhiana road map")
st.caption("Choose a road above to highlight its representative location on the map. Pins identify corridor reference points, not full road boundaries or live traffic conditions.")
ROAD_MAP_POINTS = [
    {"road": "Ferozepur Road", "id": "ferozepur_road", "position": [75.81661, 30.89669]},
    {"road": "GT Road", "id": "gt_road", "position": [75.85000, 30.91200]},
    {"road": "Pakhowal Road", "id": "pakhowal_road", "position": [75.821115, 30.882361]},
    {"road": "Chandigarh Road", "id": "chandigarh_road", "position": [75.91000, 30.91000]},
    {"road": "Jalandhar Bypass", "id": "jalandhar_bypass", "position": [76.041652, 30.855931]},
    {"road": "Gill Road", "id": "gill_road", "position": [75.860393, 30.897635]},
    {"road": "Dugri Road", "id": "dugri_road", "position": [75.849563, 30.887601]},
]
selected_id = ROAD_OPTIONS[selected_road]
map_points = [
    {**point, "color": [13, 148, 136, 220] if point["id"] == selected_id else [39, 91, 135, 190],
     "radius": 230 if point["id"] == selected_id else 150}
    for point in ROAD_MAP_POINTS
]
map_layers = [
    pdk.Layer(
        "ScatterplotLayer",
        data=map_points,
        get_position="position",
        get_fill_color="color",
        get_line_color=[255, 255, 255, 230],
        get_radius="radius",
        line_width_min_pixels=2,
        stroked=True,
        filled=True,
        pickable=True,
        auto_highlight=True,
    ),
    pdk.Layer(
        "TextLayer",
        data=map_points,
        get_position="position",
        get_text="road",
        get_size=13,
        get_color=[35, 49, 66, 255],
        get_pixel_offset=[0, -18],
        get_alignment_baseline="'bottom'",
        billboard=True,
        font_family="Arial",
        font_weight=600,
    ),
]
traffic_map = pdk.Deck(
    layers=map_layers,
    initial_view_state=pdk.ViewState(
        latitude=30.9000,
        longitude=75.8650,
        zoom=10.7,
        pitch=0,
        bearing=0,
    ),
    map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
    tooltip={"text": "{road}"},
)
st.pydeck_chart(traffic_map, use_container_width=True, height=440)

st.caption("Data integrity: the existing Minnesota traffic model is not used for Ludhiana. Road-specific predictions remain disabled until local traffic data is collected and a Ludhiana model is trained.")

section("08 / REPORTS", "Export your analysis")
if REPORT_PATH.exists():
    st.download_button("📄 Download generated PDF report",data=REPORT_PATH.read_bytes(),file_name="UrbanPulse_Traffic_Report.pdf",mime="application/pdf")
else:
    st.info("Generate a PDF report from the VS Code terminal using the command below.")
    st.code("python -m src.generate_report",language="cmd")

section("09 / PROJECT SCOPE", "About UrbanPulse AI")
st.markdown("""
<div class="panel">
<b>Current working module:</b> historical traffic analysis and prediction.<br><br>
<b>Future modules:</b> air quality, waste, water and energy require separate reliable datasets and should be analyzed independently when locations and dates differ.<br><br>
This is an educational analytics prototype, not a live city-monitoring service.
</div>
""",unsafe_allow_html=True)
st.markdown("<br><div style='text-align:center;color:#7893a8;font-size:.8rem'>URBANPULSE AI · SMART CITY ANALYTICS PROTOTYPE</div>",unsafe_allow_html=True)
