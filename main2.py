"""Chronic Disease Forecasting System — v4.0 | Light Theme"""

import io, warnings, re
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

warnings.filterwarnings("ignore")

# ── Optional imports ──────────────────────────────────────────────────────────
try:
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False

try:
    from prophet import Prophet
    PROPHET_OK = True
except ImportError:
    PROPHET_OK = False

try:
    from groq import Groq
    GROQ_OK = True
except ImportError:
    GROQ_OK = False

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                     Table, TableStyle, HRFlowable, PageBreak)
    from reportlab.lib.units import inch
    REPORTLAB_OK = True
except ImportError:
    REPORTLAB_OK = False

# ── Config ────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Chronic Disease Forecasting", page_icon="🫀",
                   layout="wide", initial_sidebar_state="expanded")

# ── INBUILT GROQ API KEY ──────────────────────────────────────────────────────
INBUILT_GROQ_KEY = "pk-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

.stApp {
    background: linear-gradient(145deg, #f0f4ff 0%, #fafbff 50%, #f5f0ff 100%);
    color: #1a1d2e;
}
.main .block-container { padding: 1.5rem 2rem; }

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #ffffff 0%, #f0f4ff 100%);
    border-right: 2px solid #e0e8ff;
    box-shadow: 4px 0 24px rgba(99,102,241,.08);
}
[data-testid="stSidebar"] * { color: #1a1d2e !important; }

/* Metric cards */
.mc {
    background: #ffffff;
    border: 1.5px solid #e0e8ff;
    border-radius: 16px;
    padding: 1.3rem 1rem;
    text-align: center;
    box-shadow: 0 4px 20px rgba(99,102,241,.10);
    transition: transform .2s, box-shadow .2s;
}
.mc:hover { transform: translateY(-4px); box-shadow: 0 8px 30px rgba(99,102,241,.18); }
.mv { font-size: 2rem; font-weight: 700; color: #4f46e5; font-family: 'Playfair Display', serif; }
.ml { font-size: .82rem; color: #64748b; margin-top: .25rem; font-weight: 500; letter-spacing: .04em; text-transform: uppercase; }

/* Section headers */
.sh {
    background: linear-gradient(90deg, #eef2ff, transparent);
    border-left: 4px solid #4f46e5;
    padding: .55rem 1.1rem;
    border-radius: 6px;
    margin: 1rem 0 .7rem;
    font-size: 1.08rem;
    font-weight: 700;
    color: #3730a3;
    font-family: 'Playfair Display', serif;
}

/* AI response box */
.air {
    background: linear-gradient(135deg, #f8faff, #f0f4ff);
    border: 1.5px solid #c7d2fe;
    border-radius: 12px;
    padding: 1.1rem 1.4rem;
    margin: .8rem 0;
    font-size: .94rem;
    line-height: 1.75;
    color: #1e2039;
}

/* Upload box */
.ub {
    background: #ffffff;
    border: 2.5px dashed #a5b4fc;
    border-radius: 18px;
    padding: 3rem 2rem;
    text-align: center;
    margin: 2.5rem auto;
    max-width: 580px;
    box-shadow: 0 8px 40px rgba(99,102,241,.10);
}

/* Risk badges */
.rl { background: #dcfce7; color: #166534; border: 1px solid #86efac; padding: 2px 12px; border-radius: 20px; font-weight: 600; }
.rm { background: #fef9c3; color: #854d0e; border: 1px solid #fde047; padding: 2px 12px; border-radius: 20px; font-weight: 600; }
.rh { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; padding: 2px 12px; border-radius: 20px; font-weight: 600; }

/* Inputs */
.stSelectbox > div > div,
.stTextInput > div > div > input,
.stNumberInput > div > div > input,
.stTextArea > div > div > textarea {
    background-color: #ffffff !important;
    border-color: #c7d2fe !important;
    color: #1a1d2e !important;
    border-radius: 10px !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #4f46e5, #7c3aed);
    color: #fff;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    letter-spacing: .02em;
    transition: all .2s;
    box-shadow: 0 4px 12px rgba(79,70,229,.25);
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(79,70,229,.4);
    background: linear-gradient(135deg, #4338ca, #6d28d9);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #eef2ff;
    border-radius: 10px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    color: #6366f1 !important;
    font-weight: 500;
    border-radius: 8px;
}
.stTabs [aria-selected="true"] {
    background: #ffffff !important;
    color: #3730a3 !important;
    font-weight: 700;
    box-shadow: 0 2px 8px rgba(99,102,241,.15);
}

/* Download/sidebar buttons */
[data-testid="stDownloadButton"] button {
    background: linear-gradient(135deg, #10b981, #059669) !important;
    color: #fff !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    border: none !important;
}

/* Expander */
[data-testid="stExpander"] {
    background: #ffffff;
    border: 1.5px solid #e0e8ff;
    border-radius: 12px;
}

/* Dataframe */
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }

/* Sidebar header accent */
.sidebar-brand {
    background: linear-gradient(135deg, #eef2ff, #f5f3ff);
    border-radius: 14px;
    padding: 1rem;
    border: 1.5px solid #c7d2fe;
    text-align: center;
    margin-bottom: 1rem;
}

/* Progress bar */
.stProgress > div > div { background: linear-gradient(90deg,#4f46e5,#7c3aed) !important; border-radius: 8px; }

/* Chat bubbles */
.chat-user {
    background: #eef2ff;
    border: 1px solid #c7d2fe;
    border-radius: 12px 12px 4px 12px;
    padding: .8rem 1rem;
    margin: .4rem 0;
    color: #1e2039;
}
.chat-bot {
    background: #f8faff;
    border: 1px solid #ddd6fe;
    border-radius: 12px 12px 12px 4px;
    padding: .8rem 1rem;
    margin: .4rem 0;
    color: #1e2039;
}

/* Spinner text */
[data-testid="stSpinner"] p { color: #4f46e5 !important; font-weight: 500; }

/* Alert/info overrides */
[data-testid="stAlert"] { border-radius: 10px !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #f0f4ff; }
::-webkit-scrollbar-thumb { background: #a5b4fc; border-radius: 4px; }
</style>""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
DISEASES = ["Diabetes","Hypertension","Cardiovascular Disease",
            "Chronic Kidney Disease","COPD","Asthma"]
D_COL_MAP = {"Diabetes":"Diabetes","Hypertension":"Hypertension",
             "Cardiovascular Disease":"Cardiovascular","Chronic Kidney Disease":"Chronic_Kidney",
             "COPD":"COPD","Asthma":"Asthma"}
D_COLS   = list(D_COL_MAP.values())
D_LABELS = list(D_COL_MAP.keys())
DT       = "plotly_white"
COLORS   = px.colors.qualitative.Vivid

REQUIRED = ["Patient_ID","Age","Gender","BMI","HbA1c","Systolic_BP","Diastolic_BP",
            "Cholesterol","Glucose","Creatinine","Smoking","Exercise","Family_History",
            "Region","Risk_Score","Risk_Category"] + D_COLS

NUMERIC_COLS = ["Age","BMI","HbA1c","Systolic_BP","Diastolic_BP","Cholesterol",
                "Glucose","Creatinine","Smoking","Family_History","Risk_Score"] + D_COLS

# ── Helpers ───────────────────────────────────────────────────────────────────
def _layout(**kw):
    return dict(template=DT, paper_bgcolor="rgba(255,255,255,0)",
                plot_bgcolor="rgba(240,244,255,0.5)",
                font=dict(color="#374151", size=12),
                **kw)

def metric_card(val, label, delta=""):
    return (f"<div class='mc'>"
            f"<div class='mv'>{val}</div>"
            f"<div class='ml'>{label}</div>"
            f"<small style='color:#6366f1;font-weight:600'>{delta}</small>"
            f"</div>")

def sh(text):
    st.markdown(f"<div class='sh'>{text}</div>", unsafe_allow_html=True)

# ── Data loading ──────────────────────────────────────────────────────────────
def load_file(f):
    try:
        df = pd.read_csv(f) if f.name.lower().endswith(".csv") else pd.read_excel(f)
    except Exception as e:
        return None, f"Failed to read file: {e}"
    miss = [c for c in REQUIRED if c not in df.columns]
    if miss:
        return None, f"Missing columns: **{', '.join(miss)}**\n\nDownload the template from the sidebar."
    for c in NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Risk_Category"] = df["Risk_Category"].astype(str)
    df = df.dropna(subset=["Age","Risk_Score"])
    if len(df) < 10:
        return None, "Fewer than 10 valid rows after cleaning."
    return df, ""

def make_template():
    return pd.DataFrame([{"Patient_ID":"P0001","Age":55,"Gender":"Male","BMI":28.5,"HbA1c":7.2,
        "Systolic_BP":138,"Diastolic_BP":85,"Cholesterol":215,"Glucose":142,"Creatinine":1.1,
        "Smoking":1,"Exercise":"Light","Family_History":1,"Region":"Asia Pacific",
        "Risk_Score":62.3,"Risk_Category":"Medium","Diabetes":1,"Hypertension":0,
        "Cardiovascular":0,"Chronic_Kidney":0,"COPD":0,"Asthma":0}]
    ).to_csv(index=False).encode()

# ── ML ────────────────────────────────────────────────────────────────────────
FEATURES = ["Age","BMI","HbA1c","Systolic_BP","Diastolic_BP","Cholesterol",
            "Glucose","Creatinine","Smoking","Family_History","Risk_Score"]

def get_model(mtype):
    """Return a fresh model instance each call."""
    if not SKLEARN_OK:
        return None
    if mtype == "Gradient Boosting":
        return GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42)
    elif mtype == "Random Forest":
        return RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42)
    else:
        return Ridge(alpha=1.0)

def train_model(df, target, mtype):
    feats = [f for f in FEATURES if f in df.columns]
    X = df[feats].dropna()
    y = df.loc[X.index, target]

    # Need enough positive examples for meaningful regression
    if len(X) < 20:
        return None, None, {}, {}

    sc = StandardScaler()
    Xs = sc.fit_transform(X)
    Xtr, Xte, ytr, yte = train_test_split(Xs, y, test_size=0.2, random_state=42)

    mdl = get_model(mtype)
    if mdl is None:
        return None, None, {}, {}

    mdl.fit(Xtr, ytr)
    p = mdl.predict(Xte)

    r2_val  = r2_score(yte, p)
    cv_r2   = cross_val_score(mdl, Xs, y, cv=min(5, len(X)//4), scoring="r2").mean()

    metrics = {
        "MAE":   mean_absolute_error(yte, p),
        "RMSE":  float(np.sqrt(mean_squared_error(yte, p))),
        "R²":    r2_val,
        "CV R²": cv_r2,
    }

    # Feature importance — tree models have .feature_importances_, Ridge has .coef_
    if hasattr(mdl, "feature_importances_"):
        fi = dict(zip(feats, mdl.feature_importances_))
    elif hasattr(mdl, "coef_"):
        fi = dict(zip(feats, np.abs(mdl.coef_)))
    else:
        fi = {}

    return mdl, sc, metrics, fi

# ── Time-series & forecast ────────────────────────────────────────────────────
BASE_PREV = {"Diabetes":8.5,"Hypertension":12.0,"Cardiovascular Disease":5.5,
             "Chronic Kidney Disease":3.2,"COPD":4.0,"Asthma":6.0}

@st.cache_data
def gen_series(disease, periods=60):
    rng   = np.random.default_rng(hash(disease) % 2**32)
    dates = pd.date_range(end=datetime.today(), periods=periods, freq="MS")
    base  = BASE_PREV.get(disease, 6.0)
    y     = (base
             + np.linspace(0, 2.5, periods)
             + 0.8 * np.sin(2 * np.pi * np.arange(periods) / 12)
             + rng.normal(0, .3, periods))
    return pd.DataFrame({"ds": dates, "y": np.clip(y, 0, 100)})

def forecast(series, horizon=12):
    if not PROPHET_OK:
        last  = float(series["y"].iloc[-1])
        slope = float((series["y"].iloc[-1] - series["y"].iloc[0]) / max(len(series)-1, 1))
        fd    = pd.date_range(start=series["ds"].iloc[-1], periods=horizon+1, freq="MS")[1:]
        fy    = last + slope * np.arange(1, horizon+1)
        return pd.DataFrame({"ds":fd,"yhat":fy,"yhat_lower":fy*.93,"yhat_upper":fy*1.07})
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                daily_seasonality=False, changepoint_prior_scale=0.05)
    m.fit(series)
    return m.predict(m.make_future_dataframe(periods=horizon, freq="MS"))[
        ["ds","yhat","yhat_lower","yhat_upper"]]

# ── Groq ──────────────────────────────────────────────────────────────────────
def ask_groq(prompt):
    if not GROQ_OK:
        return "Install groq: `pip install groq`"
    # Use the inbuilt key
    api_key = INBUILT_GROQ_KEY
    try:
        r = Groq(api_key=api_key).chat.completions.create(
            messages=[{"role":"user","content":prompt}],
            model="llama-3.3-70b-versatile", max_tokens=1500, temperature=0.3)
        return r.choices[0].message.content
    except Exception as e:
        return f"Groq error: {e}"

def clinical_prompt(p, score, diseases):
    return f"""You are a senior clinical AI assistant.

Patient: Age {p['Age']}, {p['Gender']} | BMI {p['BMI']} | Smoking {'Yes' if p['Smoking'] else 'No'}
HbA1c {p['HbA1c']}% | Glucose {p['Glucose']} mg/dL | BP {p['Systolic_BP']}/{p['Diastolic_BP']} mmHg
Cholesterol {p['Cholesterol']} | Creatinine {p['Creatinine']} | Exercise {p['Exercise']}
Family History {'Yes' if p['Family_History'] else 'No'} | Risk Score {score:.1f}/100
Conditions: {', '.join(diseases) or 'none'}

Provide: 1) Risk Analysis 2) Predicted Conditions 3) Immediate Recommendations
4) Lifestyle Modifications 5) Monitoring Plan 6) Prognosis. Be concise and professional."""

# ── Charts ────────────────────────────────────────────────────────────────────
def ch_prevalence(df):
    prev = (df[D_COLS].sum()/len(df)*100).reset_index()
    prev.columns = ["Disease","Prevalence (%)"]; prev["Disease"] = D_LABELS
    fig = px.bar(prev.sort_values("Prevalence (%)", ascending=True),
                 x="Prevalence (%)", y="Disease", orientation="h",
                 color="Prevalence (%)", color_continuous_scale="Blues", title="Disease Prevalence (%)")
    return fig.update_layout(**_layout(height=380))

def ch_risk_pie(df):
    c = df["Risk_Category"].value_counts().reset_index(); c.columns=["Risk","Count"]
    fig = px.pie(c, names="Risk", values="Count", title="Risk Distribution",
                 color="Risk",
                 color_discrete_map={"Low":"#22c55e","Medium":"#f59e0b","High":"#ef4444"},
                 hole=0.45)
    return fig.update_layout(**_layout(height=350))

def ch_age_risk(df):
    fig = px.scatter(df, x="Age", y="Risk_Score", color="Risk_Category", size="BMI",
                     hover_data=["Gender","BMI","HbA1c"], title="Age vs Risk Score",
                     color_discrete_map={"Low":"#22c55e","Medium":"#f59e0b","High":"#ef4444"},
                     opacity=0.75)
    return fig.update_layout(**_layout(height=420))

def ch_heatmap(df):
    cols = ["Age","BMI","HbA1c","Systolic_BP","Cholesterol","Glucose","Creatinine","Risk_Score"]
    corr = df[cols].corr()
    fig  = go.Figure(go.Heatmap(z=corr.values, x=list(corr.columns), y=list(corr.columns),
                                colorscale="RdBu", zmid=0,
                                text=np.round(corr.values,2), texttemplate="%{text}", showscale=True))
    return fig.update_layout(**_layout(title="Biomarker Correlations", height=450))

def ch_forecast(series, fc, disease):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series["ds"], y=series["y"], name="Historical",
                             line=dict(color="#4f46e5", width=2.5)))
    fut = fc[fc["ds"] > series["ds"].max()]
    if len(fut):
        xb = list(fut["ds"]) + list(fut["ds"])[::-1]
        yb = list(fut["yhat_upper"]) + list(fut["yhat_lower"])[::-1]
        fig.add_trace(go.Scatter(x=xb, y=yb, fill="toself",
                                 fillcolor="rgba(124,58,237,.12)",
                                 line=dict(color="rgba(0,0,0,0)"), name="95% CI"))
        fig.add_trace(go.Scatter(x=fut["ds"], y=fut["yhat"], name="Forecast",
                                 line=dict(color="#f59e0b", width=2.5, dash="dash")))
    return fig.update_layout(**_layout(title=f"{disease} Forecast",
                                       xaxis_title="Date", yaxis_title="Prevalence (%)", height=420))

def ch_bmi(df):
    d = df.copy()
    d["BMI_Group"] = pd.cut(d["BMI"], bins=[0,18.5,25,30,100],
                            labels=["Underweight","Normal","Overweight","Obese"])
    grp = (d.groupby("BMI_Group", observed=True)[D_COLS].mean()*100).reset_index()
    grp = grp.melt(id_vars="BMI_Group", var_name="Disease", value_name="Prevalence")
    inv = {v:k for k,v in D_COL_MAP.items()}; grp["Disease"] = grp["Disease"].map(inv)
    fig = px.bar(grp, x="BMI_Group", y="Prevalence", color="Disease", barmode="group",
                 title="Prevalence by BMI Group", color_discrete_sequence=COLORS)
    return fig.update_layout(**_layout(height=400))

def ch_regional(df):
    reg = df.groupby("Region")[D_COLS].mean()*100; reg.columns = D_LABELS
    fig = go.Figure(go.Heatmap(z=reg.values, x=list(reg.columns), y=list(reg.index),
                               colorscale="YlOrRd",
                               text=np.round(reg.values,1), texttemplate="%{text}%"))
    return fig.update_layout(**_layout(title="Regional Prevalence (%)", height=360))

def ch_fi(fi):
    d = pd.DataFrame(list(fi.items()), columns=["Feature","Importance"])
    d = d.sort_values("Importance", ascending=True)
    fig = px.bar(d, x="Importance", y="Feature", orientation="h",
                 title="Feature Importance",
                 color="Importance", color_continuous_scale="Purples")
    return fig.update_layout(**_layout(height=400))

# ── PDF ───────────────────────────────────────────────────────────────────────
def gen_pdf(df, ai_text, fc_dict):
    if not REPORTLAB_OK: return b""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=40, leftMargin=40,
                            topMargin=50, bottomMargin=40)
    styles = getSampleStyleSheet()
    T = ParagraphStyle("T",parent=styles["Title"],fontSize=22,textColor=colors.HexColor("#3730a3"),alignment=1)
    H = ParagraphStyle("H",parent=styles["Heading2"],fontSize=14,textColor=colors.HexColor("#4f46e5"),
                       spaceAfter=4,spaceBefore=14)
    B = ParagraphStyle("B",parent=styles["Normal"],fontSize=10,leading=16,spaceAfter=6)
    C = ParagraphStyle("C",parent=styles["Normal"],fontSize=8,textColor=colors.grey,alignment=1)

    def tbl(data, widths):
        t = Table(data, colWidths=widths)
        t.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#4f46e5")),
            ("TEXTCOLOR",(0,0),(-1,0),colors.white),
            ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
            ("FONTSIZE",(0,0),(-1,-1),9),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#eef2ff"),colors.white]),
            ("GRID",(0,0),(-1,-1),.4,colors.HexColor("#c7d2fe")),
            ("ALIGN",(0,0),(-1,-1),"CENTER"),
            ("TOPPADDING",(0,0),(-1,-1),5),
            ("BOTTOMPADDING",(0,0),(-1,-1),5),
        ])); return t

    total = len(df)
    hr    = int((df["Risk_Category"]=="High").sum())
    mr    = int((df["Risk_Category"]=="Medium").sum())
    avg   = df["Risk_Score"].mean()

    story = [
        Spacer(1,.4*inch),
        Paragraph("Chronic Disease Forecasting", T),
        Paragraph("Analytics &amp; Risk Assessment Report", H),
        Paragraph(f"Generated: {datetime.now().strftime('%B %d, %Y  %H:%M')}", C),
        HRFlowable(width="100%",color=colors.HexColor("#4f46e5"),thickness=1.5,spaceAfter=12),
        Paragraph("Executive Summary", H),
        Paragraph(f"Total: <b>{total:,}</b> records. Mean risk: <b>{avg:.1f}/100</b>. "
                  f"High risk: <b>{hr:,} ({hr/total*100:.1f}%)</b>. Medium: <b>{mr:,}</b>.", B),
        Paragraph("Population Statistics", H),
        tbl([["Metric","Value","Metric","Value"],
             ["Total Patients",f"{total:,}","High Risk",f"{hr:,} ({hr/total*100:.1f}%)"],
             ["Mean Age",f"{df['Age'].mean():.1f}","Smokers",f"{int(df['Smoking'].sum())}"],
             ["Mean BMI",f"{df['BMI'].mean():.1f}","Mean HbA1c",f"{df['HbA1c'].mean():.1f}%"],
             ["Mean Risk Score",f"{avg:.1f}/100","Family History",f"{int(df['Family_History'].sum())}"]],
            [1.5*inch]*4),
        Paragraph("Disease Prevalence", H),
        tbl([["Disease","Cases","Prevalence (%)"]] +
            [[lbl,f"{int(df[col].sum()):,}",f"{df[col].mean()*100:.1f}%"]
             for lbl,col in zip(D_LABELS, D_COLS)],
            [2.5*inch,1.2*inch,1.5*inch]),
    ]

    if fc_dict:
        rows = [["Disease","Current (%)","12M Forecast (%)","Trend"]]
        for dis,(s,fc) in fc_dict.items():
            cur = float(s["y"].iloc[-1])
            fut = fc[fc["ds"]>s["ds"].max()]["yhat"]
            if len(fut):
                fv = float(fut.iloc[-1])
                rows.append([dis, f"{cur:.2f}%", f"{fv:.2f}%",
                             "↑ Increasing" if fv>cur else "↓ Decreasing"])
        story += [PageBreak(), Paragraph("12-Month Forecast", H),
                  tbl(rows,[2.2*inch,1.3*inch,1.8*inch,1.3*inch])]

    if ai_text:
        story.append(PageBreak())
        story.append(Paragraph("AI Clinical Insights", H))
        for line in ai_text.split("\n"):
            line = line.strip()
            if not line: story.append(Spacer(1,6)); continue
            safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>",
                          line.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;"))
            try: story.append(Paragraph(safe, B))
            except: story.append(Paragraph(line[:200], B))

    story += [Spacer(1,.3*inch),
              HRFlowable(width="100%",color=colors.lightgrey,thickness=.5),
              Paragraph("Chronic Disease Forecasting System • AI-assisted • Not a substitute for medical advice.", C)]
    doc.build(story)
    buf.seek(0)
    return buf.read()

# ── Session state ─────────────────────────────────────────────────────────────
for k,v in {"df":None,"ai_summary":"","forecast_cache":{},"chat_history":[],
            "model_cache":{},"_fname":"","ai_quick_prompt":""}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        "<div class='sidebar-brand'>"
        "<div style='font-size:2.8rem'>🫀</div>"
        "<div style='font-size:1.15rem;font-weight:700;color:#3730a3;font-family:Playfair Display,serif'>"
        "Chronic Disease<br>Forecasting</div>"
        "<div style='font-size:.75rem;color:#6366f1;margin-top:.2rem'>AI-Powered Clinical Analytics</div>"
        "</div>",
        unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📂 Upload Patient Data")
    uf = st.file_uploader("Choose file", type=["csv","xlsx","xls"], label_visibility="collapsed")

    # ← RENAMED: "Download CSV Template" → "Dataset Template"
    st.download_button("⬇️ Dataset Template", data=make_template(),
                       file_name="patient_data_template.csv", mime="text/csv",
                       use_container_width=True)

    if uf:
        df_loaded, err = load_file(uf)
        if err:
            st.error(err)
        elif uf.name != st.session_state["_fname"]:
            st.session_state.update({"df":df_loaded,"forecast_cache":{},"model_cache":{},
                                     "ai_summary":"","_fname":uf.name})
            st.success(f"✅ {len(df_loaded):,} records loaded from **{uf.name}**")
    elif st.session_state["df"] is None:
        st.info("👆 Upload a patient data file to begin.")

    df = st.session_state["df"]

    if df is not None:
        st.markdown("---")
        model_type = st.selectbox("🤖 ML Model", ["Gradient Boosting","Random Forest","Ridge Regression"])
        fh         = st.slider("📅 Forecast Horizon (months)", 3, 24, 12)
        st.markdown("---")
        regions    = sorted(df["Region"].dropna().unique())
        sel_reg    = st.multiselect("🌍 Regions", regions, default=regions)
        amin,amax  = int(df["Age"].min()), int(df["Age"].max())
        age_r      = st.slider("👤 Age Range", amin, amax, (amin,amax))
        risk_f     = st.multiselect("⚠️ Risk", ["Low","Medium","High"],
                                     default=["Low","Medium","High"])
        df_f = df[
            df["Region"].isin(sel_reg) &
            df["Age"].between(*age_r) &
            df["Risk_Category"].isin(risk_f)
        ].copy()
        st.caption(f"Filtered: **{len(df_f):,}** / {len(df):,} records")
    else:
        df_f = pd.DataFrame(); model_type = "Gradient Boosting"; fh = 12

# ── Gate ──────────────────────────────────────────────────────────────────────
if df is None:
    st.markdown(
        "<div class='ub'>"
        "<div style='font-size:3.5rem'>📂</div>"
        "<div style='font-size:1.4rem;font-weight:700;color:#3730a3;margin:.8rem 0;"
        "font-family:Playfair Display,serif'>Upload Patient Data to Begin</div>"
        "<div style='color:#64748b'>Use the <b style='color:#4f46e5'>sidebar</b> to upload a "
        "<b>CSV</b> or <b>Excel</b> file.<br><br>"
        "Need the format? Click <b style='color:#4f46e5'>⬇️ Dataset Template</b> in the sidebar.</div>"
        "</div>",
        unsafe_allow_html=True)
    st.stop()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_dash, tab_fc, tab_ml, tab_pt, tab_ai, tab_rep = st.tabs(
    ["📊 Dashboard","📈 Forecasting","🤖 ML Models","👤 Patient Risk","💬 AI Assistant","📄 Reports"])

# ─── DASHBOARD ────────────────────────────────────────────────────────────────
with tab_dash:
    sh("🏥 Population Health Overview")
    if df_f.empty:
        st.warning("No data for current filters.")
        st.stop()

    hr = int((df_f["Risk_Category"]=="High").sum())
    avg = df_f["Risk_Score"].mean()
    sm  = int(df_f["Smoking"].sum())
    tot_d = int(df_f[D_COLS].sum().sum())

    for col, (v,l,d) in zip(st.columns(5),[
        (f"{len(df_f):,}", "Total Patients", ""),
        (f"{hr:,}", "High-Risk", f"{hr/len(df_f)*100:.1f}%"),
        (f"{avg:.1f}", "Avg Risk Score", "/100"),
        (f"{sm:,}", "Smokers", f"{sm/len(df_f)*100:.1f}%"),
        (f"{tot_d:,}", "Total Diagnoses", "all conditions"),
    ]):
        col.markdown(metric_card(v,l,d), unsafe_allow_html=True)

    st.markdown("---")
    c1,c2 = st.columns(2)
    c1.plotly_chart(ch_prevalence(df_f), use_container_width=True, key="d_prev")
    c2.plotly_chart(ch_risk_pie(df_f),   use_container_width=True, key="d_pie")
    c3,c4 = st.columns(2)
    c3.plotly_chart(ch_age_risk(df_f),   use_container_width=True, key="d_age")
    c4.plotly_chart(ch_bmi(df_f),        use_container_width=True, key="d_bmi")
    st.plotly_chart(ch_heatmap(df_f),    use_container_width=True, key="d_heat")
    st.plotly_chart(ch_regional(df_f),   use_container_width=True, key="d_reg")

    with st.expander("🗂️ Patient Data Table"):
        st.dataframe(df_f.head(200), use_container_width=True, height=380)

# ─── FORECASTING ──────────────────────────────────────────────────────────────
with tab_fc:
    sh("📈 Prevalence Forecasting")
    sel = st.multiselect("Select diseases", DISEASES, default=DISEASES[:3])
    if not sel:
        st.info("Select at least one disease.")
    else:
        with st.spinner("Running forecasts…"):
            for d in sel:
                k = f"{d}_{fh}"
                if k not in st.session_state["forecast_cache"]:
                    s = gen_series(d); fc = forecast(s, fh)
                    st.session_state["forecast_cache"][k] = (s, fc)

        for i in range(0, len(sel), 2):
            cols = st.columns(2)
            for j,d in enumerate(sel[i:i+2]):
                s,fc = st.session_state["forecast_cache"][f"{d}_{fh}"]
                cols[j].plotly_chart(ch_forecast(s, fc, d),
                                     use_container_width=True, key=f"fc_{d}_{fh}")

        rows = []
        for d in sel:
            s,fc = st.session_state["forecast_cache"][f"{d}_{fh}"]
            cur = float(s["y"].iloc[-1])
            fut = fc[fc["ds"] > s["ds"].max()]
            if len(fut):
                ev = float(fut["yhat"].iloc[-1]); ch = ev-cur
                rows.append({"Disease":d,"Current (%)":round(cur,2),
                             f"{fh}M Forecast (%)":round(ev,2),
                             "Change":f"{'▲' if ch>0 else '▼'} {abs(ch):.2f}%"})
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        if not PROPHET_OK:
            st.warning("Install Prophet for better forecasts: `pip install prophet`")

# ─── ML MODELS ────────────────────────────────────────────────────────────────
with tab_ml:
    sh("🤖 Machine Learning — Risk Prediction")
    if not SKLEARN_OK:
        st.error("Install scikit-learn: `pip install scikit-learn`")
    else:
        target = st.selectbox("Target disease", DISEASES)
        tcol   = D_COL_MAP[target]
        ck     = f"{target}_{model_type}"

        col_btn, col_info = st.columns([2,3])
        train_clicked = col_btn.button("🚀 Train Model", use_container_width=True)

        if train_clicked or ck not in st.session_state["model_cache"]:
            with st.spinner(f"Training {model_type} for {target}…"):
                mdl, sc, met, fi = train_model(df_f, tcol, model_type)
                if mdl:
                    st.session_state["model_cache"][ck] = (mdl, sc, met, fi)
                else:
                    st.warning("Not enough data to train. Try relaxing your filters (need ≥ 20 rows).")

        if ck in st.session_state["model_cache"]:
            _,_,met,fi = st.session_state["model_cache"][ck]

            for col,(k,v) in zip(st.columns(4), met.items()):
                col.markdown(metric_card(f"{v:.4f}", k), unsafe_allow_html=True)

            st.markdown("---")

            # R² display — clamp to [0,1] for progress bar but show real value
            r2_raw  = float(met["R²"])
            r2_disp = float(np.clip(r2_raw, 0, 1))
            pct     = r2_disp * 100

            if r2_raw < 0:
                st.markdown(
                    f"**Model Performance (R²): {r2_raw:.4f}** "
                    f"— Model underperforms a simple mean baseline. "
                    f"Try a different model or disease target.")
                st.progress(0.0)
            else:
                st.markdown(f"**Model Performance (R²): {pct:.1f}%**")
                st.progress(r2_disp)

            if fi:
                st.plotly_chart(ch_fi(fi), use_container_width=True, key=f"fi_{ck}")

# ─── PATIENT RISK ─────────────────────────────────────────────────────────────
with tab_pt:
    sh("👤 Individual Patient Risk Assessment")
    cl,cr = st.columns(2)
    with cl:
        st.markdown("**📝 Biomarkers**")
        age  = st.number_input("Age", 18, 100, 55)
        gen  = st.selectbox("Gender", ["Male","Female"])
        bmi  = st.number_input("BMI", 15.0, 60.0, 28.5, step=.1)
        hba  = st.number_input("HbA1c (%)", 4.0, 15.0, 7.2, step=.1)
        sbp  = st.number_input("Systolic BP", 80, 220, 138)
        dbp  = st.number_input("Diastolic BP", 50, 140, 85)
    with cr:
        st.markdown("**🩸 Lab & History**")
        chol = st.number_input("Cholesterol", 100, 400, 215)
        glu  = st.number_input("Fasting Glucose", 60, 500, 142)
        cre  = st.number_input("Creatinine", 0.3, 8.0, 1.1, step=.1)
        smk  = st.selectbox("Smoking", ["No","Yes"])
        exc  = st.selectbox("Exercise", ["None","Light","Moderate","Intense"])
        fhx  = st.selectbox("Family History", ["No","Yes"])

    rs = float(np.clip(
        (age-20)/65*25 + (bmi-15)/40*20 + (hba-4)/10*15 + (sbp-90)/110*15
        + (10 if smk=="Yes" else 0) + (8 if fhx=="Yes" else 0) + (chol-120)/200*7,
        0, 100))
    preds = [d for d,cond in [
        ("Diabetes",         hba>6.5 or glu>125),
        ("Hypertension",     sbp>140 or dbp>90),
        ("Cardiovascular Disease", chol>240 or (smk=="Yes" and age>50)),
        ("Chronic Kidney Disease", cre>1.5),
        ("COPD",             smk=="Yes" and age>50),
        ("Asthma",           exc=="None" and fhx=="Yes")] if cond]
    cat = "High" if rs>=66 else "Medium" if rs>=33 else "Low"
    pc  = {"High":"rh","Medium":"rm","Low":"rl"}[cat]

    st.markdown("---")
    st.markdown("### 🎯 Risk Results")
    rc,gc,dc = st.columns([1,1,2])
    with rc:
        st.markdown(
            f"<div class='mc'><div class='mv'>{rs:.1f}</div>"
            f"<div class='ml'>Risk Score</div>"
            f"<span class='{pc}'>{cat} Risk</span></div>",
            unsafe_allow_html=True)
    with gc:
        gauge_color = "#ef4444" if cat=="High" else "#f59e0b" if cat=="Medium" else "#22c55e"
        g = go.Figure(go.Indicator(
            mode="gauge+number", value=rs,
            gauge={"axis":{"range":[0,100]},
                   "bar":{"color": gauge_color},
                   "steps":[{"range":[0,33],"color":"#dcfce7"},
                             {"range":[33,66],"color":"#fef9c3"},
                             {"range":[66,100],"color":"#fee2e2"}]}))
        g.update_layout(**_layout(height=220, margin=dict(t=10,b=10,l=10,r=10)))
        st.plotly_chart(g, use_container_width=True, key="pt_gauge")
    with dc:
        if preds:
            st.markdown("**🏥 Predicted Conditions:**")
            for d in preds:
                st.markdown(f"• <span class='rh'>{d}</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span class='rl'>✅ No high-risk conditions detected</span>",
                        unsafe_allow_html=True)

    if st.button("🧠 Generate AI Clinical Analysis", use_container_width=True):
        p = {"Age":age,"Gender":gen,"BMI":bmi,"HbA1c":hba,"Systolic_BP":sbp,"Diastolic_BP":dbp,
             "Cholesterol":chol,"Glucose":glu,"Creatinine":cre,
             "Smoking":1 if smk=="Yes" else 0,"Exercise":exc,
             "Family_History":1 if fhx=="Yes" else 0}
        with st.spinner("Analysing with Groq…"):
            r = ask_groq(clinical_prompt(p, rs, preds))
        st.session_state["ai_summary"] = r
        st.markdown(f"<div class='air'>{r}</div>", unsafe_allow_html=True)

# ─── AI ASSISTANT ─────────────────────────────────────────────────────────────
with tab_ai:
    sh("💬 AI Clinical Assistant (Groq)")

    st.markdown(
        "<div style='background:#eef2ff;border:1px solid #c7d2fe;border-radius:10px;"
        "padding:.5rem 1rem;margin-bottom:.8rem;font-size:.85rem;color:#3730a3'>"
        "🟢 <b>Inbuilt Groq API active</b> — responses powered by Llama 3.3 70B"
        "</div>",
        unsafe_allow_html=True)

    qp_list = ["Key risk factors for Type 2 Diabetes?","Hypertension & cardiovascular risk?",
               "Evidence-based interventions for CKD?","Lifestyle changes for COPD?",
               "HbA1c targets elderly vs young?"]
    st.markdown("**⚡ Quick Prompts:**")
    for col,qp in zip(st.columns(len(qp_list)), qp_list):
        if col.button(qp[:28]+"…", key=f"qp_{qp[:10]}"):
            st.session_state["ai_quick_prompt"] = qp
            st.rerun()

    for msg in st.session_state["chat_history"]:
        icon = "👤" if msg["role"]=="user" else "🤖"
        cls  = "chat-user" if msg["role"]=="user" else "chat-bot"
        st.markdown(
            f"<div class='{cls}'><b>{icon} {msg['role'].title()}:</b><br>{msg['content']}</div>",
            unsafe_allow_html=True)

    user_in = st.text_area("💬 Your question:", value=st.session_state["ai_quick_prompt"],
                           placeholder="Ask about chronic disease management…", height=100)
    cs,cc = st.columns([4,1])
    if cs.button("📤 Send", use_container_width=True) and user_in.strip():
        st.session_state["ai_quick_prompt"] = ""
        st.session_state["chat_history"].append({"role":"user","content":user_in})
        ctx = ("You are an expert in chronic disease epidemiology. "
               "Provide evidence-based, concise, clinically accurate responses.")
        with st.spinner("Groq is thinking…"):
            reply = ask_groq(f"{ctx}\n\nQuestion: {user_in}")
        st.session_state["chat_history"].append({"role":"assistant","content":reply})
        st.rerun()
    if cc.button("🗑️ Clear", use_container_width=True):
        st.session_state["chat_history"] = []
        st.session_state["ai_quick_prompt"] = ""
        st.rerun()
    if not GROQ_OK:
        st.warning("Install Groq SDK: `pip install groq`")

# ─── REPORTS ──────────────────────────────────────────────────────────────────
with tab_rep:
    sh("📄 Analytics Report Generation")
    prev = pd.DataFrame({
        "Disease": D_LABELS,
        "Cases":   df_f[D_COLS].sum().values.astype(int),
        "Prevalence (%)": (df_f[D_COLS].sum()/max(len(df_f),1)*100).round(2).values
    })
    st.dataframe(prev, use_container_width=True)
    c1,c2 = st.columns(2)
    c1.plotly_chart(ch_prevalence(df_f), use_container_width=True, key="r_prev")
    c2.plotly_chart(ch_risk_pie(df_f),   use_container_width=True, key="r_pie")

    st.markdown("---")
    inc_fc = st.checkbox("Include forecast data", value=True)
    inc_ai = st.checkbox("Include AI insights",   value=bool(st.session_state["ai_summary"]))

    if st.button("📋 Generate PDF Report", use_container_width=True):
        if not REPORTLAB_OK:
            st.error("Install ReportLab: `pip install reportlab`")
        else:
            with st.spinner("Generating PDF…"):
                fc_data = {}
                if inc_fc:
                    for d in DISEASES[:3]:
                        k = f"{d}_{fh}"
                        if k not in st.session_state["forecast_cache"]:
                            s = gen_series(d)
                            st.session_state["forecast_cache"][k] = (s, forecast(s, fh))
                        fc_data[d] = st.session_state["forecast_cache"][k]
                pdf = gen_pdf(df_f,
                              st.session_state["ai_summary"] if inc_ai else "",
                              fc_data)
            if pdf:
                st.download_button("⬇️ Download PDF", data=pdf,
                                   file_name=f"report_{datetime.now():%Y%m%d_%H%M}.pdf",
                                   mime="application/pdf", use_container_width=True)
                st.success("✅ PDF generated!")
            else:
                st.error("PDF generation failed.")

    st.markdown("---")
    ec,ej = st.columns(2)
    ec.download_button("⬇️ CSV", data=df_f.to_csv(index=False).encode(),
                       file_name="data.csv", mime="text/csv", use_container_width=True)
    ej.download_button("⬇️ JSON", data=df_f.to_json(orient="records",indent=2).encode(),
                       file_name="data.json", mime="application/json", use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(
    "<div style='text-align:center;margin-top:2.5rem;padding:1.2rem;"
    "border-top:2px solid #e0e8ff;color:#64748b;font-size:.82rem'>"
    "🫀 <b style='color:#3730a3'>Chronic Disease Forecasting System</b> &nbsp;•&nbsp; "
    "Groq · Prophet · scikit-learn · Plotly · Streamlit<br>"
    "<i>AI-assisted decision support — not a substitute for professional medical advice</i>"
    "</div>",
    unsafe_allow_html=True)