from __future__ import annotations

import base64
import math
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from economic_tab import render_economic_tab

from selector_core import find_candidate_families, point_near_family_boundary, Q_MIN, Q_MAX, H_MIN, H_MAX
from pump_selection import (
    BASE_SELECTION_FREQUENCY_HZ, OPTIMIZATION_FREQUENCIES_HZ,
    PUMP_CURVE_FREQUENCIES_HZ, load_pump_catalog, pump_head, valid_flow_range,
    estimated_rpm, solve_operating_point, rank_pump_candidates,
    evaluate_frequency_regulation, estimate_operating_power,
)

BASE_DIR = Path(__file__).resolve().parent
UCSM_LOGO_PATH = BASE_DIR / "ucsm_logo.png"
PUMP_CATALOG_PATH = BASE_DIR / "pump_catalog.json"
PUMP_MODELS, PUMP_FAMILIES = load_pump_catalog(PUMP_CATALOG_PATH)

# =============================================================================
# HYDROVOLT | Irrigación fotovoltaica - versión 1.4 en Python
# NASA POWER + demanda de riego + sistema hidráulico + modelos Pedrollo F
# Selección única de modelo a 60 Hz + regulación que exige cumplir Q y H + comparación de potencia.
# =============================================================================

st.set_page_config(
    page_title="HYDROVOLT v1.4 | Irrigación fotovoltaica",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Estilo visual --------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
    .stApp { background: radial-gradient(circle at 85% 0%, #142c42 0%, #0a1422 42%, #07111d 100%); color:#eaf2fb; }
    .block-container { max-width:1500px; padding-top:1.6rem; padding-bottom:3rem; }
    h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.025em; color:#f4f8ff; }
    .hero { border:1px solid #29445f; border-radius:20px; padding:1.45rem 1.65rem; margin-bottom:1.25rem; background:linear-gradient(115deg,rgba(20,49,73,.96),rgba(12,28,46,.94)); box-shadow:0 16px 48px rgba(0,0,0,.18); min-height:145px; display:flex; flex-direction:column; justify-content:center; }
    .brand-logo { padding:.65rem; border:1px solid #29445f; border-radius:16px; background:rgba(10,23,37,.72); display:flex; align-items:center; justify-content:center; min-height:145px; }
    .brand-logo img { width:100%; max-width:225px; height:auto; object-fit:contain; }
    .eyebrow { color:#62d8e8; text-transform:uppercase; font-size:.72rem; letter-spacing:.16em; font-weight:700; margin-bottom:.45rem; }
    .hero-title { font:700 clamp(1.65rem,3vw,2.45rem) 'Space Grotesk',sans-serif; line-height:1.1; color:#f5f8fc; }
    .hero-title span { color:#62d8e8; }
    .hero-sub { color:#a9bfd4; font-size:.94rem; margin-top:.7rem; max-width:1000px; line-height:1.55; }
    .tag { display:inline-block; margin:.7rem .35rem 0 0; border:1px solid #355675; color:#c5e7f4; background:#10283e; border-radius:99px; padding:.28rem .63rem; font-size:.72rem; }
    .section-sub { color:#9eb3ca; font-size:.88rem; line-height:1.55; margin:.1rem 0 .8rem; }
    .muted { color:#9eb3ca; }
    .result-chip { display:inline-block; border:1px solid #247c87; background:rgba(16,91,98,.23); color:#a6f2ef; border-radius:12px; padding:.56rem .85rem; font:700 1.35rem 'Space Grotesk',sans-serif; margin:.25rem .3rem .25rem 0; }
    .info-box { border-left:3px solid #39c7aa; background:rgba(17,106,89,.13); padding:.78rem .95rem; border-radius:0 10px 10px 0; color:#c9f5e8; font-size:.86rem; line-height:1.5; }
    .warn-box { border-left:3px solid #e8b94b; background:rgba(123,88,18,.16); padding:.78rem .95rem; border-radius:0 10px 10px 0; color:#fae9b8; font-size:.84rem; line-height:1.52; }
    div[data-testid="stMetric"] { background:rgba(17,32,50,.82); border:1px solid #2b435c; border-radius:14px; padding:.75rem .95rem; }
    div[data-testid="stMetricLabel"] { color:#a9bfd4; }
    div[data-testid="stMetricValue"] { color:#f4f8ff; font-family:'Space Grotesk',sans-serif; min-width:0 !important; white-space:normal !important; overflow:visible !important; text-overflow:clip !important; }
    div[data-testid="stMetricValue"] > div, div[data-testid="stMetricValue"] p { white-space:normal !important; overflow:visible !important; text-overflow:clip !important; overflow-wrap:anywhere !important; word-break:normal !important; line-height:1.15 !important; font-size:clamp(1.15rem,1.7vw,1.75rem) !important; }
    div[data-testid="stMetricLabel"] > div { white-space:normal !important; overflow:visible !important; text-overflow:clip !important; line-height:1.25 !important; }
    .kpi-card { min-height:126px; height:100%; box-sizing:border-box; background:linear-gradient(145deg,rgba(17,36,56,.96),rgba(12,27,44,.94)); border:1px solid #2b4a65; border-radius:16px; padding:1rem 1.05rem .9rem; box-shadow:0 10px 26px rgba(0,0,0,.12); display:flex; flex-direction:column; justify-content:space-between; gap:.42rem; }
    .kpi-label { color:#b7cadd; font-size:.83rem; line-height:1.3; font-weight:600; min-height:2.2em; }
    .kpi-value { color:#f5f8ff; font-family:'Space Grotesk',sans-serif; font-size:clamp(1.35rem,1.8vw,1.85rem); font-weight:700; line-height:1.12; letter-spacing:-.035em; white-space:normal; overflow-wrap:anywhere; }
    .kpi-unit { color:#9fb8cf; font-size:.78rem; line-height:1.25; font-weight:500; }
    .kpi-foot { color:#66dfb5; font-size:.72rem; line-height:1.2; margin-top:.05rem; }
    .water-kpi { border:1px solid #267c83; border-left:4px solid #58d2dc; border-radius:16px; background:linear-gradient(100deg,rgba(13,70,82,.48),rgba(17,35,54,.9)); padding:1rem 1.2rem; margin:.85rem 0 .35rem; display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:1rem; }
    .water-kpi-label { color:#b8d5e2; font-size:.88rem; font-weight:650; margin-bottom:.22rem; }
    .water-kpi-main { color:#f8fbff; font-family:'Space Grotesk',sans-serif; font-size:clamp(1.8rem,2.8vw,2.5rem); font-weight:700; line-height:1.08; letter-spacing:-.035em; }
    .water-kpi-unit { color:#a8d9e0; font-family:'DM Sans',sans-serif; font-size:.95rem; font-weight:600; letter-spacing:0; }
    .water-kpi-side { color:#b8cadd; font-size:.82rem; line-height:1.55; text-align:right; }
    .water-kpi-side strong { color:#78e2c0; font-size:1rem; }
    @media (max-width: 850px) { .brand-logo { min-height:100px; } .hero { min-height:100px; } .water-kpi-side { text-align:left; } }
    
    div.stButton>button[kind="primary"],button[kind="primary"] { background:linear-gradient(90deg,#51d6e5,#67e0c2); color:#06202b; border:0; font-weight:800; min-height:2.7rem; }
    div.stButton>button[kind="primary"]:hover,button[kind="primary"]:hover { background:#a3f2e8; color:#06202b; }
    [data-testid="stNumberInput"] label,[data-testid="stSelectbox"] label,[data-testid="stTextInput"] label,[data-testid="stSlider"] label { color:#dce8f6 !important; font-weight:600; }
    .stTabs [data-baseweb="tab"] { color:#b8cadd; font-weight:700; }
    .stTabs [aria-selected="true"] { color:#67ddeb !important; }
    hr { border-color:#2a4159; }
    footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

header_logo, header_content = st.columns([1.15, 5.0], gap="large")
with header_logo:
    if UCSM_LOGO_PATH.exists():
        logo_encoded = base64.b64encode(UCSM_LOGO_PATH.read_bytes()).decode("ascii")
        st.markdown(
            f'<div class="brand-logo"><img src="data:image/png;base64,{logo_encoded}" '
            'alt="Universidad Católica de Santa María"></div>',
            unsafe_allow_html=True,
        )
with header_content:
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Universidad Católica de Santa María · Ingeniería · Energías renovables</div>
          <div class="hero-title">HYDRO<span>VOLT</span></div>
          <div class="hero-sub">Evaluación preliminar de irrigación fotovoltaica para el Perú. Calcula la demanda de riego, dimensiona el sistema hidráulico, selecciona modelos Pedrollo, compara puntos de operación a distintas frecuencias y estima el generador fotovoltaico.</div>
          <span class="tag">NASA POWER · comunidad AG</span><span class="tag">FAO-56 Penman–Monteith</span><span class="tag">Darcy–Weisbach</span><span class="tag">Colebrook–White</span><span class="tag">Pedrollo · 60 Hz</span><span class="tag">VAN · TIR · FV vs diésel</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ------------------------- Catálogo de regiones -----------------------------
# Coordenadas y altitudes de localidades capitales como valores iniciales.
# El usuario puede reemplazarlos por las coordenadas exactas del predio.
REGIONS: dict[str, dict[str, Any]] = {
    "Amazonas": {"city":"Chachapoyas", "lat":-6.2317, "lon":-77.8690, "elev":2335},
    "Áncash": {"city":"Huaraz", "lat":-9.5278, "lon":-77.5278, "elev":3052},
    "Apurímac": {"city":"Abancay", "lat":-13.6339, "lon":-72.8814, "elev":2377},
    "Arequipa": {"city":"Arequipa", "lat":-16.4090, "lon":-71.5375, "elev":2335},
    "Ayacucho": {"city":"Ayacucho", "lat":-13.1588, "lon":-74.2239, "elev":2761},
    "Cajamarca": {"city":"Cajamarca", "lat":-7.1617, "lon":-78.5128, "elev":2750},
    "Callao": {"city":"Callao", "lat":-12.0566, "lon":-77.1181, "elev":5},
    "Cusco": {"city":"Cusco", "lat":-13.5319, "lon":-71.9675, "elev":3399},
    "Huancavelica": {"city":"Huancavelica", "lat":-12.7869, "lon":-74.9764, "elev":3676},
    "Huánuco": {"city":"Huánuco", "lat":-9.9306, "lon":-76.2422, "elev":1894},
    "Ica": {"city":"Ica", "lat":-14.0678, "lon":-75.7286, "elev":406},
    "Junín": {"city":"Huancayo", "lat":-12.0651, "lon":-75.2049, "elev":3259},
    "La Libertad": {"city":"Trujillo", "lat":-8.1116, "lon":-79.0288, "elev":34},
    "Lambayeque": {"city":"Chiclayo", "lat":-6.7714, "lon":-79.8409, "elev":27},
    "Lima": {"city":"Lima", "lat":-12.0464, "lon":-77.0428, "elev":154},
    "Loreto": {"city":"Iquitos", "lat":-3.7491, "lon":-73.2538, "elev":104},
    "Madre de Dios": {"city":"Puerto Maldonado", "lat":-12.5933, "lon":-69.1891, "elev":183},
    "Moquegua": {"city":"Moquegua", "lat":-17.1983, "lon":-70.9357, "elev":1410},
    "Pasco": {"city":"Cerro de Pasco", "lat":-10.6675, "lon":-76.2567, "elev":4330},
    "Piura": {"city":"Piura", "lat":-5.1945, "lon":-80.6328, "elev":29},
    "Puno": {"city":"Puno", "lat":-15.8402, "lon":-70.0219, "elev":3827},
    "San Martín": {"city":"Moyobamba", "lat":-6.0342, "lon":-76.9717, "elev":860},
    "Tacna": {"city":"Tacna", "lat":-18.0066, "lon":-70.2463, "elev":562},
    "Tumbes": {"city":"Tumbes", "lat":-3.5669, "lon":-80.4515, "elev":7},
    "Ucayali": {"city":"Pucallpa", "lat":-8.3791, "lon":-74.5539, "elev":154},
}

# Catálogo inicial de cultivos representativos por departamento.
# Kc_medio son valores de referencia para pre-dimensionamiento, no una
# certificación de aptitud agronómica. El usuario puede editar el Kc.
CROP_KC = {
    "Arroz": 1.20, "Café": 1.05, "Cacao": 1.05, "Maíz": 1.20,
    "Maíz amarillo duro": 1.20, "Plátano / banano": 1.10, "Yuca": 0.80,
    "Papa": 1.15, "Palta": 0.85, "Espárrago": 0.95, "Mango": 0.85,
    "Limón": 0.70, "Cítricos": 0.70, "Uva / vid": 0.85, "Olivo": 0.70,
    "Orégano": 0.90, "Alfalfa": 1.05, "Quinua": 1.00, "Cebada": 1.15,
    "Avena": 1.15, "Haba": 1.10, "Frijol / menestras": 1.10,
    "Algodón": 1.15, "Caña de azúcar": 1.25, "Cebolla": 1.05,
    "Ajo": 1.00, "Camote": 0.65, "Fresa": 0.85, "Mandarina": 0.70,
    "Manzana": 0.95, "Durazno": 0.90, "Granadilla": 0.95,
    "Piña": 0.30, "Jengibre": 1.00, "Palma aceitera": 1.00,
    "Camu camu": 0.95, "Papaya": 1.00, "Pijuayo": 0.95,
    "Arándano": 0.90, "Granada": 0.85, "Pecano": 0.90,
    "Paprika / ají": 1.05, "Tomate": 1.15, "Hortalizas de hoja": 1.00,
    "Flores": 1.00, "Cañihua": 1.00, "Tuna": 0.55,
}

REGION_CROPS: dict[str, list[str]] = {
    "Amazonas": ["Café", "Cacao", "Arroz", "Maíz", "Plátano / banano", "Yuca"],
    "Áncash": ["Palta", "Papa", "Maíz", "Espárrago", "Mango", "Alfalfa"],
    "Apurímac": ["Papa", "Maíz", "Quinua", "Palta", "Haba", "Alfalfa"],
    "Arequipa": ["Arroz", "Ajo", "Cebolla", "Papa", "Alfalfa", "Palta", "Uva / vid"],
    "Ayacucho": ["Papa", "Maíz", "Quinua", "Palta", "Tuna", "Alfalfa"],
    "Cajamarca": ["Café", "Arroz", "Papa", "Maíz", "Cacao", "Caña de azúcar"],
    "Callao": ["Hortalizas de hoja", "Fresa", "Flores", "Maíz"],
    "Cusco": ["Café", "Cacao", "Papa", "Maíz", "Quinua", "Granadilla", "Palta"],
    "Huancavelica": ["Papa", "Maíz", "Cebada", "Quinua", "Haba", "Alfalfa"],
    "Huánuco": ["Papa", "Café", "Cacao", "Plátano / banano", "Granadilla", "Palta"],
    "Ica": ["Uva / vid", "Espárrago", "Palta", "Algodón", "Granada", "Arándano", "Mandarina", "Pecano"],
    "Junín": ["Café", "Cacao", "Piña", "Plátano / banano", "Papa", "Maíz", "Jengibre"],
    "La Libertad": ["Arroz", "Caña de azúcar", "Espárrago", "Palta", "Arándano", "Maíz", "Uva / vid"],
    "Lambayeque": ["Arroz", "Caña de azúcar", "Mango", "Limón", "Uva / vid", "Palta", "Algodón"],
    "Lima": ["Palta", "Manzana", "Mandarina", "Fresa", "Maíz", "Camote", "Espárrago", "Cítricos"],
    "Loreto": ["Yuca", "Plátano / banano", "Arroz", "Cacao", "Maíz", "Camu camu", "Pijuayo"],
    "Madre de Dios": ["Cacao", "Plátano / banano", "Yuca", "Papaya", "Piña", "Maíz"],
    "Moquegua": ["Palta", "Uva / vid", "Olivo", "Orégano", "Papa", "Alfalfa", "Tuna"],
    "Pasco": ["Café", "Granadilla", "Papa", "Cacao", "Maíz", "Plátano / banano"],
    "Piura": ["Mango", "Limón", "Plátano / banano", "Arroz", "Uva / vid", "Cacao", "Frijol / menestras", "Algodón"],
    "Puno": ["Papa", "Quinua", "Cañihua", "Cebada", "Avena", "Alfalfa", "Haba"],
    "San Martín": ["Café", "Cacao", "Arroz", "Plátano / banano", "Palma aceitera", "Maíz", "Yuca"],
    "Tacna": ["Olivo", "Uva / vid", "Orégano", "Paprika / ají", "Cebolla", "Ajo", "Palta"],
    "Tumbes": ["Arroz", "Plátano / banano", "Limón", "Cacao", "Maíz", "Mango"],
    "Ucayali": ["Palma aceitera", "Cacao", "Plátano / banano", "Yuca", "Papaya", "Maíz", "Camu camu"],
}



# ---------------------- Recomendación de sistemas de riego ------------------
# Eficiencias iniciales de aplicación para predimensionamiento. Son editables:
# la eficiencia real depende de conducción, distribución, suelo, pendiente,
# presión, viento, mantenimiento y manejo del sistema.
IRRIGATION_SYSTEMS: dict[str, dict[str, Any]] = {
    "Inundación controlada / pozas": {
        "eff_pct": 60.0, "range": "50–75 % (referencia orientativa)",
        "description": "El agua se conduce por gravedad y cubre temporalmente unidades niveladas o pozas. En arroz puede manejarse con lámina controlada y periodos de secas intermitentes.",
        "hydraulic": "Generalmente no requiere presión en el campo; la bomba vence desnivel y pérdidas de la conducción hasta la parcela.",
        "alternatives": "Secas intermitentes (manejo del riego) o melgas, según nivelación, suelo y disponibilidad de agua.",
    },
    "Riego por surcos": {
        "eff_pct": 60.0, "range": "45–75 % (referencia orientativa)",
        "description": "El agua avanza por pequeños canales entre hileras. Requiere pendiente suave, caudal de avance controlado y evaluación de infiltración y escorrentía.",
        "hydraulic": "La presión en parcela suele ser baja; se dimensiona la conducción, compuertas o sifones y la cota de entrega.",
        "alternatives": "Goteo o aspersión cuando la topografía, el suelo, el cultivo y la disponibilidad energética lo justifiquen.",
    },
    "Aspersión": {
        "eff_pct": 75.0, "range": "70–85 % (referencia orientativa)",
        "description": "Distribuye agua mediante aspersores que aplican una precipitación artificial. La uniformidad depende del espaciamiento, viento, boquillas y presión.",
        "hydraulic": "Necesita presión de operación en los aspersores; incorporar la presión mínima exigida por el fabricante como carga en el punto de entrega.",
        "alternatives": "Surcos en terrenos apropiados o goteo para reducir mojado de follaje y evaporación.",
    },
    "Goteo": {
        "eff_pct": 90.0, "range": "85–95 % (referencia orientativa)",
        "description": "Aplica agua lentamente y de manera localizada cerca de la zona radicular mediante emisores. Requiere filtración, regulación y lavado de laterales.",
        "hydraulic": "Incorporar presión de entrada requerida por goteros, filtros y reguladores según sus fichas técnicas; revisar uniformidad y pérdidas en laterales.",
        "alternatives": "Microaspersión en determinados frutales y condiciones de suelo.",
    },
    "Microaspersión": {
        "eff_pct": 85.0, "range": "75–90 % (referencia orientativa)",
        "description": "Aplica agua en pequeñas áreas alrededor de cada planta mediante microaspersores. Es frecuente en frutales y plantaciones permanentes.",
        "hydraulic": "Incorporar la presión mínima del microaspersor y las pérdidas de filtros, reguladores y tuberías.",
        "alternatives": "Goteo, según textura del suelo, marco de plantación y manejo agronómico.",
    },
}

# Recomendación inicial por cultivo; no representa una certificación de aptitud.
# La persona usuaria puede cambiar el método en la interfaz.
CROP_IRRIGATION: dict[str, str] = {}
for _crop_name in ["Arroz"]:
    CROP_IRRIGATION[_crop_name] = "Inundación controlada / pozas"
for _crop_name in ["Maíz", "Maíz amarillo duro", "Yuca", "Camote", "Frijol / menestras", "Caña de azúcar"]:
    CROP_IRRIGATION[_crop_name] = "Riego por surcos"
for _crop_name in ["Papa", "Alfalfa", "Quinua", "Cebada", "Avena", "Haba", "Cañihua"]:
    CROP_IRRIGATION[_crop_name] = "Aspersión"
for _crop_name in [
    "Palta", "Café", "Cacao", "Plátano / banano", "Espárrago", "Mango", "Limón", "Cítricos",
    "Uva / vid", "Olivo", "Orégano", "Fresa", "Mandarina", "Manzana", "Durazno", "Granadilla",
    "Piña", "Jengibre", "Palma aceitera", "Camu camu", "Papaya", "Pijuayo", "Arándano", "Granada",
    "Pecano", "Paprika / ají", "Tomate", "Hortalizas de hoja", "Flores", "Tuna", "Cebolla", "Ajo",
]:
    CROP_IRRIGATION[_crop_name] = "Goteo"


MONTHS_ES = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio", "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"]
NASA_API = "https://power.larc.nasa.gov/api/temporal/daily/point"
NASA_PARAMS = "ALLSKY_SFC_SW_DWN,T2M,T2M_MAX,T2M_MIN,T2MDEW,WS2M,PRECTOTCORR"


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


@st.cache_data(ttl=12 * 60 * 60, show_spinner=False)
def fetch_nasa_power(lat: float, lon: float, start_year: int, end_year: int) -> tuple[pd.DataFrame, dict[str, str]]:
    """Descarga una serie diaria puntual desde NASA POWER (comunidad AG)."""
    params = {
        "parameters": NASA_PARAMS,
        "community": "AG",
        "longitude": f"{lon:.5f}",
        "latitude": f"{lat:.5f}",
        "start": f"{start_year}0101",
        "end": f"{end_year}1231",
        "format": "JSON",
        "time-standard": "LST",
    }
    response = requests.get(NASA_API, params=params, timeout=(15, 180), headers={"User-Agent": "HYDROVOLT-Peru/0.1"})
    response.raise_for_status()
    payload = response.json()
    if payload.get("messages"):
        messages = payload.get("messages")
        if isinstance(messages, list) and messages:
            raise RuntimeError("NASA POWER: " + "; ".join(str(x) for x in messages))
    parameters = payload.get("properties", {}).get("parameter", {})
    if not parameters:
        raise RuntimeError("La respuesta de NASA POWER no contiene datos en 'properties.parameter'.")

    def as_series(key: str) -> pd.Series:
        if key not in parameters:
            raise RuntimeError(f"NASA POWER no devolvió el parámetro {key}. Revisa comunidad AG y periodo.")
        return pd.Series(parameters[key], name=key, dtype="float64")

    df = pd.concat([as_series(p) for p in NASA_PARAMS.split(",")], axis=1)
    df.index = pd.to_datetime(df.index, format="%Y%m%d", errors="coerce")
    df.index.name = "Fecha"
    df = df[~df.index.isna()].sort_index()
    df = df.replace([-999, -999.0, -9999, -9999.0], np.nan)
    df = df.dropna(subset=["ALLSKY_SFC_SW_DWN", "T2M_MAX", "T2M_MIN", "T2M", "T2MDEW", "WS2M"])
    if df.empty:
        raise RuntimeError("NASA POWER devolvió una serie vacía o todos los valores son faltantes para esta ubicación/periodo.")

    # Metadatos/unidades informados por el encabezado de NASA POWER.
    meta = payload.get("header", {}).get("parameters", {}) or payload.get("parameters", {}) or {}
    units: dict[str, str] = {}
    for key in NASA_PARAMS.split(","):
        item = meta.get(key, {}) if isinstance(meta, dict) else {}
        units[key] = str(item.get("units", "")) if isinstance(item, dict) else ""
    return df, units


def saturation_vapour_pressure(temp_c: float | np.ndarray) -> float | np.ndarray:
    return 0.6108 * np.exp((17.27 * temp_c) / (temp_c + 237.3))


def extraterrestrial_radiation_mj(latitude_deg: float, day_of_year: int) -> float:
    """Radiación extraterrestre diaria Ra, FAO-56, en MJ/m²/día."""
    lat = math.radians(latitude_deg)
    dr = 1 + 0.033 * math.cos(2 * math.pi * day_of_year / 365)
    delta = 0.409 * math.sin(2 * math.pi * day_of_year / 365 - 1.39)
    arg = -math.tan(lat) * math.tan(delta)
    ws = math.acos(max(-1.0, min(1.0, arg)))
    gsc = 0.0820
    return (24 * 60 / math.pi) * gsc * dr * (ws * math.sin(lat) * math.sin(delta) + math.cos(lat) * math.cos(delta) * math.sin(ws))


def compute_fao56_eto(df: pd.DataFrame, latitude_deg: float, altitude_m: float, solar_units: str = "") -> pd.DataFrame:
    """Calcula ETo diaria FAO-56 Penman-Monteith con variables de NASA POWER."""
    out = df.copy()
    # NASA AG suele reportar radiación en MJ/m²/día; se respeta la unidad declarada.
    raw_rs = out["ALLSKY_SFC_SW_DWN"].astype(float)
    units = (solar_units or "").lower().replace(" ", "")
    if "kwh" in units or "kw-hr" in units or "kwh" in units:
        rs_mj = raw_rs * 3.6
    elif "mj" in units:
        rs_mj = raw_rs
    else:
        # Respaldo por magnitud si la API no entrega el metadato de unidades.
        rs_mj = raw_rs * 3.6 if float(raw_rs.median()) < 10 else raw_rs
    out["Radiacion_kWh_m2_dia"] = rs_mj / 3.6

    tmax = out["T2M_MAX"].astype(float)
    tmin = out["T2M_MIN"].astype(float)
    tmean = out["T2M"].astype(float)
    tdew = out["T2MDEW"].astype(float)
    u2 = out["WS2M"].astype(float).clip(lower=0.1)
    rs = rs_mj.clip(lower=0)

    # Presión atmosférica (kPa) y constante psicrométrica.
    p_atm = 101.3 * (((293.0 - 0.0065 * max(0.0, altitude_m)) / 293.0) ** 5.26)
    gamma = 0.000665 * p_atm
    es = (saturation_vapour_pressure(tmax) + saturation_vapour_pressure(tmin)) / 2.0
    ea = saturation_vapour_pressure(tdew)
    delta = 4098.0 * saturation_vapour_pressure(tmean) / np.power(tmean + 237.3, 2)

    j = out.index.dayofyear.to_numpy()
    ra = np.array([extraterrestrial_radiation_mj(latitude_deg, int(d)) for d in j], dtype=float)
    rso = (0.75 + 2e-5 * max(0.0, altitude_m)) * ra
    rns = (1 - 0.23) * rs
    ratio = np.divide(rs, rso, out=np.zeros_like(rs, dtype=float), where=rso > 0)
    ratio = np.clip(ratio, 0, 1.0)
    sigma = 4.903e-9
    tmax_k = tmax + 273.16
    tmin_k = tmin + 273.16
    cloudiness_factor = np.clip(1.35 * ratio - 0.35, 0.0, 1.0)
    rnl = sigma * ((np.power(tmax_k, 4) + np.power(tmin_k, 4)) / 2) * (0.34 - 0.14 * np.sqrt(np.maximum(ea, 0))) * cloudiness_factor
    rn = rns - rnl
    g = 0.0
    eto = (0.408 * delta * (rn - g) + gamma * (900 / (tmean + 273.0)) * u2 * (es - ea)) / (delta + gamma * (1 + 0.34 * u2))
    out["ETo_mm_dia"] = np.maximum(0, eto)
    out["ETc_mm_dia_ref"] = out["ETo_mm_dia"]
    out["Mes"] = out.index.month
    return out


CRANE_FT_TABLE = [
    # Crane F.T. 410M, Apéndice A, tabla A-24 (página A-46).
    # f_T para tubería comercial nueva de acero en turbulencia completa.
    {"label": "15 mm", "representative_mm": 15.0, "fT": 0.027},
    {"label": "20 mm", "representative_mm": 20.0, "fT": 0.025},
    {"label": "25 mm", "representative_mm": 25.0, "fT": 0.023},
    {"label": "32 mm", "representative_mm": 32.0, "fT": 0.022},
    {"label": "40 mm", "representative_mm": 40.0, "fT": 0.021},
    {"label": "50 mm", "representative_mm": 50.0, "fT": 0.019},
    {"label": "65–80 mm", "representative_mm": 72.5, "fT": 0.018},
    {"label": "100 mm", "representative_mm": 100.0, "fT": 0.017},
    {"label": "125 mm", "representative_mm": 125.0, "fT": 0.016},
    {"label": "150 mm", "representative_mm": 150.0, "fT": 0.015},
    {"label": "200–250 mm", "representative_mm": 225.0, "fT": 0.014},
    {"label": "300–400 mm", "representative_mm": 350.0, "fT": 0.013},
    {"label": "450–600 mm", "representative_mm": 525.0, "fT": 0.012},
]

def colebrook_friction_factor(reynolds: float, relative_roughness: float) -> float:
    """Factor Darcy: 64/Re en laminar, Colebrook-White en turbulento.

    En el intervalo 2 000 <= Re < 4 000 se interpola entre las ramas
    laminar y turbulenta, siguiendo la zona crítica indicada por Crane.
    La rama turbulenta se resuelve con bisección directamente sobre
    la ecuación implícita de Colebrook-White.
    """
    if reynolds <= 0:
        return 0.0

    rr = max(0.0, float(relative_roughness))
    if reynolds < 2000.0:
        return 64.0 / reynolds

    def colebrook_residual(f: float) -> float:
        root_f = math.sqrt(max(f, 1e-14))
        argument = rr / 3.7 + 2.51 / (reynolds * root_f)
        return 1.0 / root_f + 2.0 * math.log10(max(argument, 1e-30))

    # Colebrook tiene una raíz positiva dentro de este intervalo físico
    # para los rangos habituales de tuberías hidráulicas comerciales.
    low, high = 1e-5, 1.0
    f_low, f_high = colebrook_residual(low), colebrook_residual(high)
    if f_low * f_high > 0:
        raise ValueError("No se pudo acotar la solución de Colebrook-White; revisa Re y rugosidad.")

    for _ in range(120):
        mid = 0.5 * (low + high)
        f_mid = colebrook_residual(mid)
        if abs(f_mid) < 1e-12 or (high - low) < 1e-12:
            f_turbulent = mid
            break
        if f_low * f_mid > 0:
            low, f_low = mid, f_mid
        else:
            high, f_high = mid, f_mid
    else:
        f_turbulent = 0.5 * (low + high)

    if reynolds >= 4000.0:
        return f_turbulent

    # Zona de transición: resultado aproximado, no un régimen estable.
    f_laminar = 64.0 / reynolds
    weight = (reynolds - 2000.0) / 2000.0
    return (1.0 - weight) * f_laminar + weight * f_turbulent


def crane_reference_size_for_diameter(diameter_mm: float) -> dict[str, Any]:
    """Estima automáticamente el grupo f_T de Crane según D interno.

    Crane organiza la tabla A-46 por diámetros nominales, mientras que el
    usuario introduce el diámetro interior real. Como ese dato por sí solo
    no identifica inequívocamente DN/OD/serie, se adopta el grupo tabulado
    cuyo diámetro representativo es el más cercano. La interfaz lo informa
    como estimación, no como equivalencia dimensional exacta.
    """
    if not math.isfinite(float(diameter_mm)) or float(diameter_mm) <= 0:
        raise ValueError("El diámetro interior debe ser mayor que cero.")
    selected = min(CRANE_FT_TABLE, key=lambda row: abs(row["representative_mm"] - float(diameter_mm)))
    result = dict(selected)
    result["within_nominal_range"] = 15.0 <= float(diameter_mm) <= 600.0
    return result


def crane_elbow_coefficients(f_t: float) -> dict[str, float]:
    """K para codos estándar Crane A-49, a partir del f_T de A-46."""
    return {
        "K90_standard": 30.0 * float(f_t),
        "K45_standard": 16.0 * float(f_t),
        "fT_Crane": float(f_t),
    }

def calculate_pv_module_count(
    q_m3h: float,
    head_m: float,
    pump_efficiency: float,
    motor_efficiency: float,
    drive_efficiency: float,
    pumping_hours_day: float,
    hsp_h_day: float,
    performance_ratio: float,
    panel_power_wp: float,
    start_factor: float,
    number_of_pumps: int,
    area_ha: float,
) -> dict[str, float | int]:
    """Pre-dimensiona el generador FV por energía diaria y comprueba el pico.

    El conteo recomendado se basa en energía diaria. El criterio heredado
    (máximo entre potencia FV requerida y potencia de arranque simplificada)
    queda disponible como comparación, no como verificación del inversor.
    """
    vals = [q_m3h, head_m, pump_efficiency, motor_efficiency, drive_efficiency,
            pumping_hours_day, hsp_h_day, performance_ratio, panel_power_wp,
            start_factor, number_of_pumps, area_ha]
    if not all(math.isfinite(float(v)) for v in vals):
        raise ValueError("Todos los datos del dimensionamiento deben ser números finitos.")
    if q_m3h <= 0 or head_m <= 0:
        raise ValueError("El caudal y la altura manométrica deben ser mayores que cero.")
    if not (0 < pump_efficiency <= 1 and 0 < motor_efficiency <= 1 and 0 < drive_efficiency <= 1):
        raise ValueError("Las eficiencias de bomba, motor y accionamiento deben estar entre 0 y 100 %.")
    if pumping_hours_day <= 0 or hsp_h_day <= 0 or panel_power_wp <= 0 or area_ha <= 0:
        raise ValueError("Horas de bombeo, HSP, potencia del panel y área deben ser mayores que cero.")
    if not (0 < performance_ratio <= 1) or start_factor < 1 or number_of_pumps < 1:
        raise ValueError("PR debe estar entre 0 y 100 %, factor de arranque >= 1 y bombas >= 1.")

    rho = 1000.0  # kg/m³, agua cerca de temperatura ambiente (pre-dimensionamiento)
    g = 9.80665
    q_m3s = q_m3h / 3600.0
    p_hyd_kw = rho * g * q_m3s * head_m / 1000.0
    p_shaft_kw = p_hyd_kw / pump_efficiency
    p_motor_kw = p_shaft_kw / motor_efficiency
    p_input_kw = p_motor_kw / drive_efficiency
    daily_energy_kwh = p_input_kw * pumping_hours_day

    p_fv_required_kwp = daily_energy_kwh / (hsp_h_day * performance_ratio)
    start_power_total_kw = p_input_kw * start_factor

    # Se supone reparto uniforme de carga entre bombas idénticas en paralelo.
    p_fv_per_pump_kwp = p_fv_required_kwp / number_of_pumps
    p_start_per_pump_kw = start_power_total_kw / number_of_pumps
    panels_energy_per_pump = math.ceil(p_fv_per_pump_kwp * 1000.0 / panel_power_wp)
    panels_legacy_per_pump = math.ceil(max(p_fv_per_pump_kwp, p_start_per_pump_kw) * 1000.0 / panel_power_wp)

    return {
        "p_hyd_kw": p_hyd_kw,
        "p_shaft_kw": p_shaft_kw,
        "p_motor_kw": p_motor_kw,
        "p_input_kw": p_input_kw,
        "daily_energy_kwh": daily_energy_kwh,
        "p_fv_required_kwp": p_fv_required_kwp,
        "start_power_total_kw": start_power_total_kw,
        "p_fv_per_pump_kwp": p_fv_per_pump_kwp,
        "p_start_per_pump_kw": p_start_per_pump_kw,
        "panels_energy_per_pump": panels_energy_per_pump,
        "panels_energy_total": panels_energy_per_pump * number_of_pumps,
        "panels_legacy_per_pump": panels_legacy_per_pump,
        "panels_legacy_total": panels_legacy_per_pump * number_of_pumps,
        "panels_energy_per_ha": (panels_energy_per_pump * number_of_pumps) / area_ha,
        "panels_legacy_per_ha": (panels_legacy_per_pump * number_of_pumps) / area_ha,
        "installed_energy_kwp": panels_energy_per_pump * number_of_pumps * panel_power_wp / 1000.0,
        "installed_legacy_kwp": panels_legacy_per_pump * number_of_pumps * panel_power_wp / 1000.0,
    }


def system_head_curve(
    q_m3h_values: np.ndarray,
    static_head_m: float,
    pipe_length_m: float,
    diameter_m: float,
    roughness_m: float,
    k_total: float,
    water_temp_c: float = 20.0,
) -> pd.DataFrame:
    """Curva del sistema H(Q): Darcy-Weisbach + pérdidas en codos Crane."""
    t = float(np.clip(water_temp_c, 0, 100))
    rho = 1000.0 * (1 - ((t + 288.9414) / (508929.2 * (t + 68.12963))) * (t - 3.9863) ** 2)
    mu = 2.414e-5 * (10 ** (247.8 / (t + 133.15)))  # Pa·s
    area = math.pi * diameter_m**2 / 4
    rows = []
    for q_m3h in q_m3h_values:
        q_m3s = max(0.0, float(q_m3h)) / 3600.0
        velocity = q_m3s / area if q_m3s > 0 else 0.0
        re = rho * velocity * diameter_m / mu if velocity > 0 else 0.0
        f = colebrook_friction_factor(re, roughness_m / diameter_m) if re > 0 else 0.0
        velocity_head = velocity**2 / (2 * 9.80665)
        hf = f * (pipe_length_m / diameter_m) * velocity_head if re > 0 else 0.0
        h_elbows = max(0.0, k_total) * velocity_head
        h_total = static_head_m + hf + h_elbows
        if re < 2000:
            regime = "Laminar"
        elif re < 4000:
            regime = "Transición (estimación interpolada)"
        else:
            regime = "Turbulento (Colebrook–White)"
        rows.append({
            "Q_m3_h": float(q_m3h), "H_m": h_total, "Velocidad_m_s": velocity,
            "Reynolds": re, "f_Darcy": f, "Regimen": regime,
            "Perdida_mayor_m": hf, "Perdida_codos_m": h_elbows,
            "K_codos_total": max(0.0, k_total), "H_estatica_m": static_head_m,
        })
    return pd.DataFrame(rows)


# -------------------------- Estado de la aplicación -------------------------
for key, default in {
    "nasa_df": None,
    "nasa_units": {},
    "irrigation_daily_volume": None,
    "irrigation_q_m3h": None,
    "project_hectares": 1.0,
    "pumping_hours_day": 6.0,
    "pv_result": None,
    "last_location_key": None,
    "selected_pump_operating_point": None,
    "pump_selection_signature": None,
    "pump_rank_cache_signature": None,
    "pump_rank_cache": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ------------------------------- Sidebar ------------------------------------
with st.sidebar:
    if UCSM_LOGO_PATH.exists():
        st.image(str(UCSM_LOGO_PATH), width=185)
        st.markdown("<div style='height:1px;background:#3a4a59;margin:.2rem 0 1rem'></div>", unsafe_allow_html=True)
    st.markdown("### 📍 Ubicación del proyecto")
    region = st.selectbox("Departamento", list(REGIONS.keys()), index=list(REGIONS.keys()).index("Moquegua"))
    default_loc = REGIONS[region]
    locality = st.text_input("Provincia / distrito / localidad", value=default_loc["city"])
    edit_coords = st.checkbox("Editar coordenadas y altitud del predio", value=False)
    if edit_coords:
        lat = st.number_input("Latitud (°; sur negativa)", min_value=-18.5, max_value=0.0, value=float(default_loc["lat"]), step=0.0001, format="%.4f")
        lon = st.number_input("Longitud (°; oeste negativa)", min_value=-82.0, max_value=-68.0, value=float(default_loc["lon"]), step=0.0001, format="%.4f")
        altitude = st.number_input("Altitud del predio (m s. n. m.)", min_value=0.0, max_value=6000.0, value=float(default_loc["elev"]), step=10.0)
    else:
        lat, lon, altitude = float(default_loc["lat"]), float(default_loc["lon"]), float(default_loc["elev"])
        st.caption(f"Coordenada inicial: {lat:.4f}, {lon:.4f} · {altitude:.0f} m s. n. m.")
    st.markdown("---")
    st.markdown("### ☀️ Periodo NASA POWER")
    years_col1, years_col2 = st.columns(2)
    with years_col1:
        start_year = st.number_input("Año inicial", min_value=1981, max_value=2025, value=2001, step=1)
    with years_col2:
        end_year = st.number_input("Año final", min_value=1981, max_value=2025, value=2025, step=1)
    st.caption("Por defecto: 2001–2025 (25 años completos). Puedes cambiar el periodo.")
    download_nasa = st.button("CONSULTAR NASA POWER", type="primary", use_container_width=True)

if start_year > end_year:
    st.error("El año inicial debe ser menor o igual que el año final.")
    st.stop()

location_key = (region, locality, round(lat, 4), round(lon, 4), int(altitude), int(start_year), int(end_year))
if st.session_state.last_location_key != location_key:
    # No borrar el cache de NASA global, solo evitar que se use el resultado
    # previo como si perteneciera a otra localidad.
    st.session_state.last_location_key = location_key
    st.session_state.nasa_df = None
    st.session_state.nasa_units = {}
    st.session_state.pv_result = None
    st.session_state.hydraulic_design = None
    st.session_state.selected_pump_operating_point = None
    st.session_state.pv_result = None
    st.session_state.pop("hydraulic_curve", None)

if download_nasa:
    try:
        with st.spinner("Consultando la serie diaria de NASA POWER. Para un periodo de 25 años puede tardar un poco..."):
            nasa_raw, nasa_units = fetch_nasa_power(float(lat), float(lon), int(start_year), int(end_year))
            nasa_processed = compute_fao56_eto(nasa_raw, float(lat), float(altitude), nasa_units.get("ALLSKY_SFC_SW_DWN", ""))
            st.session_state.nasa_df = nasa_processed
            st.session_state.nasa_units = nasa_units
            st.session_state.last_location_key = location_key
            st.session_state.pv_result = None
        st.success(f"NASA POWER: se descargaron {len(nasa_processed):,} días válidos para {locality}, {region}.")
    except requests.RequestException as exc:
        st.error(f"No se pudo conectar con NASA POWER: {exc}. Verifica tu conexión y vuelve a consultar.")
    except Exception as exc:
        st.error(f"No se pudo procesar la respuesta de NASA POWER: {exc}")

# --------------------------------- Tabs --------------------------------------
tab_agro, tab_hydraulic, tab_pv, tab_econ, tab_method = st.tabs([
    "🌱 Agricultura y NASA POWER",
    "💧 Sistema de bombeo",
    "☀️ Número de paneles FV",
    "💰 Viabilidad económica",
    "📘 Metodología y fuentes",
])

# ============================ TAB 1: AGRICULTURA =============================
with tab_agro:
    st.markdown("## Demanda de agua del cultivo")
    st.markdown('<div class="section-sub">Los cultivos que aparecen cambian según el departamento. La radiación y las variables meteorológicas se consultan para las coordenadas del predio en NASA POWER; no se asigna un promedio único a todo el departamento.</div>', unsafe_allow_html=True)

    crop_options = REGION_CROPS[region]
    crop_col, area_col, month_col = st.columns([1.35, 0.8, 1.0])
    with crop_col:
        crop = st.selectbox("Cultivo de referencia para la región", crop_options)
    with area_col:
        hectares = st.number_input("Superficie agrícola (ha)", min_value=1.0, max_value=10.0, value=1.0, step=0.5)
        previous_area = float(st.session_state.get("project_hectares", 1.0))
        if abs(previous_area - float(hectares)) > 1e-9:
            st.session_state.pv_result = None
        st.session_state.project_hectares = float(hectares)
    with month_col:
        selected_month = st.selectbox("Mes de evaluación", MONTHS_ES, index=6)
        st.session_state.selected_month = selected_month

    recommended_irrigation = CROP_IRRIGATION.get(crop, "Goteo")
    irr_col, eta_col = st.columns([1.45, 0.8])
    with irr_col:
        irrigation_method = st.selectbox(
            "Sistema de riego recomendado (editable)",
            list(IRRIGATION_SYSTEMS.keys()),
            index=list(IRRIGATION_SYSTEMS.keys()).index(recommended_irrigation),
            key=f"irrigation_method_{crop}",
        )
    method_info = IRRIGATION_SYSTEMS[irrigation_method]
    eta_key = f"irrigation_eff_{crop}_{irrigation_method}"
    with eta_col:
        irrigation_eff_pct = st.number_input(
            "Eficiencia de aplicación (%)",
            min_value=30.0, max_value=100.0,
            value=float(method_info["eff_pct"]), step=1.0, key=eta_key,
            help="Valor inicial orientativo editable. Para diseño final debe determinarse la eficiencia real de conducción, distribución y aplicación.",
        )
        irrigation_eff = float(irrigation_eff_pct) / 100.0

    is_recommended = irrigation_method == recommended_irrigation
    rec_status = "Coincide con la recomendación inicial" if is_recommended else f"Método alternativo seleccionado; recomendación inicial: {recommended_irrigation}"
    st.markdown(
        f'<div class="info-box"><b>Recomendación para {crop}: {recommended_irrigation}.</b> '
        f'{method_info["description"]}<br><b>Eficiencia inicial:</b> {method_info["eff_pct"]:.0f}% '
        f'({method_info["range"]}). <b>Implicación hidráulica:</b> {method_info["hydraulic"]}<br>'
        f'<span style="color:#9eb3ca">{rec_status}. Alternativas: {method_info["alternatives"]}</span></div>',
        unsafe_allow_html=True,
    )
    st.session_state.selected_irrigation_method = irrigation_method
    st.session_state.irrigation_efficiency = irrigation_eff

    kc_col, note_col = st.columns([0.8, 2.2])
    with kc_col:
        kc_default = CROP_KC.get(crop, 1.0)
        kc_value = st.number_input("Kc de diseño (editable)", min_value=0.1, max_value=2.0, value=float(kc_default), step=0.05, format="%.2f", help="Valor inicial orientativo para etapa media. Ajusta según variedad, cobertura, clima y calendario fenológico.")
    with note_col:
        st.markdown(f'<div class="warn-box"><b>Catálogo regional preliminar</b><br>{crop} se incluye como cultivo representativo para {region}. El Kc inicial mostrado corresponde a una referencia de etapa media y puede editarse. La lista no sustituye un estudio de aptitud de suelo, clima, agua ni datos estadísticos distritales.</div>', unsafe_allow_html=True)

    st.markdown("### Precipitación efectiva (P_eff)")
    peff_col, peff_factor_col = st.columns([1.4, 0.8])
    with peff_col:
        peff_mode = st.selectbox(
            "Tratamiento de la precipitación efectiva",
            ["No descontar (P_eff = 0)", "Estimar desde NASA POWER", "Ingresar P_eff manual"],
            index=0,
            help="El informe descuenta P_eff de ETc. La fracción efectiva de lluvia no es universal; debe ajustarse al suelo, pendiente y método de riego.",
        )
    with peff_factor_col:
        if peff_mode == "Estimar desde NASA POWER":
            peff_factor_pct = st.number_input("Fracción efectiva de lluvia (%)", min_value=0.0, max_value=100.0, value=70.0, step=5.0)
            manual_peff = 0.0
        elif peff_mode == "Ingresar P_eff manual":
            manual_peff = st.number_input("P_eff manual (mm/día)", min_value=0.0, max_value=100.0, value=0.0, step=0.1)
            peff_factor_pct = 0.0
        else:
            manual_peff = 0.0
            peff_factor_pct = 0.0

    nasa_df = st.session_state.nasa_df
    if nasa_df is None:
        st.markdown('<div class="result-placeholder">', unsafe_allow_html=True)
        st.markdown("**Aún no se han consultado los datos climáticos.**\n\nSelecciona el departamento y la localidad en el panel izquierdo, confirma las coordenadas del predio y pulsa **CONSULTAR NASA POWER**.")
        st.markdown('</div>', unsafe_allow_html=True)
        st.info("La consulta requiere conexión a Internet en el equipo donde ejecutes la aplicación.")
    else:
        # Agrupación climatológica por mes para el periodo solicitado.
        monthly = nasa_df.groupby("Mes").agg(
            Radiacion_kWh_m2_dia=("Radiacion_kWh_m2_dia", "mean"),
            ETo_mm_dia=("ETo_mm_dia", "mean"),
            T2M=("T2M", "mean"),
            T2M_MAX=("T2M_MAX", "mean"),
            T2M_MIN=("T2M_MIN", "mean"),
            WS2M=("WS2M", "mean"),
            PRECTOTCORR=("PRECTOTCORR", "mean"),
        ).reindex(range(1, 13))
        month_num = MONTHS_ES.index(selected_month) + 1
        row = monthly.loc[month_num]
        eto = float(row["ETo_mm_dia"])
        etc = eto * float(kc_value)
        precip_value = float(row.get("PRECTOTCORR", 0.0))
        precip_mean = max(0.0, precip_value) if math.isfinite(precip_value) else 0.0
        if peff_mode == "Estimar desde NASA POWER":
            peff = precip_mean * float(peff_factor_pct) / 100.0
        elif peff_mode == "Ingresar P_eff manual":
            peff = float(manual_peff)
        else:
            peff = 0.0
        dnet = max(0.0, etc - peff)
        dbruta = dnet / irrigation_eff
        # 1 mm sobre 1 ha = 10 m³.
        gross_volume_ha = dbruta * 10.0
        gross_daily_volume = gross_volume_ha * float(hectares)
        agro_signature = (
            region, crop, float(hectares), selected_month, float(kc_value), irrigation_method,
            float(irrigation_eff), peff_mode, round(float(peff), 6),
            round(float(lat), 5), round(float(lon), 5), int(start_year), int(end_year),
        )
        if st.session_state.get("agro_signature") != agro_signature:
            st.session_state.hydraulic_design = None
            st.session_state.pop("hydraulic_curve", None)
            st.session_state.pv_result = None
            st.session_state.agro_signature = agro_signature
        st.session_state.irrigation_daily_volume = gross_daily_volume

        # Demanda bruta de los 12 meses [m³/mes] para la evaluación económica (v1.5.1).
        # V_m = max(0, ETo_m·Kc − Peff_m) / η · 10 m³/(mm·ha) · A · días_m
        month_days = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=float)
        eto_m = monthly["ETo_mm_dia"].to_numpy(dtype=float)
        precip_m = np.clip(np.nan_to_num(monthly["PRECTOTCORR"].to_numpy(dtype=float)), 0.0, None)
        if peff_mode == "Estimar desde NASA POWER":
            peff_m = precip_m * float(peff_factor_pct) / 100.0
        elif peff_mode == "Ingresar P_eff manual":
            peff_m = np.full(12, float(manual_peff))
        else:
            peff_m = np.zeros(12)
        dnet_m = np.maximum(0.0, np.nan_to_num(eto_m) * float(kc_value) - peff_m)
        monthly_gross_volume = dnet_m / irrigation_eff * 10.0 * float(hectares) * month_days
        st.session_state.monthly_gross_volume_m3 = [float(v) for v in monthly_gross_volume]
        critical_month = int(np.argmax(dnet_m)) + 1
        if critical_month != month_num:
            st.caption(f"Nota: el mes de mayor demanda neta es {MONTHS_ES[critical_month - 1]} "
                       f"({dnet_m[critical_month - 1]:.2f} mm/día). Para dimensionar conviene usar el mes crítico.")
        st.session_state.irrigation_q_m3h = None
        st.session_state.selected_crop = crop
        st.session_state.selected_irrigation_method = irrigation_method
        st.session_state.irrigation_efficiency = irrigation_eff
        st.session_state.crop_kc = float(kc_value)
        st.session_state.peff_mm_day = peff

        # Indicadores con unidades independientes: evita truncamiento y puntos suspensivos.
        kpi_cols = st.columns(4, gap="medium")
        kpi_data = [
            ("Radiación media diaria", f"{float(row['Radiacion_kWh_m2_dia']):.2f}", "kWh/m²/día", "NASA POWER · GHI"),
            ("ETo de referencia", f"{eto:.2f}", "mm/día", "FAO-56 Penman–Monteith"),
            ("ETc del cultivo", f"{etc:.2f}", "mm/día", f"Kc de diseño = {kc_value:.2f}"),
            ("P_eff descontada", f"{peff:.2f}", "mm/día", "Precipitación efectiva"),
        ]
        for col, (label, value, unit, foot) in zip(kpi_cols, kpi_data):
            with col:
                st.markdown(
                    f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
                    f'<div class="kpi-value">{value}</div><div class="kpi-unit">{unit}</div>'
                    f'<div class="kpi-foot">{foot}</div></div>',
                    unsafe_allow_html=True,
                )
        st.markdown(
            f'<div class="water-kpi"><div><div class="water-kpi-label">Agua bruta requerida para el predio</div>'
            f'<div class="water-kpi-main">{gross_daily_volume:,.1f} <span class="water-kpi-unit">m³/día</span></div></div>'
            f'<div class="water-kpi-side">Demanda específica<br><strong>{gross_volume_ha:,.1f} m³/ha·día</strong><br>'
            f'Superficie evaluada: {hectares:.2f} ha</div></div>',
            unsafe_allow_html=True,
        )
        st.caption(f"Sistema aplicado: {irrigation_method} · eficiencia de aplicación: {irrigation_eff_pct:.0f}% · lámina neta: {dnet:.2f} mm/día · lámina bruta: {dbruta:.2f} mm/día · precipitación NASA promedio: {precip_mean:.2f} mm/día")

        chart1, chart2 = st.columns(2, gap="large")
        with chart1:
            fig_rad = go.Figure()
            fig_rad.add_trace(go.Bar(x=MONTHS_ES, y=monthly["Radiacion_kWh_m2_dia"], name="Radiación NASA", marker_color="#58c9df"))
            fig_rad.update_layout(title="Radiación solar media diaria por mes · NASA POWER", yaxis_title="kWh/m²/día", xaxis_title="Mes", height=360, template="plotly_dark", margin=dict(l=20,r=20,t=55,b=25), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(10,24,39,.55)")
            fig_rad.add_vline(x=month_num - 1, line_dash="dot", line_color="#f4c95d", line_width=2)
            st.plotly_chart(fig_rad, use_container_width=True)
        with chart2:
            fig_eto = go.Figure()
            fig_eto.add_trace(go.Scatter(x=MONTHS_ES, y=monthly["ETo_mm_dia"], name="ETo", mode="lines+markers", line=dict(color="#f4c95d", width=3)))
            fig_eto.add_trace(go.Scatter(x=MONTHS_ES, y=monthly["ETo_mm_dia"] * kc_value, name="ETc estimada", mode="lines+markers", line=dict(color="#6bddb6", width=3)))
            fig_eto.update_layout(title="Evapotranspiración media diaria", yaxis_title="mm/día", xaxis_title="Mes", height=360, template="plotly_dark", margin=dict(l=20,r=20,t=55,b=25), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(10,24,39,.55)", legend=dict(orientation="h",y=-.22))
            st.plotly_chart(fig_eto, use_container_width=True)

        # Demanda de agua en función de superficie.
        hectares_x = np.arange(1, 11, dtype=float)
        volume_y = gross_volume_ha * hectares_x
        fig_water = go.Figure()
        fig_water.add_trace(go.Scatter(x=hectares_x, y=volume_y, mode="lines+markers", name="Demanda diaria", line=dict(color="#63d7e8", width=3)))
        fig_water.add_trace(go.Scatter(x=[hectares], y=[gross_daily_volume], mode="markers", name="Superficie ingresada", marker=dict(color="#ff6b6b", size=13, line=dict(color="white",width=1))))
        fig_water.update_layout(title="Superficie agrícola vs. volumen diario de riego", xaxis_title="Superficie (ha)", yaxis_title="Volumen bruto (m³/día)", height=330, template="plotly_dark", margin=dict(l=20,r=20,t=55,b=25), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(10,24,39,.55)")
        st.plotly_chart(fig_water, use_container_width=True)

        summary_left, summary_right = st.columns([1, 1])
        with summary_left:
            st.markdown("#### Datos del punto consultado")
            st.write(f"**Región:** {region}")
            st.write(f"**Localidad indicada:** {locality}")
            st.write(f"**Coordenadas:** {lat:.4f}°, {lon:.4f}°")
            st.write(f"**Altitud empleada:** {altitude:.0f} m s. n. m.")
            st.write(f"**Periodo histórico:** {start_year}–{end_year}")
            st.write(f"**Cultivo:** {crop}")
            st.write(f"**Sistema de riego:** {irrigation_method}")
            st.write(f"**Eficiencia aplicada:** {irrigation_eff_pct:.0f}%")
            st.write(f"**Días válidos recibidos:** {len(nasa_df):,}")
        with summary_right:
            st.markdown("#### Descarga de datos")
            output = nasa_df.copy().reset_index().rename(columns={
                "ALLSKY_SFC_SW_DWN": "ALLSKY_SFC_SW_DWN_original",
                "T2M": "Temperatura_media_C", "T2M_MAX": "Temperatura_max_C",
                "T2M_MIN": "Temperatura_min_C", "T2MDEW": "Punto_rocio_C",
                "WS2M": "Viento_2m_m_s", "PRECTOTCORR": "Precipitacion_mm_dia",
                "ETo_mm_dia": "ETo_FAO56_mm_dia", "Radiacion_kWh_m2_dia": "Radiacion_kWh_m2_dia",
            })
            st.download_button("DESCARGAR SERIE NASA POWER (CSV)", data=output.to_csv(index=False).encode("utf-8-sig"), file_name=f"NASA_POWER_{region.replace(' ','_')}_{start_year}_{end_year}.csv", mime="text/csv", use_container_width=True)
            monthly_export = monthly.copy().reset_index(names="Mes_numero")
            monthly_export["Mes"] = monthly_export["Mes_numero"].map(dict(enumerate(MONTHS_ES, start=1)))
            st.download_button("DESCARGAR RESUMEN MENSUAL (CSV)", data=monthly_export.to_csv(index=False).encode("utf-8-sig"), file_name=f"Resumen_mensual_{region.replace(' ','_')}.csv", mime="text/csv", use_container_width=True)

        st.markdown('<div class="warn-box"><b>Alcance del balance hídrico:</b> ETc = ETo × Kc; la lámina neta es max(0, ETc − P_eff) y la lámina bruta es d_net / eficiencia. Cuando se estima P_eff con NASA POWER se aplica una fracción editable a la precipitación media diaria del mes; esto es una aproximación y no sustituye un balance de lluvia efectiva basado en suelo y manejo. No se incorporan todavía textura de suelo, profundidad radicular, fracción de agotamiento, calendario fenológico ni lavado de sales. Los Kc son valores de etapa media orientativos.</div>', unsafe_allow_html=True)

# ============================= TAB 2: HIDRÁULICA ============================
with tab_hydraulic:
    st.markdown("## Selección de bomba y punto de funcionamiento")
    st.markdown('<div class="section-sub">Calcula la curva del sistema con Darcy–Weisbach y pérdidas en codos Crane. HYDROVOLT selecciona una sola bomba a 60 Hz y, para esa misma bomba, busca la menor frecuencia que todavía satisface simultáneamente el caudal y la altura requeridos. También compara la potencia estimada frente al funcionamiento a 60 Hz.</div>', unsafe_allow_html=True)
    current_method = st.session_state.get("selected_irrigation_method")
    if current_method:
        st.info(f"Sistema de riego seleccionado en el módulo agrícola: **{current_method}**. Para sistemas presurizados, incorpora la presión mínima requerida por los emisores o aspersores en la carga del punto de entrega.")

    current_volume = st.session_state.irrigation_daily_volume
    if current_volume is not None:
        st.markdown(f'<div class="info-box">Demanda del módulo agrícola disponible: <b>{current_volume:,.2f} m³/día</b>. Puedes vincularla al caudal de diseño calculado abajo.</div>', unsafe_allow_html=True)
    else:
        st.info("Primero puedes calcular la demanda de agua en la pestaña Agricultura y NASA POWER. También puedes trabajar con un caudal manual.")

    st.markdown("### Datos de operación")
    auto_q = st.checkbox("Calcular caudal a partir del volumen diario del módulo agrícola", value=current_volume is not None)
    c1,c2,c3 = st.columns(3)
    with c1:
        pump_hours = st.number_input("Horas de bombeo al día", min_value=0.1, max_value=24.0, value=float(st.session_state.get("pumping_hours_day", 6.0)), step=0.5)
        st.session_state.pumping_hours_day = float(pump_hours)
        if auto_q and current_volume is not None:
            q_design = float(current_volume) / pump_hours
            st.metric("Caudal de diseño", f"{q_design:.2f} m³/h")
        else:
            q_design = st.number_input("Caudal de diseño Q (m³/h)", min_value=0.1, max_value=1000.0, value=10.0, step=0.5)
    with c2:
        static_head = st.number_input("Altura estática total (m)", min_value=0.0, max_value=500.0, value=25.0, step=1.0, help="Diferencia vertical entre el nivel dinámico de agua y el punto de entrega. No incluye pérdidas.")
    with c3:
        water_temp = st.number_input("Temperatura del agua (°C)", min_value=0.0, max_value=100.0, value=20.0, step=1.0)

    st.markdown("### Tubería y accesorios")
    p1,p2,p3,p4 = st.columns(4)
    with p1:
        diameter_mm = st.number_input("Diámetro interno (mm)", min_value=10.0, max_value=1000.0, value=75.0, step=5.0)
    with p2:
        pipe_length = st.number_input("Longitud total de tubería (m)", min_value=1.0, max_value=20000.0, value=150.0, step=5.0)
    with p3:
        material = st.selectbox("Material de tubería", ["PVC / PEAD", "Acero comercial", "Acero galvanizado", "Hierro fundido", "Concreto"], index=0)
    with p4:
        roughness_defaults = {"PVC / PEAD":0.0015, "Acero comercial":0.045, "Acero galvanizado":0.15, "Hierro fundido":0.26, "Concreto":0.30}
        roughness_mm = st.number_input("Rugosidad absoluta (mm)", min_value=0.0001, max_value=5.0, value=float(roughness_defaults[material]), step=0.005, format="%.4f", help="Valor inicial típico; puedes editarlo si tienes datos del fabricante.")

    st.markdown("#### Cantidad de codos")
    crane_ref = crane_reference_size_for_diameter(float(diameter_mm))
    f_t_crane = float(crane_ref["fT"])
    crane_k = crane_elbow_coefficients(f_t_crane)
    k90 = crane_k["K90_standard"]
    k45 = crane_k["K45_standard"]

    elbow_cols = st.columns(2)
    with elbow_cols[0]:
        n_elbows_90 = st.number_input("Cantidad de codos de 90°", min_value=0, max_value=200, value=4, step=1)
    with elbow_cols[1]:
        n_elbows_45 = st.number_input("Cantidad de codos de 45°", min_value=0, max_value=200, value=0, step=1)

    k_total = int(n_elbows_90) * k90 + int(n_elbows_45) * k45
    st.caption(
        f"Referencia Crane estimada automáticamente: **{crane_ref['label']}** a partir de D interno = **{diameter_mm:.1f} mm** · "
        f"fT = **{f_t_crane:.3f}** · K₉₀ = **{k90:.3f}** · K₄₅ = **{k45:.3f}** · "
        f"ΣK codos = **{k_total:.3f}**"
    )
    st.caption(
        "El grupo fT se aproxima por el valor representativo de diámetro más cercano en la tabla Crane. "
        "El diámetro interior ingresado sigue siendo el que se utiliza en velocidad, Reynolds, Colebrook y Darcy. "
        "No se requiere seleccionar manualmente un grupo Crane: la referencia se calcula automáticamente."
    )
    if not crane_ref["within_nominal_range"]:
        st.warning("El diámetro interior ingresado queda fuera del intervalo nominal aproximado de la tabla Crane (15–600 mm). Se utiliza el grupo extremo más cercano solo como referencia orientativa.")
    st.markdown(
        '<div class="warn-box">Se consideran únicamente codos estándar de 90° y 45°. No se agregan pérdidas de válvulas, filtros, entradas, salidas ni curvas especiales. Los factores fT de Crane corresponden a tubería comercial nueva de acero en turbulencia completa; al aplicarlos a otros materiales son valores referenciales. Cuando exista un K específico del fabricante del codo, debe preferirse ese dato.</div>',
        unsafe_allow_html=True,
    )

    c5,c6,c7 = st.columns(3)
    with c5:
        design_efficiency = st.number_input("Eficiencia global bomba (para potencia) %", min_value=10, max_value=90, value=65, step=1) / 100
    with c6:
        max_flow_multiplier = st.selectbox("Extensión de curva", [1.5, 2.0, 2.5, 3.0], index=2, format_func=lambda x: f"{x:.1f} × Q diseño")
    with c7:
        show_friction = st.checkbox("Mostrar detalle de pérdidas", value=True)

    calculate_hydraulic = st.button("CALCULAR CURVA DEL SISTEMA", type="primary", use_container_width=True)
    if calculate_hydraulic:
        try:
            if diameter_mm <= 0 or pipe_length <= 0 or q_design <= 0:
                raise ValueError("El caudal, diámetro y longitud deben ser mayores que cero.")
            d_m = diameter_mm / 1000.0
            eps_m = roughness_mm / 1000.0
            qmax = max(q_design * max_flow_multiplier, q_design + 0.1)
            q_values = np.linspace(0, qmax, 100)
            curve = system_head_curve(q_values, static_head, pipe_length, d_m, eps_m, k_total, water_temp)
            q_row = system_head_curve(np.array([q_design]), static_head, pipe_length, d_m, eps_m, k_total, water_temp).iloc[0]
            st.session_state.hydraulic_curve = curve
            st.session_state.pv_result = None
            st.session_state.hydraulic_design = {
                "q": float(q_design), "h": float(q_row["H_m"]), "v": float(q_row["Velocidad_m_s"]),
                "re": float(q_row["Reynolds"]), "f": float(q_row["f_Darcy"]),
                "regime": str(q_row["Regimen"]),
                "hf": float(q_row["Perdida_mayor_m"]), "h_elbows": float(q_row["Perdida_codos_m"]),
                "k": float(k_total), "k90": float(k90), "k45": float(k45),
                "n90": int(n_elbows_90), "n45": int(n_elbows_45),
                "fT_crane": float(f_t_crane),
                "crane_reference_group": str(crane_ref["label"]),
                "static": float(static_head), "d": float(d_m), "L": float(pipe_length),
                "roughness": float(eps_m), "water_temp_c": float(water_temp),
                "eta_pump": float(design_efficiency), "pump_hours_day": float(pump_hours),
            }
            st.session_state.irrigation_q_m3h = float(q_design)
        except Exception as exc:
            st.error(f"No se pudo calcular la curva: {exc}")

    if "hydraulic_curve" in st.session_state and "hydraulic_design" in st.session_state:
        curve = st.session_state.hydraulic_curve
        design = st.session_state.hydraulic_design
        hydraulic_power_kw = 1000 * 9.80665 * (design["q"] / 3600) * design["h"] / 1000
        shaft_power_kw = hydraulic_power_kw / max(float(design.get("eta_pump", design_efficiency)), 0.01)
        hp = shaft_power_kw / 0.745699872
        kpi1,kpi2,kpi3,kpi4 = st.columns(4)
        kpi1.metric("Caudal de diseño", f"{design['q']:.2f} m³/h")
        kpi2.metric("Altura del sistema", f"{design['h']:.2f} m")
        kpi3.metric("Velocidad en tubería", f"{design['v']:.2f} m/s")
        kpi4.metric("Potencia al eje estimada", f"{shaft_power_kw:.2f} kW", f"{hp:.2f} HP")

        fig_curve = go.Figure()
        fig_curve.add_trace(go.Scatter(x=curve["Q_m3_h"], y=curve["H_m"], mode="lines", name="Curva del sistema H(Q)", line=dict(color="#62d8e8", width=3)))
        fig_curve.add_trace(go.Scatter(x=[design["q"]], y=[design["h"]], mode="markers+text", name="Punto de diseño", text=[f"Q={design['q']:.2f} m³/h<br>H={design['h']:.2f} m"], textposition="top right", marker=dict(size=13,color="#ff6b6b",line=dict(color="white",width=1))))
        fig_curve.add_hline(y=design["static"], line_dash="dash", line_color="#f4c95d", annotation_text="Altura estática", annotation_position="bottom right")
        fig_curve.update_layout(title="Curva característica del sistema de tuberías", xaxis_title="Caudal Q (m³/h)", yaxis_title="Altura requerida H (m)", height=470, template="plotly_dark", hovermode="x unified", margin=dict(l=20,r=25,t=60,b=25), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(10,24,39,.55)", legend=dict(orientation="h",y=-.18))
        st.plotly_chart(fig_curve, use_container_width=True)

        # Preselección de familias: se ingresa al mapa con Q de diseño y SOLO
        # la altura estática. Las pérdidas se reservan para la curva del sistema
        # y la posterior comparación con la curva de cada modelo de bomba.
        candidates = []
        family_selection_head = float(design["static"])
        in_map_range = (
            Q_MIN <= design["q"] <= Q_MAX
            and H_MIN <= family_selection_head <= H_MAX
        )
        if in_map_range:
            try:
                candidates = find_candidate_families(
                    design["q"], family_selection_head
                )
            except Exception:
                candidates = []
        st.markdown("### Referencia preliminar por mapa de familias Pedrollo")
        st.caption(
            f"Punto utilizado en el mapa de familias: Q = {design['q']:.2f} m³/h · "
            f"H estática = {family_selection_head:.2f} m. "
            f"La altura dinámica total ({design['h']:.2f} m) se conserva para la "
            "curva del sistema y se utilizará después al contrastar los modelos específicos."
        )
        if candidates:
            if len(candidates) == 1:
                st.markdown(f'<span class="result-chip">Familia {candidates[0]}</span>', unsafe_allow_html=True)
            else:
                st.write("Familias candidatas a revisar:")
                st.markdown(" ".join([f'<span class="result-chip">{x}</span>' for x in candidates]), unsafe_allow_html=True)
            st.caption("El mapa de prestaciones Pedrollo (3450 min⁻¹, 60 Hz) se utiliza solo como referencia preliminar con contornos redigitalizados y altura estática. Esta familia sugerida NO es la selección final ni obliga al selector automático: la bomba definitiva se elige aparte con la curva total del sistema a 60 Hz.")
            if point_near_family_boundary(design["q"], family_selection_head):
                st.warning("El punto de referencia del mapa (caudal + altura estática) está muy próximo al límite de uno o más campos digitalizados. Verifica el contorno en el catálogo original; no tomes este resultado como selección final de bomba.")
        elif not in_map_range:
            st.warning("El punto de preselección (caudal + altura estática) está fuera del rango representado en el mapa suministrado. No se asigna una familia.")
        else:
            st.warning("No se detectó una familia dentro de los contornos digitalizados para el punto de caudal + altura estática. Verifica el punto o el catálogo original.")

        st.markdown("### Selección automática de bomba Pedrollo")
        st.caption(
            "La preselección por mapa de familias se conserva como orientación. "
            "La recomendación definitiva compara la curva del sistema completa con las curvas H–Q de los 63 modelos a 60 Hz. "
            "Primero prioriza las bombas cuya intersección puede cubrir el punto de diseño a 60 Hz (para luego reducir frecuencia); dentro de ellas busca la menor desviación H–Q. "
            "Puedes dejar la selección automática o fijar una familia/modelo manualmente."
        )
        if candidates:
            st.info(
                "El mapa solo ofrece una preselección de familias (no selecciona un modelo ni es la recomendación definitiva): "
                + ", ".join(candidates)
                + ". La bomba definitiva se selecciona en el bloque siguiente comparando las curvas H–Q a 60 Hz; ese mismo modelo alimenta todas las gráficas y cálculos posteriores."
            )

        system_parameters = {
            "static_head_m": float(design["static"]),
            "pipe_length_m": float(design["L"]),
            "diameter_m": float(design["d"]),
            "roughness_m": float(design.get("roughness", 0.0000015)),
            "k_total": float(design["k"]),
            "water_temp_c": float(design.get("water_temp_c", 20.0)),
        }

        def _system_head_values(q_values: np.ndarray) -> np.ndarray:
            evaluated = system_head_curve(
                np.asarray(q_values, dtype=float),
                system_parameters["static_head_m"],
                system_parameters["pipe_length_m"],
                system_parameters["diameter_m"],
                system_parameters["roughness_m"],
                system_parameters["k_total"],
                system_parameters["water_temp_c"],
            )
            return evaluated["H_m"].to_numpy(dtype=float)

        design_system_head = float(_system_head_values(np.array([design["q"]], dtype=float))[0])
        cache_signature = (
            "HYDROVOLT_v1.4_rank_models_at_60Hz",
            round(float(design["q"]), 7),
            round(system_parameters["static_head_m"], 7),
            round(system_parameters["pipe_length_m"], 7),
            round(system_parameters["diameter_m"], 9),
            round(system_parameters["roughness_m"], 12),
            round(system_parameters["k_total"], 7),
            round(system_parameters["water_temp_c"], 4),
        )
        if st.session_state.get("pump_rank_cache_signature") != cache_signature:
            # Precalcular la curva del sistema acelera la evaluación de 63 modelos
            # x 1 frecuencia nominal (60 Hz). La interpolación se usa solo para buscar raíces;
            # la curva visible se vuelve a calcular con la función hidráulica original.
            q_catalog_max = max(float(item["q_max"]) for item in PUMP_MODELS)
            q_search_max = max(q_catalog_max * 1.02, float(design["q"]) * 2.5, 1.0)
            search_points = int(np.clip(q_search_max * 35, 3000, 10000))
            q_search_grid = np.linspace(0.0, q_search_max, search_points)
            h_search_grid = _system_head_values(q_search_grid)

            def _fast_system_head(q_values: np.ndarray) -> np.ndarray:
                return np.interp(np.asarray(q_values, dtype=float), q_search_grid, h_search_grid)

            st.session_state.pump_rank_cache = rank_pump_candidates(
                PUMP_MODELS,
                [BASE_SELECTION_FREQUENCY_HZ],
                _fast_system_head,
                float(design["q"]),
                design_system_head,
            )
            st.session_state.pump_rank_cache_signature = cache_signature

        ranked_all = st.session_state.get("pump_rank_cache", [])
        automatic_family_label = "Automática · mejor ajuste H–Q a 60 Hz"
        family_options = [automatic_family_label] + PUMP_FAMILIES
        family_col, model_col = st.columns([1.0, 2.35])
        with family_col:
            selected_family_mode = st.selectbox(
                "Familia de bomba",
                family_options,
                index=0,
                format_func=lambda value: value if value == automatic_family_label else f"F {value}",
                key="pedrollo_family_selector_v14",
            )
        automatic_family = selected_family_mode == automatic_family_label
        family_filter = None if automatic_family else selected_family_mode
        ranked_scope = [
            item for item in ranked_all
            if family_filter is None or item["family"] == family_filter
        ]
        recommended_at_60 = ranked_scope[0] if ranked_scope else None

        scope_models = [
            item for item in PUMP_MODELS
            if family_filter is None or item["family"] == family_filter
        ]
        scope_models = sorted(scope_models, key=lambda item: (item["family"], item["p2_kw"], item["model"]))
        # El nombre del modelo, la familia, la ecuación, la primera curva y las
        # frecuencias se alimentan de UN SOLO registro seleccionado. En automático
        # se usa directamente el candidato ganador, nunca un nombre de otra lista.
        default_model_name = (
            recommended_at_60["model"] if recommended_at_60 is not None
            else scope_models[0]["model"]
        )
        model_lookup = {item["model"]: item for item in scope_models}
        model_names = [item["model"] for item in scope_models]
        model_index = model_names.index(default_model_name) if default_model_name in model_names else 0
        manual_model_col = st.columns([1.0, 2.35])
        with manual_model_col[0]:
            manual_model_selection = st.checkbox(
                "Elegir modelo manualmente",
                value=False,
                key=f"pedrollo_manual_model_v14_{'auto' if automatic_family else selected_family_mode.replace('/', '_')}",
                help="Permite fijar un modelo de la familia seleccionada. En modo automático, la misma bomba ganadora se usa en todos los mensajes y gráficas.",
            )
        if manual_model_selection:
            with manual_model_col[1]:
                selected_model_name = st.selectbox(
                    "Modelo específico (selección manual · 60 Hz)",
                    model_names,
                    index=model_index,
                    format_func=lambda name: f"{name} · {model_lookup[name]['p2_kw']:.2f} kW P2",
                    key=f"pedrollo_model_manual_v14_{'auto' if automatic_family else selected_family_mode.replace('/', '_')}",
                )
            selected_pump = dict(model_lookup[selected_model_name])
            selected_operating_point = solve_operating_point(
                selected_pump, BASE_SELECTION_FREQUENCY_HZ, _system_head_values
            )
            selection_mode_label = "Selección manual"
        else:
            if recommended_at_60 is not None:
                selected_pump = dict(recommended_at_60)
                # Recalcular la intersección con la función hidráulica exacta; el
                # ranking usa una interpolación acelerada solo para comparar modelos.
                selected_operating_point = solve_operating_point(
                    selected_pump, BASE_SELECTION_FREQUENCY_HZ, _system_head_values
                )
                selection_mode_label = "Selección automática"
            else:
                selected_pump = dict(scope_models[0])
                selected_operating_point = solve_operating_point(
                    selected_pump, BASE_SELECTION_FREQUENCY_HZ, _system_head_values
                )
                selection_mode_label = "Modelo de referencia; no hay intersección válida a 60 Hz"
            selected_model_name = str(selected_pump["model"])
            with manual_model_col[1]:
                st.markdown(
                    f"**{selection_mode_label}**  \n" + (
                        "El modelo único del análisis se identifica en el resultado consolidado de abajo."
                        if not manual_model_selection else
                        f"Modelo fijado: {selected_pump['model']} · familia F {selected_pump['family']} · {selected_pump['p2_kw']:.2f} kW P2"
                    )
                )

        # Mensaje único: los datos vienen de selected_pump y selected_operating_point.
        # Esto evita que la tarjeta anuncie un modelo distinto al graficado.
        selected_pump_family = str(selected_pump["family"])
        if selected_operating_point.get("status") == "OK":
            q60 = float(selected_operating_point["q_op"])
            h60 = float(selected_operating_point["h_op"])
            q_margin_60 = 100.0 * (q60 - float(design["q"])) / float(design["q"])
            h_margin_60 = 100.0 * (h60 - float(design_system_head)) / float(design_system_head)
            covers_60 = (q60 >= float(design["q"]) * 0.9995) and (h60 >= float(design_system_head) * 0.9995)
            recommendation_message = (
                f"Bomba seleccionada para todo el análisis a 60 Hz: **{selected_pump['model']}** · familia **F {selected_pump_family}** · "
                f"Qop₆₀ = **{q60:.2f} m³/h** · Hop₆₀ = **{h60:.2f} m**. "
                f"Margen frente al diseño: Q {q_margin_60:+.2f} % · H {h_margin_60:+.2f} %."
            )
            if covers_60:
                st.success(recommendation_message + " La bomba puede satisfacer el punto de diseño a 60 Hz; a continuación se busca cuánto puede reducirse la frecuencia sin perder caudal ni altura.")
            else:
                st.warning(recommendation_message + " Esta bomba no satisface simultáneamente el caudal y la altura a 60 Hz; reducir la frecuencia no resolverá la falta de capacidad.")
        else:
            st.warning(
                f"{selection_mode_label}: **{selected_pump['model']}** · familia **F {selected_pump_family}**. "
                f"No se encontró una intersección válida a 60 Hz: {selected_operating_point.get('status', 'sin resultado')}. "
                "Revisa el diámetro, las pérdidas, el punto de diseño o selecciona otra familia/modelo."
            )

        if recommended_at_60 is not None and not manual_model_selection:
            with st.expander("Ver las 5 bombas mejor ajustadas a este punto a 60 Hz", expanded=False):
                top_candidates = ranked_scope[:5]
                top_df = pd.DataFrame([{
                    "Modelo": item["model"],
                    "Familia": f"F {item['family']}",
                    "P2 nominal (kW)": round(float(item["p2_kw"]), 2),
                    "Q operación (m³/h)": round(float(item["q_op"]), 2),
                    "H operación (m)": round(float(item["h_op"]), 2),
                    "Margen Q a 60 Hz (%)": round(float(item["q_error_pct"]), 2),
                    "Margen H a 60 Hz (%)": round(float(item["h_error_pct"]), 2),
                    "Cubre diseño a 60 Hz": "Sí" if item.get("covers_design_at_60hz", False) else "No",
                    "Ajuste combinado (%)": round(float(item["fit_error_pct"]), 2),
                    "R² ajuste H-Q": round(float(item["r2"]), 5),
                } for item in top_candidates])
                st.dataframe(top_df, use_container_width=True, hide_index=True)

        qmin_valid, qmax_valid = valid_flow_range(selected_pump, BASE_SELECTION_FREQUENCY_HZ)
        pump_kpi1, pump_kpi2, pump_kpi3, pump_kpi4 = st.columns(4)
        pump_kpi1.metric("Potencia nominal P2", f"{selected_pump['p2_kw']:.2f} kW")
        pump_kpi2.metric("Rango Q válido", f"{qmin_valid:.2f}–{qmax_valid:.2f} m³/h")
        pump_kpi3.metric("Ajuste de curva R²", f"{selected_pump['r2']:.5f}")
        pump_kpi4.metric("RPM de referencia", f"{estimated_rpm(BASE_SELECTION_FREQUENCY_HZ):.0f} rpm")
        st.caption(f"Bomba seleccionada: {selected_pump['model']} · familia F {selected_pump_family} · Potencia de catálogo equivalente: {selected_pump['p2_hp']:.1f} HP · Curva nominal: 60 Hz")
        st.latex(
            rf"H_{{bomba,60}}(Q) = {selected_pump['a']:.5f} "
            rf"+ ({selected_pump['b']:.6f})Q "
            rf"- ({selected_pump['c']:.7f})Q^2"
        )
        st.caption(
            f"Ecuación de catálogo a 60 Hz: {selected_pump['equation']} · "
            f"{selected_pump['n_points']} puntos usados en el ajuste. "
            + ("El catálogo incluye Q = 0 para este modelo." if selected_pump["q_min"] == 0 else "El catálogo no incluye Q = 0: el coeficiente a es extrapolado y no debe interpretarse como altura de cierre.")
        )

        selection_signature = (selected_pump["model"], BASE_SELECTION_FREQUENCY_HZ, round(float(design["q"]), 7), round(float(design_system_head), 7), round(float(design.get("eta_pump", 0.65)), 5))
        if st.session_state.get("pump_selection_signature") != selection_signature:
            st.session_state.pv_result = None
            st.session_state.pump_selection_signature = selection_signature
        st.session_state.selected_pump_operating_point = {
            **selected_operating_point,
            "model_name": selected_pump["model"],
            "family": selected_pump["family"],
            "p2_kw": selected_pump["p2_kw"],
            "eta_pump": float(design.get("eta_pump", 0.65)),
        }

        st.markdown("#### 1. Curva completa de bombeo y curva del sistema")
        # Eje X: desde cero hasta el final del rango de catálogo de la bomba.
        # Si el catálogo no proporciona datos hasta Q=0, el tramo extrapolado se
        # dibuja punteado y el tramo soportado por catálogo se dibuja continuo.
        q_axis_max = max(float(qmax_valid) * 1.045, float(design["q"]) * 1.02, 1.0)
        q_system_graph = np.linspace(0.0, q_axis_max, 420)
        system_graph_df = system_head_curve(
            q_system_graph,
            system_parameters["static_head_m"],
            system_parameters["pipe_length_m"],
            system_parameters["diameter_m"],
            system_parameters["roughness_m"],
            system_parameters["k_total"],
            system_parameters["water_temp_c"],
        )

        q_pump_full = np.linspace(0.0, float(qmax_valid), 420)
        h_pump_full = np.asarray(pump_head(selected_pump, q_pump_full, BASE_SELECTION_FREQUENCY_HZ), dtype=float)
        q_pump_supported = np.linspace(float(qmin_valid), float(qmax_valid), 360)
        h_pump_supported = np.asarray(pump_head(selected_pump, q_pump_supported, BASE_SELECTION_FREQUENCY_HZ), dtype=float)

        # La escala vertical se basa principalmente en la curva de la bomba,
        # no en los valores muy altos que puede alcanzar la curva del sistema
        # lejos del punto de trabajo. Así se aprecia toda la característica H-Q.
        pump_h_max = float(np.nanmax(h_pump_full)) if len(h_pump_full) else 1.0
        y_axis_max = max(pump_h_max * 1.12, float(system_parameters["static_head_m"]) * 1.08, 1.0)
        if design_system_head <= y_axis_max * 1.35:
            y_axis_max = max(y_axis_max, design_system_head * 1.06)

        fig_operating = go.Figure()
        fig_operating.add_trace(go.Scatter(
            x=system_graph_df["Q_m3_h"], y=system_graph_df["H_m"],
            mode="lines", name="Curva del sistema",
            line=dict(color="#62d8e8", width=3),
            hovertemplate="Sistema<br>Q = %{x:.2f} m³/h<br>H = %{y:.2f} m<extra></extra>",
        ))

        if qmin_valid > 0:
            mask_extrap = q_pump_full <= float(qmin_valid) + 1e-9
            fig_operating.add_trace(go.Scatter(
                x=q_pump_full[mask_extrap], y=h_pump_full[mask_extrap],
                mode="lines", name="Bomba · tramo extrapolado",
                line=dict(color="#f4b942", width=2.6, dash="dot"),
                hovertemplate="Bomba (extrapolación matemática)<br>Q = %{x:.2f} m³/h<br>H = %{y:.2f} m<extra></extra>",
            ))
        fig_operating.add_trace(go.Scatter(
            x=q_pump_supported, y=h_pump_supported,
            mode="lines", name=f"Bomba {selected_pump['model']} · {BASE_SELECTION_FREQUENCY_HZ:.0f} Hz",
            line=dict(color="#f4b942", width=3.4),
            hovertemplate="Bomba · rango de catálogo<br>Q = %{x:.2f} m³/h<br>H = %{y:.2f} m<extra></extra>",
        ))
        fig_operating.add_trace(go.Scatter(
            x=[float(qmax_valid)], y=[float(pump_head(selected_pump, float(qmax_valid), BASE_SELECTION_FREQUENCY_HZ))],
            mode="markers+text", name="Fin de curva catalogada",
            text=["Qmáx catálogo"], textposition="top left",
            marker=dict(size=8, color="#f4b942", line=dict(color="white", width=1)),
            hovertemplate="Fin de rango publicado<br>Qmáx = %{x:.2f} m³/h<br>H = %{y:.2f} m<extra></extra>",
        ))
        fig_operating.add_trace(go.Scatter(
            x=[float(design["q"])], y=[float(design_system_head)],
            mode="markers+text", name="Punto de diseño",
            text=[f"Diseño<br>Q={design['q']:.2f} m³/h<br>H={design_system_head:.2f} m"],
            textposition="bottom left", marker=dict(size=10, color="#a78bfa", symbol="diamond", line=dict(color="white", width=1.2)),
            hovertemplate="Diseño<br>Q = %{x:.2f} m³/h<br>H = %{y:.2f} m<extra></extra>",
        ))
        if selected_operating_point["status"] == "OK":
            fig_operating.add_trace(go.Scatter(
                x=[selected_operating_point["q_op"]], y=[selected_operating_point["h_op"]],
                mode="markers+text", name="Punto de operación",
                text=[f"Qop = {selected_operating_point['q_op']:.2f} m³/h<br>Hop = {selected_operating_point['h_op']:.2f} m"],
                textposition="top right", marker=dict(size=13, color="#ff6b6b", line=dict(color="white", width=1.4)),
            ))
        fig_operating.add_vline(x=float(design["q"]), line_dash="dot", line_color="#a78bfa", annotation_text="Caudal de diseño", annotation_position="top left")
        fig_operating.update_layout(
            title=f"Curva característica completa · {selected_pump['model']} · {BASE_SELECTION_FREQUENCY_HZ:.0f} Hz",
            xaxis=dict(title="Caudal Q (m³/h)", range=[0, q_axis_max], rangemode="tozero"),
            yaxis=dict(title="Altura H (m)", range=[0, y_axis_max], rangemode="tozero"),
            height=540, template="plotly_dark", hovermode="x unified",
            margin=dict(l=25, r=25, t=65, b=55),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(10,24,39,.55)",
            legend=dict(orientation="h", y=-0.23),
        )
        st.plotly_chart(fig_operating, use_container_width=True)
        if qmin_valid > 0:
            st.caption(
                f"La línea continua representa el rango publicado por Pedrollo ({qmin_valid:.2f}–{qmax_valid:.2f} m³/h). "
                f"El tramo punteado entre 0 y {qmin_valid:.2f} m³/h se muestra solo como extrapolación matemática de la ecuación; no es un dato de catálogo. "
                f"El extremo derecho marca el caudal máximo publicado. La escala vertical prioriza la curva completa de la bomba; la curva del sistema puede salir del marco a caudales altos."
            )
        else:
            st.caption(
                f"La curva continua cubre todo el rango publicado por Pedrollo (0–{qmax_valid:.2f} m³/h). "
                f"El extremo derecho marca el caudal máximo del catálogo. La escala vertical prioriza la curva completa de la bomba; la curva del sistema puede salir del marco a caudales altos."
            )

        if selected_operating_point["status"] == "OK":
            op1, op2, op3 = st.columns(3)
            op1.metric(f"Caudal de operación · {selected_operating_point['frequency_hz']:.0f} Hz", f"{selected_operating_point['q_op']:.2f} m³/h")
            op2.metric("Altura de operación", f"{selected_operating_point['h_op']:.2f} m")
            op3.metric("Desviación de caudal vs diseño", f"{(selected_operating_point['q_op'] / max(design['q'], 1e-9) - 1) * 100:+.1f} %")
            if selected_operating_point["multiple_intersections"]:
                st.warning("Se detectaron varias intersecciones dentro del rango catalogado; se muestra la primera a menor caudal. Revisa la curva completa y las condiciones del sistema.")
        else:
            st.warning("No se encontró un punto de operación válido para esta bomba y frecuencia: " + selected_operating_point["status"])

        st.markdown("#### 2. Curvas de bombeo a distintas frecuencias")
        st.caption(
            "Se mantiene exactamente la misma bomba seleccionada a 60 Hz. La gráfica superpone las curvas de 60, 55, 50 y 45 Hz; "
            "la frecuencia sugerida es la MENOR que todavía entrega simultáneamente el caudal y la altura de diseño. "
            "Si ninguna frecuencia cumple ambas condiciones, no se presenta una frecuencia recomendada."
        )
        frequency_evaluation = evaluate_frequency_regulation(
            selected_pump,
            OPTIMIZATION_FREQUENCIES_HZ,
            _system_head_values,
            float(design["q"]),
            float(design_system_head),
            tolerance_pct=0.05,
        )
        optimization_result = frequency_evaluation["recommended"]
        frequency_scan_results = frequency_evaluation["results"]
        optimization_frequency = (
            float(optimization_result["frequency_hz"])
            if optimization_result is not None else None
        )
        optimization_signature = (
            selected_pump["model"],
            round(float(optimization_frequency if optimization_frequency is not None else -1.0), 2),
            round(float(design["q"]), 7),
            round(float(design_system_head), 7),
            round(float(optimization_result["q_op"]), 6) if optimization_result is not None else None,
            round(float(optimization_result["h_op"]), 6) if optimization_result is not None else None,
        )
        if st.session_state.get("pump_optimization_signature_v14") != optimization_signature:
            st.session_state.pv_result = None
            st.session_state.pump_optimization_signature_v14 = optimization_signature

        eta_power = float(design.get("eta_pump", 0.65))
        # Reutiliza las eficiencias editables del módulo FV para estimar la
        # potencia eléctrica de entrada; usa los mismos valores iniciales allí.
        eta_motor_est = float(st.session_state.get("pv_eta_motor_pct_v14", 90.0)) / 100.0
        eta_drive_est = float(st.session_state.get("pv_eta_drive_pct_v14", 95.0)) / 100.0
        eta_electric = eta_motor_est * eta_drive_est
        p60_summary = None
        if selected_operating_point.get("status") == "OK":
            p60_summary = estimate_operating_power(
                float(selected_operating_point["q_op"]),
                float(selected_operating_point["h_op"]),
                eta_power,
            )

        if optimization_result is not None:
            best_freq_col1, best_freq_col2, best_freq_col3, best_freq_col4 = st.columns(4)
            best_freq_col1.metric("Frecuencia mínima que cumple", f"{optimization_frequency:.1f} Hz")
            best_freq_col2.metric("Caudal en esa frecuencia", f"{optimization_result['q_op']:.2f} m³/h")
            best_freq_col3.metric("Altura en esa frecuencia", f"{optimization_result['h_op']:.2f} m")
            best_freq_col4.metric("Potencia ideal por afinidad", f"{optimization_result['power_relative_pct']:.1f} %", f"{optimization_result['power_relative_pct'] - 100:+.1f} % vs 60 Hz")
            st.caption(
                f"RPM estimadas: {optimization_result['rpm_est']:.0f} rpm · "
                f"Margen frente al diseño: Q {optimization_result['q_margin_pct']:+.2f} % · H {optimization_result['h_margin_pct']:+.2f} %. "
                f"Se exige Qop ≥ {design['q']:.2f} m³/h y Hop ≥ {design_system_head:.2f} m; tolerancia numérica: 0,05 %."
            )

            if p60_summary is not None:
                p_rec_summary = estimate_operating_power(
                    float(optimization_result["q_op"]),
                    float(optimization_result["h_op"]),
                    eta_power,
                )
                p60_shaft = float(p60_summary["p_shaft_kw"])
                p_rec_shaft = float(p_rec_summary["p_shaft_kw"])
                p_delta_shaft = p60_shaft - p_rec_shaft
                p_delta_shaft_pct = 100.0 * p_delta_shaft / p60_shaft if p60_shaft > 0 else 0.0
                p2_nominal_kw = float(selected_pump.get("p2_kw", 0.0))
                load_60_pct = 100.0 * p60_shaft / p2_nominal_kw if p2_nominal_kw > 0 else float("nan")
                load_rec_pct = 100.0 * p_rec_shaft / p2_nominal_kw if p2_nominal_kw > 0 else float("nan")

                # Potencia eléctrica aproximada a la entrada del variador.
                p_input_60 = p60_shaft / eta_electric
                p_input_rec = p_rec_shaft / eta_electric
                p_delta_input = p_input_60 - p_input_rec
                p_delta_input_pct = 100.0 * p_delta_input / p_input_60 if p_input_60 > 0 else 0.0

                design_volume_day = float(design["q"]) * float(design.get("pump_hours_day", st.session_state.get("pumping_hours_day", 6.0)))
                t60_same_volume = design_volume_day / float(selected_operating_point["q_op"]) if float(selected_operating_point["q_op"]) > 0 else float("nan")
                trec_same_volume = design_volume_day / float(optimization_result["q_op"]) if float(optimization_result["q_op"]) > 0 else float("nan")
                e60_same_volume = p_input_60 * t60_same_volume if math.isfinite(t60_same_volume) else float("nan")
                erec_same_volume = p_input_rec * trec_same_volume if math.isfinite(trec_same_volume) else float("nan")
                energy_saved_same_volume = e60_same_volume - erec_same_volume if math.isfinite(e60_same_volume) and math.isfinite(erec_same_volume) else float("nan")
                energy_saved_pct = 100.0 * energy_saved_same_volume / e60_same_volume if math.isfinite(energy_saved_same_volume) and e60_same_volume > 0 else float("nan")

                st.markdown("##### Comparación de potencia: operación a 60 Hz frente a la frecuencia regulada")
                st.caption(
                    f"La bomba seleccionada es {selected_pump['model']} (familia F {selected_pump_family}). "
                    f"Su potencia nominal de salida P2 es {p2_nominal_kw:.2f} kW; la carga estimada se compara contra esa referencia."
                )
                shaft_cols = st.columns(4)
                shaft_cols[0].metric("P2 nominal del motor", f"{p2_nominal_kw:.2f} kW")
                shaft_cols[1].metric(
                    "Potencia al eje · 60 Hz", f"{p60_shaft:.2f} kW",
                    f"{load_60_pct:.1f} % de P2" if math.isfinite(load_60_pct) else None,
                )
                shaft_cols[2].metric(
                    f"Potencia al eje · {optimization_frequency:.1f} Hz", f"{p_rec_shaft:.2f} kW",
                    f"{load_rec_pct:.1f} % de P2" if math.isfinite(load_rec_pct) else None,
                )
                shaft_cols[3].metric(
                    "Reducción de potencia al eje", f"{p_delta_shaft:+.2f} kW",
                    f"{p_delta_shaft_pct:+.1f} % frente a 60 Hz",
                )

                input_cols = st.columns(4)
                input_cols[0].metric("Potencia eléctrica estimada · 60 Hz", f"{p_input_60:.2f} kW")
                input_cols[1].metric(
                    f"Potencia eléctrica estimada · {optimization_frequency:.1f} Hz", f"{p_input_rec:.2f} kW"
                )
                input_cols[2].metric(
                    "Reducción de potencia eléctrica", f"{p_delta_input:+.2f} kW",
                    f"{p_delta_input_pct:+.1f} % frente a 60 Hz",
                )
                input_cols[3].metric(
                    "Ahorro de energía para igual volumen diario",
                    f"{energy_saved_same_volume:+.2f} kWh/día" if math.isfinite(energy_saved_same_volume) else "—",
                    f"{energy_saved_pct:+.1f} %" if math.isfinite(energy_saved_pct) else None,
                )

                power_compare_df = pd.DataFrame([
                    {
                        "Condición": "Operación a 60 Hz",
                        "Frecuencia (Hz)": 60.0,
                        "Q operación (m³/h)": float(selected_operating_point["q_op"]),
                        "H operación (m)": float(selected_operating_point["h_op"]),
                        "Potencia hidráulica (kW)": float(p60_summary["p_hyd_kw"]),
                        "Potencia al eje estimada (kW)": p60_shaft,
                        "Potencia de entrada estimada (kW)": p_input_60,
                        "Diferencia de potencia al eje vs 60 Hz (kW)": 0.0,
                        "Diferencia de potencia de entrada vs 60 Hz (kW)": 0.0,
                        "Carga estimada respecto a P2 (%)": load_60_pct,
                        "Horas para igual volumen diario": t60_same_volume,
                        "Energía estimada para igual volumen (kWh/día)": e60_same_volume,
                    },
                    {
                        "Condición": f"Operación regulada a {optimization_frequency:.1f} Hz",
                        "Frecuencia (Hz)": optimization_frequency,
                        "Q operación (m³/h)": float(optimization_result["q_op"]),
                        "H operación (m)": float(optimization_result["h_op"]),
                        "Potencia hidráulica (kW)": float(p_rec_summary["p_hyd_kw"]),
                        "Potencia al eje estimada (kW)": p_rec_shaft,
                        "Potencia de entrada estimada (kW)": p_input_rec,
                        "Diferencia de potencia al eje vs 60 Hz (kW)": p_delta_shaft,
                        "Diferencia de potencia de entrada vs 60 Hz (kW)": p_delta_input,
                        "Carga estimada respecto a P2 (%)": load_rec_pct,
                        "Horas para igual volumen diario": trec_same_volume,
                        "Energía estimada para igual volumen (kWh/día)": erec_same_volume,
                    },
                ])
                with st.expander("Ver comparación detallada de potencia, carga del motor y energía", expanded=False):
                    st.dataframe(power_compare_df.round(3), use_container_width=True, hide_index=True)

                if p_delta_input <= 0:
                    st.warning("La estimación no muestra una reducción de potencia de entrada frente a 60 Hz. Revisa la selección, las eficiencias supuestas y los límites del modelo.")
                if p2_nominal_kw > 0 and load_60_pct > 100.0:
                    st.warning("La potencia al eje estimada en el punto de operación a 60 Hz supera la P2 nominal de catálogo. El motor podría estar subdimensionado; verifica con la curva de potencia absorbida del fabricante.")

                st.caption(
                    f"P2 nominal de catálogo: {p2_nominal_kw:.2f} kW. La carga P2 (%) compara la potencia al eje estimada con esa potencia nominal. "
                    f"Para la potencia de entrada se utilizan η de motor = {eta_motor_est*100:.1f} % y η de variador = {eta_drive_est*100:.1f} %, "
                    f"además de η de bomba = {eta_power*100:.1f} % constante entre frecuencias. Son supuestos editables, no mediciones de consumo ni curvas certificadas. "
                    "La energía eléctrica diaria se estima para entregar el mismo volumen de diseño, ajustando las horas al caudal real de cada punto."
                )
        else:
            st.error(
                "NINGUNA FRECUENCIA ENTRE 60 Y 45 Hz CUMPLE SIMULTÁNEAMENTE EL CAUDAL Y LA ALTURA DE DISEÑO. "
                "No se recomienda una frecuencia de operación. Selecciona una bomba con mayor capacidad o revisa el punto hidráulico; "
                "no debe utilizarse el punto más cercano como si satisficiera la demanda."
            )
            if selected_operating_point.get("status") == "OK":
                st.caption(
                    f"A 60 Hz, esta bomba entrega Q = {selected_operating_point['q_op']:.2f} m³/h y "
                    f"H = {selected_operating_point['h_op']:.2f} m frente a Qd = {design['q']:.2f} m³/h y "
                    f"Hd = {design_system_head:.2f} m. No se enviará un punto no conforme al dimensionamiento FV."
                )
                if p60_summary is not None:
                    p60_shaft_only = float(p60_summary["p_shaft_kw"])
                    p60_input_only = p60_shaft_only / eta_electric
                    p2_only = float(selected_pump.get("p2_kw", 0.0))
                    load_60_only = 100.0 * p60_shaft_only / p2_only if p2_only > 0 else float("nan")
                    nofit_cols = st.columns(3)
                    nofit_cols[0].metric("Potencia al eje estimada a 60 Hz", f"{p60_shaft_only:.2f} kW")
                    nofit_cols[1].metric("Potencia eléctrica estimada a 60 Hz", f"{p60_input_only:.2f} kW")
                    nofit_cols[2].metric("Carga estimada respecto a P2", f"{load_60_only:.1f} %" if math.isfinite(load_60_only) else "—")
                    st.caption("Se muestra únicamente la referencia a 60 Hz. No se calcula ahorro ni se recomienda una frecuencia inferior porque ninguna de las frecuencias evaluadas cumple simultáneamente caudal y altura.")

        overlay_frequencies = PUMP_CURVE_FREQUENCIES_HZ
        overlay_results = {
            frequency: solve_operating_point(selected_pump, frequency, _system_head_values)
            for frequency in overlay_frequencies
        }
        q_overlay_max = max(valid_flow_range(selected_pump, BASE_SELECTION_FREQUENCY_HZ)[1] * 1.045, float(design["q"]) * 1.02, 1.0)
        q_system_overlay = np.linspace(0.0, q_overlay_max, 420)
        system_overlay_df = system_head_curve(
            q_system_overlay,
            system_parameters["static_head_m"],
            system_parameters["pipe_length_m"],
            system_parameters["diameter_m"],
            system_parameters["roughness_m"],
            system_parameters["k_total"],
            system_parameters["water_temp_c"],
        )
        overlay_y_max = max(
            max(float(np.nanmax(np.asarray(pump_head(selected_pump, np.linspace(*valid_flow_range(selected_pump, frequency), 240), frequency), dtype=float))) for frequency in overlay_frequencies),
            float(np.nanmax(system_overlay_df["H_m"].to_numpy(dtype=float))) * 1.03,
            float(design_system_head) * 1.08,
            1.0,
        )
        overlay_colors = {
            60.0: "#f4b942",
            55.0: "#62d8e8",
            50.0: "#6bddb6",
            45.0: "#a78bfa",
        }
        fig_frequency = go.Figure()
        fig_frequency.add_trace(go.Scatter(
            x=system_overlay_df["Q_m3_h"], y=system_overlay_df["H_m"],
            mode="lines", name="Curva del sistema",
            line=dict(color="#f4f8ff", width=3, dash="dash"),
            hovertemplate="Sistema<br>Q = %{x:.2f} m³/h<br>H = %{y:.2f} m<extra></extra>",
        ))
        for frequency in overlay_frequencies:
            q_min_freq, q_max_freq = valid_flow_range(selected_pump, frequency)
            color = overlay_colors[frequency]
            if q_min_freq > 0:
                q_ext = np.linspace(0.0, q_min_freq, 90)
                h_ext = np.asarray(pump_head(selected_pump, q_ext, frequency), dtype=float)
                fig_frequency.add_trace(go.Scatter(
                    x=q_ext, y=h_ext, mode="lines",
                    name=f"{frequency:.0f} Hz · extrapolación",
                    line=dict(color=color, width=1.8, dash="dot"),
                    opacity=0.72, showlegend=False,
                    hovertemplate=f"{frequency:.0f} Hz · tramo extrapolado<br>Q = %{{x:.2f}} m³/h<br>H = %{{y:.2f}} m<extra></extra>",
                ))
            q_freq = np.linspace(q_min_freq, q_max_freq, 360)
            h_freq = np.asarray(pump_head(selected_pump, q_freq, frequency), dtype=float)
            is_optimum_curve = optimization_frequency is not None and math.isclose(
                optimization_frequency, float(frequency), abs_tol=1e-9
            )
            fig_frequency.add_trace(go.Scatter(
                x=q_freq, y=h_freq, mode="lines",
                name=f"Bomba · {frequency:.0f} Hz" + (" · mínima que cumple" if is_optimum_curve else ""),
                line=dict(color=color, width=4.5 if is_optimum_curve else 3.0,
                          dash="dash" if is_optimum_curve else "solid"),
                hovertemplate=f"Bomba {frequency:.0f} Hz<br>Q = %{{x:.2f}} m³/h<br>H = %{{y:.2f}} m<extra></extra>",
            ))
            operating_frequency = overlay_results[frequency]
            if operating_frequency["status"] == "OK":
                q_freq_op = float(operating_frequency["q_op"])
                h_freq_op = float(operating_frequency["h_op"])
                meets_freq = (q_freq_op >= float(design["q"]) * 0.9995) and (h_freq_op >= float(design_system_head) * 0.9995)
                fig_frequency.add_trace(go.Scatter(
                    x=[q_freq_op], y=[h_freq_op],
                    mode="markers+text", name=f"Operación · {frequency:.0f} Hz",
                    text=[f"{frequency:.0f} Hz" + (" ✓" if meets_freq else " · no cumple")],
                    textposition="top right",
                    marker=dict(size=10, color=color, symbol="circle" if meets_freq else "x", line=dict(color="white", width=1.1)),
                    hovertemplate=f"Operación {frequency:.0f} Hz<br>Qop = %{{x:.2f}} m³/h<br>Hop = %{{y:.2f}} m<br>¿Cumple Q y H?: {'Sí' if meets_freq else 'No'}<extra></extra>",
                ))

        # Si la frecuencia factible está entre las curvas de referencia, añadir
        # una curva destacada de esa misma bomba.
        if optimization_result is not None and not any(
            math.isclose(optimization_frequency, float(frequency), abs_tol=1e-9)
            for frequency in overlay_frequencies
        ):
            q_min_opt, q_max_opt = valid_flow_range(selected_pump, optimization_frequency)
            q_opt_curve = np.linspace(q_min_opt, q_max_opt, 360)
            h_opt_curve = np.asarray(pump_head(selected_pump, q_opt_curve, optimization_frequency), dtype=float)
            fig_frequency.add_trace(go.Scatter(
                x=q_opt_curve, y=h_opt_curve, mode="lines",
                name=f"Bomba · {optimization_frequency:.1f} Hz · mínima que cumple",
                line=dict(color="#ff8066", width=4, dash="dash"),
                hovertemplate=f"Bomba recomendada {optimization_frequency:.1f} Hz<br>Q = %{{x:.2f}} m³/h<br>H = %{{y:.2f}} m<extra></extra>",
            ))
        fig_frequency.add_trace(go.Scatter(
            x=[float(design["q"])], y=[float(design_system_head)],
            mode="markers", name="Punto de diseño",
            marker=dict(size=11, color="#ff6b6b", symbol="diamond", line=dict(color="white", width=1.1)),
            hovertemplate="Diseño<br>Q = %{x:.2f} m³/h<br>H = %{y:.2f} m<extra></extra>",
        ))
        if optimization_result is not None:
            fig_frequency.add_trace(go.Scatter(
                x=[optimization_result["q_op"]], y=[optimization_result["h_op"]],
                mode="markers+text", name=f"Operación mínima que cumple · {optimization_frequency:.1f} Hz",
                text=[f"Cumple · {optimization_frequency:.1f} Hz"], textposition="bottom right",
                marker=dict(size=16, color="#ff8066", symbol="star", line=dict(color="white", width=1.3)),
                hovertemplate=f"Frecuencia mínima que cumple {optimization_frequency:.1f} Hz<br>Qop = %{{x:.2f}} m³/h<br>Hop = %{{y:.2f}} m<extra></extra>",
            ))
        fig_frequency.update_layout(
            title=f"Curvas de bombeo de {selected_pump['model']} a 60, 55, 50 y 45 Hz" + (f" · mínima que cumple {optimization_frequency:.1f} Hz" if optimization_result is not None else " · sin frecuencia factible"),
            xaxis=dict(title="Caudal Q (m³/h)", range=[0, q_overlay_max], rangemode="tozero"),
            yaxis=dict(title="Altura H (m)", range=[0, overlay_y_max], rangemode="tozero"),
            height=580, template="plotly_dark", hovermode="closest",
            margin=dict(l=25, r=25, t=65, b=85),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(10,24,39,.55)",
            legend=dict(orientation="h", y=-0.27),
        )
        st.plotly_chart(fig_frequency, use_container_width=True)

        # El módulo FV solo recibe un punto que cumple simultáneamente Q y H.
        # Si no existe frecuencia factible, se bloquea el dimensionamiento.
        if optimization_result is not None:
            pv_operating_point = optimization_result
            pv_operating_label = "frecuencia mínima que cumple Q y H"
            pv_operating_status = "OK"
        else:
            pv_operating_point = selected_operating_point
            pv_operating_label = "sin punto que cumpla el diseño"
            pv_operating_status = "NO_MEETS_DESIGN"
        st.session_state.selected_pump_operating_point = {
            **pv_operating_point,
            "status": pv_operating_status,
            "model_name": selected_pump["model"],
            "family": selected_pump["family"],
            "p2_kw": selected_pump["p2_kw"],
            "eta_pump": eta_power,
            "operating_selection_basis": pv_operating_label,
        }

        # Barrido completo de frecuencias en pasos de 0.5 Hz.
        p60_reference = p60_summary["p_shaft_kw"] if p60_summary is not None else None
        scan_rows = []
        for result in frequency_scan_results:
            is_valid = result["status"] == "OK"
            if is_valid:
                power_result = estimate_operating_power(
                    float(result["q_op"]), float(result["h_op"]), eta_power
                )
                p_shaft = float(power_result["p_shaft_kw"])
                p_hyd = float(power_result["p_hyd_kw"])
                p_input = p_shaft / eta_electric
                p_rel_actual = 100.0 * p_shaft / p60_reference if p60_reference and p60_reference > 0 else float("nan")
                p_delta = p60_reference - p_shaft if p60_reference is not None else float("nan")
                p_input_60_reference = (p60_reference / eta_electric) if p60_reference is not None else None
                p_input_delta = (p_input_60_reference - p_input) if p_input_60_reference is not None else float("nan")
                p_input_delta_pct = (100.0 * p_input_delta / p_input_60_reference) if p_input_60_reference and p_input_60_reference > 0 else float("nan")
                load_pct = 100.0 * p_shaft / float(selected_pump["p2_kw"]) if float(selected_pump["p2_kw"]) > 0 else float("nan")
                status_text = "Cumple Q y H" if result.get("meets_design", False) else result.get("design_status", "No cumple diseño")
            else:
                p_shaft = p_hyd = p_input = p_rel_actual = p_delta = p_input_delta = p_input_delta_pct = load_pct = float("nan")
                status_text = result.get("design_status", result.get("status", "Sin intersección"))
            scan_rows.append({
                "Frecuencia (Hz)": float(result["frequency_hz"]),
                "RPM estimadas": round(float(result["rpm_est"])),
                "Q operación (m³/h)": round(float(result["q_op"]), 3) if is_valid else "—",
                "H operación (m)": round(float(result["h_op"]), 3) if is_valid else "—",
                "Margen Q (%)": round(float(result["q_margin_pct"]), 2) if is_valid else "—",
                "Margen H (%)": round(float(result["h_margin_pct"]), 2) if is_valid else "—",
                "Potencia hidráulica (kW)": round(p_hyd, 3) if is_valid else "—",
                "Potencia al eje estimada (kW)": round(p_shaft, 3) if is_valid else "—",
                "Potencia de entrada estimada (kW)": round(p_input, 3) if is_valid else "—",
                "Carga respecto a P2 nominal (%)": round(load_pct, 1) if is_valid else "—",
                "Potencia al eje vs 60 Hz (%)": round(p_rel_actual, 1) if is_valid else "—",
                "Reducción potencia al eje vs 60 Hz (kW)": round(p_delta, 3) if is_valid else "—",
                "Reducción potencia eléctrica vs 60 Hz (kW)": round(p_input_delta, 3) if is_valid else "—",
                "Reducción potencia eléctrica vs 60 Hz (%)": round(p_input_delta_pct, 1) if is_valid else "—",
                "Potencia ideal por afinidad (%)": round(float(result["power_relative_pct"]), 1),
                "Estado": status_text,
            })
        scan_df = pd.DataFrame(scan_rows)
        st.markdown("**Barrido de caudal, altura y potencia de 60 a 45 Hz (pasos de 0,5 Hz)**")
        with st.expander("Ver tabla completa de frecuencias", expanded=False):
            st.dataframe(scan_df, use_container_width=True, hide_index=True)
        st.download_button(
            "DESCARGAR BARRIDO DE FRECUENCIAS Y POTENCIA (CSV)",
            data=scan_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"barrido_frecuencias_potencia_{selected_pump['model'].replace('/', '-')}.csv",
            mime="text/csv",
        )
        st.markdown(
            '<div class="warn-box"><b>Criterio de regulación:</b> la bomba se selecciona una sola vez a 60 Hz. Después se busca la menor frecuencia (pasos de 0,5 Hz) que cumpla simultáneamente Qop ≥ Qd y Hop ≥ Hd. Una frecuencia que no alcanza cualquiera de los dos requisitos no se recomienda, aunque tenga una desviación combinada baja. La potencia al eje se estima como P = ρgQH/η con la eficiencia de bomba editable y constante; la P2 de catálogo es potencia nominal de salida del motor, no consumo eléctrico. La comparación de ahorro diario ajusta las horas de operación para suministrar el mismo volumen de diseño. La potencia por afinidad P/P60=(f/60)³ se muestra solo como referencia ideal. El catálogo no contiene curvas de eficiencia, potencia absorbida, BEP ni NPSH.</div>',
            unsafe_allow_html=True,
        )

        if show_friction:
            st.markdown("#### Balance de pérdidas en el punto de diseño")
            loss_data = pd.DataFrame({
                "Componente": [
                    "Altura estática",
                    "Pérdida distribuida · Darcy–Weisbach",
                    "Pérdida localizada · codos Crane",
                    "Altura dinámica total del sistema",
                ],
                "Altura (m)": [design["static"], design["hf"], design["h_elbows"], design["h"]],
            })
            st.dataframe(loss_data, use_container_width=True, hide_index=True)
            st.write(
                f"Reynolds: **{design['re']:.0f}** · Factor de fricción Darcy: **{design['f']:.5f}** · "
                f"Régimen: **{design['regime']}** · ΣK codos: **{design['k']:.3f}**"
            )
            if 2000 <= design["re"] < 4000:
                st.warning("El punto de diseño cae en la zona de transición (Re entre 2 000 y 4 000). El factor f mostrado se interpola para estimar la curva; el flujo en esa zona puede ser inestable.")
            st.caption("La potencia al eje se estima con P = ρgQH/η. No incluye pérdidas del variador, arranque eléctrico, selección del motor ni curva propia de la bomba.")

            st.markdown("#### Desglose de K utilizado para los codos")
            elbow_rows = []
            if design["n90"]:
                elbow_rows.append({"Tipo de accesorio": "Codo estándar 90°", "Cantidad": design["n90"], "K unitario": design["k90"], "K acumulado": design["n90"] * design["k90"]})
            if design["n45"]:
                elbow_rows.append({"Tipo de accesorio": "Codo estándar 45°", "Cantidad": design["n45"], "K unitario": design["k45"], "K acumulado": design["n45"] * design["k45"]})
            if elbow_rows:
                st.dataframe(pd.DataFrame(elbow_rows), use_container_width=True, hide_index=True)
            else:
                st.caption("No se ingresaron codos; ΣK = 0.")

            st.markdown("#### Tabla de pérdidas referenciales · Crane")
            st.caption("Fuente: Crane, *Flujo de fluidos en válvulas, accesorios y tuberías*, Apéndice A, Tabla A-24, página A-49 (PDF, pág. 176). Los coeficientes K de codos estándar se expresan como múltiplos de fT.")
            crane_reference_df = pd.DataFrame([
                {"Accesorio": "Codo estándar 90°", "Expresión Crane": "K = 30 fT", "K calculado": f"{30.0 * design['fT_crane']:.3f}"},
                {"Accesorio": "Codo estándar 45°", "Expresión Crane": "K = 16 fT", "K calculado": f"{16.0 * design['fT_crane']:.3f}"},
            ])
            st.dataframe(crane_reference_df, use_container_width=True, hide_index=True)
            st.caption(
                f"fT = {design['fT_crane']:.3f}; grupo de referencia estimado automáticamente: {design['crane_reference_group']}. "
                "La tabla A-24, página A-46 (PDF, pág. 173), proporciona fT para tubería comercial nueva de acero en turbulencia completa. "
                "El grupo se aproxima usando el diámetro interior ingresado y el diámetro representativo más cercano; no equivale a identificar exactamente el DN, OD o serie de la tubería. "
                "Si se conoce el K del fabricante del codo, debe utilizarse ese valor en lugar de esta referencia aproximada."
            )

        csv_curve = curve.to_csv(index=False).encode("utf-8-sig")
        st.download_button("DESCARGAR CURVA DEL SISTEMA (CSV)", data=csv_curve, file_name="curva_sistema_hydrovolt.csv", mime="text/csv")
    else:
        st.markdown('<div class="warn-box">Ingresa las dimensiones hidráulicas y pulsa <b>Calcular curva del sistema</b>. La gráfica mostrará la altura estática más las pérdidas de carga para diferentes caudales.</div>', unsafe_allow_html=True)

# =========================== TAB 3: GENERADOR FV ============================
with tab_pv:
    st.markdown("## Dimensionamiento del generador fotovoltaico")
    st.markdown(
        '<div class="section-sub">Calcula la potencia fotovoltaica y el número de módulos a partir de la demanda eléctrica del bombeo, la irradiación histórica NASA POWER y la potencia nominal de cada panel.</div>',
        unsafe_allow_html=True,
    )

    nasa_for_pv = st.session_state.nasa_df
    hydraulic_for_pv = st.session_state.get("hydraulic_design")
    pump_operating_for_pv = st.session_state.get("selected_pump_operating_point")
    pump_point_unavailable = False
    if hydraulic_for_pv is not None and pump_operating_for_pv is not None:
        if pump_operating_for_pv.get("status") == "OK":
            hydraulic_for_pv = {**hydraulic_for_pv, "q": float(pump_operating_for_pv["q_op"]), "h": float(pump_operating_for_pv["h_op"]), "pump_model": pump_operating_for_pv.get("model_name"), "pump_frequency_hz": pump_operating_for_pv.get("frequency_hz")}
        else:
            hydraulic_for_pv = None
            pump_point_unavailable = True
    area_for_pv = float(st.session_state.get("project_hectares", 1.0))

    if nasa_for_pv is None:
        st.warning("Primero consulta NASA POWER en la pestaña Agricultura. La irradiación del mes de diseño se obtendrá de esa serie histórica.")
    if hydraulic_for_pv is None:
        if pump_point_unavailable:
            st.warning("No existe un punto de operación válido para la bomba y frecuencia seleccionadas. Regresa a Sistema de bombeo, cambia el modelo o la frecuencia y vuelve a comprobar la intersección.")
        else:
            st.warning("Primero calcula la curva del sistema y selecciona una bomba con intersección válida en la pestaña Sistema de bombeo.")

    if nasa_for_pv is not None:
        month_names = MONTHS_ES
        min_month_data = nasa_for_pv.groupby("Mes")["Radiacion_kWh_m2_dia"].mean().dropna()
        if not min_month_data.empty:
            worst_month_number = int(min_month_data.idxmin())
            worst_month_name = MONTHS_ES[worst_month_number - 1]
            worst_hsp = float(min_month_data.min())
        else:
            worst_month_name, worst_hsp = "No disponible", float("nan")
        default_month_name = worst_month_name if worst_month_name in month_names else st.session_state.get("selected_month", "Julio")
        default_month_index = month_names.index(default_month_name) if default_month_name in month_names else 6
        month_design = st.selectbox("Mes para dimensionamiento solar", month_names, index=default_month_index, key="pv_design_month")
        month_number = month_names.index(month_design) + 1
        monthly_solar = nasa_for_pv[nasa_for_pv["Mes"] == month_number]["Radiacion_kWh_m2_dia"].dropna()
        hsp_nasa = float(monthly_solar.mean()) if not monthly_solar.empty else float("nan")
        if math.isfinite(hsp_nasa) and hsp_nasa > 0:
            solar_a, solar_b = st.columns(2)
            solar_a.metric(f"HSP estimadas · {month_design}", f"{hsp_nasa:.2f} h/día")
            solar_b.metric("Mes de menor radiación histórica", f"{worst_month_name}", f"{worst_hsp:.2f} kWh/m²/día" if math.isfinite(worst_hsp) else None)
        else:
            st.error("No se encontró radiación válida para el mes seleccionado en la serie NASA POWER.")
    else:
        month_design = st.session_state.get("selected_month", "Julio")
        hsp_nasa = float("nan")
        worst_month_name, worst_hsp = "No disponible", float("nan")

    if hydraulic_for_pv is not None:
        st.markdown("### Datos que provienen del cálculo hidráulico")
        hq1, hq2, hq3 = st.columns(3)
        hq1.metric("Caudal de operación", f"{hydraulic_for_pv['q']:.2f} m³/h")
        hq2.metric("Altura de operación", f"{hydraulic_for_pv['h']:.2f} m")
        hq3.metric("Eficiencia estimada de bomba", f"{hydraulic_for_pv.get('eta_pump', 0.65)*100:.1f} %")
        if hydraulic_for_pv.get("pump_model"):
            st.caption(f"Punto de operación usado para el cálculo FV: Pedrollo {hydraulic_for_pv['pump_model']} · {hydraulic_for_pv['pump_frequency_hz']:.1f} Hz. La frecuencia proviene del ajuste H–Q en pasos de 0.5 Hz (si existe intersección válida); la eficiencia continúa siendo un dato editable estimado, no un valor extraído de la curva de catálogo.")

    st.markdown("### Datos de los módulos y del accionamiento")
    st.caption("La eficiencia de bomba es un supuesto editable del módulo hidráulico; el Excel de curvas contiene H–Q y P2 nominal, pero no curvas de eficiencia. Los demás parámetros se pueden modificar con datos de las fichas técnicas reales.")
    with st.form("pv_sizing_form"):
        pv1, pv2, pv3 = st.columns(3)
        with pv1:
            panel_wp = st.number_input("Potencia nominal de cada panel (Wp)", min_value=50.0, max_value=1000.0, value=550.0, step=10.0, help="Potencia pico indicada en la ficha técnica del módulo fotovoltaico.")
            eta_motor_pct = st.number_input("Eficiencia del motor (%)", min_value=10.0, max_value=100.0, value=90.0, step=1.0, key="pv_eta_motor_pct_v14")
        with pv2:
            eta_drive_pct = st.number_input("Eficiencia del variador/controlador (%)", min_value=10.0, max_value=100.0, value=95.0, step=1.0, key="pv_eta_drive_pct_v14")
            pr_pct = st.number_input("Rendimiento global FV · PR (%)", min_value=10.0, max_value=100.0, value=80.0, step=1.0, help="Agrupa pérdidas del generador FV como temperatura, cableado, suciedad y conversión que no se hayan incluido en otra eficiencia.")
        with pv3:
            pumping_hours_pv = st.number_input("Horas de bombeo por día (h/día)", min_value=0.1, max_value=24.0, value=float(st.session_state.get("pumping_hours_day", 6.0)), step=0.5)
            number_pumps = st.number_input("Número de bombas iguales", min_value=1, max_value=50, value=1, step=1)
        start_factor = st.number_input("Factor simplificado de pico de arranque", min_value=1.0, max_value=5.0, value=1.20, step=0.05, help="El software MATLAB anterior utilizaba 1.20. Sustitúyelo por el dato del motor/controlador cuando esté disponible.")
        sizing_method = st.radio(
            "Criterio de conteo de paneles",
            ["Por energía diaria (recomendado)", "Criterio simplificado anterior (energía y pico)"],
            horizontal=True,
            help="El pico de arranque debe verificarse principalmente contra el controlador/variador. El criterio anterior se conserva solo para comparar con el software MATLAB.",
        )
        pv_submit = st.form_submit_button("CALCULAR NÚMERO DE PANELES", type="primary", use_container_width=True)

    if pv_submit:
        if nasa_for_pv is None or hydraulic_for_pv is None:
            st.error("Para calcular los paneles primero necesitas datos NASA POWER y un punto de diseño hidráulico.")
        elif not math.isfinite(hsp_nasa) or hsp_nasa <= 0:
            st.error("La HSP del mes seleccionado no es válida. Selecciona otro mes o revisa la consulta NASA POWER.")
        else:
            try:
                result_pv = calculate_pv_module_count(
                    q_m3h=float(hydraulic_for_pv["q"]),
                    head_m=float(hydraulic_for_pv["h"]),
                    pump_efficiency=float(hydraulic_for_pv.get("eta_pump", 0.65)),
                    motor_efficiency=float(eta_motor_pct) / 100.0,
                    drive_efficiency=float(eta_drive_pct) / 100.0,
                    pumping_hours_day=float(pumping_hours_pv),
                    hsp_h_day=float(hsp_nasa),
                    performance_ratio=float(pr_pct) / 100.0,
                    panel_power_wp=float(panel_wp),
                    start_factor=float(start_factor),
                    number_of_pumps=int(number_pumps),
                    area_ha=area_for_pv,
                )
                result_pv.update({
                    "panel_wp": float(panel_wp),
                    "hsp": float(hsp_nasa),
                    "month": month_design,
                    "hours": float(pumping_hours_pv),
                    "eta_motor_pct": float(eta_motor_pct),
                    "eta_drive_pct": float(eta_drive_pct),
                    "pr_pct": float(pr_pct),
                    "start_factor": float(start_factor),
                    "number_of_pumps": int(number_pumps),
                    "area_ha": area_for_pv,
                    "method": sizing_method,
                    "q_m3h": float(hydraulic_for_pv["q"]),
                    "head_m": float(hydraulic_for_pv["h"]),
                    "pump_model": hydraulic_for_pv.get("pump_model", ""),
                    "pump_frequency_hz": hydraulic_for_pv.get("pump_frequency_hz", None),
                })
                st.session_state.pv_result = result_pv
                st.success("Dimensionamiento fotovoltaico calculado.")
            except Exception as exc:
                st.error(f"No se pudo calcular el número de paneles: {exc}")

    result_pv = st.session_state.get("pv_result")
    if result_pv and (result_pv.get("month") != month_design or abs(float(result_pv.get("area_ha", area_for_pv)) - area_for_pv) > 1e-9):
        st.session_state.pv_result = None
        result_pv = None
        st.info("Cambiaste el mes solar o la superficie del proyecto. Vuelve a calcular el dimensionamiento fotovoltaico para actualizar los resultados.")
    if result_pv:
        chosen_energy_method = result_pv["method"] == "Por energía diaria (recomendado)"
        panels_per_pump = int(result_pv["panels_energy_per_pump"] if chosen_energy_method else result_pv["panels_legacy_per_pump"])
        panels_total = int(result_pv["panels_energy_total"] if chosen_energy_method else result_pv["panels_legacy_total"])
        installed_kwp = float(result_pv["installed_energy_kwp"] if chosen_energy_method else result_pv["installed_legacy_kwp"])
        panels_per_ha = panels_total / max(float(result_pv["area_ha"]), 1e-9)

        st.markdown("## Resultado del dimensionamiento")
        st.caption("Resultados principales solicitados: potencia eléctrica, potencia considerada con factor de arranque, paneles por hectárea y paneles totales.")
        out1, out2, out3 = st.columns(3)
        out1.metric("Potencia eléctrica requerida", f"{result_pv['p_input_kw']*1000:.0f} W")
        out2.metric("Potencia considerada con arranque", f"{result_pv['start_power_total_kw']*1000:.0f} W")
        out3.metric("Potencia FV requerida por energía", f"{result_pv['p_fv_required_kwp']:.2f} kWp")

        n1, n2, n3 = st.columns(3)
        n1.metric("Paneles por bomba", f"{panels_per_pump:,}")
        n2.metric("Número de paneles totales", f"{panels_total:,}")
        n3.metric("Paneles por hectárea", f"{panels_per_ha:.1f}")

        details1, details2, details3, details4 = st.columns(4)
        details1.metric("Potencia hidráulica", f"{result_pv['p_hyd_kw']:.2f} kW")
        details2.metric("Potencia al eje", f"{result_pv['p_shaft_kw']:.2f} kW")
        details3.metric("Energía eléctrica diaria", f"{result_pv['daily_energy_kwh']:.2f} kWh/día")
        details4.metric("Capacidad FV instalada", f"{installed_kwp:.2f} kWp")

        fig_pv = go.Figure()
        fig_pv.add_trace(go.Bar(
            x=["Potencia FV requerida", "Potencia FV instalada"],
            y=[result_pv["p_fv_required_kwp"], installed_kwp],
            marker_color=["#58c9df", "#6bddb6"],
            text=[f"{result_pv['p_fv_required_kwp']:.2f} kWp", f"{installed_kwp:.2f} kWp"],
            textposition="outside",
            name="Potencia pico",
        ))
        fig_pv.update_layout(
            title="Verificación de potencia del generador fotovoltaico",
            yaxis_title="Potencia pico (kWp)",
            height=360,
            template="plotly_dark",
            showlegend=False,
            margin=dict(l=20, r=20, t=60, b=25),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(10,24,39,.55)",
        )
        st.plotly_chart(fig_pv, use_container_width=True)

        if chosen_energy_method:
            st.info("El número recomendado de paneles se determina por energía diaria. La potencia considerada con pico de arranque se muestra por separado y debe verificarse contra la capacidad de sobrecarga y corriente del controlador/variador; los Wp de los paneles no garantizan por sí solos el arranque del motor.")
        else:
            st.warning("Se aplicó el criterio simplificado del MATLAB anterior: el conteo usa el mayor valor entre la potencia FV por energía y el pico de arranque estimado. Es una aproximación conservadora, pero no sustituye la verificación de corriente de arranque y capacidad de sobrecarga del controlador/variador.")

        st.caption(f"HSP usada: {result_pv['hsp']:.2f} h/día · mes: {result_pv['month']} · PR: {result_pv['pr_pct']:.1f} % · potencia nominal del panel: {result_pv['panel_wp']:.0f} Wp · área: {result_pv['area_ha']:.2f} ha · bombas: {result_pv['number_of_pumps']} · riego: {st.session_state.get('selected_irrigation_method', 'No indicado')}")
        st.markdown('<div class="warn-box"><b>Nota sobre la irradiación:</b> NASA POWER entrega aquí radiación global sobre superficie horizontal (GHI). Se usa como aproximación inicial de HSP; la formulación del informe define HPOA como irradiación en el plano de los módulos. Para el dimensionamiento definitivo habrá que convertir GHI a plano inclinado usando la inclinación y orientación del arreglo y las componentes directa/difusa, o introducir HPOA medida.</div>', unsafe_allow_html=True)

        export_pv = pd.DataFrame([{
            "Mes_diseno": result_pv["month"],
            "HSP_h_dia": result_pv["hsp"],
            "Q_m3_h": result_pv["q_m3h"],
            "H_m": result_pv["head_m"],
            "Bomba_Pedrollo": result_pv.get("pump_model", ""),
            "Frecuencia_Hz": result_pv.get("pump_frequency_hz", None),
            "Potencia_hidraulica_kW": result_pv["p_hyd_kw"],
            "Potencia_eje_kW": result_pv["p_shaft_kw"],
            "Potencia_electrica_kW": result_pv["p_input_kw"],
            "Energia_diaria_kWh": result_pv["daily_energy_kwh"],
            "Potencia_FV_requerida_kWp": result_pv["p_fv_required_kwp"],
            "Pico_arranque_estimado_kW": result_pv["start_power_total_kw"],
            "Paneles_por_bomba": panels_per_pump,
            "Numero_bombas": result_pv["number_of_pumps"],
            "Paneles_totales": panels_total,
            "Paneles_equivalentes_por_ha": panels_per_ha,
            "Potencia_FV_instalada_kWp": installed_kwp,
            "Cultivo": st.session_state.get("selected_crop", ""),
            "Sistema_de_riego": st.session_state.get("selected_irrigation_method", ""),
            "Eficiencia_de_riego_pct": 100.0 * float(st.session_state.get("irrigation_efficiency", 0.0)),
        }])
        st.download_button("DESCARGAR DIMENSIONAMIENTO FV (CSV)", data=export_pv.to_csv(index=False).encode("utf-8-sig"), file_name="dimensionamiento_fotovoltaico_hydrovolt.csv", mime="text/csv")
    else:
        st.markdown('<div class="warn-box">Completa la consulta NASA POWER y calcula primero la curva del sistema. Después ingresa la potencia nominal de los paneles y las eficiencias de motor/accionamiento para obtener el número de módulos.</div>', unsafe_allow_html=True)


# ======================= TAB 4: VIABILIDAD ECONÓMICA ========================
with tab_econ:
    render_economic_tab()


# ============================== TAB 5: MÉTODO ===============================
with tab_method:
    st.markdown("## Metodología, supuestos y fuentes")
    st.markdown("### Datos climáticos")
    st.markdown("- Fuente meteorológica: **NASA POWER**, comunidad **AG (Agroclimatology)**, servicio Daily Point API.\n- Parámetros descargados: `ALLSKY_SFC_SW_DWN`, `T2M`, `T2M_MAX`, `T2M_MIN`, `T2MDEW`, `WS2M` y `PRECTOTCORR`.\n- La consulta utiliza latitud y longitud del punto indicado; los valores de coordenadas precargados corresponden a localidades capitales departamentales y deben sustituirse por las del predio para el diseño final.\n- Radiación y meteorología se procesan como series históricas diarias; las gráficas presentan promedios climatológicos por mes del periodo elegido.")
    st.markdown("### Demanda de riego")
    st.latex(r"ET_c = K_c\,ET_o")
    st.latex(r"d_{net}=\max(0,ET_c-P_{eff}),\qquad d_{bruta}=d_{net}/\eta_{riego}")
    st.latex(r"V_{req,d}=10 A d_{bruta}")
    st.markdown("El cálculo de ETo sigue FAO-56 Penman–Monteith con radiación, temperaturas, punto de rocío y viento a 2 m. El sistema de riego recomendado por cultivo modifica el valor inicial de eficiencia, que permanece editable. La precipitación efectiva puede omitirse, ingresarse manualmente o estimarse como una fracción configurable de la precipitación media mensual de NASA POWER.")
    st.markdown("### Dimensionamiento fotovoltaico")
    st.latex(r"P_h=\rho gQH,\quad P_{eje}=P_h/\eta_b,\quad P_{motor}=P_{eje}/\eta_m,\quad P_{entrada}=P_{motor}/\eta_{drive}")
    st.latex(r"E_{día}=P_{entrada}t_b,\quad P_{FV,req}=\frac{E_{día}}{HSP\,PR},\quad N_{mod}=\left\lceil\frac{1000P_{FV,req}}{P_{mod}}\right\rceil")
    st.markdown("El número de módulos se calcula por energía diaria conforme a las ecuaciones del informe. La potencia considerada con pico de arranque se reporta por separado; el criterio simplificado heredado queda disponible como comparación, pero no sustituye la verificación de corriente de arranque y capacidad de sobrecarga del controlador/variador.")
    st.markdown("### Viabilidad económica y comparación con diésel")
    st.latex(r"CCV=\sum_{t=0}^{N}\frac{C_t}{(1+i)^t},\qquad VAN_{inc}=\sum_{t=0}^{N}\frac{C_{t,diésel}-C_{t,FV}}{(1+i)^t}")
    st.latex(r"V_{comb}=P\,\frac{V_{año}}{Q_{op}}\,c_{esp}\quad[\text{L/año}],\qquad CNA=\frac{CCV}{\sum_t V_{agua,t}/(1+i)^t}\quad[\text{moneda/m}^3]")
    st.markdown("La alternativa diésel entrega el mismo caudal y altura y bombea el mismo volumen anual, igual a la demanda bruta de riego de los 12 meses calculada en la pestaña Agricultura (limitada a la capacidad del diseño); las horas anuales son V_año/Q_op. Las electrobombas se reponen según su vida útil en ambas alternativas y al final del horizonte se descuenta el valor residual lineal de los equipos. La evaluación es a precios constantes (tasa y alzas reales). En motobomba, P es la potencia al eje; con grupo electrógeno, la potencia eléctrica del motor de la bomba. El consumo se estima con un consumo específico editable (L/kWh) o con el consumo horario de la ficha técnica. El VAN incremental positivo indica que el ahorro de combustible, mantenimiento y reposiciones del diésel compensa la mayor inversión FV. La TIR incremental se resuelve por bisección y el periodo de recuperación se interpola sobre el flujo acumulado. Cada grupo de datos puede ingresarse en soles, dólares o euros; se convierte a la moneda de resultados con los tipos de cambio indicados (soles por unidad). El precio del diésel puede ingresarse por galón (1 gal = 3,785 L) o por litro. Emisiones: 2,68 kg CO₂ por litro de diésel.")
    st.markdown("### Sistemas de riego — supuestos iniciales")
    st.markdown("La recomendación se asigna por tipo de cultivo como punto de partida y puede modificarse. Los valores predeterminados de eficiencia son orientativos: surcos/inundación 60%, aspersión 75%, microaspersión 85% y goteo 90%. La eficiencia real debe verificarse en campo y depende de conducción, distribución, aplicación, suelo, topografía, presión y mantenimiento.")
    st.markdown("### Curva del sistema hidráulico")
    st.latex(r"H(Q)=H_{estática}+\left[f(Q)\frac{L}{D}+\sum K_{codos}\right]\frac{8Q^2}{\pi^2D^4g}")
    st.latex(r"v=\frac{4Q}{\pi D^2},\qquad Re=\frac{\rho vD}{\mu}")
    st.latex(r"\frac{1}{\sqrt f}=-2\log_{10}\left(\frac{\varepsilon}{3.7D}+\frac{2.51}{Re\sqrt f}\right)")
    st.latex(r"h_{codos}=\left(\sum K_i\right)\frac{v^2}{2g},\qquad K_{90}=30f_T,\quad K_{45}=16f_T")
    st.latex(r"K_i=f\frac{L_{eq,i}}{D}\quad\text{(equivalencia; no se suma junto con el mismo }K_i\text{)}")
    st.markdown("Para Re < 2 000 se emplea f = 64/Re; para Re > 4 000 se resuelve Colebrook–White por bisección iterativa. Entre 2 000 y 4 000 se interpola como aproximación, porque Crane identifica esa franja como zona crítica/transicional. Las pérdidas locales consideradas corresponden exclusivamente a codos estándar de 90° y 45°; no se consideran válvulas, filtros, entradas, salidas ni curvas especiales. El usuario ingresa el diámetro interior real para los cálculos hidráulicos. A partir de ese diámetro, HYDROVOLT estima automáticamente el grupo fT tabulado por Crane cuyo diámetro representativo es el más cercano. Esta correspondencia es aproximada porque el diámetro interior no identifica por sí solo el diámetro nominal, exterior ni la serie de la tubería. No se combina K con L_eq/D para un mismo codo, para evitar doble contabilización. Fuente de K: Crane, Apéndice A, Tabla A-24, p. A-49; fT: tabla A-24, p. A-46.")
    st.markdown("### Curvas de bombas Pedrollo y variación de frecuencia")
    st.latex(r"H_{60}(Q)=a+bQ-cQ^2")
    st.latex(r"H_f(Q)=ar^2+brQ-cQ^2,\qquad r=\frac{f}{60}")
    st.markdown("El catálogo incorporado contiene 63 modelos de 21 familias Pedrollo serie F (EN 733), con coeficientes obtenidos por regresión polinómica de grado 2 por mínimos cuadrados sobre los puntos de la hoja Datos del archivo Ecuaciones_bombas_Pedrollo_F_60Hz.xlsx. El caudal se expresa en m³/h y la altura en m. La selección automática compara los puntos de operación de los 63 modelos exclusivamente a 60 Hz. Primero prioriza las bombas cuya intersección a 60 Hz cubre o supera el punto de diseño (Qop ≥ Qd y Hop ≥ Hd), para que posteriormente pueda reducirse la frecuencia; dentro de ese conjunto minimiza la desviación relativa combinada de caudal y altura. Si ninguna bomba cubre el diseño, presenta la alternativa válida más cercana y advierte que reducir la frecuencia no subsana la falta de capacidad. P2 solo desempata recomendaciones equivalentes. La familia que acompaña al modelo recomendado siempre procede del mismo registro del catálogo; la preselección digitalizada por mapa se muestra únicamente como orientación independiente. Cada ecuación se evalúa dentro del Q mínimo y Q máximo tabulados, escalados por r. Si no hay intersección dentro del rango del catálogo, no se extrapola y se informa la condición.")
    st.markdown("La primera gráfica y la selección definitiva de modelo permanecen fijadas a 60 Hz. El mismo registro de bomba seleccionado se utiliza en la tarjeta, ecuación, curvas y dimensionamiento FV. La segunda gráfica superpone las curvas completas de esa bomba a 60, 55, 50 y 45 Hz junto con la curva del sistema y los puntos de operación. HYDROVOLT evalúa frecuencias entre 60 y 45 Hz en incrementos de 0,5 Hz y recomienda únicamente la menor frecuencia que satisface simultáneamente Qop ≥ Qd y Hop ≥ Hd. Si ninguna cumple los dos requisitos, no se recomienda una frecuencia y no se envía un punto no conforme al dimensionamiento FV. La tabla complementaria presenta las 31 frecuencias evaluadas. Las RPM se estiman proporcionalmente desde 3450 rpm a 60 Hz. La potencia hidraulica y al eje se estiman mediante P_h = ρgQH y P_eje = P_h/η_bomba. La potencia de entrada se aproxima adicionalmente mediante las eficiencias editables de bomba, motor y variador. Se presentan por separado la potencia al eje a 60 Hz y a la frecuencia factible, su reduccion en kW y porcentaje, la potencia electrica de entrada estimada en ambos escenarios y su diferencia. Tambien se muestra la carga aproximada respecto a P2 nominal y la energia electrica de entrada estimada para bombear el mismo volumen diario, ajustando las horas al caudal de cada punto. La relación ideal P/P60=(f/60)^3 se presenta aparte y no representa consumo eléctrico medido. P2 es la potencia nominal de salida del motor indicada en el catálogo, no la potencia eléctrica absorbida. El Excel tampoco contiene BEP ni NPSH; la recomendación H-Q no equivale a una selección definitiva por máxima eficiencia y debe verificarse con las curvas oficiales del fabricante.")
    st.markdown("### Fuentes de referencia")
    st.markdown("""- [NASA POWER Data Access Viewer](https://power.larc.nasa.gov/data-access-viewer/)
- [NASA POWER Daily API — documentación](https://power.larc.nasa.gov/docs/services/api/temporal/daily/)
- [NASA POWER — parámetros](https://power.larc.nasa.gov/docs/tutorials/parameters/)
- [FAO-56: evapotranspiración del cultivo, capítulo 5](https://www.fao.org/4/x0490e/x0490e0a.htm)
- [FAO-56: coeficientes Kc, capítulo 6](https://www.fao.org/4/X0490E/x0490e0b.htm)
- [MIDAGRI: Manual Nº 6 — Cálculo de eficiencia para sistemas de riego](https://www.gob.pe/institucion/midagri/informes-publicaciones/6197883-manual-n-6-calculo-de-eficiencia-para-sistemas-de-riego)
- [FAO: eficiencias indicativas de riego](https://www.fao.org/4/t7202e/t7202e08.htm)
- [MIDAGRI: boletines estadísticos El Agro en Cifras](https://www.gob.pe/institucion/midagri/informes-publicaciones)""")
    st.markdown('<div class="warn-box"><b>Advertencia de alcance:</b> las listas de cultivos por departamento son una base inicial de cultivos regionalmente representativos; no constituyen un mapa oficial de aptitud agroecológica ni garantizan que sean recomendables en cualquier distrito. La recomendación de riego y sus eficiencias son criterios iniciales editables, no una selección agronómica definitiva. Antes de cerrar la tesis, deben contrastarse con estadísticas MIDAGRI/SIEA, INIA, suelo, topografía, calidad y disponibilidad de agua y calendario de siembra local. La preselección de familia Pedrollo proviene de contornos digitalizados aproximadamente; las ecuaciones H–Q se ajustan a los puntos del Excel proporcionado y no sustituyen la curva oficial del fabricante. No se dispone todavía de curvas de eficiencia, BEP ni NPSH para verificar el punto óptimo completo.</div>', unsafe_allow_html=True)

st.markdown("---")
st.caption("HYDROVOLT · Versión 1.5.1 en Python · Todos los resultados son de pre-dimensionamiento y deben validarse con datos de campo y fichas técnicas oficiales.")
