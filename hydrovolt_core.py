# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HydroVolt-UCSM. Ver el archivo LICENSE.
# HydroVolt-Python: https://github.com/HydroVolt-UCSM/hydrovolt-python
"""Funciones de cálculo de HydroVolt-Python, independientes de la interfaz.

Este módulo no importa Streamlit: puede usarse desde scripts, cuadernos o
pruebas automáticas. La interfaz (app.py) solo recoge datos y muestra
resultados.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import requests
from pathlib import Path

PUMP_CATALOG_PATH_DEFAULT = Path(__file__).resolve().parent / "pump_catalog.json"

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


# ------------------------- Demanda de riego (FAO-56) -------------------------
MONTH_DAYS = (31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def gross_daily_volume_m3(eto_mm_day: float, kc: float, peff_mm_day: float,
                          irrigation_efficiency: float, area_ha: float) -> float:
    """Volumen bruto diario de riego [m³/día].

    d_net = max(0, ETo·Kc − P_eff) [mm/día]; d_bruta = d_net / η;
    1 mm sobre 1 ha = 10 m³ (FAO-56, Allen et al., 1998).
    """
    if not (0 < irrigation_efficiency <= 1):
        raise ValueError("La eficiencia de riego debe estar entre 0 y 1.")
    if area_ha <= 0 or kc < 0:
        raise ValueError("El área debe ser mayor que cero y Kc no negativo.")
    d_net = max(0.0, float(eto_mm_day) * float(kc) - float(peff_mm_day))
    return d_net / irrigation_efficiency * 10.0 * float(area_ha)


def monthly_gross_volume_m3(eto_mm_day_by_month, kc: float, peff_mm_day_by_month,
                            irrigation_efficiency: float, area_ha: float) -> np.ndarray:
    """Volumen bruto mensual de riego [m³/mes] para los 12 meses.

    V_m = max(0, ETo_m·Kc − P_eff,m) / η · 10 · A · días_m
    """
    eto_m = np.nan_to_num(np.asarray(eto_mm_day_by_month, dtype=float))
    peff_m = np.asarray(peff_mm_day_by_month, dtype=float)
    if eto_m.shape != (12,) or peff_m.shape != (12,):
        raise ValueError("ETo y P_eff deben tener 12 valores mensuales.")
    if not (0 < irrigation_efficiency <= 1):
        raise ValueError("La eficiencia de riego debe estar entre 0 y 1.")
    d_net = np.maximum(0.0, eto_m * float(kc) - peff_m)
    return d_net / irrigation_efficiency * 10.0 * float(area_ha) * np.asarray(MONTH_DAYS)
