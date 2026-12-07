# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HydroVolt-UCSM. Ver el archivo LICENSE.
# HydroVolt-Python: https://github.com/HydroVolt-UCSM/hydrovolt-python
"""Pestaña 'Viabilidad económica' de HYDROVOLT (FV frente a diésel).

Manejo de monedas
-----------------
- El usuario elige una moneda de RESULTADOS (S/, US$ o €) y los tipos de cambio
  (soles por dólar y soles por euro).
- Cada bloque de datos tiene su propia moneda de INGRESO, porque en la práctica
  los equipos importados se cotizan en dólares y el combustible en soles.
- Si se cambia la moneda de ingreso de un bloque, los montos ya escritos se
  convierten automáticamente con el tipo de cambio vigente (no se reinterpretan).
- Los cálculos se hacen siempre en la moneda de resultados.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from economic_analysis import (
    CURRENCIES,
    DIESEL_CO2_KG_PER_L,
    LITERS_PER_US_GALLON,
    EconomicInputs,
    convert_currency,
    currency_rates_pen,
    evaluate,
    fmt_money,
    sensitivity,
)

COST_DEFAULTS_PATH = Path(__file__).resolve().parent / "cost_defaults.json"


def load_cost_defaults(path: Path = COST_DEFAULTS_PATH) -> dict[str, dict[str, Any]]:
    """Lee los valores iniciales con su fuente y fecha desde ``cost_defaults.json``."""
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return {k: v for k, v in data.items() if not k.startswith("_")}


COST_DEFAULTS = load_cost_defaults()


def _dv(key: str) -> float:
    return float(COST_DEFAULTS[key]["value"])


CUR_CODES = list(CURRENCIES.keys())
CUR_LABEL = {c: CURRENCIES[c]["name"] for c in CUR_CODES}
SYM = {c: CURRENCIES[c]["symbol"] for c in CUR_CODES}

# Montos monetarios de cada bloque: se convierten al cambiar su moneda.
MONEY_KEYS = {
    "eco_cur_pv": ["eco_module_wp", "eco_bos_wp", "eco_drive_cost", "eco_pump_cost"],
    "eco_cur_diesel": ["eco_diesel_cost"],
    "eco_cur_op": ["eco_fuel_price", "eco_fuel_transport", "eco_maint_h"],
}

# Sistema de ejemplo para explorar la pestaña sin haber completado el flujo.
DEMO_PV_RESULT = {
    "installed_energy_kwp": 6.60, "installed_legacy_kwp": 6.60,
    "p_shaft_kw": 2.87, "p_motor_kw": 3.19, "p_input_kw": 3.36,
    "daily_energy_kwh": 20.2, "q_m3h": 30.0, "head_m": 24.0, "hours": 6.0,
    "method": "Por energía diaria (recomendado)", "pump_model": "F 32/200C (ejemplo)",
    "pump_frequency_hz": 57.5, "area_ha": 5.0,
}


def _rates() -> dict[str, float]:
    return currency_rates_pen(float(st.session_state.eco_tc_usd), float(st.session_state.eco_tc_eur))


def _on_currency_change(cur_key: str) -> None:
    """Convierte los montos del bloque al cambiar su moneda de ingreso."""
    old = st.session_state.get(f"{cur_key}__prev", st.session_state[cur_key])
    new = st.session_state[cur_key]
    if old != new:
        rates = _rates()
        for k in MONEY_KEYS[cur_key]:
            if k in st.session_state:
                st.session_state[k] = round(convert_currency(float(st.session_state[k]), old, new, rates), 4)
    st.session_state[f"{cur_key}__prev"] = new


def _on_volume_unit_change(unit_key: str, value_keys: list[str], gallon_label: str) -> None:
    """Convierte precios o consumos al cambiar entre galón y litro."""
    old = st.session_state.get(f"{unit_key}__prev", st.session_state[unit_key])
    new = st.session_state[unit_key]
    if old != new:
        # Para precios por unidad: S/ por galón -> S/ por litro divide entre 3,785.
        # Para consumos por hora: gal/h -> L/h multiplica por 3,785.
        is_price = unit_key == "eco_fuel_unit"
        to_liters = new != gallon_label
        factor = LITERS_PER_US_GALLON
        mult = (1.0 / factor if to_liters else factor) if is_price else (factor if to_liters else 1.0 / factor)
        for k in value_keys:
            st.session_state[k] = round(float(st.session_state[k]) * mult, 4)
    st.session_state[f"{unit_key}__prev"] = new


def _init_defaults(pv: dict[str, Any]) -> None:
    """Valores iniciales orientativos (editables). Solo se escriben la primera vez."""
    p_motor = float(pv.get("p_motor_kw", 3.0))
    # Valores iniciales desde cost_defaults.json (cada uno con fuente y fecha).
    defaults = {
        "eco_out_cur": "PEN",
        "eco_tc_usd": _dv("tc_usd_pen"),
        "eco_tc_eur": _dv("tc_eur_pen"),
        "eco_cur_pv": "USD", "eco_cur_pv__prev": "USD",
        "eco_cur_diesel": "USD", "eco_cur_diesel__prev": "USD",
        "eco_cur_op": "PEN", "eco_cur_op__prev": "PEN",
        "eco_horizon": int(_dv("horizon_years")), "eco_rate": _dv("discount_rate_pct"), "eco_days": int(_dv("days_year_fallback")),
        "eco_fuel_esc": _dv("fuel_escalation_pct"), "eco_om_esc": _dv("om_escalation_pct"),
        "eco_module_wp": _dv("module_cost_per_wp"), "eco_bos_wp": _dv("bos_cost_per_wp"),
        "eco_drive_cost": round(_dv("drive_cost_base") + _dv("drive_cost_per_kw") * p_motor, 0),
        "eco_pump_cost": round(_dv("pump_cost_base") + _dv("pump_cost_per_kw") * p_motor, 0),
        "eco_pv_install": _dv("pv_install_pct"), "eco_pv_om": _dv("pv_om_pct"),
        "eco_drive_year": int(_dv("drive_life_years")), "eco_drive_pct": 100.0,
        "eco_pump_life": int(_dv("pump_life_years")), "eco_pv_life": int(_dv("pv_array_life_years")),
        "eco_residual": True,
        "eco_diesel_config": "Motobomba diésel (acople directo)",
        "eco_diesel_cost": round(_dv("diesel_cost_base") + _dv("diesel_cost_per_kw") * max(p_motor, 1.0), 0),
        "eco_diesel_install": _dv("diesel_install_pct"),
        "eco_fuel_method": "Consumo específico (L/kWh)",
        "eco_sfc": _dv("sfc_l_per_kwh"), "eco_fuel_lh": 1.0, "eco_fuel_lh_unit": "L/h", "eco_fuel_lh_unit__prev": "L/h",
        "eco_fuel_unit": "galón", "eco_fuel_unit__prev": "galón", "eco_fuel_price": _dv("fuel_price"),
        "eco_fuel_transport": _dv("fuel_transport"),
        "eco_maint_h": _dv("maintenance_per_hour"), "eco_engine_life": int(_dv("engine_life_hours")),
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def _money_caption(value: float, unit_suffix: str, cur_in: str, cur_out: str, rates: dict[str, float], decimals: int = 2) -> str:
    if cur_in == cur_out:
        return ""
    conv = convert_currency(value, cur_in, cur_out, rates)
    return f"≈ {fmt_money(conv, cur_out, decimals)}{unit_suffix} en la moneda de resultados"


def render_economic_tab() -> None:
    st.markdown("## Viabilidad económica y comparación con diésel")
    st.markdown(
        '<div class="section-sub">Compara el costo de ciclo de vida del bombeo fotovoltaico dimensionado en la pestaña anterior '
        'con una alternativa diésel que entrega el mismo caudal y altura y bombea el mismo volumen anual (la demanda de riego de los 12 meses). Calcula VAN, TIR, periodo de '
        'recuperación, costo nivelado del agua bombeada y emisiones evitadas.</div>',
        unsafe_allow_html=True,
    )

    pv = st.session_state.get("pv_result")
    demo = False
    if not pv:
        st.warning("Todavía no hay un dimensionamiento FV calculado. Completa las pestañas anteriores y pulsa CALCULAR NÚMERO DE PANELES.")
        demo = st.checkbox("Explorar la pestaña con un sistema de EJEMPLO (no corresponde a tu diseño)", key="eco_demo")
        if not demo:
            return
        pv = DEMO_PV_RESULT

    _init_defaults(pv)
    chosen_energy = pv.get("method", "Por energía diaria (recomendado)") == "Por energía diaria (recomendado)"
    installed_kwp = float(pv["installed_energy_kwp"] if chosen_energy else pv["installed_legacy_kwp"])
    p_shaft = float(pv["p_shaft_kw"])
    p_motor = float(pv.get("p_motor_kw", p_shaft / 0.9))
    p_input = float(pv["p_input_kw"])
    q = float(pv["q_m3h"])
    hours = float(pv["hours"])

    if demo:
        st.info("Modo ejemplo: se usa un sistema ficticio de 6,6 kWp y 30 m³/h × 24 m solo para mostrar cómo funciona la pestaña.")

    st.markdown("### Datos que provienen del dimensionamiento FV")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Potencia FV instalada", f"{installed_kwp:.2f} kWp")
    d2.metric("Potencia al eje de la bomba", f"{p_shaft:.2f} kW")
    d3.metric("Caudal de operación", f"{q:.2f} m³/h")
    d4.metric("Horas de bombeo", f"{hours:.1f} h/día")

    # ------------------------------------------------------------------
    st.markdown("### 1 · Monedas y tipo de cambio")
    st.caption(
        "Elige en qué moneda quieres ver los resultados. Cada grupo de datos se puede ingresar en su propia moneda "
        "(por ejemplo, equipos en US$ y combustible en S/). Si cambias la moneda de un grupo, los montos ya escritos se convierten solos."
    )
    m1, m2, m3 = st.columns(3)
    with m1:
        st.selectbox("Moneda de resultados", CUR_CODES, format_func=CUR_LABEL.get, key="eco_out_cur")
    with m2:
        st.number_input("Tipo de cambio · S/ por 1 US$", min_value=0.01, step=0.01, format="%.3f", key="eco_tc_usd",
                        help="Valor inicial referencial (ver cost_defaults.json). Actualízalo con el tipo de cambio BCRP del día de la evaluación.")
    with m3:
        st.number_input("Tipo de cambio · S/ por 1 €", min_value=0.01, step=0.01, format="%.3f", key="eco_tc_eur",
                        help="Valor referencial editable. Úsalo solo si algún precio está cotizado en euros.")
    out = st.session_state.eco_out_cur
    rates = _rates()
    st.markdown(
        f'<div class="info-box">1 US$ = S/ {rates["USD"]:.3f} · 1 € = S/ {rates["EUR"]:.3f} · '
        f'1 € = US$ {rates["EUR"] / rates["USD"]:.3f}. Todos los resultados se expresan en <b>{CUR_LABEL[out]}</b>.</div>',
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    st.markdown("### 2 · Parámetros de evaluación")
    g1, g2, g3, g4, g5 = st.columns(5)
    g1.number_input("Horizonte (años)", min_value=1, max_value=40, step=1, key="eco_horizon")
    g2.number_input("Tasa de descuento (%)", min_value=0.0, max_value=50.0, step=0.5, key="eco_rate",
                    help="8 % es la Tasa Social de Descuento del MEF (Invierte.pe) para evaluación a precios reales. Para un agricultor privado puede usarse su costo de capital.")
    g3.number_input("Días de bombeo al año (solo si no hay demanda mensual)", min_value=1, max_value=366, step=5, key="eco_days",
                    help="Se usa únicamente cuando la pestaña Agricultura no entregó la demanda de los 12 meses (por ejemplo, en modo ejemplo).")
    g4.number_input("Alza anual REAL del diésel (%)", min_value=-10.0, max_value=30.0, step=0.5, key="eco_fuel_esc",
                    help="Alza por encima de la inflación, coherente con una tasa de descuento real (la Tasa Social del MEF es real).")
    g5.number_input("Alza anual REAL de O&M (%)", min_value=-10.0, max_value=30.0, step=0.5, key="eco_om_esc")
    st.caption("Evaluación a precios constantes (términos reales). Indica en tus cotizaciones si los precios incluyen IGV y mantén el mismo criterio en todos los datos.")

    # Volumen anual a partir de la demanda real de los 12 meses (pestaña Agricultura).
    monthly_volume = None if demo else st.session_state.get("monthly_gross_volume_m3")
    capped_months: list[str] = []
    if monthly_volume is not None and len(monthly_volume) == 12:
        month_days = [31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        capacity = [q * hours * d for d in month_days]
        month_names = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
        delivered = []
        for name, v, cap in zip(month_names, monthly_volume, capacity):
            if v > cap * (1 + 1e-6):
                capped_months.append(name)
            delivered.append(min(float(v), cap))
        monthly_volume = delivered
        st.markdown(
            f'<div class="info-box"><b>Volumen anual desde la demanda real:</b> {sum(monthly_volume):,.0f} m³/año '
            f'(suma de la demanda bruta de los 12 meses). Ambos sistemas bombean solo ese volumen; las horas anuales se calculan como '
            f'V/Q<sub>op</sub>.</div>', unsafe_allow_html=True)
        if capped_months:
            st.warning("En " + ", ".join(capped_months) + " la demanda supera la capacidad del diseño (Q·h·días). "
                       "Se limitó el volumen a esa capacidad: el mes de diseño elegido no es el mes crítico. "
                       "Revisa el mes de evaluación en la pestaña Agricultura.")
        with st.expander("Ver volumen mensual usado en la evaluación"):
            st.dataframe(pd.DataFrame({"Mes": month_names, "Volumen_m3": np.round(monthly_volume, 1),
                                       "Capacidad_diseno_m3": np.round(capacity, 1)}), hide_index=True, use_container_width=True)
    else:
        monthly_volume = None
        st.warning("No hay demanda mensual de la pestaña Agricultura: se usa Q × horas × días de bombeo al año, "
                   "que sobreestima el volumen si el caudal de diseño corresponde al mes pico.")

    left, right = st.columns(2, gap="large")

    # --------------------------- Sistema FV ---------------------------
    with left:
        st.markdown("### 3 · Sistema fotovoltaico")
        st.selectbox("Moneda de ingreso de los equipos FV", CUR_CODES, format_func=CUR_LABEL.get, key="eco_cur_pv",
                     on_change=_on_currency_change, args=("eco_cur_pv",))
        cpv = st.session_state.eco_cur_pv
        s = SYM[cpv]
        a, b = st.columns(2)
        a.number_input(f"Módulos FV ({s} por Wp)", min_value=0.0, step=0.01, format="%.3f", key="eco_module_wp")
        b.number_input(f"Estructura, cableado y BOS ({s} por Wp)", min_value=0.0, step=0.01, format="%.3f", key="eco_bos_wp")
        a.number_input(f"Variador/controlador solar ({s})", min_value=0.0, step=50.0, format="%.2f", key="eco_drive_cost")
        b.number_input(f"Electrobomba ({s})", min_value=0.0, step=50.0, format="%.2f", key="eco_pump_cost")
        a.number_input("Instalación y obra civil (% de equipos)", min_value=0.0, max_value=100.0, step=1.0, key="eco_pv_install")
        b.number_input("O&M anual (% de la inversión)", min_value=0.0, max_value=20.0, step=0.25, key="eco_pv_om")
        a.number_input("Reposición del variador cada (años)", min_value=0, max_value=40, step=1, key="eco_drive_year",
                       help="0 = no se repone dentro del horizonte.")
        b.number_input("Costo de reposición (% del variador)", min_value=0.0, max_value=200.0, step=5.0, key="eco_drive_pct")
        a.number_input("Vida útil de la electrobomba (años)", min_value=1, max_value=40, step=1, key="eco_pump_life",
                       help="Se aplica a la electrobomba del sistema FV y a la del grupo electrógeno.")
        b.number_input("Vida útil de módulos y estructura (años)", min_value=1, max_value=40, step=1, key="eco_pv_life")
        st.checkbox("Incluir valor residual de los equipos al final del horizonte (depreciación lineal)", key="eco_residual")
        cap = _money_caption(st.session_state.eco_module_wp, "/Wp", cpv, out, rates, 3)
        if cap:
            st.caption(f"Ejemplo de conversión: {fmt_money(st.session_state.eco_module_wp, cpv, 3)}/Wp {cap}.")

    # ------------------------- Sistema diésel -------------------------
    with right:
        st.markdown("### 4 · Alternativa diésel")
        st.radio("Configuración diésel", ["Motobomba diésel (acople directo)", "Grupo electrógeno + misma electrobomba"],
                 key="eco_diesel_config", horizontal=True)
        st.selectbox("Moneda de ingreso del equipo diésel", CUR_CODES, format_func=CUR_LABEL.get, key="eco_cur_diesel",
                     on_change=_on_currency_change, args=("eco_cur_diesel",))
        cd = st.session_state.eco_cur_diesel
        is_motobomba = st.session_state.eco_diesel_config.startswith("Motobomba")
        a, b = st.columns(2)
        a.number_input(f"{'Motobomba diésel' if is_motobomba else 'Grupo electrógeno'} ({SYM[cd]})",
                       min_value=0.0, step=50.0, format="%.2f", key="eco_diesel_cost")
        b.number_input("Instalación, caseta y tanque (% del equipo)", min_value=0.0, max_value=100.0, step=1.0, key="eco_diesel_install")
        a.number_input("Vida útil del motor diésel (horas)", min_value=500, max_value=100000, step=500, key="eco_engine_life",
                       help="Al acumular estas horas se repone el equipo diésel.")
        sug_kw = (p_shaft if is_motobomba else p_motor) / 0.8
        b.markdown(f"<div class='muted' style='padding-top:1.9rem'>Potencia mínima sugerida del motor diésel ≈ "
                   f"<b>{sug_kw:.1f} kW ({sug_kw / 0.7457:.1f} HP)</b> (carga ≤ 80 %).</div>", unsafe_allow_html=True)

        st.radio("¿Cómo se estima el consumo de combustible?", ["Consumo específico (L/kWh)", "Consumo horario de la ficha técnica"],
                 key="eco_fuel_method", horizontal=True)
        if st.session_state.eco_fuel_method.startswith("Consumo específico"):
            base = "kWh al eje" if is_motobomba else "kWh eléctrico"
            st.number_input(f"Consumo específico (L por {base})", min_value=0.05, max_value=2.0, step=0.01, format="%.3f", key="eco_sfc",
                            help="Motores diésel pequeños: ≈ 0,28–0,40 L/kWh según la carga. A carga parcial el consumo específico aumenta.")
        else:
            a2, b2 = st.columns([2, 1])
            a2.number_input("Consumo horario", min_value=0.01, step=0.05, format="%.3f", key="eco_fuel_lh")
            b2.selectbox("Unidad", ["L/h", "gal/h"], key="eco_fuel_lh_unit",
                        on_change=_on_volume_unit_change, args=("eco_fuel_lh_unit", ["eco_fuel_lh"], "gal/h"))

    # ------------------------ Operación y combustible ------------------------
    st.markdown("### 5 · Combustible y mantenimiento diésel")
    o0, o1, o2, o3, o4 = st.columns([1.2, 0.8, 1, 1, 1])
    o0.selectbox("Moneda de ingreso", CUR_CODES, format_func=CUR_LABEL.get, key="eco_cur_op",
                 on_change=_on_currency_change, args=("eco_cur_op",))
    cop = st.session_state.eco_cur_op
    o1.selectbox("Unidad de venta", ["galón", "litro"], key="eco_fuel_unit",
                 on_change=_on_volume_unit_change, args=("eco_fuel_unit", ["eco_fuel_price", "eco_fuel_transport"], "galón"),
                 help="En los grifos del Perú el diésel B5 se vende por galón (1 gal = 3,785 L).")
    unit = st.session_state.eco_fuel_unit
    o2.number_input(f"Precio del diésel ({SYM[cop]} por {unit})", min_value=0.0, step=0.10, format="%.2f", key="eco_fuel_price",
                    help="Valor inicial ≈ S/ 20 por galón (diésel B5 S-50 en grifos, 2026). Usa el precio del grifo más cercano al predio (app Facilito de Osinergmin).")
    o3.number_input(f"Transporte al predio ({SYM[cop]} por {unit})", min_value=0.0, step=0.10, format="%.2f", key="eco_fuel_transport")
    o4.number_input(f"Mantenimiento ({SYM[cop]} por hora)", min_value=0.0, step=0.25, format="%.2f", key="eco_maint_h",
                    help="Aceite, filtros, ajustes y repuestos menores por hora de operación.")

    # ------------------------- Conversión a la moneda base -------------------------
    ss = st.session_state
    to_out = lambda v, c: convert_currency(float(v), c, out, rates)  # noqa: E731
    per_l = 1.0 / LITERS_PER_US_GALLON if unit == "galón" else 1.0
    fuel_price_l = to_out(ss.eco_fuel_price + ss.eco_fuel_transport, cop) * per_l
    fuel_lh = float(ss.eco_fuel_lh) * (LITERS_PER_US_GALLON if ss.eco_fuel_lh_unit == "gal/h" else 1.0)

    inp = EconomicInputs(
        installed_kwp=installed_kwp, p_shaft_kw=p_shaft, p_motor_kw=p_motor, p_input_kw=p_input,
        q_m3h=q, hours_day=hours, days_year=float(ss.eco_days),
        horizon_years=int(ss.eco_horizon), discount_rate=ss.eco_rate / 100.0,
        fuel_escalation=ss.eco_fuel_esc / 100.0, om_escalation=ss.eco_om_esc / 100.0,
        module_cost_per_wp=to_out(ss.eco_module_wp, cpv), bos_cost_per_wp=to_out(ss.eco_bos_wp, cpv),
        drive_cost=to_out(ss.eco_drive_cost, cpv), electric_pump_cost=to_out(ss.eco_pump_cost, cpv),
        pv_install_pct=ss.eco_pv_install / 100.0, pv_om_pct=ss.eco_pv_om / 100.0,
        drive_replacement_year=int(ss.eco_drive_year), drive_replacement_pct=ss.eco_drive_pct / 100.0,
        diesel_config="motobomba" if is_motobomba else "grupo",
        diesel_equipment_cost=to_out(ss.eco_diesel_cost, cd), diesel_install_pct=ss.eco_diesel_install / 100.0,
        fuel_method="especifico" if ss.eco_fuel_method.startswith("Consumo específico") else "horario",
        sfc_l_per_kwh=float(ss.eco_sfc), fuel_l_per_h=fuel_lh,
        fuel_price_per_l=fuel_price_l, maintenance_per_hour=to_out(ss.eco_maint_h, cop),
        engine_life_hours=float(ss.eco_engine_life), co2_kg_per_l=DIESEL_CO2_KG_PER_L,
        monthly_volume_m3=monthly_volume,
        pump_life_years=float(ss.eco_pump_life), pv_array_life_years=float(ss.eco_pv_life),
        include_residual=bool(ss.eco_residual),
    )

    with st.expander("Ver cómo quedan los datos convertidos a la moneda de resultados", expanded=False):
        conv_rows = [
            ("Módulos FV", f"{fmt_money(ss.eco_module_wp, cpv, 3)}/Wp", f"{fmt_money(inp.module_cost_per_wp, out, 3)}/Wp"),
            ("Estructura y BOS", f"{fmt_money(ss.eco_bos_wp, cpv, 3)}/Wp", f"{fmt_money(inp.bos_cost_per_wp, out, 3)}/Wp"),
            ("Variador/controlador", fmt_money(ss.eco_drive_cost, cpv, 2), fmt_money(inp.drive_cost, out, 2)),
            ("Electrobomba", fmt_money(ss.eco_pump_cost, cpv, 2), fmt_money(inp.electric_pump_cost, out, 2)),
            ("Equipo diésel", fmt_money(ss.eco_diesel_cost, cd, 2), fmt_money(inp.diesel_equipment_cost, out, 2)),
            ("Diésel puesto en predio", f"{fmt_money(ss.eco_fuel_price + ss.eco_fuel_transport, cop, 2)}/{unit}",
             f"{fmt_money(fuel_price_l, out, 3)}/L · {fmt_money(fuel_price_l * LITERS_PER_US_GALLON, out, 2)}/gal"),
            ("Mantenimiento diésel", f"{fmt_money(ss.eco_maint_h, cop, 2)}/h", f"{fmt_money(inp.maintenance_per_hour, out, 2)}/h"),
        ]
        st.dataframe(pd.DataFrame(conv_rows, columns=["Dato", "Como se ingresó", f"En {CUR_LABEL[out]}"]),
                     hide_index=True, use_container_width=True)

    try:
        res = evaluate(inp)
    except ValueError as exc:
        st.error(f"No se pudo evaluar: {exc}")
        return

    with st.expander("Fuentes de los valores iniciales (cost_defaults.json)", expanded=False):
        st.dataframe(pd.DataFrame([
            {"Parámetro": k, "Valor": v["value"], "Unidad": v["unit"], "Moneda": v.get("currency") or "",
             "Fuente": v["source"], "Estado": v["status"]} for k, v in COST_DEFAULTS.items()
        ]), hide_index=True, use_container_width=True)
        n_pend = sum(1 for v in COST_DEFAULTS.values() if v["status"] != "VERIFICADO")
        if n_pend:
            st.caption(f"{n_pend} valores iniciales están marcados como PENDIENTE: reemplázalos por cotizaciones o fuentes citables antes de publicar resultados.")
    if res.get("irr_sign_changes", 1) > 1:
        st.caption("El flujo incremental cambia de signo más de una vez: la TIR puede no ser única; prioriza el VAN.")

    # ------------------------------ Resultados ------------------------------
    st.markdown("## Resultados económicos")
    viable = res["npv"] > 0
    verdict_cls = "info-box" if viable else "warn-box"
    pb = res["payback_disc"]
    pb_txt = f"recupera la diferencia de inversión en {pb:.1f} años (descontado)" if math.isfinite(pb) else "no recupera la diferencia de inversión dentro del horizonte"
    st.markdown(
        f'<div class="{verdict_cls}"><b>{"El bombeo FV es económicamente conveniente" if viable else "En estas condiciones el diésel resulta más barato"}</b> '
        f'frente a la alternativa diésel: VAN incremental de {fmt_money(res["npv"], out)} a {ss.eco_rate:.1f} % en {int(ss.eco_horizon)} años; '
        f'el sistema FV {pb_txt}.</div>', unsafe_allow_html=True,
    )

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Inversión FV", fmt_money(res["capex_pv"], out))
    r2.metric("Inversión diésel", fmt_money(res["capex_d"], out))
    r3.metric("VAN incremental (FV − diésel)", fmt_money(res["npv"], out))
    r4.metric("TIR incremental", f"{res['irr'] * 100:.1f} %" if math.isfinite(res["irr"]) else "No existe")

    r5, r6, r7, r8 = st.columns(4)
    r5.metric("Recuperación simple", f"{res['payback_simple']:.1f} años" if math.isfinite(res["payback_simple"]) else "> horizonte")
    r6.metric("Recuperación descontada", f"{pb:.1f} años" if math.isfinite(pb) else "> horizonte")
    r7.metric("Ahorro del primer año", fmt_money(res["annual_savings_y1"], out))
    be = res["breakeven_fuel_price_per_l"]
    r8.metric("Precio diésel de equilibrio", f"{fmt_money(be * LITERS_PER_US_GALLON, out, 2)}/gal" if math.isfinite(be) and be > 0 else "FV conviene aun con diésel gratis",
              help="Precio del diésel (puesto en predio) con el que ambos sistemas cuestan lo mismo en valor presente.")

    r9, r10, r11, r12 = st.columns(4)
    r9.metric("Costo de ciclo de vida FV", fmt_money(res["lcc_pv"], out))
    r10.metric("Costo de ciclo de vida diésel", fmt_money(res["lcc_d"], out))
    r11.metric("Costo del agua FV", f"{fmt_money(res['lcow_pv'], out, 3)}/m³")
    r12.metric("Costo del agua diésel", f"{fmt_money(res['lcow_d'], out, 3)}/m³")

    r13, r14, r15, r16 = st.columns(4)
    r13.metric(f"Diésel evitado ({res['fuel_l_year']:,.0f} L/año)", f"{res['fuel_gal_year']:,.0f} gal/año")
    r14.metric("Gasto anual en combustible evitado", fmt_money(res["annual_fuel_cost"], out))
    r15.metric(f"CO₂ evitado ({res['co2_t_total']:.0f} t en {int(ss.eco_horizon)} años)", f"{res['co2_t_year']:.1f} t/año")
    r16.metric(f"Agua bombeada ({res['hours_year']:,.0f} h/año)", f"{res['volume_year']:,.0f} m³/año")

    # ------------------------------ Gráficas ------------------------------
    cash = res["cash"]
    plot_style = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(10,24,39,.55)",
                      margin=dict(l=20, r=20, t=60, b=30), legend=dict(orientation="h", y=-0.2))
    c1, c2 = st.columns([1.35, 1], gap="large")
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=cash["Año"], y=cash["FV_costo_desc_acumulado"], name="Fotovoltaico",
                                 mode="lines+markers", line=dict(color="#58d2dc", width=3)))
        fig.add_trace(go.Scatter(x=cash["Año"], y=cash["Diesel_costo_desc_acumulado"], name="Diésel",
                                 mode="lines+markers", line=dict(color="#e8b94b", width=3)))
        if math.isfinite(pb):
            fig.add_vline(x=pb, line=dict(color="#6bddb6", dash="dot"),
                          annotation_text=f"Recuperación {pb:.1f} años", annotation_position="top left")
        fig.update_layout(title=f"Costo acumulado en valor presente ({SYM[out]})", xaxis_title="Año",
                          yaxis_title=f"Costo acumulado descontado ({SYM[out]})", height=400, **plot_style)
        fig.update_xaxes(range=[-0.3, int(ss.eco_horizon) + 0.3])
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        parts = ["Inversión", "O&M", "Reposiciones", "Combustible", "Valor residual"]
        colors = {"Inversión": "#58c9df", "O&M": "#6bddb6", "Reposiciones": "#9d8df1", "Combustible": "#e8b94b", "Valor residual": "#8a9bb0"}
        fig2 = go.Figure()
        for part in parts:
            fig2.add_trace(go.Bar(name=part, x=["Fotovoltaico", "Diésel"],
                                  y=[res["lcc_pv_parts"][part], res["lcc_d_parts"][part]], marker_color=colors[part]))
        fig2.update_layout(barmode="stack", title=f"Composición del costo de ciclo de vida ({SYM[out]})",
                           yaxis_title=f"Valor presente ({SYM[out]})", height=400, **plot_style)
        st.plotly_chart(fig2, use_container_width=True)

    sens = sensitivity(inp, np.linspace(0.5, 1.5, 11))
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=sens["Variacion_pct"], y=sens["VAN_precio_diesel"], name="Precio del diésel", line=dict(color="#e8b94b", width=3)))
    fig3.add_trace(go.Scatter(x=sens["Variacion_pct"], y=sens["VAN_costo_FV"], name="Costo de equipos FV", line=dict(color="#58d2dc", width=3)))
    fig3.add_trace(go.Scatter(x=sens["Variacion_pct"], y=sens["VAN_tasa_descuento"], name="Tasa de descuento", line=dict(color="#9d8df1", width=3, dash="dash")))
    fig3.add_hline(y=0, line=dict(color="#a9bfd4", dash="dot"))
    fig3.update_layout(title="Sensibilidad del VAN incremental", xaxis_title="Variación respecto al caso base (%)",
                       yaxis_title=f"VAN incremental ({SYM[out]})", height=380, **plot_style)
    st.plotly_chart(fig3, use_container_width=True)

    with st.expander("Ver flujo de caja año por año", expanded=False):
        view = cash[["Año", "FV_inversion", "FV_OyM", "FV_reposiciones", "FV_total", "Diesel_inversion", "Diesel_combustible",
                     "Diesel_mantenimiento", "Diesel_reposiciones", "Diesel_total", "Ahorro_FV_vs_diesel", "Ahorro_descontado_acumulado"]]
        st.dataframe(view.style.format({c: "{:,.0f}" for c in view.columns if c != "Año"}), hide_index=True, use_container_width=True)
        export = cash.copy()
        export.insert(1, "Moneda", out)
        st.download_button("DESCARGAR FLUJO DE CAJA (CSV)", data=export.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"viabilidad_economica_hydrovolt_{out}.csv", mime="text/csv")

    st.markdown(
        '<div class="warn-box"><b>Alcance de la evaluación:</b> análisis a precios constantes con alzas anuales editables; no incluye '
        'impuestos, financiamiento, depreciación, subsidios ni valor residual. Ambos sistemas entregan el mismo caudal durante las mismas horas; '
        'en la práctica la motobomba puede operar más horas y el FV depende de la radiación diaria. El consumo de combustible proviene del '
        'consumo específico o de la ficha técnica y debe verificarse con el fabricante. Los costos iniciales son referenciales y deben '
        'reemplazarse por cotizaciones. CO₂: 2,68 kg por litro de diésel quemado.</div>', unsafe_allow_html=True,
    )
