# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HydroVolt-UCSM. Ver el archivo LICENSE.
# HydroVolt-Python: https://github.com/HydroVolt-UCSM/hydrovolt-python
"""Viabilidad económica de HYDROVOLT: bombeo FV frente a bombeo diésel.

Todas las funciones trabajan en una sola moneda base (la de resultados).
La conversión de monedas se hace antes, con ``convert_currency``.

Convenciones del flujo de caja (costos positivos):
- Año 0: inversión inicial (CAPEX).
- Años 1..N: operación y mantenimiento, combustible y reposiciones.
- El flujo incremental (ahorro) es costo_diésel - costo_FV; en el año 0
  vale -(CAPEX_FV - CAPEX_diésel).
- Evaluación a precios constantes: tasa de descuento y alzas en términos reales.

Cambios v1.5.1:
- El volumen anual sale de la demanda bruta de 12 meses (``monthly_volume_m3``);
  las horas anuales de ambos sistemas son V_año / Q_op.
- La electrobomba se repone según ``pump_life_years`` en el sistema FV y en el
  grupo electrógeno (antes no se reponía).
- Valor residual lineal de los equipos en el año N (``include_residual``).
- ``lcoe_*`` se renombra ``cost_per_shaft_kwh_*``: es costo por kWh al eje,
  no un LCOE por kWh generado.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

LITERS_PER_US_GALLON = 3.785411784
DIESEL_CO2_KG_PER_L = 2.68  # factor de emisión típico de combustión de diésel

CURRENCIES: dict[str, dict[str, str]] = {
    "PEN": {"symbol": "S/", "name": "Soles (S/)"},
    "USD": {"symbol": "US$", "name": "Dólares (US$)"},
    "EUR": {"symbol": "€", "name": "Euros (€)"},
}


def currency_rates_pen(usd_to_pen: float, eur_to_pen: float) -> dict[str, float]:
    """Soles por unidad de cada moneda."""
    if usd_to_pen <= 0 or eur_to_pen <= 0:
        raise ValueError("Los tipos de cambio deben ser mayores que cero.")
    return {"PEN": 1.0, "USD": float(usd_to_pen), "EUR": float(eur_to_pen)}


def convert_currency(value: float, from_cur: str, to_cur: str, rates_pen: dict[str, float]) -> float:
    """Convierte ``value`` de ``from_cur`` a ``to_cur`` pasando por soles."""
    return float(value) * rates_pen[from_cur] / rates_pen[to_cur]


def fmt_money(value: float, cur: str, decimals: int = 0) -> str:
    symbol = CURRENCIES[cur]["symbol"]
    if not math.isfinite(value):
        return "—"
    sign = "-" if value < 0 else ""
    return f"{sign}{symbol} {abs(value):,.{decimals}f}"


@dataclass
class EconomicInputs:
    """Datos ya convertidos a la moneda de resultados."""

    # Datos técnicos del diseño
    installed_kwp: float
    p_shaft_kw: float
    p_motor_kw: float
    p_input_kw: float
    q_m3h: float
    hours_day: float
    days_year: float
    # Parámetros generales
    horizon_years: int = 20
    discount_rate: float = 0.08
    fuel_escalation: float = 0.02
    om_escalation: float = 0.0
    # Sistema FV
    module_cost_per_wp: float = 0.0
    bos_cost_per_wp: float = 0.0
    drive_cost: float = 0.0
    electric_pump_cost: float = 0.0
    pv_install_pct: float = 0.10
    pv_om_pct: float = 0.01
    drive_replacement_year: int = 10
    drive_replacement_pct: float = 1.0
    # Sistema diésel
    diesel_config: str = "motobomba"  # "motobomba" | "grupo"
    diesel_equipment_cost: float = 0.0
    diesel_install_pct: float = 0.10
    fuel_method: str = "especifico"  # "especifico" | "horario"
    sfc_l_per_kwh: float = 0.33
    fuel_l_per_h: float = 0.0
    fuel_price_per_l: float = 0.0
    maintenance_per_hour: float = 0.0
    engine_life_hours: float = 10000.0
    co2_kg_per_l: float = DIESEL_CO2_KG_PER_L
    # Demanda real de agua (v1.5.1): volumen bruto mensual de riego [m³/mes], 12 valores.
    # Si se entrega, ambos sistemas bombean solo ese volumen y las horas anuales
    # se obtienen como V_año / Q_op. Si es None se usa Q·h·días (criterio anterior).
    monthly_volume_m3: list[float] | None = None
    # Vidas útiles para reposiciones y valor residual (v1.5.1)
    pump_life_years: float = 10.0       # electrobomba (FV y grupo electrógeno)
    pv_array_life_years: float = 25.0   # módulos, estructura y BOS
    include_residual: bool = True       # valor residual lineal al final del horizonte
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        positives = {
            "potencia FV instalada": self.installed_kwp,
            "potencia al eje": self.p_shaft_kw,
            "caudal": self.q_m3h,
            "horas de bombeo": self.hours_day,
            "días de bombeo": self.days_year,
            "vida útil del motor diésel": self.engine_life_hours,
        }
        for label, value in positives.items():
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"El dato '{label}' debe ser mayor que cero.")
        if self.horizon_years < 1:
            raise ValueError("El horizonte de evaluación debe ser al menos de 1 año.")
        if self.discount_rate <= -1:
            raise ValueError("La tasa de descuento debe ser mayor que -100 %.")
        if self.fuel_method == "especifico" and self.sfc_l_per_kwh <= 0:
            raise ValueError("El consumo específico de diésel debe ser mayor que cero.")
        if self.fuel_method == "horario" and self.fuel_l_per_h <= 0:
            raise ValueError("El consumo horario de diésel debe ser mayor que cero.")
        if self.monthly_volume_m3 is not None:
            vols = list(self.monthly_volume_m3)
            if len(vols) != 12 or not all(math.isfinite(float(v)) and float(v) >= 0 for v in vols):
                raise ValueError("El volumen mensual debe tener 12 valores finitos y no negativos (m³/mes).")
            if sum(vols) <= 0:
                raise ValueError("El volumen anual de riego debe ser mayor que cero.")
        if self.pump_life_years <= 0 or self.pv_array_life_years <= 0:
            raise ValueError("Las vidas útiles de la electrobomba y del generador FV deben ser mayores que cero.")


def _npv(rate: float, flows: np.ndarray) -> float:
    years = np.arange(len(flows))
    return float(np.sum(flows / (1.0 + rate) ** years))


def irr(flows: np.ndarray) -> float:
    """TIR por bisección. Devuelve NaN si no hay cambio de signo en [-99 %, 1000 %]."""
    lo, hi = -0.99, 10.0
    f_lo, f_hi = _npv(lo, flows), _npv(hi, flows)
    if not (math.isfinite(f_lo) and math.isfinite(f_hi)) or f_lo * f_hi > 0:
        return float("nan")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f_mid = _npv(mid, flows)
        if abs(f_mid) < 1e-9 or (hi - lo) < 1e-10:
            return mid
        if f_lo * f_mid < 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return 0.5 * (lo + hi)


def _payback(cumulative: np.ndarray) -> float:
    """Año (interpolado) en que el acumulado pasa de negativo a >= 0."""
    if cumulative[0] >= 0:
        return 0.0
    for t in range(1, len(cumulative)):
        if cumulative[t] >= 0 > cumulative[t - 1]:
            step = cumulative[t] - cumulative[t - 1]
            return (t - 1) + (-cumulative[t - 1] / step if step else 0.0)
    return float("nan")


def annual_volume_m3(inp: EconomicInputs) -> float:
    """Volumen anual bombeado [m³/año]: demanda mensual real o, en su defecto, Q·h·días."""
    if inp.monthly_volume_m3 is not None:
        return float(sum(float(v) for v in inp.monthly_volume_m3))
    return inp.q_m3h * inp.hours_day * inp.days_year


def annual_pumping_hours(inp: EconomicInputs) -> float:
    """Horas de bombeo al año [h/año] necesarias para entregar el volumen anual al caudal Q_op."""
    return annual_volume_m3(inp) / inp.q_m3h


def _year_based_replacements(n: int, life_years: float) -> list[int]:
    """Años (1..n-1) en que se repone un equipo de vida ``life_years`` comprado en el año 0."""
    if life_years <= 0 or not math.isfinite(life_years):
        return []
    years: list[int] = []
    k = 1
    while True:
        t = int(math.ceil(k * life_years - 1e-9))
        if t >= n:
            return years
        years.append(t)
        k += 1


def _residual_fraction_years(n: int, life_years: float, last_purchase_year: int) -> float:
    """Fracción de vida remanente al final del año n (depreciación lineal)."""
    if life_years <= 0 or not math.isfinite(life_years):
        return 0.0
    return float(min(1.0, max(0.0, (last_purchase_year + life_years - n) / life_years)))


def diesel_fuel_liters_year(inp: EconomicInputs) -> float:
    hours_year = annual_pumping_hours(inp)
    if inp.fuel_method == "horario":
        return inp.fuel_l_per_h * hours_year
    # Motobomba: el motor diésel entrega directamente la potencia al eje.
    # Grupo electrógeno: entrega la potencia eléctrica del motor de la bomba
    # (arranque directo/estrella-triángulo, sin variador).
    power_kw = inp.p_shaft_kw if inp.diesel_config == "motobomba" else inp.p_motor_kw
    return power_kw * hours_year * inp.sfc_l_per_kwh


def evaluate(inp: EconomicInputs) -> dict[str, Any]:
    """Evalúa costos de ciclo de vida, VAN incremental, TIR y periodo de recuperación."""
    inp.validate()
    n = int(inp.horizon_years)
    years = np.arange(n + 1)
    i = inp.discount_rate
    disc = 1.0 / (1.0 + i) ** years
    hours_year = annual_pumping_hours(inp)
    volume_year = annual_volume_m3(inp)
    escal_om = (1.0 + inp.om_escalation) ** np.maximum(years - 1, 0)
    escal_fuel = (1.0 + inp.fuel_escalation) ** np.maximum(years - 1, 0)
    operating = (years >= 1).astype(float)

    # --------------------------- Sistema FV ---------------------------
    wp = inp.installed_kwp * 1000.0
    pv_modules = inp.module_cost_per_wp * wp
    pv_bos = inp.bos_cost_per_wp * wp
    pv_equipment = pv_modules + pv_bos + inp.drive_cost + inp.electric_pump_cost
    pv_install = pv_equipment * inp.pv_install_pct
    capex_pv = pv_equipment + pv_install

    pv_capex_flow = np.where(years == 0, capex_pv, 0.0)
    pv_om_flow = capex_pv * inp.pv_om_pct * escal_om * operating
    pv_repl_flow = np.zeros(n + 1)
    pv_residual_flow = np.zeros(n + 1)
    # Variador: se repone cada ``drive_replacement_year`` años (0 = no se repone).
    k = int(inp.drive_replacement_year)
    drive_years = _year_based_replacements(n, float(k)) if k >= 1 else []
    for t in drive_years:
        pv_repl_flow[t] += inp.drive_cost * inp.drive_replacement_pct * escal_om[t]
    # Electrobomba: se repone según su vida útil (antes nunca se reponía).
    pump_years = _year_based_replacements(n, inp.pump_life_years)
    for t in pump_years:
        pv_repl_flow[t] += inp.electric_pump_cost * escal_om[t]

    residual_pv = 0.0
    if inp.include_residual:
        residual_pv += (pv_modules + pv_bos) * _residual_fraction_years(n, inp.pv_array_life_years, 0)
        if k >= 1:
            last = drive_years[-1] if drive_years else 0
            residual_pv += inp.drive_cost * (inp.drive_replacement_pct if drive_years else 1.0) * escal_om[last] * _residual_fraction_years(n, float(k), last)
        last = pump_years[-1] if pump_years else 0
        residual_pv += inp.electric_pump_cost * escal_om[last] * _residual_fraction_years(n, inp.pump_life_years, last)
        pv_residual_flow[n] = -residual_pv
    pv_total = pv_capex_flow + pv_om_flow + pv_repl_flow + pv_residual_flow

    # ------------------------- Sistema diésel -------------------------
    diesel_equipment = inp.diesel_equipment_cost
    if inp.diesel_config == "grupo":
        diesel_equipment += inp.electric_pump_cost
    diesel_install = diesel_equipment * inp.diesel_install_pct
    capex_d = diesel_equipment + diesel_install

    fuel_l_year = diesel_fuel_liters_year(inp)
    d_capex_flow = np.where(years == 0, capex_d, 0.0)
    d_fuel_flow = fuel_l_year * inp.fuel_price_per_l * escal_fuel * operating
    d_maint_flow = hours_year * inp.maintenance_per_hour * escal_om * operating
    d_repl_flow = np.zeros(n + 1)
    d_residual_flow = np.zeros(n + 1)
    engine_years: list[int] = []
    for t in range(1, n):
        if math.floor(hours_year * t / inp.engine_life_hours) > math.floor(hours_year * (t - 1) / inp.engine_life_hours):
            d_repl_flow[t] += inp.diesel_equipment_cost * escal_om[t]
            engine_years.append(t)
    d_pump_years: list[int] = []
    if inp.diesel_config == "grupo":
        # En la configuración con grupo electrógeno la electrobomba también se desgasta.
        d_pump_years = _year_based_replacements(n, inp.pump_life_years)
        for t in d_pump_years:
            d_repl_flow[t] += inp.electric_pump_cost * escal_om[t]

    residual_d = 0.0
    if inp.include_residual:
        # Motor diésel: horas consumidas del último equipo al final del horizonte.
        hours_total = hours_year * n
        used = hours_total - len(engine_years) * inp.engine_life_hours
        frac_engine = min(1.0, max(0.0, 1.0 - used / inp.engine_life_hours))
        last = engine_years[-1] if engine_years else 0
        residual_d += inp.diesel_equipment_cost * escal_om[last] * frac_engine
        if inp.diesel_config == "grupo":
            last = d_pump_years[-1] if d_pump_years else 0
            residual_d += inp.electric_pump_cost * escal_om[last] * _residual_fraction_years(n, inp.pump_life_years, last)
        d_residual_flow[n] = -residual_d
    d_total = d_capex_flow + d_fuel_flow + d_maint_flow + d_repl_flow + d_residual_flow

    # ---------------------------- Indicadores ----------------------------
    savings = d_total - pv_total  # año 0: -(CAPEX_FV - CAPEX_diésel)
    npv_inc = float(np.sum(savings * disc))
    irr_inc = irr(savings)
    cum_simple = np.cumsum(savings)
    cum_disc = np.cumsum(savings * disc)
    lcc_pv = float(np.sum(pv_total * disc))
    lcc_d = float(np.sum(d_total * disc))
    pv_volume = float(np.sum(volume_year * operating * disc))
    energy_hyd_year = inp.p_shaft_kw * hours_year  # kWh al eje entregados a la bomba
    pv_energy = float(np.sum(energy_hyd_year * operating * disc))
    sign_changes = int(np.sum(np.diff(np.sign(savings[np.abs(savings) > 1e-9])) != 0))

    # El VAN es lineal en el precio del diésel: VAN(p) = A + B p
    fuel_pv_per_unit_price = float(np.sum(fuel_l_year * escal_fuel * operating * disc))
    a_term = npv_inc - fuel_pv_per_unit_price * inp.fuel_price_per_l
    breakeven_fuel_price = -a_term / fuel_pv_per_unit_price if fuel_pv_per_unit_price > 0 else float("nan")

    cash = pd.DataFrame({
        "Año": years,
        "FV_inversion": pv_capex_flow,
        "FV_OyM": pv_om_flow,
        "FV_reposiciones": pv_repl_flow,
        "FV_valor_residual": pv_residual_flow,
        "FV_total": pv_total,
        "Diesel_inversion": d_capex_flow,
        "Diesel_combustible": d_fuel_flow,
        "Diesel_mantenimiento": d_maint_flow,
        "Diesel_reposiciones": d_repl_flow,
        "Diesel_valor_residual": d_residual_flow,
        "Diesel_total": d_total,
        "Ahorro_FV_vs_diesel": savings,
        "Factor_descuento": disc,
        "Ahorro_descontado": savings * disc,
        "Ahorro_acumulado": cum_simple,
        "Ahorro_descontado_acumulado": cum_disc,
        "FV_costo_desc_acumulado": np.cumsum(pv_total * disc),
        "Diesel_costo_desc_acumulado": np.cumsum(d_total * disc),
    })

    return {
        "capex_pv": capex_pv,
        "capex_d": capex_d,
        "pv_breakdown": {"Módulos FV": pv_modules, "Estructura y BOS": pv_bos, "Variador/controlador": inp.drive_cost,
                         "Electrobomba": inp.electric_pump_cost, "Instalación": pv_install},
        "d_breakdown": {"Equipo diésel": inp.diesel_equipment_cost,
                        "Electrobomba": inp.electric_pump_cost if inp.diesel_config == "grupo" else 0.0,
                        "Instalación": diesel_install},
        "lcc_pv": lcc_pv,
        "lcc_d": lcc_d,
        "lcc_pv_parts": {"Inversión": float(np.sum(pv_capex_flow * disc)), "O&M": float(np.sum(pv_om_flow * disc)),
                         "Reposiciones": float(np.sum(pv_repl_flow * disc)), "Combustible": 0.0,
                         "Valor residual": float(np.sum(pv_residual_flow * disc))},
        "lcc_d_parts": {"Inversión": float(np.sum(d_capex_flow * disc)), "O&M": float(np.sum(d_maint_flow * disc)),
                        "Reposiciones": float(np.sum(d_repl_flow * disc)), "Combustible": float(np.sum(d_fuel_flow * disc)),
                        "Valor residual": float(np.sum(d_residual_flow * disc))},
        "npv": npv_inc,
        "irr": irr_inc,
        "payback_simple": _payback(cum_simple),
        "payback_disc": _payback(cum_disc),
        "annual_om_pv": float(pv_om_flow[1]) if n >= 1 else 0.0,
        "annual_fuel_cost": float(d_fuel_flow[1]) if n >= 1 else 0.0,
        "annual_maint_d": float(d_maint_flow[1]) if n >= 1 else 0.0,
        "annual_savings_y1": float(savings[1]) if n >= 1 else 0.0,
        "fuel_l_year": fuel_l_year,
        "fuel_gal_year": fuel_l_year / LITERS_PER_US_GALLON,
        "co2_t_year": fuel_l_year * inp.co2_kg_per_l / 1000.0,
        "co2_t_total": fuel_l_year * inp.co2_kg_per_l * n / 1000.0,
        "hours_year": hours_year,
        "volume_year": volume_year,
        "lcow_pv": lcc_pv / pv_volume if pv_volume > 0 else float("nan"),
        "lcow_d": lcc_d / pv_volume if pv_volume > 0 else float("nan"),
        # Costo por kWh entregado AL EJE de la bomba (no es un LCOE por kWh generado).
        "cost_per_shaft_kwh_pv": lcc_pv / pv_energy if pv_energy > 0 else float("nan"),
        "cost_per_shaft_kwh_d": lcc_d / pv_energy if pv_energy > 0 else float("nan"),
        "breakeven_fuel_price_per_l": breakeven_fuel_price,
        "engine_replacements": len(engine_years),
        "drive_replacements": len(drive_years),
        "pump_replacements_pv": len(pump_years),
        "residual_pv": residual_pv,
        "residual_d": residual_d,
        "irr_sign_changes": sign_changes,
        "volume_from_demand": inp.monthly_volume_m3 is not None,
        "cash": cash,
    }


def sensitivity(inp: EconomicInputs, factors: np.ndarray) -> pd.DataFrame:
    """VAN incremental al variar el precio del diésel y el costo de los equipos FV."""
    rows = []
    for f in factors:
        a = EconomicInputs(**{**inp.__dict__, "fuel_price_per_l": inp.fuel_price_per_l * f})
        b = EconomicInputs(**{**inp.__dict__,
                              "module_cost_per_wp": inp.module_cost_per_wp * f,
                              "bos_cost_per_wp": inp.bos_cost_per_wp * f,
                              "drive_cost": inp.drive_cost * f})
        c = EconomicInputs(**{**inp.__dict__, "discount_rate": max(inp.discount_rate * f, -0.99)})
        rows.append({
            "Variacion_pct": (f - 1.0) * 100.0,
            "VAN_precio_diesel": evaluate(a)["npv"],
            "VAN_costo_FV": evaluate(b)["npv"],
            "VAN_tasa_descuento": evaluate(c)["npv"],
        })
    return pd.DataFrame(rows)
