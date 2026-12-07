# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HydroVolt-UCSM. Ver el archivo LICENSE.
# HydroVolt-Python: https://github.com/HydroVolt-UCSM/hydrovolt-python
"""Verificación de fórmulas (capa A): Xie, Ringler y Hossain Mondal (2021).

Xie, H., Ringler, C. y Hossain Mondal, M. A. (2021). Solar or diesel: A comparison
of costs for groundwater-fed irrigation in sub-Saharan Africa under two energy
solutions. Earth's Future, 9, e2020EF001611. doi:10.1029/2020EF001611 (CC BY).

Parámetros publicados: e = 0.4 L/kWh (Ec. 8), d = 5 %, horizonte de 25 años,
alza del diésel pe = 0, 2 y 4 % (Ec. 12). Se construye un caso sintético con
demanda mensual (1 ha, 30 m, η = 0.5) y se comparan las ecuaciones del artículo
con economic_analysis.evaluate.

Diferencia de convención documentada: Xie suma el combustible de y = 0 a 24
(pago al inicio de cada año, Ec. 12); HydroVolt lo paga al final de los años
1 a 25. Por eso VP_HydroVolt × (1 + d) = FC_diesel de Xie exactamente.
"""
import math

import pytest

from economic_analysis import EconomicInputs, evaluate

E_L_PER_KWH = 0.4
D = 0.05
YEARS = 25
MONTH_DAYS = (31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
HEAD_M = 30.0
ETA = 0.5  # bomba × motor
Q_M3H = 20.0
P_MOTOR_KW = 1000 * 9.80665 * Q_M3H / 3600 * HEAD_M / ETA / 1000  # potencia eléctrica del motor
# Volumen diario medio por mes [m³/día] de un perfil de riego sintético (1 ha)
DAILY_M3 = (60, 65, 55, 40, 25, 15, 10, 15, 30, 45, 55, 60)
MONTHLY_M3 = [v * n for v, n in zip(DAILY_M3, MONTH_DAYS)]
PRICE = 1.0  # US$/L, año 0


def _inputs(price: float, pe: float) -> EconomicInputs:
    return EconomicInputs(
        installed_kwp=5.0, p_shaft_kw=P_MOTOR_KW, p_motor_kw=P_MOTOR_KW, p_input_kw=P_MOTOR_KW,
        q_m3h=Q_M3H, hours_day=8.0, days_year=365, monthly_volume_m3=MONTHLY_M3,
        horizon_years=YEARS, discount_rate=D, fuel_escalation=pe, om_escalation=0.0,
        diesel_config="grupo", diesel_equipment_cost=0.0, diesel_install_pct=0.0,
        fuel_method="especifico", sfc_l_per_kwh=E_L_PER_KWH, fuel_price_per_l=price,
        maintenance_per_hour=0.0, engine_life_hours=1e9, electric_pump_cost=0.0,
        pump_life_years=100, include_residual=False,
    )


def _xie_annual_fuel_l() -> float:
    # Ec. 8: V = Σ E_i · ndays_i · e, con E_i = energía diaria del mes i [kWh]
    kwh_per_m3 = P_MOTOR_KW / Q_M3H
    return sum(v * kwh_per_m3 * n * E_L_PER_KWH for v, n in zip(DAILY_M3, MONTH_DAYS))


def _xie_fuel_pv(price: float, pe: float, v_l: float) -> float:
    # Ec. 12: FC = Σ_{y=0}^{24} pr·(1+pe)^y · V / (1+d)^y
    return sum(price * (1 + pe) ** y * v_l / (1 + D) ** y for y in range(YEARS))


def test_annual_diesel_consumption_eq8():
    r = evaluate(_inputs(PRICE, 0.02))
    assert r["fuel_l_year"] == pytest.approx(_xie_annual_fuel_l(), rel=1e-9)


@pytest.mark.parametrize("pe", [0.0, 0.02, 0.04])
def test_present_value_of_fuel_eq12(pe):
    with_fuel = evaluate(_inputs(PRICE, pe))["lcc_d"]
    without_fuel = evaluate(_inputs(0.0, pe))["lcc_d"]
    pv_hydrovolt = with_fuel - without_fuel
    pv_xie = _xie_fuel_pv(PRICE, pe, _xie_annual_fuel_l())
    assert pv_hydrovolt * (1 + D) == pytest.approx(pv_xie, rel=1e-9)
    # Con pe = d el factor de descuento se anula: FC = 25 · pr · V (control de la fórmula)
    if math.isclose(pe, D):
        assert pv_xie == pytest.approx(YEARS * PRICE * _xie_annual_fuel_l())
