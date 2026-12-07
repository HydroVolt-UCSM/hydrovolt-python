# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HydroVolt-UCSM. Ver el archivo LICENSE.
# HydroVolt-Python: https://github.com/HydroVolt-UCSM/hydrovolt-python
"""Caso peruano (sierra, 3820 m): bombeo FV en la C.C. Tacamani, Juliaca, Puno.

Leqque Fernández, C. y Coanqui Huayta, L. (2025). Diseño e implementación de un
sistema fotovoltaico para una bomba hidráulica sumergible de 1 HP destinada al
riego en la localidad de Tacamani a 3820 msnm [Tesis de pregrado, Universidad
Nacional de Juliaca].

Se usan las entradas publicadas en la tesis y se comparan los resultados de las
funciones de HydroVolt con los valores reportados (secciones 4.1 y 4.3).
"""
import pytest

from economic_analysis import EconomicInputs, evaluate
from hydrovolt_core import calculate_pv_module_count, system_head_curve

DAILY_VOLUME_M3 = 15.34  # 3.06 mm/día × 5000 m² (sección 4.1.2)
HSP_H = 4.96             # NASA POWER, feb-2020 (Tabla 6)
Q_M3H = DAILY_VOLUME_M3 / HSP_H  # 0.000859 m³/s = 51.55 L/min (sección 4.1.3)
HEAD_M = 68.26           # altura total (sección 4.1.7)
PUMP_EFF = 0.58          # placa de la electrobomba (sección 4.1.10)


def test_friction_loss_smooth_hdpe_pipe():
    # Politubo liso D = 31.75 mm, L = 300 m; tesis: f = 0.024 (Moody), hf = 13.73 m.
    # La viscosidad usada en la tesis (1.307 mPa·s) corresponde a agua a ~10 °C.
    curve = system_head_curve([Q_M3H], static_head_m=0.0, pipe_length_m=300.0,
                              diameter_m=0.03175, roughness_m=1.5e-6, k_total=0.0,
                              water_temp_c=10.0)
    row = curve.iloc[0]
    assert row["Reynolds"] == pytest.approx(26303, rel=0.01)
    assert row["f_Darcy"] == pytest.approx(0.024, rel=0.03)
    assert row["Perdida_mayor_m"] == pytest.approx(13.73, rel=0.02)


def test_hydraulic_power_and_daily_energy():
    # Tesis: P_HB = 0.575 kW; E_Pd = 2853 Wh/día / 0.58 = 4918.97 Wh/día.
    res = calculate_pv_module_count(
        q_m3h=Q_M3H, head_m=HEAD_M, pump_efficiency=PUMP_EFF, motor_efficiency=1.0,
        drive_efficiency=1.0, pumping_hours_day=HSP_H, hsp_h_day=HSP_H,
        performance_ratio=0.9 * 0.7 / 1.2, panel_power_wp=610.0, start_factor=1.0,
        number_of_pumps=1, area_ha=0.5,
    )
    assert res["p_hyd_kw"] == pytest.approx(0.575, rel=0.01)
    assert res["daily_energy_kwh"] * 1000 == pytest.approx(4918.97, rel=0.01)
    # P_G = 1.2·E/(0.9·HSP·0.7) = 1889 Wp: equivale a un PR = 0.9·0.7/1.2 = 0.525.
    assert res["p_fv_required_kwp"] * 1000 == pytest.approx(1889.0, rel=0.01)
    # HydroVolt redondea hacia arriba: 4 × 610 Wp. La tesis instaló 3 × 610 = 1830 Wp (< 1889 Wp).
    assert res["panels_energy_total"] == 4


def test_incremental_npv_pv_vs_gasoline_genset():
    # Tesis: VAN_FV = S/ 3858.25 y VAN_GE = −S/ 4336.04 (12 %, 15 años, Tablas 13 y 15).
    # El VAN incremental FV − GE debe ser 8194.29; los ingresos por alfalfa y los
    # costos comunes (corte, transporte) se cancelan.
    inp = EconomicInputs(
        installed_kwp=1.83, p_shaft_kw=0.575, p_motor_kw=0.75, p_input_kw=1.293,
        q_m3h=Q_M3H, hours_day=1.0, days_year=336,  # la tesis supone 0.88 L/h × 7×4×12 = 336 h/año
        horizon_years=15, discount_rate=0.12, fuel_escalation=0.0, om_escalation=0.0,
        module_cost_per_wp=2100 / 1830, bos_cost_per_wp=1284 / 1830, drive_cost=1500,
        electric_pump_cost=2700, pv_install_pct=0.0, pv_om_pct=300 / 7584,
        drive_replacement_year=0, diesel_config="grupo", diesel_equipment_cost=4392 - 2700,
        diesel_install_pct=0.0, fuel_method="horario", fuel_l_per_h=0.88,
        fuel_price_per_l=15 / 3.785, maintenance_per_hour=800 / 336,
        engine_life_hours=1e9, pump_life_years=20, include_residual=False,
    )
    r = evaluate(inp)
    assert r["capex_pv"] == pytest.approx(7584.0)
    assert r["capex_d"] == pytest.approx(4392.0)
    assert r["annual_fuel_cost"] == pytest.approx(1171.78, abs=0.01)
    assert r["npv"] == pytest.approx(3858.25 - (-4336.04), abs=0.5)
