# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HydroVolt-UCSM. Ver el archivo LICENSE.
# HydroVolt-Python: https://github.com/HydroVolt-UCSM/hydrovolt-python
"""Pruebas del módulo económico de HYDROVOLT (pytest)."""
import math

import numpy as np
import pytest

from economic_analysis import EconomicInputs, annual_pumping_hours, evaluate, irr

TC = 3.47


def base_inputs(**over):
    p_motor = 3.19
    kw = dict(
        installed_kwp=6.6, p_shaft_kw=2.87, p_motor_kw=p_motor, p_input_kw=3.36, q_m3h=30.0,
        hours_day=6.0, days_year=300.0,
        module_cost_per_wp=0.25 * TC, bos_cost_per_wp=0.20 * TC,
        drive_cost=(250 + 120 * p_motor) * TC, electric_pump_cost=(350 + 110 * p_motor) * TC,
        diesel_equipment_cost=(600 + 230 * p_motor) * TC,
        fuel_price_per_l=20.5 / 3.785411784, maintenance_per_hour=1.0,
    )
    kw.update(over)
    return EconomicInputs(**kw)


def test_npv_matches_independent_discounting():
    res = evaluate(base_inputs())
    s = res["cash"]["Ahorro_FV_vs_diesel"].to_numpy()
    npv = sum(s[t] / 1.08 ** t for t in range(len(s)))
    assert res["npv"] == pytest.approx(npv, rel=1e-12)


def test_npv_is_zero_at_irr():
    res = evaluate(base_inputs())
    s = res["cash"]["Ahorro_FV_vs_diesel"].to_numpy()
    assert sum(s[t] / (1 + res["irr"]) ** t for t in range(len(s))) == pytest.approx(0.0, abs=1e-6)


def test_irr_textbook_case():
    # -100 hoy y +110 en un año -> TIR = 10 %
    assert irr(np.array([-100.0, 110.0])) == pytest.approx(0.10, abs=1e-9)


def test_breakeven_fuel_price_gives_zero_npv():
    inp = base_inputs(maintenance_per_hour=0.0, engine_life_hours=1e9)
    res = evaluate(inp)
    be = res["breakeven_fuel_price_per_l"]
    res_be = evaluate(EconomicInputs(**{**inp.__dict__, "fuel_price_per_l": be}))
    assert res_be["npv"] == pytest.approx(0.0, abs=1e-6)


def test_fuel_liters_specific_consumption():
    res = evaluate(base_inputs(include_residual=False))
    assert res["fuel_l_year"] == pytest.approx(2.87 * 6 * 300 * 0.33)


def test_monthly_volume_sets_hours_and_fuel():
    months = [1000.0] * 12  # 12 000 m³/año
    inp = base_inputs(monthly_volume_m3=months)
    assert annual_pumping_hours(inp) == pytest.approx(12000.0 / 30.0)
    res = evaluate(inp)
    assert res["volume_year"] == pytest.approx(12000.0)
    assert res["fuel_l_year"] == pytest.approx(2.87 * 400.0 * 0.33)
    assert res["volume_from_demand"] is True


def test_less_water_means_less_diesel_savings():
    full = evaluate(base_inputs())
    real = evaluate(base_inputs(monthly_volume_m3=[2000.0] * 12))
    assert real["npv"] < full["npv"]


def test_electric_pump_is_replaced_in_pv_system():
    res = evaluate(base_inputs(pump_life_years=8, drive_replacement_year=0, include_residual=False))
    repl = res["cash"]["FV_reposiciones"].to_numpy()
    pump = base_inputs().electric_pump_cost
    assert repl[8] == pytest.approx(pump) and repl[16] == pytest.approx(pump)
    assert res["pump_replacements_pv"] == 2


def test_residual_value_pv_array_linear():
    inp = base_inputs(drive_replacement_year=0, pump_life_years=100, pv_array_life_years=25)
    res = evaluate(inp)
    wp = 6.6 * 1000
    arr = (inp.module_cost_per_wp + inp.bos_cost_per_wp) * wp
    expected = arr * 5 / 25 + inp.electric_pump_cost * 80 / 100
    assert res["residual_pv"] == pytest.approx(expected)
    assert res["cash"]["FV_valor_residual"].iloc[-1] == pytest.approx(-expected)


def test_residual_value_engine_by_hours():
    # 1800 h/año, vida 10 000 h: reposiciones en años 6, 12, 17; al año 20 lleva 6000 h de 10 000.
    res = evaluate(base_inputs())
    assert res["engine_replacements"] == 3
    frac = 1 - (1800 * 20 - 3 * 10000) / 10000
    assert res["residual_d"] == pytest.approx(base_inputs().diesel_equipment_cost * frac)


def test_invalid_monthly_volume_raises():
    with pytest.raises(ValueError):
        evaluate(base_inputs(monthly_volume_m3=[1.0] * 11))


def test_cost_defaults_have_sources():
    from economic_tab import COST_DEFAULTS
    for key, item in COST_DEFAULTS.items():
        assert {"value", "unit", "source", "status"} <= set(item), key
        assert item["source"], key
