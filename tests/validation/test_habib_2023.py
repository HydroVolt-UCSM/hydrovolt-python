# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HydroVolt-UCSM. Ver el archivo LICENSE.
# HydroVolt-Python: https://github.com/HydroVolt-UCSM/hydrovolt-python
"""Caso internacional (capa A): Habib et al. (2023), Heliyon 9, e16105.

doi:10.1016/j.heliyon.2023.e16105 (CC BY). Pakistán, 11.3 ha.
Se alimentan las funciones con las entradas publicadas; no se usa ubicación ni
NASA POWER, por lo que el límite geográfico (Perú) de la interfaz no interviene.
"""
import numpy as np
import pytest

from hydrovolt_core import PUMP_CATALOG_PATH_DEFAULT, calculate_pv_module_count
from pump_selection import load_pump_catalog, rank_pump_candidates

Q_M3H = 51.0
HEAD_M = 60.5


def test_hydraulic_and_motor_power():
    # Artículo: P_h = 8.39 kW; con η_bomba = 0.53, potencia del motor = 15.84 kW.
    res = calculate_pv_module_count(
        q_m3h=Q_M3H, head_m=HEAD_M, pump_efficiency=0.53, motor_efficiency=1.0,
        drive_efficiency=1.0, pumping_hours_day=8.0, hsp_h_day=5.5,
        performance_ratio=0.8, panel_power_wp=550.0, start_factor=1.0,
        number_of_pumps=1, area_ha=11.3,
    )
    assert res["p_hyd_kw"] == pytest.approx(8.39, rel=0.01)
    assert res["p_shaft_kw"] == pytest.approx(15.84, rel=0.01)


def test_pedrollo_f_catalog_covers_design_point():
    # El selector debe encontrar al menos un modelo Pedrollo F que cubra 51 m³/h a 60.5 m.
    models, _ = load_pump_catalog(PUMP_CATALOG_PATH_DEFAULT)
    static = 40.0
    k = (HEAD_M - static) / Q_M3H**2

    def system_head(q):
        return static + k * np.asarray(q, dtype=float) ** 2

    ranked = rank_pump_candidates(models, (60.0,), system_head, Q_M3H, HEAD_M)
    assert ranked, "ningún modelo cruza la curva del sistema"
    best = ranked[0]
    assert best["covers_design_at_60hz"]
    assert best["q_op"] == pytest.approx(Q_M3H, rel=0.02)
    assert best["h_op"] == pytest.approx(HEAD_M, rel=0.02)
