# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HydroVolt-UCSM. Ver el archivo LICENSE.
# HydroVolt-Python: https://github.com/HydroVolt-UCSM/hydrovolt-python
"""Caso internacional (capa A): Kaymaz Ozcanli y Dogan (2026), Sustainability 18, 4786.

doi:10.3390/su18104786. Konya, Türkiye. Se verifican la energía específica de
bombeo y la potencia FV por hectárea con las entradas publicadas.
"""
import pytest

from hydrovolt_core import calculate_pv_module_count

PR = 0.80
YIELD_KWH_PER_KWP_YEAR = 1608.0
VOLUME_M3_PER_HA_YEAR = 9992.0  # Karapınar (valor de diseño más exigente del artículo)


@pytest.mark.parametrize("head_m, kwh_per_m3, kwp_per_ha", [(45.0, 0.175, 1.4), (80.0, 0.311, 2.4)])
def test_specific_energy_and_pv_per_ha(head_m, kwh_per_m3, kwp_per_ha):
    daily_volume = VOLUME_M3_PER_HA_YEAR / 365.0
    hsp = YIELD_KWH_PER_KWP_YEAR / 365.0
    res = calculate_pv_module_count(
        q_m3h=daily_volume, head_m=head_m, pump_efficiency=0.70, motor_efficiency=1.0,
        drive_efficiency=1.0, pumping_hours_day=1.0, hsp_h_day=hsp, performance_ratio=PR,
        panel_power_wp=500.0, start_factor=1.0, number_of_pumps=1, area_ha=1.0,
    )
    assert res["daily_energy_kwh"] / daily_volume == pytest.approx(kwh_per_m3, rel=0.01)
    # El artículo redondea a una cifra decimal: se acepta ±5 %.
    assert res["p_fv_required_kwp"] == pytest.approx(kwp_per_ha, rel=0.05)
