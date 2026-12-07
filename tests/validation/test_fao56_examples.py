# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HydroVolt-UCSM. Ver el archivo LICENSE.
# HydroVolt-Python: https://github.com/HydroVolt-UCSM/hydrovolt-python
"""Verificación de ETo y Ra contra los ejemplos resueltos de FAO-56.

Allen, R. G., Pereira, L. S., Raes, D. y Smith, M. (1998). Crop evapotranspiration:
Guidelines for computing crop water requirements (FAO Irrigation and Drainage
Paper 56). FAO. Ejemplos 8 y 18.
"""
import math

import pandas as pd
import pytest

from hydrovolt_core import compute_fao56_eto, extraterrestrial_radiation_mj


def test_example_8_extraterrestrial_radiation():
    # 3 de septiembre (J = 246), latitud 20° S -> Ra = 32.2 MJ/m²/día
    assert extraterrestrial_radiation_mj(-20.0, 246) == pytest.approx(32.2, abs=0.05)


def _dew_point_from_ea(ea_kpa: float) -> float:
    x = math.log(ea_kpa / 0.6108)
    return 237.3 * x / (17.27 - x)


def test_example_18_daily_eto_brussels():
    # Bruselas, 6 de julio, 50°48' N, 100 m. Resultado FAO-56: ETo = 3.9 mm/día.
    df = pd.DataFrame(
        {
            "ALLSKY_SFC_SW_DWN": [22.07],  # Rs [MJ/m²/día] (n = 9.25 h)
            "T2M_MAX": [21.5],
            "T2M_MIN": [12.3],
            "T2M": [(21.5 + 12.3) / 2.0],
            "T2MDEW": [_dew_point_from_ea(1.409)],  # ea = 1.409 kPa
            "WS2M": [2.078],  # 10 km/h a 10 m llevado a 2 m
        },
        index=pd.to_datetime(["2026-07-06"]),
    )
    out = compute_fao56_eto(df, latitude_deg=50.8, altitude_m=100.0, solar_units="MJ/m^2/day")
    assert float(out["ETo_mm_dia"].iloc[0]) == pytest.approx(3.9, abs=0.1)
