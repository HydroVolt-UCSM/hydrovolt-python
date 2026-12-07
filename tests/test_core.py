# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HydroVolt-UCSM. Ver el archivo LICENSE.
# HydroVolt-Python: https://github.com/HydroVolt-UCSM/hydrovolt-python
"""Pruebas unitarias de hydrovolt_core (sin interfaz)."""
import subprocess
import sys

import numpy as np
import pytest

from hydrovolt_core import MONTH_DAYS, gross_daily_volume_m3, monthly_gross_volume_m3


def test_core_does_not_import_streamlit():
    code = "import sys, hydrovolt_core; sys.exit(1 if 'streamlit' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_gross_daily_volume_one_mm_one_ha_is_ten_m3():
    # 1 mm/día sobre 1 ha con η = 1 y sin lluvia -> 10 m³/día
    assert gross_daily_volume_m3(1.0, 1.0, 0.0, 1.0, 1.0) == pytest.approx(10.0)


def test_gross_daily_volume_rain_and_efficiency():
    # (5·0.8 − 1) / 0.75 · 10 · 2 = 80 m³/día
    assert gross_daily_volume_m3(5.0, 0.8, 1.0, 0.75, 2.0) == pytest.approx(80.0)
    # Lluvia mayor que ETc -> sin riego
    assert gross_daily_volume_m3(2.0, 1.0, 5.0, 0.8, 1.0) == 0.0


def test_monthly_volume_matches_daily_times_days():
    eto = np.linspace(3.0, 6.0, 12)
    peff = np.zeros(12)
    vols = monthly_gross_volume_m3(eto, 0.9, peff, 0.85, 3.0)
    expected = [gross_daily_volume_m3(e, 0.9, 0.0, 0.85, 3.0) * d for e, d in zip(eto, MONTH_DAYS)]
    assert np.allclose(vols, expected)


def test_monthly_volume_rejects_bad_shape():
    with pytest.raises(ValueError):
        monthly_gross_volume_m3([1.0] * 11, 1.0, [0.0] * 11, 0.8, 1.0)
