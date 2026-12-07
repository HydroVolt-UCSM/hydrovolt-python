# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HydroVolt-UCSM. Ver el archivo LICENSE.
# HydroVolt-Python: https://github.com/HydroVolt-UCSM/hydrovolt-python
"""Prueba de humo: la interfaz Streamlit carga sin excepciones (sin llamar a NASA POWER)."""
from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_app_loads_without_exceptions():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert len(at.tabs) == 5
