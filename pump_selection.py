# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HydroVolt-UCSM. Ver el archivo LICENSE.
# HydroVolt-Python: https://github.com/HydroVolt-UCSM/hydrovolt-python
"""Funciones de selección y escalamiento de curvas Pedrollo serie F."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Any

import numpy as np

REFERENCE_FREQUENCY_HZ = 60.0
REFERENCE_RPM = 3450.0
BASE_SELECTION_FREQUENCY_HZ = 60.0
PUMP_CURVE_FREQUENCIES_HZ = (60.0, 55.0, 50.0, 45.0)
OPTIMIZATION_FREQUENCIES_HZ = tuple(60.0 - 0.5 * step for step in range(31))  # 60.0 a 45.0 Hz, pasos de 0.5 Hz


def load_pump_catalog(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Carga ecuaciones ajustadas desde el catálogo JSON derivado del Excel."""
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    models = payload.get("models", [])
    if not models:
        raise ValueError("El catálogo Pedrollo no contiene modelos.")
    families = sorted(
        {str(item["family"]) for item in models},
        key=lambda value: tuple(int(part) for part in value.split("/")),
    )
    return models, families


def frequency_ratio(frequency_hz: float) -> float:
    frequency = float(frequency_hz)
    if not math.isfinite(frequency) or frequency <= 0:
        raise ValueError("La frecuencia debe ser un valor positivo.")
    return frequency / REFERENCE_FREQUENCY_HZ


def estimated_rpm(frequency_hz: float) -> float:
    """RPM por proporcionalidad respecto a 3450 rpm a 60 Hz (aproximación)."""
    return REFERENCE_RPM * frequency_ratio(frequency_hz)


def valid_flow_range(model: dict[str, Any], frequency_hz: float) -> tuple[float, float]:
    ratio = frequency_ratio(frequency_hz)
    return float(model["q_min"]) * ratio, float(model["q_max"]) * ratio


def pump_head(model: dict[str, Any], q_m3h: float | np.ndarray, frequency_hz: float) -> float | np.ndarray:
    """H_n(Q) = a*r² + b*r*Q - c*Q², con Q en el caudal a la nueva velocidad."""
    ratio = frequency_ratio(frequency_hz)
    q = np.asarray(q_m3h, dtype=float)
    h = float(model["a"]) * ratio**2 + float(model["b"]) * ratio * q - float(model["c"]) * q**2
    if np.ndim(q_m3h) == 0:
        return float(h)
    return h


def solve_operating_point(
    model: dict[str, Any],
    frequency_hz: float,
    system_head: Callable[[np.ndarray], np.ndarray],
    samples: int = 181,
) -> dict[str, Any]:
    """Busca H_bomba(Q)=H_sistema(Q) dentro del rango válido del catálogo.

    Se usa un barrido para localizar un intervalo con cambio de signo y luego
    bisección. Nunca extrapola la ecuación fuera del Qmin/Qmax documentado.
    """
    q_min, q_max = valid_flow_range(model, frequency_hz)
    result: dict[str, Any] = {
        "frequency_hz": float(frequency_hz),
        "rpm_est": estimated_rpm(frequency_hz),
        "q_min_valid": q_min,
        "q_max_valid": q_max,
        "q_op": None,
        "h_op": None,
        "status": "",
        "multiple_intersections": False,
    }
    if not (math.isfinite(q_min) and math.isfinite(q_max)) or q_max <= q_min or samples < 3:
        result["status"] = "Rango de caudal inválido en los datos de catálogo."
        return result

    q_grid = np.linspace(q_min, q_max, int(samples))
    h_system = np.asarray(system_head(q_grid), dtype=float)
    h_pump = np.asarray(pump_head(model, q_grid, frequency_hz), dtype=float)
    difference = h_pump - h_system
    finite = np.isfinite(difference)
    if not finite.all():
        result["status"] = "No se pudo evaluar la intersección por datos hidráulicos no finitos."
        return result

    crossings: list[tuple[int, int]] = []
    for index in range(len(q_grid) - 1):
        left, right = difference[index], difference[index + 1]
        if left == 0:
            crossings.append((index, index))
        elif left * right < 0 or right == 0:
            crossings.append((index, index + 1))

    if not crossings:
        if difference[0] < 0:
            result["status"] = "La bomba no alcanza la altura del sistema al inicio de su rango válido."
        elif difference[-1] > 0:
            result["status"] = "La intersección quedaría fuera del rango de caudal del catálogo; no se extrapola."
        else:
            result["status"] = "No se detectó una intersección dentro del rango válido del catálogo."
        return result

    i0, i1 = crossings[0]
    result["multiple_intersections"] = len(crossings) > 1
    if i0 == i1:
        q_root = float(q_grid[i0])
    else:
        low, high = float(q_grid[i0]), float(q_grid[i1])
        f_low = float(difference[i0])
        for _ in range(70):
            mid = 0.5 * (low + high)
            h_sys_mid = float(np.asarray(system_head(np.array([mid], dtype=float)))[0])
            f_mid = float(pump_head(model, mid, frequency_hz)) - h_sys_mid
            if abs(f_mid) < 1e-8 or (high - low) < 1e-8:
                low = high = mid
                break
            if f_low * f_mid > 0:
                low, f_low = mid, f_mid
            else:
                high = mid
        q_root = 0.5 * (low + high)

    h_root = float(pump_head(model, q_root, frequency_hz))
    result.update({
        "q_op": q_root,
        "h_op": h_root,
        "status": "OK" if q_root > 0 else "Solo se encontró equilibrio a caudal cero; no existe caudal útil.",
    })
    return result



def rank_pump_candidates(
    models: list[dict[str, Any]],
    frequencies_hz: tuple[float, ...] | list[float],
    system_head: Callable[[np.ndarray], np.ndarray],
    target_q_m3h: float,
    target_h_m: float,
    family: str | None = None,
    frequency_hz: float | None = None,
) -> list[dict[str, Any]]:
    """Ordena modelos por su aptitud a 60 Hz para posterior regulación.

    Solo se consideran intersecciones válidas dentro del rango de caudal publicado
    (escalado por afinidad). Primero se priorizan las bombas cuyo punto a 60 Hz
    cubre o supera el punto de diseño (Qop >= Qd y Hop >= Hd), de modo que el
    variador pueda reducir velocidad para aproximarse al diseño. Dentro de ese
    grupo se minimiza la distancia euclídea de errores relativos Q/H. Si ninguna
    bomba cubre el diseño, se devuelve la más cercana entre las insuficientes.
    P2 se utiliza únicamente como criterio secundario.
    """
    target_q = float(target_q_m3h)
    target_h = float(target_h_m)
    if not (math.isfinite(target_q) and target_q > 0 and math.isfinite(target_h) and target_h > 0):
        raise ValueError("El punto de diseño debe tener caudal y altura positivos y finitos.")

    selected_models = [item for item in models if family is None or str(item.get("family")) == str(family)]
    selected_frequencies = [
        float(value) for value in frequencies_hz
        if frequency_hz is None or math.isclose(float(value), float(frequency_hz), abs_tol=1e-9)
    ]
    ranked: list[dict[str, Any]] = []

    for model in selected_models:
        for frequency in selected_frequencies:
            operating = solve_operating_point(model, frequency, system_head)
            if operating.get("status") != "OK" or operating.get("q_op") is None or operating.get("h_op") is None:
                continue
            q_op = float(operating["q_op"])
            h_op = float(operating["h_op"])
            q_error_pct = 100.0 * (q_op - target_q) / target_q
            h_error_pct = 100.0 * (h_op - target_h) / target_h
            fit_error_pct = math.hypot(q_error_pct, h_error_pct)
            covers_design = (q_op >= target_q * (1.0 - 1e-6)) and (h_op >= target_h * (1.0 - 1e-6))
            ranked.append({
                **model,
                **operating,
                "q_error_pct": q_error_pct,
                "h_error_pct": h_error_pct,
                "fit_error_pct": fit_error_pct,
                "covers_design_at_60hz": covers_design,
                "target_q_m3h": target_q,
                "target_h_m": target_h,
            })

    # Primero se prioriza una bomba con capacidad suficiente a 60 Hz, aunque
    # quede algo sobredimensionada: después podrá reducirse la frecuencia.
    # Dentro del grupo se elige la menor desviación combinada; si ninguna cubre
    # el diseño, se informa la opción insuficiente más cercana.
    ranked.sort(key=lambda item: (
        not bool(item["covers_design_at_60hz"]),
        item["fit_error_pct"],
        float(item.get("p2_kw", math.inf)),
        -float(item["frequency_hz"]),
        str(item.get("model", "")),
    ))
    return ranked

def evaluate_frequency_regulation(
    model: dict[str, Any],
    frequencies_hz: tuple[float, ...] | list[float],
    system_head: Callable[[np.ndarray], np.ndarray],
    target_q_m3h: float,
    target_h_m: float,
    tolerance_pct: float = 0.05,
) -> dict[str, Any]:
    """Evalúa frecuencias y recomienda la MENOR que cumple Q y H de diseño.

    No recomienda la frecuencia con menor error geométrico si esta queda por
    debajo del caudal o de la altura requeridos. Se exige cumplir ambos valores
    simultáneamente; la tolerancia solo absorbe pequeños errores numéricos.

    Devuelve:
      - recommended: el punto de operación de menor frecuencia que cumple;
        None cuando ninguna frecuencia satisface simultáneamente Q y H.
      - results: barrido completo, útil para tabla, gráfica y auditoría.
    """
    target_q = float(target_q_m3h)
    target_h = float(target_h_m)
    tolerance_fraction = max(0.0, float(tolerance_pct)) / 100.0
    if not (math.isfinite(target_q) and target_q > 0 and math.isfinite(target_h) and target_h > 0):
        raise ValueError("El punto de diseño debe tener caudal y altura positivos y finitos.")

    results: list[dict[str, Any]] = []
    for frequency in sorted({float(value) for value in frequencies_hz}, reverse=True):
        operating = solve_operating_point(model, frequency, system_head)
        row: dict[str, Any] = {
            **operating,
            "target_q_m3h": target_q,
            "target_h_m": target_h,
            "q_error_pct": None,
            "h_error_pct": None,
            "fit_error_pct": None,
            "q_margin_pct": None,
            "h_margin_pct": None,
            "power_relative_pct": 100.0 * (frequency / REFERENCE_FREQUENCY_HZ) ** 3,
            "meets_q": False,
            "meets_h": False,
            "meets_design": False,
        }
        if operating.get("status") == "OK" and operating.get("q_op") is not None and operating.get("h_op") is not None:
            q_op = float(operating["q_op"])
            h_op = float(operating["h_op"])
            q_error_pct = 100.0 * (q_op - target_q) / target_q
            h_error_pct = 100.0 * (h_op - target_h) / target_h
            meets_q = q_op >= target_q * (1.0 - tolerance_fraction)
            meets_h = h_op >= target_h * (1.0 - tolerance_fraction)
            row.update({
                "q_error_pct": q_error_pct,
                "h_error_pct": h_error_pct,
                "fit_error_pct": math.hypot(q_error_pct, h_error_pct),
                "q_margin_pct": q_error_pct,
                "h_margin_pct": h_error_pct,
                "meets_q": meets_q,
                "meets_h": meets_h,
                "meets_design": meets_q and meets_h,
            })
            if meets_q and meets_h:
                row["design_status"] = "Cumple caudal y altura"
            elif not meets_q and not meets_h:
                row["design_status"] = "No alcanza caudal ni altura"
            elif not meets_q:
                row["design_status"] = "No alcanza caudal"
            else:
                row["design_status"] = "No alcanza altura"
        else:
            row["design_status"] = operating.get("status", "Sin intersección válida")
        results.append(row)

    feasible = [row for row in results if row.get("meets_design", False)]
    # El barrido está ordenado de 60 a 45 Hz; el último factible es la menor
    # frecuencia que todavía satisface simultáneamente caudal y altura.
    recommended = feasible[-1] if feasible else None
    return {
        "recommended": recommended,
        "results": results,
        "feasible_count": len(feasible),
        "tolerance_pct": float(tolerance_pct),
        "selection_rule": "Menor frecuencia que cumple simultáneamente Qop >= Qd y Hop >= Hd.",
    }


def estimate_operating_power(
    q_m3h: float,
    head_m: float,
    pump_efficiency: float,
    water_density_kg_m3: float = 1000.0,
    gravity_m_s2: float = 9.80665,
) -> dict[str, float]:
    """Estima potencia hidráulica y de eje en un punto de operación.

    La eficiencia de bomba es un supuesto editable y se mantiene constante
    entre frecuencias porque el catálogo H-Q no incluye curvas de rendimiento.
    """
    q = float(q_m3h)
    h = float(head_m)
    eta = float(pump_efficiency)
    if not all(math.isfinite(value) for value in (q, h, eta, water_density_kg_m3, gravity_m_s2)):
        raise ValueError("Los datos de potencia deben ser finitos.")
    if q < 0 or h < 0 or not (0 < eta <= 1):
        raise ValueError("Caudal y altura no pueden ser negativos, y la eficiencia debe estar entre 0 y 100 %.")
    q_m3s = q / 3600.0
    p_hyd_kw = float(water_density_kg_m3) * float(gravity_m_s2) * q_m3s * h / 1000.0
    p_shaft_kw = p_hyd_kw / eta
    return {"p_hyd_kw": p_hyd_kw, "p_shaft_kw": p_shaft_kw}
