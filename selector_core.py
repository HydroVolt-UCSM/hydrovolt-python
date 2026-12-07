# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HydroVolt-UCSM. Ver el archivo LICENSE.
# HydroVolt-Python: https://github.com/HydroVolt-UCSM/hydrovolt-python
"""Preselección de familias Pedrollo a partir del mapa Q-H suministrado.

Mapa de referencia: 3450 min-1, 60 Hz. Los contornos se redigitalizaron
sobre el gráfico actualizado suministrado por el usuario (imagen 1342x700).
La digitalización es una aproximación visual; no sustituye las curvas
individuales oficiales de cada modelo.
"""
from __future__ import annotations

import math
from matplotlib.path import Path as MplPath

MAP_FILENAME = "campo_prestaciones_pedrollo.png"
Q_MIN, Q_MAX = 6.0, 350.0       # m3/h, rango etiquetado del gráfico
H_MIN, H_MAX = 8.0, 110.0       # m, rango etiquetado del gráfico

# Calibración de los ejes logarítmicos sobre el gráfico 1342x700:
# Q=6 m3/h -> x≈94 px; Q=10 -> x≈228; Q=20 -> x≈418; Q=100 -> x≈870.
# H=8 m -> y≈594 px; H=10 -> y≈552; H=20 -> y≈423; H=100 -> y≈124.
_Q_X0 = 94.0
_Q_LOG_SCALE = 273.0
_H_Y0 = 594.0
_H_LOG_SCALE = 186.15

# Coordenadas (x,y) en píxeles del gráfico actualizado.
# Cada polígono traza el contorno visible del campo de prestaciones de esa familia.
# Los bordes curvos se aproximan con varios puntos para reducir errores en los límites.
FAMILY_POLYGONS: dict[str, list[tuple[float, float]]] = {
    "32/250": [
        (94,214),(110,185),(135,129),(200,129),(260,131),(320,133),
        (380,136),(430,141),(480,151),(505,163),(523,177),(488,255),
        (450,248),(410,242),(370,236),(330,232),(290,229),(250,226),
        (210,225),(170,224),(135,225),
    ],
    "32/200": [
        (94,307),(110,280),(135,225),(200,226),(270,230),(340,239),
        (410,252),(480,267),(534,275),(486,407),(455,389),(420,370),
        (380,351),(340,336),(300,325),(260,316),(220,310),(180,308),(135,307),
    ],
    "32/160": [
        (94,389),(110,360),(135,307),(200,309),(270,318),(340,332),
        (405,350),(455,370),(486,387),(450,495),(420,474),(390,453),
        (360,438),(325,423),(290,411),(250,401),(210,394),(170,391),(135,390),
    ],
    "40/250": [
        (394,129),(450,129),(500,130),(550,131),(585,132),(605,160),
        (624,190),(585,266),(555,260),(525,253),(486,255),(500,215),
        (523,177),(495,162),(465,149),(430,138),
    ],
    "40/200": [
        (534,275),(555,271),(585,266),(605,278),(625,289),(610,325),
        (585,375),(560,365),(535,354),(510,344),(486,334),
    ],
    "40/160": [
        (486,334),(510,343),(540,355),(565,366),(585,375),(605,397),
        (625,421),(610,454),(585,495),(550,495),(510,495),(480,495),
        (450,495),(462,457),(475,430),(486,407),
    ],
    "40/125": [
        (450,495),(485,495),(520,495),(555,495),(585,495),(600,520),
        (610,548),(607,570),(605,590),(590,574),(575,555),(555,537),
        (535,522),(515,511),(490,502),(470,497),
    ],
    "50/250": [
        (585,129),(630,129),(670,130),(700,135),(725,156),(715,177),
        (706,196),(675,194),(650,192),(624,190),(610,166),
    ],
    "50/200": [
        (624,190),(670,193),(715,199),(760,207),(800,217),(840,230),
        (840,265),(840,295),(840,325),(800,313),(760,302),(715,295),
        (675,291),(640,289),(625,289),(605,278),(585,266),
    ],
    "50/160": [
        (625,320),(660,326),(700,340),(725,355),(740,366),(730,392),
        (710,445),(680,438),(650,431),(620,425),(585,421),(585,395),
        (585,375),(605,345),
    ],
    "50/125": [
        (585,421),(620,426),(655,433),(690,445),(725,463),(750,480),
        (770,495),(755,530),(737,570),(715,555),(690,536),(665,515),
        (640,495),(615,480),(585,470),
    ],
    "65/250": [
        # El contorno anterior comenzaba demasiado a la derecha y omitía
        # parte del campo de la familia en caudales medios (aprox. 70-95 m3/h)
        # y alturas altas. Se amplía el borde izquierdo siguiendo el mapa fuente.
        (725,156),(760,151),(800,146),(840,142),(880,142),(920,145),
        (955,158),(980,192),(970,218),(958,245),(935,244),(910,244),
        (890,244),(878,221),(850,209),(825,196),(800,184),(775,173),
        (750,164),
    ],
    "65/200": [
        (890,244),(915,253),(940,266),(958,282),(950,310),(935,360),
        (910,350),(885,340),(860,332),(840,324),(852,295),(870,268),
    ],
    "65/160": [
        (840,324),(865,333),(890,344),(915,354),(935,360),(928,385),
        (915,408),(885,405),(850,402),(800,400),(812,372),(826,348),
    ],
    "65/125": [
        (800,400),(835,402),(870,405),(915,408),(930,425),(940,440),
        (925,470),(910,500),(890,540),(870,527),(850,512),(830,500),(800,490),
    ],
    "80/250": [
        (840,142),(900,144),(960,147),(1015,159),(1070,192),(1058,219),
        (1045,245),(1020,245),(990,245),(958,245),(968,218),(980,192),
    ],
    "80/200": [
        (958,245),(985,254),(1015,266),(1045,276),(1068,282),(1055,312),
        (1037,362),(1010,360),(980,359),(950,359),(935,360),(945,330),(958,300),
    ],
    "80/160": [
        (950,350),(980,356),(1015,366),(1050,377),(1085,380),(1075,405),
        (1050,470),(1030,455),(1005,435),(980,418),(960,408),(940,400),
    ],
    "100/250": [
        (840,142),(900,144),(970,150),(1040,162),(1100,180),(1160,200),
        (1190,222),(1180,250),(1160,300),(1140,288),(1115,272),(1090,258),
        (1070,249),(1058,246),(1045,245),(1060,218),(1070,192),
    ],
    "100/200": [
        (1068,282),(1090,286),(1120,292),(1158,300),(1145,330),(1120,400),
        (1095,392),(1065,384),(1037,380),(1045,355),(1058,325),
    ],
    "100/160": [
        (1085,380),(1110,390),(1140,410),(1160,435),(1175,455),(1160,470),
        (1145,505),(1130,540),(1110,520),(1090,495),(1070,470),(1050,450),
        (1035,435),(1050,410),
    ],
}

FAMILY_ORDER = sorted(
    FAMILY_POLYGONS,
    key=lambda name: (int(name.split("/")[0]), int(name.split("/")[1])),
)
_FAMILY_PATHS = {name: MplPath(vertices) for name, vertices in FAMILY_POLYGONS.items()}


def operating_point_to_map_xy(q_m3h: float, h_m: float) -> tuple[float, float]:
    """Convierte Q-H a píxeles del mapa usando la escala logarítmica del gráfico."""
    if q_m3h <= 0 or h_m <= 0:
        raise ValueError("El caudal y la altura deben ser mayores que cero.")
    x = _Q_X0 + _Q_LOG_SCALE * math.log(q_m3h / Q_MIN)
    y = _H_Y0 - _H_LOG_SCALE * math.log(h_m / H_MIN)
    return x, y


def find_candidate_families(q_m3h: float, h_m: float) -> list[str]:
    """Devuelve las familias cuyo campo Q-H contiene el punto operativo.

    Se utiliza un margen de 1.2 px para minimizar falsos negativos debidos
    al grosor de los trazos y a la resolución del mapa digitalizado.
    """
    if not (math.isfinite(q_m3h) and math.isfinite(h_m)):
        return []
    if not (Q_MIN <= q_m3h <= Q_MAX and H_MIN <= h_m <= H_MAX):
        return []
    point = operating_point_to_map_xy(q_m3h, h_m)
    return [name for name in FAMILY_ORDER if _FAMILY_PATHS[name].contains_point(point, radius=1.2)]


def point_near_family_boundary(q_m3h: float, h_m: float, tolerance_px: float = 4.0) -> bool:
    """Indica si el punto está cerca de un contorno digitalizado (orientativo)."""
    if not (math.isfinite(q_m3h) and math.isfinite(h_m)) or q_m3h <= 0 or h_m <= 0:
        return False
    x, y = operating_point_to_map_xy(q_m3h, h_m)
    # Una prueba de contención con varios radios detecta puntos dentro/fuera
    # de la banda de tolerancia del borde.
    for path in _FAMILY_PATHS.values():
        inside_small = path.contains_point((x, y), radius=-tolerance_px)
        inside_large = path.contains_point((x, y), radius=tolerance_px)
        if inside_small != inside_large:
            return True
    return False
