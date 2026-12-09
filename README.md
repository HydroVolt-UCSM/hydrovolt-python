# HydroVolt-Python

[![tests](https://github.com/HydroVolt-UCSM/hydrovolt-python/actions/workflows/tests.yml/badge.svg)](https://github.com/HydroVolt-UCSM/hydrovolt-python/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24910743.svg)](https://doi.org/10.5281/zenodo.24910743)

**Techno-economic pre-sizing of solar photovoltaic (PV) water pumping versus diesel pumping for small-scale irrigation (1–10 ha) in Peru.**

HydroVolt-Python is an open-source Streamlit application that chains, in one workflow:

1. **Climate**: daily NASA POWER data (AG community) for any site in Peru.
2. **Crop water demand**: FAO-56 Penman–Monteith reference evapotranspiration (ETo), crop coefficient (Kc), effective rainfall and irrigation efficiency → daily and monthly gross irrigation volume.
3. **Hydraulics**: system curve with Darcy–Weisbach, Colebrook–White friction factor and Crane fitting losses.
4. **Pump selection**: 63 Pedrollo F centrifugal pump models (60 Hz catalogue curves), affinity laws and the lowest VFD frequency (45–60 Hz) that still meets the design flow and head.
5. **PV sizing**: daily energy balance with peak sun hours (HSP) and performance ratio (PR).
6. **Economics**: life-cycle cost, incremental NPV and IRR, payback, levelised cost of water, break-even diesel price, avoided diesel and CO₂ of the PV system versus a diesel motor-pump or a diesel genset.

The user interface is in Spanish. A Spanish quick guide is in [`LEEME.txt`](LEEME.txt).

> **Scope.** The interface accepts coordinates in Peru only (latitude −18.5° to 0°, longitude −82° to −68°), because the region, crop and cost catalogues are Peruvian. The calculation functions in `hydrovolt_core.py` and `economic_analysis.py` do not depend on location and can be called directly (see the example below and `tests/validation`). Results are for **pre-sizing** and must be checked against field data and manufacturer data sheets.

## Installation

Requirements: Python ≥ 3.10 and an Internet connection (for NASA POWER).

```bash
git clone https://github.com/HydroVolt-UCSM/hydrovolt-python.git
cd hydrovolt-python
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

On Windows you can also double-click `run_app.bat`, which installs the dependencies and starts the app.

## Running the application

```bash
streamlit run app.py
```

The app opens at <http://localhost:8501>. Work through the tabs in order:

| Tab | What it does |
|---|---|
| Agricultura y clima | Choose region/locality (or exact coordinates), crop, area, irrigation method and month; downloads NASA POWER and computes ETo, ETc and the gross irrigation volume. |
| Sistema de bombeo | Pipe, fittings and static head → system curve; automatic Pedrollo F selection at 60 Hz and minimum compliant frequency. |
| Generador FV | Number of PV modules and installed kWp from the operating point and HSP. |
| Viabilidad económica | PV vs diesel comparison (NPV, IRR, payback, LCOW, sensitivity, CSV cash flow). Default costs are in `cost_defaults.json` with their source and status; replace them with local quotations. |
| Metodología | Equations and assumptions used. |

## Using the calculation modules without the interface

```python
from hydrovolt_core import gross_daily_volume_m3, system_head_curve, calculate_pv_module_count

# 0.5 ha of alfalfa, ETo = 4.0 mm/day, Kc = 0.95, no effective rain, sprinkler efficiency 75 %
v_day = gross_daily_volume_m3(eto_mm_day=4.0, kc=0.95, peff_mm_day=0.0,
                              irrigation_efficiency=0.75, area_ha=0.5)      # m³/day
q = v_day / 5.0                                                              # m³/h over 5 h of pumping

curve = system_head_curve([q], static_head_m=20.0, pipe_length_m=300.0,
                          diameter_m=0.04, roughness_m=1.5e-6, k_total=3.0)
head = float(curve["H_m"].iloc[0])

pv = calculate_pv_module_count(q_m3h=q, head_m=head, pump_efficiency=0.60,
                               motor_efficiency=0.85, drive_efficiency=0.95,
                               pumping_hours_day=5.0, hsp_h_day=5.5,
                               performance_ratio=0.80, panel_power_wp=550.0,
                               start_factor=1.0, number_of_pumps=1, area_ha=0.5)
print(f"{v_day:.1f} m³/day, H = {head:.1f} m, PV = {pv['installed_energy_kwp']:.2f} kWp")
```

The economic model is in `economic_analysis.py` (`EconomicInputs`, `evaluate`, `sensitivity`).

## Tests and validation

```bash
pip install -r requirements-dev.txt
python -m pytest -v
```

The test suite runs automatically on every push and pull request (GitHub Actions, Ubuntu and Windows, Python 3.10–3.13). It contains:

| File | What is checked |
|---|---|
| `tests/test_economic_analysis.py` | NPV and IRR against independent calculations, break-even fuel price, fuel use, replacements and residual values. |
| `tests/test_core.py` | Irrigation volume functions; the core module does not import Streamlit. |
| `tests/test_app_smoke.py` | The Streamlit interface loads without errors. |
| `tests/validation/test_fao56_examples.py` | FAO-56 worked examples 8 (Ra) and 18 (daily ETo). |
| `tests/validation/test_tacamani_puno.py` | Field case in Tacamani, Puno, Peru (3820 m a.s.l.): friction loss, hydraulic power, daily energy, PV size and incremental NPV of PV vs a gasoline genset reproduce the published values (Leqque Fernández & Coanqui Huayta, 2025). |
| `tests/validation/test_habib_2023.py` | Hydraulic and shaft power and Pedrollo F coverage of the 51 m³/h at 60.5 m duty point of Habib et al. (2023). |
| `tests/validation/test_kaymaz_ozcanli_2026.py` | Specific pumping energy (kWh/m³) and PV kWp per hectare of Kaymaz Ozcanli & Dogan (2026). |
| `tests/validation/test_xie_2021.py` | Annual diesel consumption (Eq. 8, 0.4 L/kWh) and present value of diesel fuel for 0, 2 and 4 % price escalation (Eq. 12) of Xie et al. (2021); the only difference is the documented timing convention (beginning vs end of year). |

Validation tests feed each function with the inputs published in the source and compare the outputs with the published results; the tolerance and the source section are stated in each test.

## Repository layout

| Path | Content |
|---|---|
| `app.py` | Streamlit interface. |
| `hydrovolt_core.py` | Location-independent calculations: NASA POWER client, FAO-56 ETo, hydraulics, PV sizing, irrigation volumes. |
| `pump_selection.py`, `selector_core.py` | Pump curves, affinity laws, operating point, ranking and frequency search. |
| `economic_analysis.py`, `economic_tab.py` | Economic model and its interface tab. |
| `pump_catalog.json`, `Ecuaciones_bombas_Pedrollo_F_60Hz.xlsx` | Pedrollo F curve coefficients (H = a + bQ − cQ²) and their source spreadsheet. |
| `cost_defaults.json` | Default costs with unit, currency, source, date and verification status. |
| `tests/` | Automated tests (see above). |

## How to cite

If you use HydroVolt-Python, please cite the archived release on Zenodo:

> Arapa Quispe, C. A., Barreda Gómez, E. M., Pomareda Condori, A. G., Taco Vargas, M. A., & Valdez Loaiza, J. C. (2026). *HydroVolt-Python: techno-economic pre-sizing of photovoltaic versus diesel water pumping for small-scale irrigation in Peru* (Version 1.5.1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24910743

The same metadata are in [`CITATION.cff`](CITATION.cff) (GitHub shows a *Cite this repository* button).

## Main references

- Allen, R. G., Pereira, L. S., Raes, D., & Smith, M. (1998). *Crop evapotranspiration: Guidelines for computing crop water requirements* (FAO Irrigation and Drainage Paper 56). FAO.
- NASA Langley Research Center. *POWER Project Data Access* (Prediction Of Worldwide Energy Resources). <https://power.larc.nasa.gov/>
- Crane Co. (2013). *Flow of fluids through valves, fittings and pipe* (Technical Paper No. 410).
- Habib, S., et al. (2023). Technical modelling of solar photovoltaic water pumping system and evaluation of system performance and their socio-economic impact. *Heliyon*, 9, e16105. <https://doi.org/10.1016/j.heliyon.2023.e16105>
- Kaymaz Ozcanli, A., & Dogan, F. N. (2026). Techno-economic assessment of grid-connected and off-grid solar water pumping for sugar beet irrigation in Konya, Türkiye. *Sustainability*, 18, 4786. <https://doi.org/10.3390/su18104786>
- Xie, H., Ringler, C., & Hossain Mondal, M. A. (2021). Solar or diesel: A comparison of costs for groundwater-fed irrigation in sub-Saharan Africa under two energy solutions. *Earth's Future*, 9, e2020EF001611. <https://doi.org/10.1029/2020EF001611>
- Leqque Fernández, C., & Coanqui Huayta, L. (2025). *Diseño e implementación de un sistema fotovoltaico para una bomba hidráulica sumergible de 1 HP destinada al riego en la localidad de Tacamani a 3820 msnm* [Undergraduate thesis, Universidad Nacional de Juliaca].

## License

MIT, see [LICENSE](LICENSE). Pump curve data are derived from Pedrollo's public catalogue; Pedrollo is a trademark of its owner and this project is not affiliated with it.
