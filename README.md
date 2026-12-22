# Delhi Air Quality Early Warning

Predicts whether tomorrow's daily AQI at a Delhi monitoring station will be **Very Poor or worse (AQI above 300)**, and explains each warning. It extends the basic AQI regression I built during my IBM SkillsBuild internship (Aug-Sep 2026) into a forecasting project with a proper time-based evaluation.

## Question
Can we warn one to three days ahead that air will turn Very Poor, and how many bad days do we catch versus false alarms we raise?

## Data
- Four CPCB stations (DTU, IHBAS, ITO, Sirifort), 2017-2025, from the [OpenCity Delhi hourly air quality reports](https://data.opencity.in/dataset/delhi-hourly-air-quality-reports).
- 2017-2023 files contain published hourly AQI. 2024-25 files contain 15-minute pollutant readings, converted to daily AQI here from PM2.5 and PM10 using CPCB breakpoints (other pollutants are not included).
- Daily weather from the Open-Meteo archive.
- A day counts only if it has at least 18 valid hourly readings. About 2,900-3,050 of 3,287 days per station are usable.

## Method
- **Features** use only information available by the end of day *t*: lagged and rolling AQI, city-wide AQI, season, weather. The target is day *t+h* (h = 1, 2, 3).
- **Split by time:** train up to 2022, validate on 2023 (model and threshold selection), test on 2024-25, scored once.
- **Models:** baseline "tomorrow = today", logistic regression, random forest, CatBoost.
- **Alert cost:** the threshold can be chosen by weighing a missed bad day against a false alarm.
- **Explanations:** SHAP values from CatBoost.
- **Uncertainty:** day-level bootstrap confidence intervals and a calibration check on the test period.

## Results (test period 2024-25)
| Horizon | Baseline F1 | Best model F1 | Bad days caught (baseline → model) |
|---|---|---|---|
| 1 day | 0.817 | 0.839 | 81.7% → 88.8% |
| 2 days | 0.774 | 0.806 | 77.3% → 83.7% |
| 3 days | 0.753 | 0.771 | 75.2% → 76.6% |

- The gain is real but modest, because smog episodes persist and "tomorrow = today" is a strong baseline. It shrinks as the horizon grows.
- **How sure are we?** A day-level bootstrap (2,000 resamples) gives +7.1 points more Very Poor+ days caught than the baseline (95% CI +4.6 to +10.0) and +2.2 F1 points (95% CI +0.3 to +4.3). Probabilities are well calibrated: Brier score 0.055, expected calibration error 0.014.
- Weighting a missed bad day 5x a false alarm (an assumption) cut missed days from 116 to 41 at the cost of 224 false alarms instead of 115.
- Today's AQI is the strongest predictor, followed by rainfall, the 7-day average, wind speed and city-wide AQI.
- Most misses occur in March-June, when bad days are rare. Winter episodes are caught reliably.

## Limitations
- The AQI definition changes in 2024; a check of November-December averages showed no obvious break, but this cannot be proven with four stations.
- Test rows are four stations on the same days, so they are not independent.
- One city, one period. Results may differ elsewhere.

## Run it
```
pip install -r requirements.txt
pytest tests
streamlit run app.py
```
Notebooks (run in Colab with data in Google Drive): `01_eda`, `02_model`, `03_advanced`, `04_uncertainty`. Code is in `src/`.

## Structure
```
src/        data loading, features, training, explanations, export
notebooks/  EDA, modeling, advanced analysis
tests/      unit tests (no future information in features, correct targets, data parsing)
app.py      Streamlit dashboard
artifacts/  small result files used by the dashboard
```
