# Survival Outcome Prediction Post-HCT

Ranked **top 150 globally** (1,200+ participants) in the CIBMTR healthcare ML challenge on Kaggle.

## Overview

Predict survival outcomes after Hematopoietic Cell Transplantation (HCT) using patient clinical features, HLA matching data, and comorbidity indicators. The competition metric is the **Stratified Concordance Index (C-Index)**.

## Approach

### Target Engineering
Four survival analysis targets derived from event/time data using out-of-fold predictions:
1. **Cox Proportional Hazards** — Partial hazard ratio (C-Index: 0.6564)
2. **Kaplan-Meier** — Survival probability at event time (C-Index: 0.9983)
3. **Nelson-Aalen** — Negative cumulative hazard (C-Index: 0.9983)
4. **EFS Time × Event Sign** — For native Cox loss training

### 8-Model Ensemble
| Model | Target | Loss | Weight | C-Index |
|-------|--------|------|--------|---------|
| CatBoost | Cox | RMSE | 1.0 | 0.6613 |
| LightGBM | Cox | RMSE | 1.0 | 0.6596 |
| CatBoost | KM | RMSE | 8.0 | 0.6751 |
| LightGBM | KM | RMSE | 4.0 | 0.6668 |
| CatBoost | NA | RMSE | 8.0 | 0.6767 |
| LightGBM | NA | RMSE | 4.0 | 0.6691 |
| CatBoost | EFS-Sign | Cox | 6.0 | 0.6708 |
| CatBoost | EFS-Sign | Cox | 6.0 | 0.6700 |

**Ensemble C-Index: 0.6805** (weighted rank averaging)

### Key Innovations
- **HLA sum recalculation**: Recomputed missing composite HLA scores from raw match values
- **Survival targets**: Leveraging Cox, KM, and NA estimators as supervised targets
- **Weighted rank ensemble**: Rank-based averaging since C-Index only evaluates ordering

## Feature Engineering
- Numeric columns: Missing → -1
- Categorical columns: Missing → "Unknown"
- HLA composites: Recalculated from raw match values
- 28,800 training samples with 58 features

## Run the Streamlit App

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```
survival-outcome-hct/
├── app.py              # Streamlit application
├── requirements.txt    # Python dependencies
└── README.md
```

## Competition

[CIBMTR - Equity Post-HCT Survival Predictions](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions)
