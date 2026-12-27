# 🚦 Ludhiana Traffic Condition Prediction

15-minute-ahead forecasting of **traffic speed** and **congestion** for 5 Ludhiana road segments:
cleaning → EDA → feature engineering → Linear Regression / Random Forest / XGBoost → FastAPI → Streamlit → Azure.

> ⚠️ **The dataset is SIMULATED.** `Ludhiana_Traffic_1_Minute_14_Days.xlsx` says so in its Read_Me sheet
> ("do not report as measured traffic"). The app shows a banner for this. Say so in your report / viva,
> and re-run the pipeline on real data (e.g. Mappls) when you have it.

```
data/raw/*.xlsx ─► src/preprocess.py ─► data/processed/traffic_clean.csv ─► src/features.py ─► src/train.py
                                                                                   │
                                          models/model.joblib + reports/ (metrics, importance, test predictions)
                                                                                   ▼
                                           api/main.py (FastAPI)  ◄──── app/dashboard.py (Streamlit)
```

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py            # load → clean → verify target → train (≈ 4 min; RF is the slow part)
python tests/test_features.py     # leakage tests

uvicorn api.main:app --reload     # API       → http://localhost:8000/docs
streamlit run app/dashboard.py    # dashboard → http://localhost:8501
API_URL=http://localhost:8000 streamlit run app/dashboard.py     # dashboard via the API
```
A trained model and the cleaned data are already included, so the API and dashboard work without re-training.
(The included model was trained **without XGBoost**; after `pip install -r requirements.txt` the pipeline trains it too.)

## How the project maps to your slides
| Slide | Where |
|---|---|
| Objectives: clean data | `src/preprocess.py` → `reports/cleaning_report.json` |
| EDA, peak hours, weekday/weekend, location trends | Dashboard → *Traffic insights* tab |
| Lag, rolling, time features | `src/features.py` (71 features: lags 1-60 min, rolling 5-60 min, time-of-day, segment) |
| Target: t + 15 min | `HORIZON_STEPS = 15` in `src/config.py` (1-minute data) |
| LR / RF / XGBoost; MAE, RMSE, R² | `src/train.py` → `reports/metrics.json`, dashboard → *Model performance* |
| Insights / predictions | Dashboard → *Forecast* tab, `api/main.py` |

## What the data looks like (and what the code does about it)
- 100,725 rows · 5 segments · 1-minute readings · 2026-11-01 → 2026-11-14 (IST) · no missing values, duplicates or gaps.
  The cleaning code still checks for all of these, but on this file it has nothing to fix.
- The file ships `target_speed_15m`. The pipeline checks it equals the observed speed 15 min later
  (`provided_target_check` in the cleaning report) and builds its own target the same way, so training and live inference match.
- The dataset's `traffic_condition` (Low/Moderate/High) comes from `congestion_index` (cut-offs 0.35 / 0.65), not from speed.
  So the app forecasts **both** speed and congestion index, and derives the condition from the forecast index.
- **Time-based split** (first 80% train, last 20% test) and a **persistence baseline** ("next 15 min = right now"),
  because a model that can't beat that isn't adding anything.

## API
| Endpoint | Purpose |
|---|---|
| `GET /health`, `/locations`, `/model/info` | status, road segments, features |
| `POST /predict` | `{"location":"Mall Road","timestamp":"2026-11-13T17:30:00"}` — replay from stored data |
| `POST /predict/readings` | `{"location": "...", "readings": [61+ consecutive 1-min readings]}` — each reading has `timestamp, traffic_speed_kmph, traffic_volume_1min, road_occupancy_pct, congestion_index` |

## Use a different dataset
Put it in `data/raw/`, then `python run_pipeline.py --raw data/raw/yourfile.xlsx`. Edit column names, `FREQ`,
`HORIZON_STEPS`, `LAGS` and `ROLL_WINDOWS` in `src/config.py` (e.g. 5-minute data: `FREQ="5min"`, `HORIZON_STEPS=3`).

## Docker
```bash
docker compose up --build        # API :8000, dashboard :8501
```

## Deploy to Azure Container Apps
Check flags against `az containerapp create --help`; the CLI changes between versions.
```bash
RG=rg-traffic; LOC=centralindia; ACR=<uniqueacrname>
az group create -n $RG -l $LOC
az acr create -g $RG -n $ACR --sku Basic --admin-enabled true
az acr build -r $ACR -t traffic-api:v1 -f Dockerfile.api .
az acr build -r $ACR -t traffic-dashboard:v1 -f Dockerfile.dashboard .

az containerapp env create -n traffic-env -g $RG -l $LOC
PW=$(az acr credential show -n $ACR --query "passwords[0].value" -o tsv)

az containerapp create -n traffic-api -g $RG --environment traffic-env \
  --image $ACR.azurecr.io/traffic-api:v1 --target-port 8000 --ingress external \
  --registry-server $ACR.azurecr.io --registry-username $ACR --registry-password $PW
API_FQDN=$(az containerapp show -n traffic-api -g $RG --query properties.configuration.ingress.fqdn -o tsv)

az containerapp create -n traffic-dashboard -g $RG --environment traffic-env \
  --image $ACR.azurecr.io/traffic-dashboard:v1 --target-port 8501 --ingress external \
  --registry-server $ACR.azurecr.io --registry-username $ACR --registry-password $PW \
  --env-vars API_URL=https://$API_FQDN
```
### Next steps for a stronger cloud project
Raw/processed data in **Blob Storage / ADLS Gen2** + **Data Factory** ingestion · experiment tracking and model registry in
**Azure ML (MLflow)** · managed identity instead of the ACR admin password, secrets in **Key Vault** ·
**GitHub Actions** (test → `az acr build` → update app) · scheduled retraining · SHAP explanations in the dashboard.
