# Heart Disease Prediction API

A simple FastAPI app that serves predictions from a scikit-learn classifier
(Random Forest) trained on the [Kaggle Heart Disease Dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)
(focus: Docker + deployment, not accuracy).

## Project structure

```
app/
  __init__.py
  main.py          # FastAPI app: /health, /info, /predict
  schemas.py       # Pydantic request/response models
model/
  heart_model.joblib
  metadata.json    # training info surfaced by GET /info
data/
  heart.csv        # dataset used for training (1025 rows, 13 features + target)
train.py           # downloads/loads heart.csv, trains, saves model with joblib
requirements.txt
Dockerfile
docker-compose.yml
render.yaml        # optional Render Blueprint
```

## Model

- **Classifier:** `SimpleImputer(median) -> RandomForestClassifier(n_estimators=300, random_state=42)`
- **Target:** `target` — 1 = heart disease present, 0 = absent
- **Features:** `age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal`
- **Saved with:** joblib to `model/heart_model.joblib`
- **Holdout accuracy:** 1.00 on a 20% stratified split (see `model/metadata.json`).
  This is inflated because the 1025-row Kaggle file contains many duplicate
  rows that leak across a random split — accuracy is not the focus of this assignment.

Retrain at any time:

```bash
pip install -r requirements.txt
python train.py
```

> Kaggle requires authentication for direct downloads. `train.py` reuses the
> local `data/heart.csv` if present (a copy of the Kaggle `heart.csv`), and
> otherwise downloads a GitHub mirror of the same file. To use the official
> download instead, place the Kaggle `heart.csv` at `data/heart.csv` and rerun.

## Run locally (without Docker)

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Swagger UI: http://localhost:8000/docs

## Run with Docker

```bash
docker-compose build
docker-compose up
```

Swagger UI: http://localhost:8000/docs

## API endpoints

| Method | Path      | Description                                        |
|--------|-----------|----------------------------------------------------|
| GET    | `/health` | `{"status": "ok", "model_loaded": true}`           |
| GET    | `/info`   | Model type, version, feature list, training info   |
| POST   | `/predict`| Returns `heart_disease` (true/false) for one patient |

### Example request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "age": 52, "sex": 1, "cp": 0, "trestbps": 125, "chol": 212,
    "fbs": 0, "restecg": 1, "thalach": 168, "exang": 0,
    "oldpeak": 1.0, "slope": 2, "ca": 2, "thal": 3
  }'
```

Example response:

```json
{"heart_disease": false, "prediction": 0, "probability": 0.03}
```

## Deploy on Render

The `Dockerfile` honours Render's injected `$PORT` environment variable
(`uvicorn ... --port ${PORT:-8000}`), so the same image works locally
(port 8000) and on Render.

1. Push this repository to GitHub (root must contain `Dockerfile`,
   `docker-compose.yml`, `requirements.txt`, `app/`, `model/`).
2. In the [Render dashboard](https://dashboard.render.com): **New -> Web Service**.
3. Connect the GitHub repo and set:
   - **Environment / Language:** Docker
   - **Docker Build Context Directory:** `.` (root)
   - **Dockerfile Path:** `./Dockerfile`
   - **Health Check Path:** `/health` (optional)
4. Create the service and wait for the build to go live.
   (`render.yaml` is also included if you prefer **New -> Blueprint**.)
5. Test the live deployment:

```bash
curl https://<your-service>.onrender.com/health
curl https://<your-service>.onrender.com/info
curl -X POST "https://<your-service>.onrender.com/predict" \
  -H "Content-Type: application/json" \
  -d '{"age":58,"sex":0,"cp":0,"trestbps":100,"chol":248,"fbs":0,"restecg":0,"thalach":122,"exang":1,"oldpeak":1.0,"slope":1,"ca":0,"thal":2}'
```

Live URL and Swagger UI:

- Live API: https://<your-service>.onrender.com
- Swagger UI: https://<your-service>.onrender.com/docs

> Note: on Render's free plan the service may spin down when idle; the first
> request after idle can take ~30-60s to wake it.

## Submission checklist

- [x] GitHub repo contains `app/`, `model/`, `Dockerfile`, `docker-compose.yml`, `requirements.txt`, `README.md`
- [ ] Live Render deployment URL: _add yours here after deploying_
