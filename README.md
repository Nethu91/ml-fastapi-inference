# Iris Classifier API (FastAPI)

## Problem
Predict iris species (setosa, versicolor, virginica) from 4 numeric features:
- sepal_length, sepal_width, petal_length, petal_width

## Model
- Algorithm: RandomForestClassifier
- Dataset: sklearn iris
- Split: 80/20 (stratified)
- Metric: Accuracy printed during training (see `train` cell)

## API
- `GET /` — Health check  
- `POST /predict` — Predict species, returns `prediction` and `confidence`  
- `GET /model-info` — Model metadata

### Example Requests
**1)**
```bash
curl -X POST "$HOST/predict" -H "Content-Type: application/json" \
 -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
