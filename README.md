# 🌸 Iris ML Prediction API

An end-to-end Machine Learning REST API that trains a Scikit-Learn `RandomForestClassifier` on the Iris dataset, serializes the trained model bundle with `joblib`, and serves real-time predictions with confidence scores using **FastAPI** and **Pydantic v2**.

---

## ✨ Key Highlights

- **Decoupled Training & Serving:** Training logic (`train.py`) exports a portable model bundle (`model`, `feature_names`, `target_names`) to `artifacts/iris_model.joblib`, keeping model binaries out of Git history.
- **Fast Startup Inference:** Loads the serialized model into RAM once at application startup rather than on every request.
- **Strict Input Validation:** Uses Pydantic `Field(..., gt=0)` constraints to reject invalid or non-positive flower measurements (`422 Unprocessable Entity`) before reaching the model.
- **Confidence & Class Probabilities:** Returns the predicted species, top confidence score, and probability breakdown across all three classes (`setosa`, `versicolor`, `virginica`).
- **Automated API Testing:** Verified with `pytest` and FastAPI's `TestClient` (`GET /`, `POST /predict`, and `422` validation edge cases).

---

## 📁 Project Structure

```text
ml-model-api/
├── artifacts/                  # Generated .joblib model bundle (gitignored)
├── src/
│   └── ml_api/
│       ├── __init__.py         # Package marker
│       ├── train.py            # Trains RandomForest, logs CV metrics, exports bundle
│       ├── schemas.py          # Pydantic request & response schemas
│       └── main.py             # FastAPI app & inference endpoints
├── tests/
│   ├── __init__.py
│   └── test_api.py             # Automated pytest + TestClient suite
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🛠️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Kaiser-svg-bot/ml-model-api.git
   cd ml-model-api
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
   *(On Windows: `venv\Scripts\activate`)*

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Usage

### 1. Train and Save the Model
Run the training script before starting the server so `artifacts/iris_model.joblib` is generated:

```bash
python3 -m src.ml_api.train
```

### 2. Start the FastAPI Server
```bash
uvicorn src.ml_api.main:app --reload
```

Open the interactive Swagger UI in your browser at:
`http://127.0.0.1:8000/docs`

---

## 🔌 API Endpoints

### `GET /` — Health Check
Confirms the server and trained model are loaded in memory.

**Sample Response (`200 OK`):**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "classes": ["setosa", "versicolor", "virginica"]
}
```

### `POST /predict` — Predict Iris Species
Accepts 4 flower measurements (in cm, all `> 0`) and returns the predicted class with probabilities.

**Request Body:**
```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

**Sample Response (`200 OK`):**
```json
{
  "predicted_species": "setosa",
  "confidence": 1.0,
  "class_probabilities": {
    "setosa": 1.0,
    "versicolor": 0.0,
    "virginica": 0.0
  }
}
```

Sending a zero or negative measurement (e.g., `"sepal_length": -5.1`) returns `422 Unprocessable Entity`.

---

## 🧪 Running Tests

Run the automated test suite from the project root (after running `python3 -m src.ml_api.train` at least once):

```bash
python3 -m pytest -v
```

Test cases in `tests/test_api.py`:
- `test_health_check` — verifies `GET /` returns `200 OK` and `model_loaded: true`
- `test_predict_setosa` — verifies `POST /predict` returns `setosa` with `confidence >= 0.9`
- `test_predict_rejects_negative_measurement` — verifies negative input triggers HTTP `422`

---

## 👤 Author

**Gaurav Chaudhary**  
B.Tech DSAI, IIT Bhilai
