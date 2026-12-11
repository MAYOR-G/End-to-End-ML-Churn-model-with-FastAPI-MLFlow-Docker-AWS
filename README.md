# Customer churn prediction

Make sure `models/churn_model.joblib` exists. If needed, run `notebooks/customer_churn_pipeline.ipynb` to train and save the model.

Start FastAPI from the project root.

```sh
python3 -m venv backend/.venv
backend/.venv/bin/python -m pip install -r backend/requirements.txt
backend/.venv/bin/python -m uvicorn backend.main:app --reload --port 8000
```

Open [the churn predictor](http://127.0.0.1:8000/app) and select **Load example**, then **Predict churn**. The page lives in `frontend/index.html` and calls FastAPI on the same server.

VS Code Live Server also works on port 5500. Keep FastAPI running on port 8000 while using that preview.
