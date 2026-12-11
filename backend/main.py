
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field


# --------------------------------------------------
# 1. LOAD THE TRAINED MODEL
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found at: {MODEL_PATH}. "
        "Run the notebook and save the trained model first."
    )

model = joblib.load(MODEL_PATH)


# --------------------------------------------------
# 2. CREATE FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict whether a telecom customer is likely to churn.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5500",
        "http://127.0.0.1:5500",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# 3. DEFINE INPUT DATA
# --------------------------------------------------

class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0, le=100)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


# --------------------------------------------------
# 4. ROOT AND FRONTEND ENDPOINTS
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running",
        "docs": "/docs"
    }


@app.get("/app", include_in_schema=False)
def frontend():
    return FileResponse(BASE_DIR / "frontend" / "index.html", media_type="text/html")


# --------------------------------------------------
# 5. HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# --------------------------------------------------
# 6. PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/predict")
def predict_churn(customer: CustomerData):

    try:
        # Convert incoming customer data to a DataFrame.
        input_data = pd.DataFrame(
            [customer.model_dump()]
        )

        # Predict the customer class.
        prediction = model.predict(input_data)[0]

        # Get class probabilities.
        probabilities = model.predict_proba(input_data)[0]

        # The training notebook encodes churn as 1 and retention as 0.
        # Accept older models trained on the original string labels as well.
        classes = list(model.classes_)
        churn_class = 1 if 1 in classes else "Yes"
        yes_index = classes.index(churn_class)
        is_churn = prediction == churn_class

        churn_probability = float(
            probabilities[yes_index]
        )

        # Return prediction.
        return {
            "prediction": "Yes" if is_churn else "No",
            "churn_probability": round(
                churn_probability * 100, 2
            ),
            "result": (
                "Customer is likely to churn"
                if is_churn
                else "Customer is likely to stay"
            )
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
