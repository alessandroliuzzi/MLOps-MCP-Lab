import logging
import time
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastmcp import FastMCP
from pydantic import BaseModel, Field

from predictor import get_model, predict_churn

# Basic structured logging for latency and requests
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# Pydantic input schema matching the Telco Customer Churn features
class CustomerFeatures(BaseModel):
    gender: Literal["Male", "Female"]
    SeniorCitizen: int = Field(..., ge=0, le=1)
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(..., ge=0)
    PhoneService: Literal["Yes", "No"]
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: str
    MonthlyCharges: float = Field(..., ge=0)
    TotalCharges: float = Field(..., ge=0)


# Initialize FastMCP server and expose prediction tool
mcp = FastMCP("Telco Churn Prediction MCP")


@mcp.tool()
def predict_customer_churn(
    gender: str,
    SeniorCitizen: int,
    Partner: str,
    Dependents: str,
    tenure: int,
    PhoneService: str,
    MultipleLines: str,
    InternetService: str,
    OnlineSecurity: str,
    OnlineBackup: str,
    DeviceProtection: str,
    TechSupport: str,
    StreamingTV: str,
    StreamingMovies: str,
    Contract: str,
    PaperlessBilling: str,
    PaymentMethod: str,
    MonthlyCharges: float,
    TotalCharges: float,
) -> dict:
    """Predict whether a telecom customer is likely to churn."""
    start_time = time.perf_counter()
    features = locals()
    features.pop("start_time", None)

    result = predict_churn(features)
    latency_ms = (time.perf_counter() - start_time) * 1000
    logger.info(f"MCP predict_customer_churn completed in {latency_ms:.2f} ms")
    return result


# Create FastAPI app and mount FastMCP at /mcp
mcp_app = mcp.http_app(path="/")
app = FastAPI(
    title="Telco Customer Churn API & MCP",
    version="1.0.0",
    lifespan=mcp_app.lifespan,
)
app.mount("/mcp", mcp_app)


@app.get("/health")
def health_check():
    """Health endpoint to verify API and model availability."""
    try:
        get_model()
        return {"status": "ok", "model_loaded": True}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/predict")
def predict(customer: CustomerFeatures):
    """REST endpoint for customer churn prediction."""
    start_time = time.perf_counter()
    try:
        result = predict_churn(customer.model_dump())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    latency_ms = (time.perf_counter() - start_time) * 1000
    logger.info(f"POST /predict completed in {latency_ms:.2f} ms")

    return {
        **result,
        "latency_ms": round(latency_ms, 2),
    }
