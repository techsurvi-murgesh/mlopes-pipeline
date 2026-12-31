"""Request / response schemas for the API.

WHY THIS FILE EXISTS
--------------------
Never trust input from the outside world. Before a request reaches the model we
validate it: are all fields present? Are the numbers in sensible ranges? Is the
contract type one we actually support?

Pydantic does this for us declaratively. If a request is malformed, FastAPI
automatically rejects it with a clear 422 error *before* it can reach the model
and cause a confusing crash. This guards against the classic production failure
where bad input produces a silently wrong prediction.

These schemas also become your API's documentation: FastAPI turns them into an
interactive OpenAPI/Swagger page at /docs for free.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    """One customer's features — the input to a prediction."""

    tenure_months: int = Field(..., ge=0, le=120, description="Months as a customer")
    monthly_charges: float = Field(..., ge=0, le=1000, description="Monthly bill")
    total_charges: float = Field(..., ge=0, description="Lifetime spend so far")
    num_support_tickets: int = Field(..., ge=0, le=100, description="Support contacts")
    age: int = Field(..., ge=18, le=120)
    contract_type: Literal["month_to_month", "one_year", "two_year"]
    payment_method: Literal["card", "bank_transfer", "electronic_check", "mailed_check"]
    has_internet: Literal["yes", "no"]
    is_senior: Literal["yes", "no"]

    # An example shown in the interactive /docs page.
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "tenure_months": 3,
                    "monthly_charges": 95.5,
                    "total_charges": 286.5,
                    "num_support_tickets": 4,
                    "age": 68,
                    "contract_type": "month_to_month",
                    "payment_method": "electronic_check",
                    "has_internet": "yes",
                    "is_senior": "yes",
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    """The model's answer."""

    churn_probability: float = Field(..., description="P(customer churns), 0..1")
    churn_prediction: bool = Field(..., description="True if probability >= 0.5")
    model_version: str = Field(..., description="Which model produced this")
