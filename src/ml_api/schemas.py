from __future__ import annotations

from typing import Dict
from pydantic import BaseModel, Field


class IrisFeatures(BaseModel):
    """Input schema for a single Iris flower measurement (all > 0 cm)."""

    sepal_length: float = Field(..., gt=0, json_schema_extra={"example": 5.1})
    sepal_width: float = Field(..., gt=0, json_schema_extra={"example": 3.5})
    petal_length: float = Field(..., gt=0, json_schema_extra={"example": 1.4})
    petal_width: float = Field(..., gt=0, json_schema_extra={"example": 0.2})


class PredictionResponse(BaseModel):
    """Output schema returned by POST /predict."""

    predicted_species: str
    confidence: float
    class_probabilities: Dict[str, float]