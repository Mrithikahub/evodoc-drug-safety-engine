from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, validator


class SeverityLevel(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class PatientHistory(BaseModel):
    age: int
    weight_kg: float
    conditions: List[str] = []
    known_allergies: List[str] = []       # exposed as known_allergies in the API
    current_medications: List[str] = []   # co-located with the patient record

    @validator("age")
    def age_must_be_non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("age cannot be negative")
        return v

    @validator("weight_kg")
    def weight_must_be_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("weight_kg must be greater than zero")
        return v

    @validator("current_medications", each_item=False)
    def normalise_current(cls, v: List[str]) -> List[str]:
        normalised = [m.lower().strip() for m in v]
        seen: set = set()
        unique = []
        for drug in normalised:
            if drug not in seen:
                seen.add(drug)
                unique.append(drug)
        return unique


class DrugSafetyRequest(BaseModel):
    proposed_medicines: List[str]
    patient_history: PatientHistory

    @validator("proposed_medicines", each_item=False)
    def proposed_not_empty(cls, v: List[str]) -> List[str]:
        if not v:
            raise ValueError("proposed_medicines must contain at least one drug")
        normalised = [m.lower().strip() for m in v]
        seen: set = set()
        unique = []
        for drug in normalised:
            if drug not in seen:
                seen.add(drug)
                unique.append(drug)
        return unique


class DrugInteraction(BaseModel):
    drug_a: str
    drug_b: str
    severity: SeverityLevel
    mechanism: str
    clinical_recommendation: str
    source: str = "fallback"


class AllergyAlert(BaseModel):
    drug: str
    allergen: str
    alert_type: str  # "exact" | "class" | "cross_class"
    severity: SeverityLevel = SeverityLevel.high


class ContraindicationAlert(BaseModel):
    drug: str
    condition: str
    reason: str
    severity: SeverityLevel


class RiskScoreBreakdown(BaseModel):
    base_score: int
    interaction_score: int
    allergy_score: int
    age_factor: int
    total_score: int


class DrugSafetyResponse(BaseModel):
    overall_risk: SeverityLevel
    risk_score: int
    risk_score_breakdown: RiskScoreBreakdown
    interactions: List[DrugInteraction]
    allergy_alerts: List[AllergyAlert]
    contraindication_alerts: List[ContraindicationAlert]
    recommendations: List[str]
    llm_used: bool
    cached: bool = False

    class Config:
        allow_mutation = True
