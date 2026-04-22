import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv

from models import (
    AllergyAlert,
    ContraindicationAlert,
    DrugInteraction,
    DrugSafetyRequest,
    DrugSafetyResponse,
    RiskScoreBreakdown,
    SeverityLevel,
)

load_dotenv()

logger = logging.getLogger(__name__)

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "meditron")

_BASE = Path(__file__).parent
_DATA_DIR = _BASE / "data"
_PROMPTS_DIR = _BASE / "prompts"


def _load_data() -> dict:
    path = _DATA_DIR / "fallback_interactions.json"
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


_raw_data = _load_data()
FALLBACK_INTERACTIONS: List[dict] = _raw_data.get("interactions", [])
ALLERGY_CLASSES: Dict[str, List[str]] = _raw_data.get("allergy_classes", {})
CROSS_CLASS_ALLERGIES: Dict[str, List[str]] = _raw_data.get("cross_class_allergies", {})

SYSTEM_PROMPT: str = (_PROMPTS_DIR / "system_prompt.txt").read_text(encoding="utf-8")

# ---------------------------------------------------------------------------
# Contraindication rule table
# ---------------------------------------------------------------------------
_CONTRAINDICATION_RULES: List[dict] = [
    {
        "conditions": ["kidney disease", "chronic kidney disease", "renal failure", "ckd", "renal impairment", "renal insufficiency"],
        "drugs": ["ibuprofen", "naproxen", "diclofenac", "celecoxib", "indomethacin", "ketorolac", "meloxicam", "piroxicam", "metformin"],
        "reason": "{drug} is contraindicated in kidney disease: NSAIDs reduce renal perfusion; metformin accumulates causing lactic acidosis risk",
        "severity": SeverityLevel.high,
    },
    {
        "conditions": ["asthma", "reactive airway disease", "bronchospasm", "copd"],
        "drugs": ["metoprolol", "atenolol", "propranolol", "bisoprolol", "carvedilol", "nadolol", "labetalol", "nebivolol"],
        "reason": "{drug} (beta-blocker) can precipitate severe bronchospasm in patients with asthma or reactive airway disease",
        "severity": SeverityLevel.high,
    },
    {
        "conditions": ["pregnancy", "pregnant", "first trimester", "second trimester", "third trimester"],
        "drugs": ["warfarin", "methotrexate", "isotretinoin", "thalidomide", "valproate", "valproic acid", "lithium"],
        "reason": "{drug} is contraindicated in pregnancy due to known teratogenic or fetotoxic risk",
        "severity": SeverityLevel.high,
    },
    {
        "conditions": ["liver disease", "hepatic failure", "cirrhosis", "severe hepatic impairment"],
        "drugs": ["methotrexate", "simvastatin", "atorvastatin", "isoniazid", "acetaminophen", "paracetamol"],
        "reason": "{drug} is contraindicated in severe hepatic impairment due to reduced hepatic metabolism and hepatotoxicity risk",
        "severity": SeverityLevel.high,
    },
    {
        "conditions": ["heart failure", "cardiac failure", "congestive heart failure", "chf"],
        "drugs": ["ibuprofen", "naproxen", "diclofenac", "celecoxib", "meloxicam"],
        "reason": "{drug} (NSAID) can worsen heart failure through sodium and water retention and increased afterload",
        "severity": SeverityLevel.high,
    },
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _normalise(drugs: List[str]) -> List[str]:
    return [d.lower().strip() for d in drugs]


def _drug_classes(drug: str) -> List[str]:
    return [cls for cls, members in ALLERGY_CLASSES.items() if drug in members]


def _drug_matches_name_or_class(pattern: str, candidate: str) -> bool:
    if pattern == candidate:
        return True
    return candidate in ALLERGY_CLASSES.get(pattern, [])


# ---------------------------------------------------------------------------
# Public rule-based analysis functions
# ---------------------------------------------------------------------------

def _check_fallback_interactions(all_drugs: List[str]) -> List[DrugInteraction]:
    all_lower = _normalise(all_drugs)
    results: List[DrugInteraction] = []
    seen_pairs: set = set()

    for entry in FALLBACK_INTERACTIONS:
        pattern_a, pattern_b = entry["drugs"][0], entry["drugs"][1]

        matched_a = [d for d in all_lower if _drug_matches_name_or_class(pattern_a, d)]
        matched_b = [d for d in all_lower if _drug_matches_name_or_class(pattern_b, d)]

        for da in matched_a:
            for db in matched_b:
                if da == db:
                    continue
                pair = tuple(sorted([da, db]))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                results.append(
                    DrugInteraction(
                        drug_a=da,
                        drug_b=db,
                        severity=SeverityLevel(entry["severity"]),
                        mechanism=entry["mechanism"],
                        clinical_recommendation=entry["clinical_recommendation"],
                        source="fallback",
                    )
                )

    return results


def _check_allergies(proposed: List[str], allergies: List[str]) -> List[AllergyAlert]:
    proposed_lower = _normalise(proposed)
    allergies_lower = _normalise(allergies)
    alerts: List[AllergyAlert] = []

    for drug in proposed_lower:
        drug_cls = _drug_classes(drug)
        alerted = False

        for allergen in allergies_lower:
            if alerted:
                break

            # 1. Exact name match
            if drug == allergen:
                alerts.append(AllergyAlert(drug=drug, allergen=allergen, alert_type="exact"))
                alerted = True
                continue

            # 2. Allergen is a class name and drug is a member of that class
            if drug in ALLERGY_CLASSES.get(allergen, []):
                alerts.append(AllergyAlert(drug=drug, allergen=allergen, alert_type="class"))
                alerted = True
                continue

            # 3. Drug and allergen share at least one class (same-class match)
            allergen_cls = _drug_classes(allergen)
            if set(drug_cls) & set(allergen_cls):
                alerts.append(AllergyAlert(drug=drug, allergen=allergen, alert_type="class"))
                alerted = True
                continue

            # 4a. Allergen is itself a class name with cross-reactivity entries
            if allergen in CROSS_CLASS_ALLERGIES:
                cross = CROSS_CLASS_ALLERGIES[allergen]
                if any(dc in cross for dc in drug_cls):
                    alerts.append(
                        AllergyAlert(drug=drug, allergen=allergen, alert_type="cross_class", severity=SeverityLevel.medium)
                    )
                    alerted = True
                    continue

            # 4b. Allergen is a specific drug whose class has cross-reactivity
            for acls in allergen_cls:
                cross = CROSS_CLASS_ALLERGIES.get(acls, [])
                if any(dc in cross for dc in drug_cls):
                    alerts.append(
                        AllergyAlert(drug=drug, allergen=allergen, alert_type="cross_class", severity=SeverityLevel.medium)
                    )
                    alerted = True
                    break

    return alerts


def _check_contraindications(proposed: List[str], conditions: List[str]) -> List[ContraindicationAlert]:
    proposed_lower = _normalise(proposed)
    conditions_lower = [c.lower().strip() for c in conditions]
    alerts: List[ContraindicationAlert] = []

    for rule in _CONTRAINDICATION_RULES:
        rule_conditions = [c.lower() for c in rule["conditions"]]

        matched_condition: Optional[str] = None
        for patient_cond in conditions_lower:
            for rule_cond in rule_conditions:
                if rule_cond in patient_cond or patient_cond in rule_cond:
                    matched_condition = patient_cond
                    break
            if matched_condition:
                break

        if not matched_condition:
            continue

        rule_drugs = [d.lower() for d in rule["drugs"]]
        for drug in proposed_lower:
            if drug in rule_drugs:
                alerts.append(
                    ContraindicationAlert(
                        drug=drug,
                        condition=matched_condition,
                        reason=rule["reason"].format(drug=drug),
                        severity=rule["severity"],
                    )
                )

    return alerts


# ---------------------------------------------------------------------------
# LLM integration
# ---------------------------------------------------------------------------

async def _call_llm(request: DrugSafetyRequest) -> Optional[str]:
    patient = request.patient_history
    user_payload = json.dumps(
        {
            "proposed_medicines": request.proposed_medicines,
            "current_medications": patient.current_medications,
            "patient_history": {
                "age": patient.age,
                "weight_kg": patient.weight_kg,
                "conditions": patient.conditions,
                "known_allergies": patient.known_allergies,
            },
        },
        indent=2,
    )
    body = {
        "model": LLM_MODEL,
        "prompt": f"{SYSTEM_PROMPT}\n\nPatient data:\n{user_payload}",
        "stream": False,
    }
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(f"{OLLAMA_URL}/api/generate", json=body)
            response.raise_for_status()
            return response.json().get("response")
    except Exception as exc:
        logger.warning("LLM call failed: %s", exc)
        return None


def _parse_llm_response(text: str) -> Optional[dict]:
    stripped = text.strip()

    if "```json" in stripped:
        try:
            start = stripped.index("```json") + 7
            end = stripped.index("```", start)
            stripped = stripped[start:end].strip()
        except ValueError:
            pass
    elif "```" in stripped:
        try:
            start = stripped.index("```") + 3
            end = stripped.index("```", start)
            stripped = stripped[start:end].strip()
        except ValueError:
            pass

    try:
        data = json.loads(stripped)
    except json.JSONDecodeError as exc:
        logger.warning("LLM JSON parse error: %s", exc)
        return None

    required_fields = {"interactions", "recommendations"}
    if not required_fields.issubset(data.keys()):
        logger.warning("LLM response missing required fields: %s", required_fields - data.keys())
        return None

    valid_severities = {"low", "medium", "high"}
    for item in data.get("interactions", []):
        if item.get("severity") not in valid_severities:
            logger.warning("Invalid severity in LLM interaction: %r", item.get("severity"))
            return None

    return data


# ---------------------------------------------------------------------------
# Risk calculation
# ---------------------------------------------------------------------------

def _determine_overall_risk(
    interactions: List[DrugInteraction],
    allergy_alerts: List[AllergyAlert],
    contraindication_alerts: List[ContraindicationAlert],
) -> SeverityLevel:
    if allergy_alerts:
        return SeverityLevel.high
    if any(i.severity == SeverityLevel.high for i in interactions):
        return SeverityLevel.high
    if any(c.severity == SeverityLevel.high for c in contraindication_alerts):
        return SeverityLevel.high
    if any(i.severity == SeverityLevel.medium for i in interactions):
        return SeverityLevel.medium
    if any(c.severity == SeverityLevel.medium for c in contraindication_alerts):
        return SeverityLevel.medium
    if interactions or contraindication_alerts:
        return SeverityLevel.low
    return SeverityLevel.low


def _calculate_risk_score(
    interactions: List[DrugInteraction],
    allergy_alerts: List[AllergyAlert],
    contraindication_alerts: List[ContraindicationAlert],
    age: int,
) -> Tuple[int, RiskScoreBreakdown]:
    interaction_score = 0
    for ix in interactions:
        if ix.severity == SeverityLevel.high:
            interaction_score += 25
        elif ix.severity == SeverityLevel.medium:
            interaction_score += 10
        else:
            interaction_score += 5

    allergy_score = len(allergy_alerts) * 30
    age_factor = 5 if age > 65 else 0
    base_score = 0

    total = min(100, base_score + interaction_score + allergy_score + age_factor)

    return total, RiskScoreBreakdown(
        base_score=base_score,
        interaction_score=interaction_score,
        allergy_score=allergy_score,
        age_factor=age_factor,
        total_score=total,
    )


def _build_recommendations(
    interactions: List[DrugInteraction],
    allergy_alerts: List[AllergyAlert],
    contraindication_alerts: List[ContraindicationAlert],
    overall_risk: SeverityLevel,
    extra_llm_recs: Optional[List[str]] = None,
) -> List[str]:
    recs: List[str] = []

    for alert in allergy_alerts:
        recs.append(
            f"ALLERGY ALERT: Do not administer {alert.drug} — patient has a known allergy to "
            f"{alert.allergen} ({alert.alert_type} match)."
        )

    for alert in contraindication_alerts:
        recs.append(f"CONTRAINDICATION: {alert.reason}")

    for ix in interactions:
        recs.append(
            f"INTERACTION ({ix.severity.value.upper()}): {ix.drug_a} + {ix.drug_b} — "
            f"{ix.clinical_recommendation}"
        )

    if extra_llm_recs:
        for rec in extra_llm_recs:
            if rec not in recs:
                recs.append(rec)

    if overall_risk == SeverityLevel.high:
        recs.append(
            "HIGH RISK: Consult a clinical pharmacist or physician before administering these medications."
        )
    elif overall_risk == SeverityLevel.medium:
        recs.append(
            "MODERATE RISK: Review all flagged interactions with a healthcare provider before proceeding."
        )
    elif not recs:
        recs.append(
            "No significant drug interactions, allergies, or contraindications detected for this patient profile."
        )

    return recs


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

async def assess_drug_safety(request: DrugSafetyRequest) -> DrugSafetyResponse:
    patient = request.patient_history
    all_drugs = request.proposed_medicines + patient.current_medications

    # Rule-based checks always run regardless of LLM availability
    allergy_alerts = _check_allergies(request.proposed_medicines, patient.known_allergies)
    contraindication_alerts = _check_contraindications(request.proposed_medicines, patient.conditions)

    # Attempt LLM first
    interactions: List[DrugInteraction] = []
    llm_used = False
    extra_recs: Optional[List[str]] = None

    raw_llm = await _call_llm(request)
    if raw_llm:
        parsed = _parse_llm_response(raw_llm)
        if parsed:
            llm_used = True
            for item in parsed.get("interactions", []):
                try:
                    interactions.append(
                        DrugInteraction(
                            drug_a=item["drug_a"],
                            drug_b=item["drug_b"],
                            severity=SeverityLevel(item["severity"]),
                            mechanism=item.get("mechanism", ""),
                            clinical_recommendation=item.get("clinical_recommendation", ""),
                            source="llm",
                        )
                    )
                except (KeyError, ValueError) as exc:
                    logger.warning("Skipping malformed LLM interaction entry: %s", exc)
            extra_recs = parsed.get("recommendations")

    # Fallback to rule-based interaction check if LLM failed
    if not llm_used:
        interactions = _check_fallback_interactions(all_drugs)

    overall_risk = _determine_overall_risk(interactions, allergy_alerts, contraindication_alerts)
    risk_score, breakdown = _calculate_risk_score(
        interactions, allergy_alerts, contraindication_alerts, patient.age
    )
    recommendations = _build_recommendations(
        interactions, allergy_alerts, contraindication_alerts, overall_risk, extra_recs
    )

    return DrugSafetyResponse(
        overall_risk=overall_risk,
        risk_score=risk_score,
        risk_score_breakdown=breakdown,
        interactions=interactions,
        allergy_alerts=allergy_alerts,
        contraindication_alerts=contraindication_alerts,
        recommendations=recommendations,
        llm_used=llm_used,
        cached=False,
    )
