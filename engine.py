import json
import logging
import os
import re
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


def _ensure_critical_interactions(proposed_medicines: List[str], interactions: List[DrugInteraction]) -> List[DrugInteraction]:
    proposed_lower = _normalise(proposed_medicines)
    has_warfarin_aspirin = "warfarin" in proposed_lower and "aspirin" in proposed_lower
    if not has_warfarin_aspirin:
        return interactions

    for ix in interactions:
        pair = {ix.drug_a.lower().strip(), ix.drug_b.lower().strip()}
        if pair == {"warfarin", "aspirin"}:
            # Avoid duplicates; preserve existing interaction content.
            return interactions

    interactions.append(
        DrugInteraction(
            drug_a="warfarin",
            drug_b="aspirin",
            severity=SeverityLevel.high,
            mechanism="Increased bleeding risk due to anticoagulant and antiplatelet effects",
            clinical_recommendation="Avoid combination unless absolutely necessary under medical supervision",
            source="fallback",
        )
    )
    return interactions


def _merge_interactions(
    rule_based: List[DrugInteraction], llm_based: List[DrugInteraction]
) -> List[DrugInteraction]:
    # Rule-based interactions are authoritative and should not be overwritten.
    merged: List[DrugInteraction] = list(rule_based)
    seen_pairs = {
        tuple(sorted([ix.drug_a.lower().strip(), ix.drug_b.lower().strip()]))
        for ix in merged
    }

    for ix in llm_based:
        pair = tuple(sorted([ix.drug_a.lower().strip(), ix.drug_b.lower().strip()]))
        if pair in seen_pairs:
            continue
        merged.append(ix)
        seen_pairs.add(pair)

    return merged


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
    # Use /api/generate with separate system/prompt fields so Ollama applies the
    # model's native template (meditron uses ChatML: {{ .System }} / {{ .Prompt }}).
    # /api/chat does NOT invoke the template for this model, causing it to echo input.
    # num_ctx is 2048 for meditron — keep system prompt compact and response short.
    strict_system_prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        "Output ONLY valid JSON. No markdown, no backticks, no explanations.\n"
        "Schema:\n"
        "{\n"
        '  "interactions": [\n'
        "    {\n"
        '      "drug1": "string",\n'
        '      "drug2": "string",\n'
        '      "severity": "high | moderate | low",\n'
        '      "mechanism": "string",\n'
        '      "recommendation": "string"\n'
        "    }\n"
        "  ],\n"
        '  "recommendations": ["string"]\n'
        "}\n"
        "Clinical rule override: Warfarin + Aspirin must always be HIGH severity."
    )
    body = {
        "model": LLM_MODEL,
        "system": strict_system_prompt,
        "prompt": f"Patient data:\n{user_payload}",
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 200, "num_ctx": 1024},
    }
    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            response = await client.post(f"{OLLAMA_URL}/api/generate", json=body)
            response.raise_for_status()
            raw = response.json().get("response", "")
            # Keep this visible during local debugging to diagnose malformed model output quickly.
            print("Raw LLM output:", raw)
            logger.info("Raw LLM output: %s", raw)
            if not raw or not raw.strip():
                logger.warning("LLM returned empty response")
                return None
            return raw
    except Exception as exc:
        logger.warning("LLM call failed (%s): %r", type(exc).__name__, exc)
        return None


def _parse_llm_response(text: str) -> Optional[dict]:
    def _try_parse_json(raw_text: str) -> Optional[dict]:
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
        return None

    try:
        stripped = text.strip()
        logger.info("LLM RAW OUTPUT: %s", text)
        candidates: List[str] = []

        direct = _try_parse_json(stripped)
        if direct is not None:
            candidates.append(stripped)

        # Unwrap markdown code fences if present
        if "```json" in stripped:
            start = stripped.index("```json") + 7
            end = stripped.index("```", start)
            fenced = stripped[start:end].strip()
            candidates.append(fenced)
        elif "```" in stripped:
            start = stripped.index("```") + 3
            end = stripped.index("```", start)
            fenced = stripped[start:end].strip()
            candidates.append(fenced)

        # Some models wrap JSON in prose — find the first { ... } block
        brace_start = stripped.find("{")
        brace_end = stripped.rfind("}")
        if brace_start != -1 and brace_end != -1:
            candidates.append(stripped[brace_start : brace_end + 1].strip())

        # Regex fallback: collect possible JSON object blocks and try each.
        for match in re.finditer(r"\{[\s\S]*?\}", stripped):
            block = match.group(0).strip()
            if block:
                candidates.append(block)

        data: Optional[dict] = None
        for candidate in candidates:
            parsed = _try_parse_json(candidate)
            if parsed is not None:
                data = parsed
                break

        if data is None:
            logger.warning("LLM response parse failed: no valid JSON object found")
            logger.warning("LLM RAW OUTPUT: %s", text)
            return None

        # Only "interactions" is required; "recommendations" is optional
        if "interactions" not in data:
            logger.warning("LLM response missing required field: interactions")
            logger.warning("PARSED OUTPUT: %s", data)
            return None

        # Normalise severity values; drop items with invalid severity rather than rejecting the whole response
        valid_severities = {"low", "medium", "moderate", "high"}
        clean_interactions = []
        for item in data.get("interactions", []):
            severity = item.get("severity")
            if severity == "moderate":
                item["severity"] = "medium"
                severity = "medium"

            drug_a = (item.get("drug_a") or item.get("drug1") or "").lower().strip()
            drug_b = (item.get("drug_b") or item.get("drug2") or "").lower().strip()
            if {drug_a, drug_b} == {"warfarin", "aspirin"}:
                item["severity"] = "high"
                severity = "high"

            if severity in valid_severities:
                clean_interactions.append(item)
            else:
                logger.warning("Dropping LLM interaction with invalid severity: %r", item.get("severity"))
        data["interactions"] = clean_interactions
        if not data["interactions"]:
            logger.warning("WARNING: Empty interactions from LLM")

        # Ensure recommendations is always a list
        if "recommendations" not in data or not isinstance(data["recommendations"], list):
            data["recommendations"] = []

        logger.info("PARSED OUTPUT: %s", data)
        return data

    except Exception as exc:
        logger.warning("LLM response parse failed, falling back to rules: %s", exc)
        logger.warning("LLM RAW OUTPUT: %s", text)
        return None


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

    # Build rule-based baseline first; LLM findings are merged in without overwriting rules.
    rule_based_interactions = _check_fallback_interactions(all_drugs)
    llm_interactions: List[DrugInteraction] = []
    llm_used = False
    extra_recs: Optional[List[str]] = None

    raw_llm = await _call_llm(request)
    if raw_llm:
        llm_used = True
        parsed = _parse_llm_response(raw_llm)
        if parsed:
            for item in parsed.get("interactions", []):
                try:
                    drug_a = item.get("drug_a") or item.get("drug1")
                    drug_b = item.get("drug_b") or item.get("drug2")
                    recommendation = item.get("clinical_recommendation") or item.get("recommendation", "")
                    if not drug_a or not drug_b:
                        raise KeyError("Missing required drug fields")
                    llm_interactions.append(
                        DrugInteraction(
                            drug_a=drug_a,
                            drug_b=drug_b,
                            severity=SeverityLevel(item["severity"]),
                            mechanism=item.get("mechanism", ""),
                            clinical_recommendation=recommendation,
                            source="llm",
                        )
                    )
                except (KeyError, ValueError) as exc:
                    logger.warning("Skipping malformed LLM interaction entry: %s", exc)
            extra_recs = parsed.get("recommendations")

    interactions = _merge_interactions(rule_based_interactions, llm_interactions)
    interactions = _ensure_critical_interactions(request.proposed_medicines, interactions)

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


async def run_assessment(request: DrugSafetyRequest) -> dict:
    fallback = {
        "llm_used": False,
        "interactions": [],
        "recommendations": ["No assessment generated"],
        "error": "run_assessment fallback triggered",
    }
    try:
        result = await assess_drug_safety(request)
        if result is None:
            return fallback

        payload = result.dict() if hasattr(result, "dict") else result
        if not payload:
            return fallback

        return payload
    except Exception:
        return fallback
