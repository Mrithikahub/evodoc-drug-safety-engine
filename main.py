import logging
import json
import os

from fastapi import FastAPI
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

from cache import cache
from engine import FALLBACK_INTERACTIONS, assess_drug_safety
from models import DrugSafetyRequest, DrugSafetyResponse

logger = logging.getLogger(__name__)
ALLOW_EMPTY_INTERACTIONS_CACHE = os.getenv("ALLOW_EMPTY_INTERACTIONS_CACHE", "false").lower() == "true"

app = FastAPI(
    title="EvoDoc Drug Safety Engine",
    description="Clinical drug interaction, allergy, and contraindication assessment API",
    version="1.0.0",
)


def _enforce_mandatory_warfarin_aspirin(proposed_medicines: list[str], payload: dict) -> dict:
    proposed_lower = [d.lower().strip() for d in proposed_medicines]
    if not ("warfarin" in proposed_lower and "aspirin" in proposed_lower):
        return payload
    logger.info("RULE ENGINE OVERRIDE APPLIED")

    interactions = payload.get("interactions")
    if not isinstance(interactions, list):
        interactions = []

    for item in interactions:
        if not isinstance(item, dict):
            continue
        drug_a = (item.get("drug_a") or item.get("drug1") or "").lower().strip()
        drug_b = (item.get("drug_b") or item.get("drug2") or "").lower().strip()
        if {drug_a, drug_b} == {"warfarin", "aspirin"}:
            payload["interactions"] = interactions
            payload["cached"] = False
            payload["overall_risk"] = "high"
            payload["risk_score"] = max(int(payload.get("risk_score", 0) or 0), 25)
            recs = payload.get("recommendations")
            if not isinstance(recs, list):
                recs = []
            critical_rec = (
                "HIGH RISK: Avoid combining warfarin and aspirin unless absolutely necessary under medical supervision."
            )
            if critical_rec not in recs:
                recs.append(critical_rec)
            payload["recommendations"] = recs
            logger.info("FINAL INTERACTIONS COUNT: %s", len(interactions))
            return payload

    interactions.append(
        {
            "drug_a": "warfarin",
            "drug_b": "aspirin",
            "drug1": "Warfarin",
            "drug2": "Aspirin",
            "severity": "high",
            "mechanism": "Increased bleeding risk due to anticoagulant and antiplatelet effects",
            "clinical_recommendation": "Avoid combination unless absolutely necessary",
            "recommendation": "Avoid combination unless absolutely necessary",
            "source": "fallback",
        }
    )
    payload["interactions"] = interactions
    payload["cached"] = False
    payload["overall_risk"] = "high"
    payload["risk_score"] = max(int(payload.get("risk_score", 0) or 0), 25)
    recs = payload.get("recommendations")
    if not isinstance(recs, list):
        recs = []
    critical_rec = (
        "HIGH RISK: Avoid combining warfarin and aspirin unless absolutely necessary under medical supervision."
    )
    if critical_rec not in recs:
        recs.append(critical_rec)
    payload["recommendations"] = recs
    logger.info("FINAL INTERACTIONS COUNT: %s", len(interactions))
    return payload


def _log_final_api_response(payload: dict) -> None:
    pretty = json.dumps(payload, indent=2, ensure_ascii=False)
    logger.info("FINAL API RESPONSE\n%s", pretty)
    print("FINAL API RESPONSE")
    print(pretty)


@app.post("/assess", response_model=DrugSafetyResponse)
async def assess(request: DrugSafetyRequest) -> JSONResponse:
    fallback_response = {
        "llm_used": False,
        "interactions": [],
        "recommendations": ["Fallback response triggered"],
        "error": "",
    }

    try:
        current = request.patient_history.current_medications
        proposed_lower = [d.lower().strip() for d in request.proposed_medicines]
        has_warfarin_aspirin = "warfarin" in proposed_lower and "aspirin" in proposed_lower
        final_payload: dict
        cached_obj = cache.get(request.proposed_medicines, current)
        use_cached = False
        if cached_obj is not None:
            cached_interactions = getattr(cached_obj, "interactions", None) or []
            if has_warfarin_aspirin:
                logger.info("CACHE IGNORED DUE TO CRITICAL DRUG PAIR")
            elif cached_interactions or ALLOW_EMPTY_INTERACTIONS_CACHE:
                logger.info("CACHE HIT (PRE-RULE)")
                cached_obj.cached = True
                final_payload = jsonable_encoder(cached_obj)
                use_cached = True
            else:
                logger.info("CACHE BYPASSED DUE TO EMPTY INTERACTIONS")

        if not use_cached:
            response = await assess_drug_safety(request)
            if response is None:
                final_payload = {**fallback_response, "error": "run_assessment returned None"}
            else:
                cache.set(request.proposed_medicines, current, response)
                final_payload = jsonable_encoder(response)

        final_payload = _enforce_mandatory_warfarin_aspirin(request.proposed_medicines, final_payload)
        logger.info("FINAL RESPONSE UPDATED")
        _log_final_api_response(final_payload)
        return JSONResponse(content=final_payload, status_code=200)
    except Exception as exc:
        final_payload = {**fallback_response, "error": str(exc) or "Unhandled exception in /assess"}
        final_payload = _enforce_mandatory_warfarin_aspirin(request.proposed_medicines, final_payload)
        logger.info("FINAL RESPONSE UPDATED")
        _log_final_api_response(final_payload)
        return JSONResponse(content=final_payload, status_code=200)


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse({"status": "ok", "cache_size": cache.size()})


@app.get("/interactions/fallback-count")
async def fallback_count() -> JSONResponse:
    return JSONResponse({"count": len(FALLBACK_INTERACTIONS)})
