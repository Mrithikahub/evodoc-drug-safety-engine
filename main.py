from fastapi import FastAPI
from fastapi.responses import JSONResponse

from cache import cache
from engine import FALLBACK_INTERACTIONS, assess_drug_safety
from models import DrugSafetyRequest, DrugSafetyResponse

app = FastAPI(
    title="EvoDoc Drug Safety Engine",
    description="Clinical drug interaction, allergy, and contraindication assessment API",
    version="1.0.0",
)


@app.post("/assess", response_model=DrugSafetyResponse)
async def assess(request: DrugSafetyRequest) -> DrugSafetyResponse:
    current = request.patient_history.current_medications
    cached = cache.get(request.proposed_medicines, current)
    if cached is not None:
        cached.cached = True
        return cached

    response = await assess_drug_safety(request)
    cache.set(request.proposed_medicines, current, response)
    return response


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse({"status": "ok", "cache_size": cache.size()})


@app.get("/interactions/fallback-count")
async def fallback_count() -> JSONResponse:
    return JSONResponse({"count": len(FALLBACK_INTERACTIONS)})
