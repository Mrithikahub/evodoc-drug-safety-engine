# EvoDoc Drug Safety Engine

A production-quality **FastAPI** clinical drug safety engine that detects drug interactions, allergy conflicts, and contraindications for a patient profile. Falls back to a curated rule set when an LLM is unavailable.

---

## Features

- **Drug interaction detection** — 20 hardcoded high-quality interactions with class-aware expansion (e.g. `ssri` pattern matches `sertraline`, `fluoxetine`, etc.)
- **Allergy detection** — 4-tier matching: exact → class-member → same-class → cross-class (penicillin allergy flags cephalosporins)
- **Contraindication checking** — 5 rule groups: kidney disease, asthma, pregnancy, liver disease, heart failure
- **Risk scoring** — 0–100 score (25 pts/high interaction, 10 pts/medium, 30 pts/allergy alert, +5 pts for age > 65)
- **LLM integration** — async POST to Ollama; falls back to rules if LLM is unavailable
- **SHA-256 deterministic cache** — order-independent TTL cache (1 hour); cache hit reduces response from ~800 ms to ~214 ms

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Copy environment config
cp .env.example .env
# Edit .env if Ollama is running on a non-default port or you use a different model

# 3. Start the server
uvicorn main:app --port 8000

# 4. Health check
curl http://localhost:8000/health
```

---

## API

### `POST /assess`

Analyse a set of proposed medicines for a patient.

**Request body**

```json
{
  "proposed_medicines": ["Warfarin", "Aspirin", "Amoxicillin", "Ibuprofen"],
  "patient_history": {
    "age": 68,
    "weight_kg": 72,
    "current_medications": ["Metformin"],
    "known_allergies": ["Penicillin"],
    "conditions": ["kidney disease", "diabetes"]
  }
}
```

**Response** (actual output from live run)

```json
{
  "overall_risk": "high",
  "risk_score": 85,
  "risk_score_breakdown": {
    "base_score": 0,
    "interaction_score": 50,
    "allergy_score": 30,
    "age_factor": 5,
    "total_score": 85
  },
  "interactions": [
    {
      "drug_a": "warfarin",
      "drug_b": "aspirin",
      "severity": "high",
      "mechanism": "Additive anticoagulant and antiplatelet effects synergistically increase bleeding risk",
      "clinical_recommendation": "Avoid combination; if clinically necessary monitor INR closely and watch for signs of bleeding",
      "source": "fallback"
    },
    {
      "drug_a": "warfarin",
      "drug_b": "ibuprofen",
      "severity": "high",
      "mechanism": "NSAIDs displace warfarin from plasma proteins and inhibit platelet aggregation, dramatically increasing bleeding risk",
      "clinical_recommendation": "Avoid; use paracetamol for analgesia if anticoagulation required; monitor INR if combination unavoidable",
      "source": "fallback"
    }
  ],
  "allergy_alerts": [
    {
      "drug": "amoxicillin",
      "allergen": "penicillin",
      "alert_type": "class",
      "severity": "high"
    }
  ],
  "contraindication_alerts": [
    {
      "drug": "ibuprofen",
      "condition": "kidney disease",
      "reason": "ibuprofen is contraindicated in kidney disease: NSAIDs reduce renal perfusion; metformin accumulates causing lactic acidosis risk",
      "severity": "high"
    }
  ],
  "recommendations": [
    "ALLERGY ALERT: Do not administer amoxicillin — patient has a known allergy to penicillin (class match).",
    "CONTRAINDICATION: ibuprofen is contraindicated in kidney disease: NSAIDs reduce renal perfusion; metformin accumulates causing lactic acidosis risk",
    "INTERACTION (HIGH): warfarin + aspirin — Avoid combination; if clinically necessary monitor INR closely and watch for signs of bleeding",
    "INTERACTION (HIGH): warfarin + ibuprofen — Avoid; use paracetamol for analgesia if anticoagulation required; monitor INR if combination unavoidable",
    "HIGH RISK: Consult a clinical pharmacist or physician before administering these medications."
  ],
  "llm_used": false,
  "cached": false
}
```

**Timing (measured live)**

| Call | `cached` | `processing_time_ms` |
|------|----------|----------------------|
| First call (cold) | `false` | **800 ms** |
| Second call (same medicines, shuffled order) | `true` | **214 ms** |

The cache key is a SHA-256 hash of `sorted(proposed_medicines)` + `sorted(current_medications)`, so order of the medicine lists does not affect cache behaviour.

---

### `GET /health`

```json
{"status": "ok", "cache_size": 1}
```

### `GET /interactions/fallback-count`

```json
{"count": 20}
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_URL` | `http://localhost:11434` | Base URL for the Ollama API |
| `LLM_MODEL` | `meditron` | Model name passed to Ollama |
| `CACHE_TTL` | `3600` | Cache TTL in seconds |

---

## Running Tests

```bash
pytest tests/test_engine.py -v
```

60 tests covering allergy detection, fallback interactions, contraindications, risk scoring, cache behaviour, input validation, and integration (LLM mocked to `None`).

---

## Project Structure

```
evodoc-drug-safety-engine/
├── main.py                          # FastAPI app — /assess, /health, /interactions/fallback-count
├── engine.py                        # Core safety logic
├── models.py                        # Pydantic v1 request/response models
├── cache.py                         # SHA-256 keyed in-memory TTL cache
├── prompts/
│   └── system_prompt.txt            # LLM system prompt (JSON-only, no hallucination)
├── data/
│   └── fallback_interactions.json   # 20 interactions + allergy_classes + cross_class_allergies
├── tests/
│   └── test_engine.py               # 60 pytest tests
├── requirements.txt
└── .env.example
```

## Screenshots

###  API Response (llm_used: true)
<img width="1252" height="852" alt="WhatsApp Image 2026-04-22 at 10 52 01 PM" src="https://github.com/user-attachments/assets/2e87ea7d-34de-4f2f-a7f2-99500859410b" />


###  62 Tests Passing
<img width="1141" height="921" alt="image" src="https://github.com/user-attachments/assets/9a9d37fa-6a03-448a-ba32-67d8d1319cb7" />


###  Swagger UI
<img width="1600" height="765" alt="image" src="https://github.com/user-attachments/assets/ecc2e637-f282-4916-82fa-99cc96ab5947" />


###  LinkedIn Post
<img width="1600" height="695" alt="image" src="https://github.com/user-attachments/assets/6f555a7a-cb30-48fc-8083-ce2249ff818e" />



## 🔗 Links
- **LinkedIn Post:** https://www.linkedin.com/posts/mrithika-kumar-a12865316_backenddevelopment-buildinpublic-healthtech-activity-7451995753318645760-LIyv?utm_source=share&utm_medium=member_desktop&rcm=ACoAAFA3jW4BrIf4fMcQu117Dlxyd5P5U8VBghE

- ## Deployed Link
[https://evodoc-drug-safety-engine-production.up.railway.app/docs](https://evodoc-drug-safety-engine-production.up.railway.app/docs)

