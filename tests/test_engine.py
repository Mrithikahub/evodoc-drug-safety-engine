"""
Tests for the EvoDoc Drug Safety Engine.

Run with:  pytest tests/test_engine.py -v
"""
import sys
from pathlib import Path
from typing import List
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from cache import InMemoryCache
from engine import (
    FALLBACK_INTERACTIONS,
    _calculate_risk_score,
    _check_allergies,
    _check_contraindications,
    _check_fallback_interactions,
    _determine_overall_risk,
    _parse_llm_response,
    assess_drug_safety,
)
from models import (
    AllergyAlert,
    DrugInteraction,
    DrugSafetyRequest,
    PatientHistory,
    SeverityLevel,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _patient(**kwargs) -> PatientHistory:
    defaults = {"age": 40, "weight_kg": 70.0, "conditions": [], "known_allergies": [], "current_medications": []}
    defaults.update(kwargs)
    return PatientHistory(**defaults)


def _request(proposed: List[str], patient: PatientHistory = None) -> DrugSafetyRequest:
    return DrugSafetyRequest(
        proposed_medicines=proposed,
        patient_history=patient or _patient(),
    )


def _make_interaction(drug_a: str, drug_b: str, severity: SeverityLevel = SeverityLevel.high) -> DrugInteraction:
    return DrugInteraction(
        drug_a=drug_a,
        drug_b=drug_b,
        severity=severity,
        mechanism="test",
        clinical_recommendation="test",
    )


# ===========================================================================
# Allergy detection
# ===========================================================================

class TestAllergyDetection:
    def test_exact_match(self):
        alerts = _check_allergies(["amoxicillin"], ["amoxicillin"])
        assert len(alerts) == 1
        assert alerts[0].alert_type == "exact"
        assert alerts[0].drug == "amoxicillin"

    def test_class_match_penicillin_flags_amoxicillin(self):
        """Core requirement: 'penicillin' allergy must flag amoxicillin."""
        alerts = _check_allergies(["amoxicillin"], ["penicillin"])
        assert len(alerts) == 1
        assert alerts[0].drug == "amoxicillin"
        assert alerts[0].allergen == "penicillin"
        assert alerts[0].alert_type == "class"
        assert alerts[0].severity == SeverityLevel.high

    def test_class_match_penicillin_flags_ampicillin(self):
        alerts = _check_allergies(["ampicillin"], ["penicillin"])
        assert any(a.drug == "ampicillin" for a in alerts)

    def test_same_class_match_both_penicillins(self):
        alerts = _check_allergies(["ampicillin"], ["amoxicillin"])
        assert len(alerts) == 1
        assert alerts[0].alert_type == "class"

    def test_cross_class_penicillin_allergen_flags_cephalosporin(self):
        """Penicillin allergy (class name) → cross-class alert for cephalosporins."""
        alerts = _check_allergies(["cephalexin"], ["penicillin"])
        assert len(alerts) == 1
        assert alerts[0].drug == "cephalexin"
        assert alerts[0].alert_type == "cross_class"
        assert alerts[0].severity == SeverityLevel.medium

    def test_cross_class_specific_penicillin_allergen_flags_cephalosporin(self):
        alerts = _check_allergies(["ceftriaxone"], ["amoxicillin"])
        assert len(alerts) == 1
        assert alerts[0].alert_type == "cross_class"

    def test_no_alert_for_unrelated_drug(self):
        assert _check_allergies(["metformin"], ["penicillin"]) == []

    def test_no_alert_for_empty_allergies(self):
        assert _check_allergies(["amoxicillin"], []) == []

    def test_no_alert_for_empty_proposed(self):
        assert _check_allergies([], ["penicillin"]) == []

    def test_case_insensitive(self):
        alerts = _check_allergies(["AMOXICILLIN"], ["Penicillin"])
        assert len(alerts) == 1

    def test_ssri_class_match(self):
        alerts = _check_allergies(["sertraline"], ["ssri"])
        assert len(alerts) == 1
        assert alerts[0].alert_type == "class"

    def test_nsaid_class_match(self):
        alerts = _check_allergies(["ibuprofen"], ["nsaid"])
        assert len(alerts) == 1
        assert alerts[0].alert_type == "class"


# ===========================================================================
# Fallback interactions
# ===========================================================================

class TestFallbackInteractions:
    def test_warfarin_aspirin_detected(self):
        results = _check_fallback_interactions(["warfarin", "aspirin"])
        assert len(results) >= 1
        all_pairs = {(r.drug_a, r.drug_b) for r in results} | {(r.drug_b, r.drug_a) for r in results}
        assert ("warfarin", "aspirin") in all_pairs

    def test_warfarin_aspirin_is_high_severity(self):
        results = _check_fallback_interactions(["warfarin", "aspirin"])
        match = next(
            (r for r in results if "warfarin" in (r.drug_a, r.drug_b) and "aspirin" in (r.drug_a, r.drug_b)),
            None,
        )
        assert match is not None
        assert match.severity == SeverityLevel.high

    def test_order_independence_warfarin_aspirin(self):
        forward = _check_fallback_interactions(["warfarin", "aspirin"])
        reverse = _check_fallback_interactions(["aspirin", "warfarin"])
        assert len(forward) == len(reverse)

    def test_no_false_positive_for_single_drug(self):
        assert _check_fallback_interactions(["warfarin"]) == []

    def test_minimum_15_entries_in_json(self):
        assert len(FALLBACK_INTERACTIONS) >= 15

    def test_exactly_20_entries_in_json(self):
        assert len(FALLBACK_INTERACTIONS) == 20

    def test_class_expansion_ssri_tramadol(self):
        results = _check_fallback_interactions(["sertraline", "tramadol"])
        assert len(results) >= 1

    def test_class_expansion_benzodiazepine_codeine(self):
        results = _check_fallback_interactions(["codeine", "diazepam"])
        assert len(results) >= 1

    def test_no_self_interaction(self):
        assert _check_fallback_interactions(["warfarin", "warfarin"]) == []

    def test_source_is_fallback(self):
        results = _check_fallback_interactions(["warfarin", "aspirin"])
        assert all(r.source == "fallback" for r in results)


# ===========================================================================
# Contraindications
# ===========================================================================

class TestContraindications:
    def test_nsaid_kidney_disease(self):
        alerts = _check_contraindications(["ibuprofen"], ["kidney disease"])
        assert len(alerts) >= 1
        assert any(a.drug == "ibuprofen" for a in alerts)
        assert all(a.severity == SeverityLevel.high for a in alerts)

    def test_metformin_kidney_disease(self):
        alerts = _check_contraindications(["metformin"], ["chronic kidney disease"])
        assert any(a.drug == "metformin" for a in alerts)

    def test_beta_blocker_asthma(self):
        alerts = _check_contraindications(["metoprolol"], ["asthma"])
        assert len(alerts) >= 1
        assert any(a.drug == "metoprolol" for a in alerts)

    def test_propranolol_asthma(self):
        alerts = _check_contraindications(["propranolol"], ["asthma"])
        assert any(a.drug == "propranolol" for a in alerts)

    def test_warfarin_pregnancy(self):
        alerts = _check_contraindications(["warfarin"], ["pregnancy"])
        assert any(a.drug == "warfarin" for a in alerts)

    def test_no_contraindication_for_safe_drug(self):
        assert _check_contraindications(["amoxicillin"], ["kidney disease"]) == []

    def test_no_contraindication_empty_conditions(self):
        assert _check_contraindications(["ibuprofen"], []) == []

    def test_partial_condition_match(self):
        alerts = _check_contraindications(["ibuprofen"], ["renal failure"])
        assert len(alerts) >= 1


# ===========================================================================
# Risk scoring
# ===========================================================================

class TestRiskScoring:
    def _allergy_alert(self) -> AllergyAlert:
        return AllergyAlert(drug="amoxicillin", allergen="penicillin", alert_type="class")

    def test_high_severity_interaction_adds_25(self):
        ix = [_make_interaction("warfarin", "aspirin", SeverityLevel.high)]
        score, breakdown = _calculate_risk_score(ix, [], [], age=40)
        assert breakdown.interaction_score == 25
        assert score == 25

    def test_medium_severity_interaction_adds_10(self):
        ix = [_make_interaction("a", "b", SeverityLevel.medium)]
        score, breakdown = _calculate_risk_score(ix, [], [], age=40)
        assert breakdown.interaction_score == 10

    def test_allergy_adds_30_per_alert(self):
        alerts = [self._allergy_alert()]
        score, breakdown = _calculate_risk_score([], alerts, [], age=40)
        assert breakdown.allergy_score == 30
        assert score == 30

    def test_two_allergy_alerts_add_60(self):
        alerts = [
            AllergyAlert(drug="amoxicillin", allergen="penicillin", alert_type="class"),
            AllergyAlert(drug="cephalexin", allergen="penicillin", alert_type="cross_class"),
        ]
        _, breakdown = _calculate_risk_score([], alerts, [], age=40)
        assert breakdown.allergy_score == 60

    def test_elderly_age_adds_5(self):
        _, breakdown = _calculate_risk_score([], [], [], age=70)
        assert breakdown.age_factor == 5

    def test_non_elderly_no_age_factor(self):
        _, breakdown = _calculate_risk_score([], [], [], age=65)
        assert breakdown.age_factor == 0

    def test_score_capped_at_100(self):
        ix = [_make_interaction(f"drug{i}", f"drug{i+10}", SeverityLevel.high) for i in range(6)]
        score, _ = _calculate_risk_score(ix, [], [], age=80)
        assert score == 100

    def test_combined_score(self):
        ix = [_make_interaction("warfarin", "aspirin", SeverityLevel.high)]  # 25
        alerts = [self._allergy_alert()]  # 30
        score, breakdown = _calculate_risk_score(ix, alerts, [], age=70)  # +5
        assert breakdown.total_score == min(100, 25 + 30 + 5)
        assert score == 60


# ===========================================================================
# Overall risk determination
# ===========================================================================

class TestOverallRisk:
    def test_allergy_always_high(self):
        alerts = [AllergyAlert(drug="amoxicillin", allergen="penicillin", alert_type="class")]
        assert _determine_overall_risk([], alerts, []) == SeverityLevel.high

    def test_high_interaction_gives_high(self):
        ix = [_make_interaction("a", "b", SeverityLevel.high)]
        assert _determine_overall_risk(ix, [], []) == SeverityLevel.high

    def test_medium_only_gives_medium(self):
        ix = [_make_interaction("a", "b", SeverityLevel.medium)]
        assert _determine_overall_risk(ix, [], []) == SeverityLevel.medium

    def test_no_findings_gives_low(self):
        assert _determine_overall_risk([], [], []) == SeverityLevel.low


# ===========================================================================
# InMemoryCache
# ===========================================================================

class TestCache:
    def _fresh_cache(self, ttl: int = 3600) -> InMemoryCache:
        return InMemoryCache(ttl=ttl)

    def _dummy_response(self):
        from models import DrugSafetyResponse, RiskScoreBreakdown
        breakdown = RiskScoreBreakdown(base_score=0, interaction_score=0, allergy_score=0, age_factor=0, total_score=0)
        return DrugSafetyResponse(
            overall_risk=SeverityLevel.low,
            risk_score=0,
            risk_score_breakdown=breakdown,
            interactions=[],
            allergy_alerts=[],
            contraindication_alerts=[],
            recommendations=["ok"],
            llm_used=False,
        )

    def test_set_and_get_returns_same_object(self):
        c = self._fresh_cache()
        resp = self._dummy_response()
        c.set(["aspirin"], [], resp)
        assert c.get(["aspirin"], []) is resp

    def test_miss_returns_none(self):
        assert self._fresh_cache().get(["aspirin"], []) is None

    def test_order_independence_proposed(self):
        c = self._fresh_cache()
        resp = self._dummy_response()
        c.set(["warfarin", "aspirin"], [], resp)
        assert c.get(["aspirin", "warfarin"], []) is resp

    def test_order_independence_current(self):
        c = self._fresh_cache()
        resp = self._dummy_response()
        c.set(["aspirin"], ["metformin", "lisinopril"], resp)
        assert c.get(["aspirin"], ["lisinopril", "metformin"]) is resp

    def test_ttl_expiry(self):
        c = self._fresh_cache(ttl=1)
        resp = self._dummy_response()
        c.set(["aspirin"], [], resp)
        key = c._make_key(["aspirin"], [])
        c._timestamps[key] -= 2  # simulate expiry
        assert c.get(["aspirin"], []) is None

    def test_size_excludes_expired(self):
        c = self._fresh_cache(ttl=1)
        resp = self._dummy_response()
        c.set(["aspirin"], [], resp)
        key = c._make_key(["aspirin"], [])
        c._timestamps[key] -= 2
        assert c.size() == 0


# ===========================================================================
# Input validation
# ===========================================================================

class TestInputValidation:
    def test_negative_age_raises(self):
        import pydantic
        with pytest.raises(pydantic.ValidationError) as exc_info:
            PatientHistory(age=-1, weight_kg=70.0)
        assert "age" in str(exc_info.value).lower()

    def test_zero_weight_raises(self):
        import pydantic
        with pytest.raises(pydantic.ValidationError):
            PatientHistory(age=30, weight_kg=0.0)

    def test_negative_weight_raises(self):
        import pydantic
        with pytest.raises(pydantic.ValidationError):
            PatientHistory(age=30, weight_kg=-5.0)

    def test_empty_proposed_raises(self):
        import pydantic
        with pytest.raises(pydantic.ValidationError):
            DrugSafetyRequest(
                proposed_medicines=[],
                patient_history=PatientHistory(age=40, weight_kg=70.0),
            )

    def test_duplicate_proposed_medicines_deduplicated(self):
        req = DrugSafetyRequest(
            proposed_medicines=["aspirin", "Aspirin", "ASPIRIN"],
            patient_history=PatientHistory(age=40, weight_kg=70.0),
        )
        assert req.proposed_medicines == ["aspirin"]

    def test_medicines_normalised_to_lowercase(self):
        req = DrugSafetyRequest(
            proposed_medicines=["WARFARIN"],
            patient_history=PatientHistory(age=40, weight_kg=70.0),
        )
        assert req.proposed_medicines == ["warfarin"]

    def test_duplicate_current_medications_deduplicated(self):
        req = DrugSafetyRequest(
            proposed_medicines=["aspirin"],
            patient_history=PatientHistory(age=40, weight_kg=70.0, current_medications=["metformin", "Metformin"]),
        )
        assert req.patient_history.current_medications == ["metformin"]


# ===========================================================================
# Integration: LLM mocked to None — fallback must fire, result never empty
# ===========================================================================

class TestIntegrationFallback:
    @pytest.mark.asyncio
    async def test_fallback_fires_when_llm_returns_none(self):
        req = _request(
            proposed=["warfarin", "aspirin"],
            patient=_patient(age=40, weight_kg=70.0),
        )
        with patch("engine._call_llm", new=AsyncMock(return_value=None)):
            result = await assess_drug_safety(req)

        assert result.llm_used is False
        assert len(result.interactions) >= 1
        assert len(result.recommendations) >= 1

    @pytest.mark.asyncio
    async def test_result_never_empty_even_with_safe_drugs_and_llm_down(self):
        req = _request(proposed=["amoxicillin"], patient=_patient())
        with patch("engine._call_llm", new=AsyncMock(return_value=None)):
            result = await assess_drug_safety(req)
        assert len(result.recommendations) >= 1

    @pytest.mark.asyncio
    async def test_allergy_and_contraindication_always_run_regardless_of_llm(self):
        patient = _patient(
            age=40,
            weight_kg=70.0,
            known_allergies=["penicillin"],
            conditions=["asthma"],
        )
        req = _request(proposed=["amoxicillin", "metoprolol"], patient=patient)

        llm_payload = '{"interactions": [], "recommendations": ["LLM says all clear"]}'
        with patch("engine._call_llm", new=AsyncMock(return_value=llm_payload)):
            result = await assess_drug_safety(req)

        assert len(result.allergy_alerts) >= 1, "Penicillin allergy must flag amoxicillin"
        assert len(result.contraindication_alerts) >= 1, "Metoprolol must be flagged for asthma"
        assert result.overall_risk == SeverityLevel.high
        assert result.llm_used is True

    @pytest.mark.asyncio
    async def test_fallback_source_label(self):
        req = _request(proposed=["warfarin", "aspirin"])
        with patch("engine._call_llm", new=AsyncMock(return_value=None)):
            result = await assess_drug_safety(req)
        assert all(ix.source == "fallback" for ix in result.interactions)

    @pytest.mark.asyncio
    async def test_risk_score_between_0_and_100(self):
        req = _request(
            proposed=["warfarin", "aspirin", "ibuprofen", "fluconazole"],
            patient=_patient(age=75, weight_kg=60.0, known_allergies=["penicillin"]),
        )
        with patch("engine._call_llm", new=AsyncMock(return_value=None)):
            result = await assess_drug_safety(req)
        assert 0 <= result.risk_score <= 100


# ===========================================================================
# LLM parser robustness
# ===========================================================================

class TestLlmParser:
    def test_parses_markdown_fenced_json(self):
        raw = """```json
{"interactions":[{"drug_a":"warfarin","drug_b":"aspirin","severity":"high","mechanism":"x","clinical_recommendation":"y"}],"recommendations":["z"]}
```"""
        parsed = _parse_llm_response(raw)
        assert parsed is not None
        assert len(parsed["interactions"]) == 1

    def test_parses_prose_wrapped_json(self):
        raw = (
            "Here is your result:\n"
            '{"interactions":[{"drug_a":"warfarin","drug_b":"aspirin","severity":"high","mechanism":"x","clinical_recommendation":"y"}],'
            '"recommendations":["monitor INR"]}\n'
            "Done."
        )
        parsed = _parse_llm_response(raw)
        assert parsed is not None
        assert parsed["interactions"][0]["severity"] == "high"
