import pytest

from app.guardrails.input_guardrails import InputGuardrails


@pytest.mark.parametrize("lead_id", ["LEAD-001", "LEAD-3FA9C1", "LEAD-ABCDEF"])
def test_generated_and_numeric_lead_ids_are_accepted(lead_id):
    assert InputGuardrails.validate_entity_id("lead", lead_id) == lead_id
