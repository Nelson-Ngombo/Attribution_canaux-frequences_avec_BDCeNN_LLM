"""Classement des erreurs d'API : une limite Gemini n'est pas un crédit Anthropic épuisé."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm_assistant import _classify_sdk_error  # noqa: E402

GEMINI_429 = ("ClientError: 429 RESOURCE_EXHAUSTED. {'error': {'message': 'You exceeded your "
              "current quota, please check your plan and billing details.', 'quotaId': '%s'}}")


def test_gemini_per_minute_limit_is_retryable():
    message = GEMINI_429 % "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"
    assert _classify_sdk_error(message) == "RATE_LIMIT"


def test_gemini_daily_quota_stops_campaign():
    message = GEMINI_429 % "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
    assert _classify_sdk_error(message) == "QUOTA_DAILY"


def test_anthropic_credit_is_still_detected():
    message = "BadRequestError: 400 Your credit balance is too low. Go to Plans & Billing."
    assert _classify_sdk_error(message) == "CREDIT_EXHAUSTED"
