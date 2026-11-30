"""The global LLM budget: a public beta can't run up the API bill."""

from __future__ import annotations

import pytest

from central_trading.llm import BudgetedLLM, LLMMessage, LLMNotAvailableError
from central_trading.llm.mock import MockLLM


def test_budget_blocks_after_limit_and_callers_see_not_available():
    from central_trading.config import get_settings

    llm = BudgetedLLM(MockLLM(get_settings()), daily_calls=2)
    msgs = [LLMMessage("user", "hi")]
    llm.complete(msgs, model="m")
    list(llm.stream(msgs, model="m"))
    with pytest.raises(LLMNotAvailableError, match="budget"):
        llm.complete(msgs, model="m")


def test_budget_resets_each_day(monkeypatch):
    from datetime import date

    from central_trading.config import get_settings

    llm = BudgetedLLM(MockLLM(get_settings()), daily_calls=1)
    llm.complete([LLMMessage("user", "hi")], model="m")
    llm._day = date(2000, 1, 1)  # pretend the last call was on an earlier day
    llm.complete([LLMMessage("user", "hi")], model="m")  # allowed again
