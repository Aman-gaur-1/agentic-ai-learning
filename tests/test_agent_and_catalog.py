from __future__ import annotations

import agent
import pytest
import shopping_agent
from langchain_core.messages import AIMessage
from raw_react_agent import apply_discount as react_apply_discount
from raw_react_agent import get_product_price as react_get_product_price
from raw_react_agent import parse_action
from shopping_agent import (
    apply_discount,
    calculate_discounted_price,
    get_product_price,
    lookup_product_price,
)


def test_job_search_tool_executes_the_provider_function(monkeypatch) -> None:
    expected = {
        "data": [{"title": "Data Analyst"}],
        "result_count": 1,
        "filters": {"query": "Data Analyst in Pune"},
    }
    received = {}

    def fake_search_jobs(query, country, date_posted, work_from_home, limit):
        received.update(
            query=query,
            country=country,
            date_posted=date_posted,
            work_from_home=work_from_home,
            limit=limit,
        )
        return expected

    monkeypatch.setattr(agent, "search_jobs", fake_search_jobs)
    result = agent.search_jobs_tool.invoke(
        {
            "query": "Data Analyst in Pune",
            "country": "in",
            "date_posted": "week",
            "work_from_home": True,
            "limit": 8,
        }
    )

    assert result == expected
    assert received == {
        "query": "Data Analyst in Pune",
        "country": "in",
        "date_posted": "week",
        "work_from_home": True,
        "limit": 8,
    }


def test_direct_api_fallback_runs_without_groq(monkeypatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    expected = {"data": [], "result_count": 0, "filters": {"query": "Analyst in India"}}
    monkeypatch.setattr(agent, "search_jobs", lambda **kwargs: expected)

    payload, mode = agent.run_agent_search("Analyst", "India", "week", False, 5)

    assert payload == expected
    assert mode == "Direct API"


def test_shopping_tools_return_catalog_values() -> None:
    assert get_product_price.invoke({"product": "laptop"}) == lookup_product_price("Laptop")
    assert apply_discount.invoke(
        {"price": lookup_product_price("Laptop"), "discount_tier": "gold"}
    ) == calculate_discounted_price(1299.99, "gold")


def test_unknown_products_and_discount_tiers_raise() -> None:
    with pytest.raises(ValueError, match="Unknown product"):
        lookup_product_price("unknown item")
    with pytest.raises(ValueError, match="Unknown discount tier"):
        calculate_discounted_price(100, "platinum")
    with pytest.raises(ValueError, match="finite"):
        calculate_discounted_price(float("inf"), "gold")
    with pytest.raises(ValueError, match="Unknown product"):
        react_get_product_price("unknown item")
    with pytest.raises(ValueError, match="Unknown discount tier"):
        react_apply_discount(100, "platinum")


def test_native_tool_loop_executes_every_tool_call(monkeypatch) -> None:
    class FakeModel:
        def __init__(self) -> None:
            self.turn = 0

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            self.turn += 1
            if self.turn == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "get_product_price",
                            "args": {"product": "laptop"},
                            "id": "call-price",
                            "type": "tool_call",
                        },
                        {
                            "name": "apply_discount",
                            "args": {"price": 1299.99, "discount_tier": "gold"},
                            "id": "call-discount",
                            "type": "tool_call",
                        },
                    ],
                )
            return AIMessage(content="The tools were both called.")

    fake_model = FakeModel()
    monkeypatch.setattr(shopping_agent, "init_chat_model", lambda *args, **kwargs: fake_model)

    answer = shopping_agent.run_agent("Get a price and apply a gold discount.")

    assert answer == "The tools were both called."
    assert fake_model.turn == 2


def test_raw_react_action_parser_uses_json_arguments() -> None:
    parsed = parse_action('Action: get_product_price\nAction Input: {"product": "Laptop, premium"}')

    assert parsed == ("get_product_price", {"product": "Laptop, premium"})
