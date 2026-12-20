from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = Path(__file__).resolve().parent / "data" / "catalog.csv"
load_dotenv(REPOSITORY_ROOT / ".env")

MAX_ITERATIONS = 10
MODEL = "meta/llama-3.1-70b-instruct"

catalog_df = pd.read_csv(CATALOG_PATH)
product_df = catalog_df.loc[
    catalog_df["record_type"] == "product", ["product", "price", "category"]
].reset_index(drop=True)
discount_df = catalog_df.loc[
    catalog_df["record_type"] == "discount", ["tier", "percentage"]
].reset_index(drop=True)


def lookup_product_price(product: str) -> float:
    """Return the catalog price or raise for an unknown product."""
    if not isinstance(product, str) or not product.strip():
        raise ValueError("Product name must be a non-empty string.")
    matches = product_df[product_df["product"].str.casefold() == product.strip().casefold()]
    if matches.empty:
        raise ValueError(f"Unknown product: {product.strip()}")
    return float(matches.iloc[0]["price"])


def calculate_discounted_price(price: float, discount_tier: str) -> float:
    """Apply a known discount tier; reject invalid prices and tiers."""
    if not isinstance(discount_tier, str) or not discount_tier.strip():
        raise ValueError("Discount tier must be a non-empty string.")
    try:
        numeric_price = float(price)
    except (TypeError, ValueError) as exc:
        raise ValueError("Price must be numeric.") from exc
    if not math.isfinite(numeric_price) or numeric_price < 0:
        raise ValueError("Price must be a finite, non-negative number.")

    matches = discount_df[discount_df["tier"].str.casefold() == discount_tier.strip().casefold()]
    if matches.empty:
        raise ValueError(f"Unknown discount tier: {discount_tier.strip()}")
    percentage = float(matches.iloc[0]["percentage"])
    return round(numeric_price * (1 - percentage / 100), 2)


@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the module's shopping catalog."""
    print(f"----> Executing get_product_price(product={product})")
    return lookup_product_price(product)


@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a listed discount tier to a price and return the final price."""
    print(f"----> Executing apply_discount(price={price}, discount_tier={discount_tier})")
    return calculate_discounted_price(price, discount_tier)


@traceable(name="agentic_ai_learning_shopping_agent")
def run_agent(question: str) -> str | None:
    tools = [get_product_price, apply_discount]
    tool_by_name = {item.name: item for item in tools}
    llm = init_chat_model(
        f"nvidia:{MODEL}",
        temperature=0,
        timeout=120,
        model_kwargs={"max_retries": 2},
    )
    llm_with_tools = llm.bind_tools(tools)
    messages = [
        SystemMessage(
            content=(
                "You are a helpful shopping assistant. Never guess a price: call "
                "get_product_price first. Only pass its exact result to apply_discount. "
                "Never calculate the discount yourself. Ask which tier to use when the "
                "user has not specified one. Use actual tool calls, not prose that looks "
                "like a tool call."
            )
        ),
        HumanMessage(content=question),
    ]
    verified_prices: set[float] = set()

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} ---")
        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls
        if not tool_calls:
            return str(ai_message.content)

        messages.append(ai_message)
        for tool_call in tool_calls:
            tool_name = tool_call.get("name")
            tool_args = tool_call.get("args", {})
            tool_call_id = tool_call.get("id")
            print(f"[Tool selected] {tool_name}: {tool_args}")
            tool_to_use = tool_by_name.get(tool_name)
            try:
                if tool_to_use is None:
                    raise ValueError(f"Unknown tool: {tool_name}")
                if tool_name == "apply_discount":
                    try:
                        requested_price = float(tool_args.get("price"))
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            "Call get_product_price first and pass its exact returned price."
                        ) from exc
                    if requested_price not in verified_prices:
                        raise ValueError(
                            "Call get_product_price first and pass its exact returned price."
                        )
                observation = tool_to_use.invoke(tool_args)
                if tool_name == "get_product_price":
                    verified_prices.add(float(observation))
            except Exception as exc:
                observation = f"Tool error: {exc}"
            print(f"[Tool result] {observation}")
            messages.append(ToolMessage(content=str(observation), tool_call_id=tool_call_id))

    print("Error: maximum iterations reached without a final answer.")
    return None


if __name__ == "__main__":
    print("LangChain native tool-calling example")
    print(run_agent("What is the price of a laptop after applying a gold discount?"))
