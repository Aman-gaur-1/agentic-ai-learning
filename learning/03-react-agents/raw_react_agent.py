from __future__ import annotations

import inspect
import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langsmith import traceable

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = Path(__file__).resolve().parent / "data" / "catalog.csv"
load_dotenv(REPOSITORY_ROOT / ".env")

MAX_ITERATIONS = 10
MODEL = "meta/llama-3.1-8b-instruct"

catalog_df = pd.read_csv(CATALOG_PATH)
product_df = catalog_df.loc[
    catalog_df["record_type"] == "product", ["product", "price", "category"]
].reset_index(drop=True)
discount_df = catalog_df.loc[
    catalog_df["record_type"] == "discount", ["tier", "percentage"]
].reset_index(drop=True)


def get_product_price(product: str) -> float:
    """Look up a product price in this ReAct lesson's local CSV catalog."""
    if not isinstance(product, str) or not product.strip():
        raise ValueError("Product name must be a non-empty string.")
    matches = product_df[product_df["product"].str.casefold() == product.strip().casefold()]
    if matches.empty:
        raise ValueError(f"Unknown product: {product.strip()}")
    return float(matches.iloc[0]["price"])


def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a listed discount tier or raise for an unknown tier."""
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


tools = {"get_product_price": get_product_price, "apply_discount": apply_discount}


def get_tool_descriptions(tool_functions: dict[str, Any]) -> str:
    descriptions = []
    for name, function in tool_functions.items():
        signature = inspect.signature(function)
        docstring = inspect.getdoc(function) or ""
        descriptions.append(f"{name}{signature} - {docstring}")
    return "\n".join(descriptions)


REACT_PROMPT = """You answer questions using the tools below.

Rules:
1. Never guess a product price. Call get_product_price first.
2. Only call apply_discount after receiving a real price from get_product_price.
3. Never calculate discounts yourself; use apply_discount.
4. Ask for a discount tier when the user did not specify one.

Tools:
{tool_descriptions}

Use this format. Action Input must be one-line JSON matching the tool arguments:
Question: the input question
Thought: what to do next
Action: one of [{tool_names}]
Action Input: {{"argument": "value"}}
Observation: the result of the tool
... repeat Thought/Action/Action Input/Observation as needed
Thought: I now know the final answer
Final Answer: the answer to the original question

Question: {question}
Thought:"""


def get_llm_with_stop():
    llm = init_chat_model(
        f"nvidia:{MODEL}",
        temperature=0,
        timeout=120,
    )
    return llm.bind(stop=["\nObservation", "Observation:", "\nQuestion:"])


def parse_action(output: str) -> tuple[str, dict[str, Any]] | None:
    """Parse one ReAct action line and its JSON argument object."""
    action_match = re.search(r"^Action:\s*([A-Za-z_][A-Za-z0-9_]*)\s*$", output, re.MULTILINE)
    input_match = re.search(r"^Action Input:\s*(\{.*\})\s*$", output, re.MULTILINE)
    if not action_match or not input_match:
        return None
    try:
        arguments = json.loads(input_match.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(arguments, dict):
        return None
    return action_match.group(1), arguments


@traceable(name="Raw ReAct Agent Loop")
def run_agent(question: str) -> str | None:
    print(f"Question: {question}\n{'=' * 60}")
    prompt = REACT_PROMPT.format(
        tool_descriptions=get_tool_descriptions(tools),
        tool_names=", ".join(tools),
        question=question,
    )
    scratchpad = ""
    llm_with_stop = get_llm_with_stop()

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} ---")
        response = llm_with_stop.invoke([HumanMessage(content=prompt + scratchpad)])
        output = str(response.content)
        print(f"LLM output:\n{output}")

        final_match = re.search(r"Final Answer:\s*(.*)", output, re.DOTALL)
        if final_match:
            return final_match.group(1).strip()

        parsed = parse_action(output)
        if parsed is None:
            print("Could not parse a valid Action and JSON Action Input.")
            return None
        tool_name, arguments = parsed
        function = tools.get(tool_name)
        if function is None:
            observation = f"Error: tool {tool_name!r} is not available."
        else:
            try:
                observation = function(**arguments)
            except Exception as exc:
                observation = f"Tool error: {exc}"
        print(f"[Tool result] {observation}")
        scratchpad += f"{output}\nObservation: {observation}\nThought:"

    print("Error: maximum iterations reached without a final answer.")
    return None


if __name__ == "__main__":
    print("Raw ReAct agent — manual prompt and parser")
    print(run_agent("What is the price of a laptop after applying a gold discount?"))
