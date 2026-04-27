"""
ai_service.py — Pydantic AI-powered finance assistant.

Provider selection is driven by AI_PROVIDER env var:
  - "ollama"      → OpenAIModel pointed at the local Ollama OpenAI-compat endpoint
  - "lmstudio"    → OpenAIModel pointed at the LM Studio endpoint
  - "openrouter"  → OpenAIModel pointed at https://openrouter.ai/api/v1

All 28 finance tools from tools.py are registered as @agent.tool_plain decorators.
The public API is chat_with_ai() — a drop-in replacement for the old chat_with_granite().

Tested against pydantic-ai==0.0.41.
"""

from __future__ import annotations
from dotenv import load_dotenv
load_dotenv()

import os
from typing import Any

from openai import AsyncOpenAI
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIModel
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    UserPromptPart,
    TextPart,
    SystemPromptPart,
)

import tools as finance_tools

# ---------------------------------------------------------------------------
# Provider configuration
# ---------------------------------------------------------------------------

AI_PROVIDER = os.environ.get("AI_PROVIDER", "ollama").lower()

# Ollama
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "granite4:latest")

# LM Studio (OpenAI-compatible)
LMSTUDIO_HOST = os.environ.get("LMSTUDIO_HOST", "http://localhost:1234")
LMSTUDIO_MODEL = os.environ.get("LMSTUDIO_MODEL", "qwen/qwen3-vl-8b")
LMSTUDIO_API_KEY = os.environ.get("LMSTUDIO_API_KEY", "lm-studio")

# OpenRouter
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "google/gemini-2.0-flash-lite-001")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def _build_model() -> OpenAIModel:
    """Construct the Pydantic AI model for the selected provider."""
    if AI_PROVIDER == "ollama":
        print(f"Using Ollama provider at {OLLAMA_HOST} with model {OLLAMA_MODEL}")
        return OpenAIModel(
            OLLAMA_MODEL,
            base_url=f"{OLLAMA_HOST}/v1",
            api_key="ollama",  # Ollama ignores the key but the field is required
        )

    elif AI_PROVIDER == "lmstudio":
        print(f"Using LM Studio provider at {LMSTUDIO_HOST} with model {LMSTUDIO_MODEL}")
        return OpenAIModel(
            LMSTUDIO_MODEL,
            base_url=f"{LMSTUDIO_HOST}/v1",
            api_key=LMSTUDIO_API_KEY,
        )

    elif AI_PROVIDER == "openrouter":
        if not OPENROUTER_API_KEY:
            raise ValueError(
                "OPENROUTER_API_KEY environment variable is required when AI_PROVIDER=openrouter"
            )
        print(f"Using OpenRouter with model {OPENROUTER_MODEL}")
        openrouter_client = AsyncOpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=OPENROUTER_API_KEY,
        )
        return OpenAIModel(OPENROUTER_MODEL, openai_client=openrouter_client)

    else:
        raise ValueError(
            f"Unknown AI_PROVIDER: '{AI_PROVIDER}'. "
            "Supported values: 'ollama', 'lmstudio', 'openrouter'."
        )


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a helpful personal finance AI assistant. "
    "You have access to tools that can query the user's uploaded bank statements and transactions. "
    "If a user asks a question about their spending, use the provided tools to fetch the data before answering. "
    "The currency is Naira (₦). "
    "Pay strict attention to the date requested by the user. "
    "If they ask for '2025 and 2026', pass date_prefixes as ['2025', '2026']. "
    "Do not assume or hallucinate a specific month (like '-07') unless the user explicitly asks for it. "
    "IMPORTANT: When searching for 'sender' or 'receiver', note that the transaction descriptions usually "
    "contain phrases like 'FROM [Name]' or 'TO [Name]'. Do not search for the literal word 'sender'; "
    "instead, search for specific names or use 'FROM' / 'TO' keywords in your query to find relevant entries."
)

# ---------------------------------------------------------------------------
# Agent definition
# ---------------------------------------------------------------------------

finance_agent = Agent(
    _build_model(),
    system_prompt=SYSTEM_PROMPT,
)

# ---------------------------------------------------------------------------
# Tool registrations — all 28 tools as @agent.tool_plain
# (tool_plain = no RunContext needed; the functions are pure Python calls)
# ---------------------------------------------------------------------------

@finance_agent.tool_plain
def get_spending_by_category(date_prefixes: list[str] | None = None) -> str:
    """Returns a breakdown of spending (negative transactions) grouped by category.
    Optionally pass date_prefixes (list of YYYY or YYYY-MM) to filter by specific times."""
    return finance_tools.get_spending_by_category(date_prefixes=date_prefixes)


@finance_agent.tool_plain
def get_largest_expenses(limit: int = 5, date_prefixes: list[str] | None = None) -> str:
    """Returns the largest negative transactions (expenses).
    limit: how many to return. Optionally filter by date_prefixes."""
    return finance_tools.get_largest_expenses(limit=limit, date_prefixes=date_prefixes)


@finance_agent.tool_plain
def semantic_search_transactions(query: str, date_prefixes: list[str] | None = None) -> str:
    """Looks up specific transactions matching a query.
    Returns results broken down by month with monthly totals.
    query: e.g. 'Amazon', 'restaurants', 'salary'.
    date_prefixes: optional list of YYYY or YYYY-MM strings."""
    return finance_tools.semantic_search_transactions(query=query, date_prefixes=date_prefixes)


@finance_agent.tool_plain
def get_total_credit_debit(date_prefixes: list[str] | None = None) -> str:
    """Calculates the exact total amount of money in (credit) and money out (debit).
    Optionally filter by date_prefixes."""
    return finance_tools.get_total_credit_debit(date_prefixes=date_prefixes)


@finance_agent.tool_plain
def get_spending_by_description(query: str, date_prefixes: list[str] | None = None) -> str:
    """Calculates the exact total amount sent to or received from a specific person, business, or entity.
    query: name of the entity (e.g. 'John', 'Amazon')."""
    return finance_tools.get_spending_by_description(query=query, date_prefixes=date_prefixes)


@finance_agent.tool_plain
def get_recipients(date_prefixes: list[str] | None = None) -> str:
    """Returns a list of all names/entities the user has sent money to (debits/expenses).
    Optionally filter by date_prefixes."""
    return finance_tools.get_recipients(date_prefixes=date_prefixes)


@finance_agent.tool_plain
def get_monthly_summary(date_prefixes: list[str] | None = None) -> str:
    """Returns month-by-month breakdown of income, expenses, and net cash flow.
    Use this to show trends over multiple months or provide an overview of financial health by month."""
    return finance_tools.get_monthly_summary(date_prefixes=date_prefixes)


@finance_agent.tool_plain
def compare_periods(period1_prefixes: list[str], period2_prefixes: list[str]) -> str:
    """Compare spending between two time periods (e.g., Jan vs Feb or Q1 vs Q2).
    Shows the difference in amount and percentage, with breakdown by category."""
    return finance_tools.compare_periods(
        period1_prefixes=period1_prefixes,
        period2_prefixes=period2_prefixes,
    )


@finance_agent.tool_plain
def get_income_by_source(date_prefixes: list[str] | None = None) -> str:
    """Groups income transactions by source/description.
    Use this to show where money is coming from (salary, transfers, refunds, etc.)."""
    return finance_tools.get_income_by_source(date_prefixes=date_prefixes)


@finance_agent.tool_plain
def detect_anomalies(date_prefixes: list[str] | None = None) -> str:
    """Finds unusual transactions based on statistical outliers (amount/frequency).
    Flags transactions more than 2 standard deviations from the mean and detects potential duplicates."""
    return finance_tools.detect_anomalies(date_prefixes=date_prefixes)


@finance_agent.tool_plain
def get_transaction_frequency(query: str, date_prefixes: list[str] | None = None) -> str:
    """Shows how often money is spent at a specific merchant or for a query.
    Calculates the average days between transactions."""
    return finance_tools.get_transaction_frequency(query=query, date_prefixes=date_prefixes)


@finance_agent.tool_plain
def get_category_trend(category: str, months: int = 6) -> str:
    """Track spending in one specific category over time.
    Shows month-by-month spending with trend indicator (increasing/decreasing/stable)."""
    return finance_tools.get_category_trend(category=category, months=months)


@finance_agent.tool_plain
def get_transactions_by_date_range(start_date: str, end_date: str, query: str = "") -> str:
    """Filter transactions by exact date range (YYYY-MM-DD) with an optional semantic query.
    Use when the user specifies exact start and end dates."""
    return finance_tools.get_transactions_by_date_range(
        start_date=start_date, end_date=end_date, query=query
    )


@finance_agent.tool_plain
def get_spending_velocity(date_prefixes: list[str] | None = None, period: str = "daily") -> str:
    """Calculate daily or weekly average spending rate.
    period: 'daily' or 'weekly'."""
    return finance_tools.get_spending_velocity(date_prefixes=date_prefixes, period=period)


@finance_agent.tool_plain
def get_running_balance(date_prefixes: list[str] | None = None) -> str:
    """Simulate account balance over time based on transaction amounts.
    Shows running total and identifies highest/lowest balance points."""
    return finance_tools.get_running_balance(date_prefixes=date_prefixes)


@finance_agent.tool_plain
def get_day_of_week_analysis(date_prefixes: list[str] | None = None) -> str:
    """Analyze spending patterns by day of week.
    Compares weekday (Mon-Fri) vs weekend (Sat-Sun) spending with detailed breakdown."""
    return finance_tools.get_day_of_week_analysis(date_prefixes=date_prefixes)


@finance_agent.tool_plain
def get_time_of_month_analysis(date_prefixes: list[str] | None = None) -> str:
    """Analyze spending patterns by time of month.
    Compares early month (1-10), mid-month (11-20), and end-of-month (21-31) spending."""
    return finance_tools.get_time_of_month_analysis(date_prefixes=date_prefixes)


@finance_agent.tool_plain
def get_largest_expense_categories(limit: int = 5, date_prefixes: list[str] | None = None) -> str:
    """Returns the largest expense categories with trend alerts.
    Shows top categories by total spending with month-over-month comparison."""
    return finance_tools.get_largest_expense_categories(limit=limit, date_prefixes=date_prefixes)


@finance_agent.tool_plain
def find_similar_transactions(query: str, date_prefixes: list[str] | None = None) -> str:
    """Find transactions similar to a query using semantic search.
    Groups related purchases and shows patterns."""
    return finance_tools.find_similar_transactions(query=query, date_prefixes=date_prefixes)


@finance_agent.tool_plain
def get_merchant_spending(merchant: str, date_prefixes: list[str] | None = None) -> str:
    """Get total spending at a specific merchant over time.
    Shows transaction history and monthly totals."""
    return finance_tools.get_merchant_spending(merchant=merchant, date_prefixes=date_prefixes)


@finance_agent.tool_plain
def get_top_merchants(limit: int = 10, date_prefixes: list[str] | None = None) -> str:
    """Returns the most frequented or highest-spend merchants.
    Ranks by total spending and transaction count."""
    return finance_tools.get_top_merchants(limit=limit, date_prefixes=date_prefixes)


@finance_agent.tool_plain
def get_merchant_comparison(
    merchant1: str, merchant2: str, date_prefixes: list[str] | None = None
) -> str:
    """Compare spending between two merchants.
    Shows transaction counts, totals, and average transaction size."""
    return finance_tools.get_merchant_comparison(
        merchant1=merchant1, merchant2=merchant2, date_prefixes=date_prefixes
    )


@finance_agent.tool_plain
def detect_recurring_transactions(
    min_occurrences: int = 3, date_prefixes: list[str] | None = None
) -> str:
    """Identify subscriptions and recurring payments.
    Finds transactions with similar amounts on regular intervals."""
    return finance_tools.detect_recurring_transactions(
        min_occurrences=min_occurrences, date_prefixes=date_prefixes
    )


@finance_agent.tool_plain
def get_subscription_summary(date_prefixes: list[str] | None = None) -> str:
    """List all recurring charges with monthly total.
    Focuses on monthly subscriptions and annual projections."""
    return finance_tools.get_subscription_summary(date_prefixes=date_prefixes)


@finance_agent.tool_plain
def get_upcoming_payments(days: int = 30, date_prefixes: list[str] | None = None) -> str:
    """Predict upcoming recurring payments in the next N days.
    Based on detected recurring transaction patterns."""
    return finance_tools.get_upcoming_payments(days=days, date_prefixes=date_prefixes)


# ---------------------------------------------------------------------------
# Message history conversion helpers
# ---------------------------------------------------------------------------

def _dicts_to_model_messages(raw_messages: list[dict]) -> list[ModelMessage]:
    """
    Convert the plain-dict message history (used by FastAPI) into Pydantic AI
    ModelMessage objects so the agent can resume from existing conversation context.

    Supported roles: 'user', 'assistant'.
    Tool-result messages from the old hand-rolled loop are skipped — Pydantic AI
    manages tool calls internally and they are not part of the serialised history.
    """
    model_messages: list[ModelMessage] = []

    for msg in raw_messages:
        role = msg.get("role", "")
        content = msg.get("content", "") or ""

        # Skip empty content, tool results, and internal tool-call records
        if not content.strip():
            continue
        if role in ("tool", "system"):
            continue
        if "tool_calls" in msg:
            continue

        if role == "user":
            model_messages.append(
                ModelRequest(parts=[UserPromptPart(content=content)])
            )
        elif role == "assistant":
            model_messages.append(
                ModelResponse(parts=[TextPart(content=content)])
            )

    return model_messages


def _model_messages_to_dicts(messages: list[ModelMessage]) -> list[dict]:
    """
    Serialise Pydantic AI ModelMessage objects back to plain dicts so they can
    be returned in the FastAPI ChatResponse and stored on the frontend.
    """
    result: list[dict] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, UserPromptPart):
                    result.append({"role": "user", "content": part.content})
                elif isinstance(part, SystemPromptPart):
                    result.append({"role": "system", "content": part.content})
        elif isinstance(msg, ModelResponse):
            text_parts = [p.content for p in msg.parts if isinstance(p, TextPart)]
            if text_parts:
                result.append({"role": "assistant", "content": " ".join(text_parts)})
    return result


# ---------------------------------------------------------------------------
# Public API — drop-in replacement for the old chat_with_granite()
# ---------------------------------------------------------------------------

async def chat_with_ai(
    messages: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """
    Run the finance agent for one conversational turn.

    Args:
        messages: Existing conversation as a list of {"role": ..., "content": ...} dicts.
                  The last message is expected to be the new user message.

    Returns:
        (reply_text, updated_history_as_dicts)
    """
    if not messages:
        return "Please ask me something about your finances.", []

    # Separate the last user message from history
    last_msg = messages[-1]
    user_prompt = last_msg.get("content", "")
    prior_history_dicts = messages[:-1]

    # Convert prior conversation to Pydantic AI format
    message_history = _dicts_to_model_messages(prior_history_dicts)

    try:
        result = await finance_agent.run(
            user_prompt,
            message_history=message_history,
        )

        reply_text = result.data  # v0.0.41 uses .data not .output

        # Build an updated history to send back
        updated_history = _model_messages_to_dicts(result.all_messages())

        print(f"Final AI Response: {reply_text}", flush=True)
        return reply_text, updated_history

    except Exception as e:
        error_msg = f"Error communicating with AI service: {str(e)}"
        print(error_msg, flush=True)
        return error_msg, messages


# Backward-compatibility alias (main.py calls chat_with_granite)
chat_with_granite = chat_with_ai
