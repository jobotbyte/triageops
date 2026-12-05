"""Talks to the AI model over HTTP, asynchronously, with a timeout and an API key.

The model is an OpenAI-compatible chat endpoint. We ask it for one JSON object that
matches our contract, and we parse nothing else. Anything odd falls back to Human Review.
"""
import json

import httpx

from app.config import settings

SYSTEM_PROMPT = (
    "You classify food-delivery complaints for a support queue.\n"
    "Reply with ONLY a JSON object, no prose, no code fences, exactly these keys:\n"
    '  "category": one of payments, delivery, restaurant, refund, unknown\n'
    '  "priority": an integer from 1 to 4\n'
    '  "team": one of payments, delivery_ops, restaurant_support, refunds, human_review\n'
    "Rules:\n"
    "  payments = charged twice, wrong charge, payment failure; team payments\n"
    "  delivery = late, missing order, wrong address, rider not responding; team delivery_ops\n"
    "  restaurant = cold food, wrong or missing items, food quality; team restaurant_support\n"
    "  refund = asking for money back, cancellation; team refunds\n"
    "  unclear or nothing fits = category unknown, team human_review, priority 4\n"
)


def _answer_to_dict(content: str) -> dict:
    """Pull the JSON object out of whatever the model replied."""
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("model reply contained no JSON object")
    parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("model reply was not a JSON object")
    return parsed


async def ask_ai(complaint: str) -> dict:
    headers = {"Authorization": f"Bearer {settings.ai_api_key.get_secret_value()}"}
    payload = {
        "model": settings.ai_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": complaint},
        ],
        "temperature": 0,
        "max_tokens": 400,
    }
    async with httpx.AsyncClient(timeout=settings.ai_timeout_seconds) as client:
        response = await client.post(settings.ai_api_url, json=payload, headers=headers)
        response.raise_for_status()
        data = response.json()

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError(f"model reply had no message content: {error}") from error
    return _answer_to_dict(content)
