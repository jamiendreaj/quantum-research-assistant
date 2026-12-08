"""The one place that talks to Claude: key loading, response cache, spend cap.

Every response is cached on disk by a hash of the exact request, so tests and CI
replay recorded answers and never spend money. The cap is checked before each
live call and is enforced from the recorded spend, not from an estimate.
"""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "results" / "llm-cache"
SPEND = ROOT / "results" / "spend.json"

MODEL = "claude-haiku-5-5"
# USD per million tokens, Claude Haiku 5.5, prompts under 100K tokens.
PRICE = {"input": 0.10, "output": 0.50}
CAP_USD = float(os.environ.get("QRA_SPEND_CAP", "2.00"))


class SpendCapReached(RuntimeError):
    pass


def _key(request):
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


def spent():
    return json.loads(SPEND.read_text())["usd"] if SPEND.exists() else 0.0


def _record(usage):
    cost = (usage["input_tokens"] * PRICE["input"] + usage["output_tokens"] * PRICE["output"]) / 1e6
    total = round(spent() + cost, 6)
    SPEND.parent.mkdir(parents=True, exist_ok=True)
    SPEND.write_text(json.dumps({"usd": total, "model": MODEL}, indent=2) + "\n")
    return cost


def _client():
    import anthropic
    if not os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("ANTHROPIC_ENV_FILE"):
        for line in Path(os.environ["ANTHROPIC_ENV_FILE"]).read_text().splitlines():
            if line.startswith("ANTHROPIC_API_KEY="):
                os.environ["ANTHROPIC_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")
    return anthropic.Anthropic()


def create(request, offline=False):
    """Return the response as a plain dict, from cache when possible."""
    path = CACHE / f"{_key(request)}.json"
    if path.exists():
        return json.loads(path.read_text())
    if offline:
        raise LookupError("no cached response for this request and offline=True")
    if spent() >= CAP_USD:
        raise SpendCapReached(f"spend cap ${CAP_USD:.2f} reached (${spent():.4f} recorded)")
    response = _client().messages.create(**request).model_dump(mode="json")
    _record(response["usage"])
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(response, indent=1))
    return response
