"""What differs between models, in one place.

A model's name decides its API surface, whether the API can force a tool,
how its cache is asked for, its service tier and its prices. Those facts live here and nowhere else:
`backends.Backend` applies them, and the loop, the prompts and the entry points are the same for every
model. To add a model, add a row to `PROFILES`.

The rows exist so a backbone comparison changes the model and nothing else. Each difference below is
there because the provider requires it or because the same behavior needs a different request:

- **Surface.** OpenAI needs the Responses API for reasoning with function tools.
- **Forcing a tool.** Claude Opus 5.5 returns a 400 on a forced `tool_choice`; `Backend.send` tells it
  instead, and the loop's forced step runs that one tool for every model.
- **Cache.** OpenAI caches the whole prefix unasked; Anthropic only what is marked. `Budget` counts
  uncached tokens, so a model caching less would run out of budget sooner for the same work: Anthropic's
  requests mark the fixed prefix and the growing history (`request`).
"""

from dataclasses import dataclass, field, replace

#: Anthropic's cache mark.
CACHE_HINT = {"type": "ephemeral"}


@dataclass(frozen=True)
class ModelProfile:
    #: "responses" or "completions".
    surface: str = "completions"
    #: Whether the API accepts a forced `tool_choice`.
    forces_tools: bool = True
    #: Whether this provider caches only what is marked.
    marks_cache: bool = False
    #: Whether OpenAI's flex tier applies, which halves the rates.
    flex: bool = False
    #: Fields added to every request.
    request: dict = field(default_factory=dict)
    #: USD per million tokens: `input`, `cache_read`, `output`, and `cache_write` where a write is billed
    #: apart. None when unpriced.
    rates: dict = None


OPENAI = ModelProfile(surface="responses", flex=True)
#: `cache_control` at the top of the request marks the end of the conversation on every turn, so the
#: history is cached as it grows; the blocks `Backend` marks hold the fixed prefix. `display` asks for a
#: readable summary for the trajectory, as `Backend` asks OpenAI for one; it changes no thinking.
ANTHROPIC = ModelProfile(marks_cache=True,
                         request={"cache_control": CACHE_HINT,
                                  "thinking": {"type": "adaptive", "display": "summarized"}})
#: A model of a provider with no row here takes that provider's defaults.
PROVIDERS = {"openai": OPENAI, "anthropic": ANTHROPIC}

PROFILES = {
    # USD per million tokens, the providers' list prices; OpenAI's for prompts up to 272k tokens.
    "openai/gpt-6-astra": replace(OPENAI, rates={"input": 10.0, "cache_read": 1.0, "output": 50.0}),
    "openai/gpt-6.1-sol": replace(OPENAI, rates={"input": 2.0, "cache_read": 0.10, "output": 10.0}),
    "openai/gpt-6.1-terra": replace(OPENAI, rates={"input": 1.0, "cache_read": 0.05, "output": 5.0}),
    # Anthropic's list prices; a five-minute cache write is 1.25 times input.
    "anthropic/claude-opus-5-5": replace(ANTHROPIC, forces_tools=False,
                                         rates={"input": 4.0, "cache_read": 0.20, "cache_write": 5.0,
                                                "output": 20.0}),
}
MODELS = list(PROFILES)


def profile_of(model):
    return PROFILES.get(model) or PROVIDERS.get(model.partition("/")[0], ModelProfile())


def service_tier(model, no_flex=False):
    """The tier a run asks for: flex where it applies, unless turned off."""
    return "flex" if profile_of(model).flex and not no_flex else None


def usd_of(model, usage, tier=None):
    """A run's cost from its summed usage, or None when the model is unpriced. `input` counts every
    prompt token, cached or not."""
    rates = profile_of(model).rates
    if rates is None:
        return None
    read = usage.get("cache_read") or 0
    write = (usage.get("cache_write") or 0) if "cache_write" in rates else 0
    usd = ((((usage.get("input") or 0) - read - write) * rates["input"] + read * rates["cache_read"]
            + write * rates.get("cache_write", 0) + (usage.get("output") or 0) * rates["output"]) / 1e6)
    return usd * 0.5 if tier == "flex" else usd
