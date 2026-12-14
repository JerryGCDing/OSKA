"""Backend adapter: one interface over two API surfaces.

OpenAI needs the Responses API for function tools with reasoning on (`models.py`, "Surface"),
so OpenAI goes through it while Anthropic uses chat completions. The two differ in tool schema
shape, in how the assistant's turn is echoed back, and in how a tool result carries an image.
All of that lives here so the agent loop never sees it.

Both surfaces read an image returned inside a tool result, so the image never has to be
smuggled in as a separate user turn.

Coordinates need no conversion at this boundary. In *tool arguments* the backends use the
schema's units. In *prose* a model need not -- some answer a request for "pixel coordinates" in
post-trained 0-1000 normalized units regardless, which on a ~1000px canvas reads as a plausible
wrong position rather than as a unit error.

So the rule is about the channel, not the model: every coordinate this system consumes must
arrive as a tool argument or schema-constrained structured output, never parsed from reply
text.
"""

import base64
import io
import json
import sys
import time
from dataclasses import dataclass

import litellm
from PIL import Image

from .locks import api_slot
from .models import CACHE_HINT, profile_of

# Images go out as JPEG: image *tokens* depend on pixel dimensions, not file size, so the
# encoding costs nothing in context, and a 1536px lossless data URL would run to megabytes on
# every turn of a many-turn loop. q92 is visually near-lossless at the scales the tools produce.
JPEG_QUALITY = 92

# The longest edge an image is sent at. OpenAI fits every image into 2048 px before it is
# tiled, so pixels beyond that are paid for in bytes and never seen, and a large photograph's
# base64 can approach the 20 MB per-image limit. The frame's
# coordinates are untouched: the model is told the frame's own size and picks in it, and the
# resize here only changes the pixels the wire carries. Nothing smaller than this is touched.
MAX_SEND_EDGE = 2048

# The per-call output budget, in tokens.
DEFAULT_MAX_TOKENS = 8192

#: How many tool calls may fail back-to-back before the caller should give up. A rejected call
#: is information the model can act on, but a model reissuing the same bad call will otherwise
#: spend the whole budget on it.
MAX_CONSECUTIVE_ERRORS = 3

#: The turns a named forced step gets beyond its own on a model the API cannot force: a forced call
#: always lands, a told model may answer in text or call something the step refuses.
TOLD_TURNS = 2

# Anthropic caches only what is explicitly marked (`models.CACHE_HINT`). OpenAI caches on its
# own. The prefix is worth marking because it is both the largest and the most stable
# part of every request: the tool schemas alone are resent in full on every turn.


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class Reply:
    text: str
    tool_calls: list
    usage: dict
    #: What the model thought before answering, as far as the provider shows it: OpenAI's
    #: reasoning *summary* (the chain itself is withheld, and the summary only comes when the
    #: request asks for it), Anthropic's thinking blocks, other providers' reasoning content.
    #: Logged with the turn; nothing in the harness reads it.
    reasoning: str = ""


def _first(*values):
    return next((v for v in values if v is not None), None)


def usage_of(dumped):
    """Normalize a usage payload across the two surfaces, keeping the parts that decide cost.

    Input and output are billed at different rates and cached input at a third, so a single
    total hides the number anyone actually needs. Reasoning tokens are billed as output and
    are frequently most of it, so they are pulled out rather than left buried.

    Cache accounting is asymmetric and worth watching: OpenAI's Responses API writes a cache
    unprompted, while Anthropic caches only what is explicitly marked, so an unmarked
    conversation pays full price on every resend.
    """
    u = dumped.get("usage") or {}
    ind = u.get("input_tokens_details") or u.get("prompt_tokens_details") or {}
    outd = u.get("output_tokens_details") or u.get("completion_tokens_details") or {}
    return {
        "input": _first(u.get("input_tokens"), u.get("prompt_tokens")),
        "output": _first(u.get("output_tokens"), u.get("completion_tokens")),
        "reasoning": outd.get("reasoning_tokens"),
        "image": ind.get("image_tokens"),
        "cache_read": _first(u.get("cache_read_input_tokens"), ind.get("cached_tokens")),
        "cache_write": _first(u.get("cache_creation_input_tokens"),
                              ind.get("cache_write_tokens"), ind.get("cache_creation_tokens")),
    }


def image_data_url(image):
    buf = io.BytesIO()
    im = image.convert("RGB")
    if max(im.size) > MAX_SEND_EDGE:
        k = MAX_SEND_EDGE / max(im.size)
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
    im.save(buf, "JPEG", quality=JPEG_QUALITY)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


#: Transient states worth waiting out rather than losing a run to, such as a 503 "experiencing
#: high demand".
OVERLOADED = (litellm.exceptions.ServiceUnavailableError,
              litellm.exceptions.RateLimitError,
              litellm.exceptions.InternalServerError)

#: Seconds to wait before each successive retry, then give up. Totals about eight minutes,
#: which is the scale a demand spike lasts; a run is long enough that spending that beats
#: restarting from nothing.
RETRY_WAITS = (15, 45, 120, 300)


class Backend:
    """Model configuration plus the surface-specific encoding. Stateless across calls."""

    def __init__(self, model, max_tokens=DEFAULT_MAX_TOKENS, timeout=180,
                 num_retries=2, service_tier=None):
        self.model = model
        self.profile = profile_of(model)
        self.surface = self.profile.surface
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.num_retries = num_retries
        #: OpenAI's `service_tier`: `flex` is billed at half the default rate for the same
        #: model and the same output, and may be slower or refused under load, which the
        #: retry below waits out. None here; the entry points ask for flex on openai/ models
        #: unless `--no-flex` (`models.service_tier`), and the run header records it.
        self.service_tier = service_tier

    # -- schema ----------------------------------------------------------------

    @property
    def caches_explicitly(self):
        """Whether this provider caches only what is marked. Anthropic does; the others do it
        themselves, and marking their requests would be noise at best."""
        return self.profile.marks_cache

    def tools_payload(self, spec):
        """Neutral (name, description, parameters) triples -> this surface's tool schema."""
        if self.surface == "completions":
            out = [{"type": "function",
                    "function": {"name": t["name"], "description": t["description"],
                                 "parameters": t["parameters"]}}
                   for t in spec["tools"]]
            # One mark on the last tool caches every tool before it: the schemas are identical
            # for every turn of a run, so this is the largest stable block in the request.
            if out and self.caches_explicitly:
                out[-1] = {**out[-1], "cache_control": CACHE_HINT}
            return out
        return [{"type": "function", "name": t["name"], "description": t["description"],
                 "parameters": t["parameters"]}
                for t in spec["tools"]]

    def tool_choice(self, name):
        """Require a tool on this turn. `"required"` means any of the ones offered.

        The named form nests differently per surface, as the schemas do. `"required"` is
        passed through: LiteLLM maps it onto each provider's own spelling -- Anthropic's
        `{"type": "any"}`, for one -- so the adapter does not have to know each dialect to say
        "choose one of these".
        """
        if name == "required":
            return "required"
        if self.surface == "completions":
            return {"type": "function", "function": {"name": name}}
        return {"type": "function", "name": name}

    # -- content blocks --------------------------------------------------------

    def _image_block(self, url):
        if self.surface == "completions":
            return {"type": "image_url", "image_url": {"url": url}}
        return {"type": "input_image", "image_url": url}

    def _text_block(self, text):
        if self.surface == "completions":
            return {"type": "text", "text": text}
        return {"type": "input_text", "text": text}

    def content(self, text, views=()):
        """Image first, then text.

        Each image is announced with its frame id and size. That is not decoration: the
        model is required to say which frame a coordinate came from, and it can only do
        that if every image it sees arrives labeled with one.
        """
        blocks = []
        for view in views:
            blocks.append(self._image_block(image_data_url(view.image)))
            blocks.append(self._text_block(
                f"[frame {view.frame_id}: {view.frame.width}x{view.frame.height} px, "
                f"from {view.frame.op} of {view.frame.parent_id or 'the original image'}]"))
        if text:
            blocks.append(self._text_block(text))
        return blocks

    # -- calling ---------------------------------------------------------------

    def send(self, conv, tools=None, force=None):
        """Run one turn. Appends the assistant's turn to `conv` and returns a `Reply`.

        `force` names a tool the model must call on this turn, for the case where looking is
        unbounded and committing is a single call.

        Retries an overloaded endpoint on a scale of minutes. `num_retries` already asks
        litellm to retry, but it spends its attempts in seconds, which is the wrong scale for
        an endpoint under load: it can return 503 for minutes at a time, and a run that dies
        to one loses every turn before it.
        """
        kw = {"model": self.model, "timeout": self.timeout, "num_retries": self.num_retries}
        if self.service_tier:
            kw["service_tier"] = self.service_tier
        if tools:
            kw["tools"] = self.tools_payload(tools)
            # The API may return several calls in a turn; which of them run is the harness's
            # decision (`loop._first_call`). One pair carries no dependency -- a
            # `describe_target` and the `pick` it precedes -- and running the two in one turn
            # saves a turn, each of which resends the whole context. Every other extra call is
            # returned unrun.
            kw["parallel_tool_calls"] = True
            if force:
                if self.profile.forces_tools:
                    kw["tool_choice"] = self.tool_choice(force)
                else:
                    conv.add_user("Call one of the tools now." if force == "required" else f"Call `{force}` now.")
        if self.surface == "responses":
            # A reasoning summary with each turn, so the trajectory can carry what the model
            # thought.
            kw["reasoning"] = {"summary": "auto"}
        kw.update(self.profile.request)

        for wait in RETRY_WAITS + (None,):
            try:
                # One of the node's API slots for the call alone, released before any wait
                # (`locks.api_slot`; no cap unless `AGENT_API_SLOTS` is set, as `run_batch` does).
                with api_slot():
                    return self._send_once(conv, kw)
            except OVERLOADED as exc:
                if wait is None:
                    raise
                print(f"  endpoint overloaded ({type(exc).__name__}); retrying in {wait}s",
                      file=sys.stderr, flush=True)
                time.sleep(wait)

    def forced_turns(self, force, turns):
        """The turns a step forcing `force` gets: `turns`, or `TOLD_TURNS` more where the model
        can only be told. `required` leaves any tool open and has turns of its own."""
        return turns + TOLD_TURNS if force not in (None, "required") and not self.profile.forces_tools else turns

    def _send_once(self, conv, kw):
        kw = {**kw, "model": self.model}
        if self.surface == "completions":
            messages = self._system_messages(conv) + self._cached_prefix(conv.turns)
            resp = litellm.completion(messages=messages,
                                      max_tokens=self.max_tokens, **kw)
            return self._read_completion(conv, resp)

        resp = litellm.responses(input=list(conv.turns), instructions=conv.system or None,
                                 max_output_tokens=self.max_tokens, **kw)
        return self._read_response(conv, resp)

    def _system_messages(self, conv):
        """The system prompt, marked as cacheable where that has to be asked for.

        It is identical for every turn of a subtask -- the stage's instructions plus the frame
        note -- so it belongs in the same stable prefix as the tool schemas.
        """
        if not conv.system:
            return []
        if not self.caches_explicitly:
            return [{"role": "system", "content": conv.system}]
        return [{"role": "system",
                 "content": [{"type": "text", "text": conv.system,
                              "cache_control": CACHE_HINT}]}]

    def _cached_prefix(self, turns):
        """Mark the opening user turn, which carries the original photograph.

        That image is resent on every turn of the subtask and never changes, so it is the last
        piece of the stable prefix. Marking is done on a copy: the conversation itself must
        stay clean, or the marks would accumulate down the turns and the breakpoints would
        land in the middle of a growing history rather than at the front of it.
        """
        if not turns or not self.caches_explicitly:
            return list(turns)
        first, rest = turns[0], list(turns[1:])
        content = first.get("content")
        if not isinstance(content, list) or not content:
            return list(turns)
        blocks = list(content)
        blocks[-1] = {**blocks[-1], "cache_control": CACHE_HINT}
        return [{**first, "content": blocks}] + rest

    def _read_completion(self, conv, resp):
        msg = resp.choices[0].message
        dumped = msg.model_dump()

        turn = {"role": "assistant", "content": msg.content or ""}
        if getattr(msg, "tool_calls", None):
            turn["tool_calls"] = [{"id": tc.id, "type": "function",
                                   "function": {"name": tc.function.name,
                                                "arguments": tc.function.arguments}}
                                  for tc in msg.tool_calls]
        # Anthropic rejects a continued conversation whose thinking blocks were dropped, so
        # the assistant turn is echoed back with them intact.
        for key in ("thinking_blocks", "reasoning_content"):
            if dumped.get(key):
                turn[key] = dumped[key]
        conv.turns.append(turn)

        calls = [ToolCall(tc.id, tc.function.name, _load_args(tc.function.arguments))
                 for tc in (msg.tool_calls or [])]
        thought = [b.get("thinking") or "" for b in (dumped.get("thinking_blocks") or [])
                   if isinstance(b, dict)]
        if dumped.get("reasoning_content"):
            thought.append(str(dumped["reasoning_content"]))
        return Reply(msg.content or "", calls, usage_of(resp.model_dump()),
                     reasoning="\n".join(t for t in thought if t).strip())

    def _read_response(self, conv, resp):
        items = [o.model_dump() if hasattr(o, "model_dump") else dict(o) for o in resp.output]
        # Reasoning items are part of the turn and must be echoed back with it.
        conv.turns.extend(items)

        text = " ".join(part.get("text", "")
                        for item in items for part in (item.get("content") or [])
                        if isinstance(part, dict) and part.get("type") == "output_text").strip()
        calls = [ToolCall(i["call_id"], i["name"], _load_args(i.get("arguments")))
                 for i in items if i.get("type") == "function_call"]
        # The reasoning items carry a summary only when the request asked for one, and the
        # chain itself never: what is logged is the provider's summary of it.
        thought = " ".join(part.get("text", "")
                           for item in items if item.get("type") == "reasoning"
                           for part in (item.get("summary") or [])
                           if isinstance(part, dict) and part.get("text")).strip()
        return Reply(text, calls, usage_of(resp.model_dump()), reasoning=thought)


class Conversation:
    """The accumulated turns for one instance, in whichever shape its backend speaks."""

    def __init__(self, backend, system=None):
        self.backend = backend
        self.system = system
        self.turns = []
        #: Back-to-back failed tool calls. The loop decides what to do about it; a
        #: conversation should not unilaterally end a run.
        self.consecutive_errors = 0
        #: What has been added since the model last saw the conversation: each user message
        #: and tool result as its text and the frame ids of the images it carried. The loop
        #: takes it after each turn and logs it with the turn, so a turn's context can be
        #: rebuilt from the trajectory alone.
        self.unsent = []

    def add_user(self, text, views=()):
        self.turns.append({"role": "user", "content": self.backend.content(text, views)})
        self.unsent.append({"role": "user", "text": text, "views": [v.frame_id for v in views]})
        return self

    def take_unsent(self):
        """The messages added since the last take, and clear them."""
        out, self.unsent = self.unsent, []
        return out

    def add_tool_result(self, call_id, text="", view=None):
        """`view` may be one `View`, a list of them, or None. A list is for the tool that
        renders several images at once -- the overview's planned views -- which belong in the
        result of the call that made them rather than in a user turn that follows it."""
        self.consecutive_errors = 0
        views = view if isinstance(view, (list, tuple)) else [view] if view is not None else []
        return self._append_result(call_id, text, list(views))

    def add_tool_error(self, call_id, message):
        """A rejected call is information the model needs, not a run-ending failure -- but a
        model that keeps reissuing it is stuck, which `consecutive_errors` makes visible."""
        self.consecutive_errors += 1
        return self._append_result(call_id, f"ERROR: {message}", [])

    def add_tool_skipped(self, call_id, message):
        """A call the harness did not run because it arrived with another in the same turn
        (one call per turn). Not an error: the model was not reissuing a failed call, so it
        does not count toward `stuck`; it is told, and makes the call on its next turn."""
        return self._append_result(call_id, f"NOT RUN: {message}", [])

    @property
    def stuck(self):
        return self.consecutive_errors >= MAX_CONSECUTIVE_ERRORS

    def _append_result(self, call_id, text, views):
        self.unsent.append({"role": "tool", "call_id": call_id, "text": text,
                            "views": [v.frame_id for v in views]})
        blocks = self.backend.content(text, views)
        if self.backend.surface == "completions":
            self.turns.append({"role": "tool", "tool_call_id": call_id, "content": blocks})
        else:
            self.turns.append({"type": "function_call_output", "call_id": call_id,
                               "output": blocks})
        return self


def _load_args(raw):
    """The call's arguments, or `{"__unparsed__": raw}` when they are not JSON.

    One repair, for one shape of failure: JSON that runs on into whitespace or control
    characters after its last value and never closes. Every value is complete, so such a call
    is closed with the braces it is missing. Nothing else is guessed: a call whose text is
    missing anything but its closing is still unparsed."""
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw or "{}")
    except json.JSONDecodeError:
        pass
    trimmed = (raw or "").rstrip(" \t\r\n\x0b\x0c")
    missing = trimmed.count("{") - trimmed.count("}")
    if trimmed and 0 < missing <= 4:
        try:
            return json.loads(trimmed + "}" * missing)
        except json.JSONDecodeError:
            pass
    return {"__unparsed__": raw}
