"""Agent middleware: image limit, and retry of looping or broken replies."""
from langchain.agents.middleware import wrap_model_call
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import ValidationError
from openai import LengthFinishReasonError
from team.model_output import output_problem

MAX_IMAGES = 5  # some servers reject more than 6 images per prompt


@wrap_model_call
def retry_loops(request, handler):
    """Ask again (twice at most) when a reply is a cut-off repetition loop or a broken tool call."""
    messages = request.messages
    for attempt in range(3):
        try:
            response = handler(request.override(messages=messages))
        except (ValidationError, LengthFinishReasonError) as exc:
            if attempt == 2:
                raise
            nudge = "Your reply was truncated. Return a concise answer or tool call." if isinstance(exc, LengthFinishReasonError) else "Tool arguments must be a JSON object."
        else:
            result = getattr(response, "result", None) or []
            problem = output_problem(result[-1] if result else None, allow_tools=True)
            if not problem:
                return response
            if attempt == 2:
                raise ValueError(problem)
            nudge = problem + " Return a concise answer or a valid tool call."
        messages = [*request.messages, HumanMessage(nudge)]


def trim_images(messages, keep=MAX_IMAGES):
    """Replace all but the newest `keep` images with a text stub."""
    out, left = [], keep
    for m in reversed(messages):
        if isinstance(m.content, list):
            blocks = []
            for b in reversed(m.content):
                if isinstance(b, dict) and b.get("type") in ("image", "image_url"):
                    if left:
                        left -= 1
                    else:
                        b = {"type": "text", "text": "[older image removed: trust your note() lines about it; look again only at a NEW box]"}
                blocks.append(b)
            m = m.model_copy(update={"content": blocks[::-1]}) if isinstance(m, BaseMessage) else m
        out.append(m)
    return out[::-1]


def trim_outputs(messages, keep=3, short=600):
    """Cut all but the newest `keep` tool outputs down to their tail: they are what fills the 49k context."""
    out, left = [], keep
    for m in reversed(messages):
        if m.type == "tool" and isinstance(m.content, str) and len(m.content) > short:
            if left:
                left -= 1
            else:
                m = m.model_copy(update={"content": "[older output cut] ..." + m.content[-short:]})
        out.append(m)
    return out[::-1]


@wrap_model_call
def limit_images(request, handler):
    return handler(request.override(messages=trim_outputs(trim_images(request.messages))))
