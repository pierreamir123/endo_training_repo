"""Agent middleware: image limit, and retry of looping or broken replies."""
from langchain.agents.middleware import wrap_model_call
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import ValidationError

MAX_IMAGES = 5  # some servers reject more than 6 images per prompt


@wrap_model_call
def retry_loops(request, handler):
    """Ask again (twice at most) when a reply is a cut-off repetition loop or a broken tool call."""
    messages = request.messages
    for attempt in range(3):
        try:
            response = handler(request.override(messages=messages))
        except ValidationError:  # tool arguments came back as a list, not an object: AIMessage can't hold them
            if attempt == 2:
                raise
            nudge = "Your last tool call had the wrong shape. Arguments must be a JSON object, e.g. {\"todos\": [...]}."
        else:
            m = response.result[-1]
            if attempt == 2 or m.tool_calls:
                return response
            if "<tool_call>" in str(m.content):  # malformed JSON, so the server returned the call as text
                nudge = "Your last tool call was not valid JSON, so nothing ran. Send it again."
            elif not str(m.content).strip():  # free models sometimes answer with nothing, which would end the run
                nudge = "Your last reply was empty. Call the next tool, or give your report if you are done."
            elif m.response_metadata.get("finish_reason") == "length":
                nudge = "Your last reply repeated itself and was cut off. Do not narrate: call the next tool."
            else:
                return response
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
