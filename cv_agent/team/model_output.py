"""Checks for model output before using it in a review or sandbox request."""


def output_problem(message, *, allow_tools=False):
    """Return a short explanation for unusable output, or None for a usable reply."""
    if message is None:
        return "The model returned no message."
    metadata = getattr(message, "response_metadata", None)
    metadata = metadata if isinstance(metadata, dict) else {}
    reason = metadata.get("finish_reason") or metadata.get("stop_reason")
    if reason in ("length", "max_tokens", "model_context_window_exceeded"):
        return "The model response was truncated."
    additional = getattr(message, "additional_kwargs", None)
    if reason in ("content_filter", "refusal") or (isinstance(additional, dict) and additional.get("refusal")):
        return "The model declined to answer."
    invalid = getattr(message, "invalid_tool_calls", None)
    if isinstance(invalid, (list, tuple)) and invalid:
        return "The model returned invalid tool arguments."
    tools = getattr(message, "tool_calls", None) or []
    if isinstance(tools, (list, tuple)) and tools:
        return None if allow_tools else "The model returned tool calls where text was required."
    text = getattr(message, "text", "")
    if not isinstance(text, str) and callable(text):
        text = text()
    if not isinstance(text, str) or not text.strip():
        return "The model returned an empty reply."
    if "<tool_call>" in text:
        return "The model returned a tool call as text."
    return None
