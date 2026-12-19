"""Chat model for the agent: Claude, OpenRouter or a Modal Model API, chosen by REVIEW_MODEL (env from the repo-root .env)."""
import json
import os

from langchain_openai import ChatOpenAI

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load_env():
    p = os.path.join(REPO, ".env")
    if os.path.exists(p):
        for ln in open(p, encoding="utf-8"):
            k, sep, v = ln.strip().partition("=")
            if sep and not k.startswith("#"):
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def fix_todo_args(response):
    """Some OpenAI-compatible servers send write_todos arguments as a bare list; wrap it before AIMessage rejects it."""
    for choice in response.get("choices") or []:
        message = choice.get("message") or {}
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            arguments = fn.get("arguments")
            if fn.get("name") == "write_todos" and isinstance(arguments, str) and arguments.lstrip().startswith("["):
                try:
                    fn["arguments"] = json.dumps({"todos": json.loads(arguments)})
                except json.JSONDecodeError:
                    pass  # Let the provider adapter report the invalid tool call.
    return response


class ToolArgsChat(ChatOpenAI):
    def _create_chat_result(self, response, generation_info=None):
        if not isinstance(response, dict):
            response = response.model_dump()
        return super()._create_chat_result(fix_todo_args(response), generation_info)


def claude_model():
    """-> the Claude model named by REVIEW_MODEL, or None. Opt-in: it sends X-ray crops to Anthropic.
    The key is read from the repo's .env only, never from whatever the launching shell happens to hold."""
    load_env()
    name = os.environ.get("REVIEW_MODEL", "")
    if not name.startswith("claude-"):
        return None
    p = os.path.join(REPO, ".env")
    key = next((ln.split("=", 1)[1].strip().strip('"') for ln in open(p, encoding="utf-8")
                if ln.startswith("ANTHROPIC_API_KEY=")), "") if os.path.exists(p) else ""
    if not key:
        raise RuntimeError("REVIEW_MODEL is set but ANTHROPIC_API_KEY is missing from .env")
    from langchain_anthropic import ChatAnthropic
    # no temperature and no thinking setting: current models reject the first and always think
    return ChatAnthropic(model=name, api_key=key, max_tokens=16000, timeout=100, max_retries=0)


def nvidia_model(public):
    """-> the NVIDIA-hosted model of REVIEW_MODEL=nvidia:<id>, only for a case marked public (NVIDIA's trial terms
    forbid health data, see scripts/try_nvidia.py); otherwise None."""
    load_env()
    kind, _, name = os.environ.get("REVIEW_MODEL", "").partition(":")
    if kind != "nvidia" or not public:
        return None
    if not os.environ.get("NVIDIA_API_KEY"):
        raise RuntimeError("NVIDIA_API_KEY is missing from .env")
    return ToolArgsChat(base_url="https://integrate.api.nvidia.com/v1", api_key=os.environ["NVIDIA_API_KEY"],
                    model=name, temperature=0.2, timeout=100, max_retries=0, max_tokens=8000)


def openrouter_model():
    """-> the OpenRouter model named by REVIEW_MODEL, for every case (the dentist chose it as the main model). An id has a
    "/" (e.g. nvidia/nemotron-3.5-super-vl:free), optionally prefixed "openrouter:". Claude / "nvidia:" ids are not
    OpenRouter ids. OpenRouter forwards to third-party providers (free ones may keep inputs): see CLAUDE.md. Else None."""
    load_env()
    name = os.environ.get("REVIEW_MODEL", "")
    name = name.removeprefix("openrouter:")
    if "/" not in name or name.startswith("claude-"):
        return None
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("REVIEW_MODEL is an OpenRouter model but OPENROUTER_API_KEY is missing from .env")
    return ToolArgsChat(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"],
                    model=name, temperature=0.2, timeout=100, max_retries=0, max_tokens=8000)


def chat_model():
    load_env()
    if os.environ.get("MODAL_API_URL"):  # Modal Model API (hosted, no GPU of ours): e.g. zai-org/GLM-5.4, vision, token = ID.SECRET
        return ToolArgsChat(base_url=os.environ["MODAL_API_URL"], api_key=os.environ["MODAL_API_KEY"],
                            model=os.environ["MODAL_API_MODEL"], temperature=0.2, timeout=100, max_retries=0, max_tokens=8000)
    raise RuntimeError("No reviewer model: set REVIEW_MODEL=claude-opus-5-5 (+ ANTHROPIC_API_KEY), an OpenRouter id, or MODAL_API_URL in .env")
