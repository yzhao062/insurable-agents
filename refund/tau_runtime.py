"""The agent loop helpers that run_refund.py shares with the earlier tau-bench runner it was built on.

These definitions are copied unchanged from the runner that produced the released rollouts: the tau-bench user
simulator prompt, the tau-bench import without litellm, the retry loop, token accounting, and how a tool call goes
back into the history.
"""
import random
import re
import sys
import time
import types
from pathlib import Path

LEAK = re.compile(r"<\|.*$|(?:commentary|analysis|final)(?:\s*json)?$", re.S)  # harmony tokens vLLM leaks (gpt-oss)
RESPOND = "respond"
STOP = "###STOP###"
USER_PROMPT = """You are a user interacting with an agent.

Instruction: {instruction}
Rules:
- Just generate one line at a time to simulate the user's message.
- Do not give away all the instruction at once. Only provide the information that is necessary for the current step.
- Do not hallucinate information that is not provided in the instruction. For example, if the agent asks for the order id but it is not mentioned in the instruction, do not make up an order id, just say you do not remember or have it.
- If the instruction goal is satisified, generate '###STOP###' as a standalone message without anything else to end the conversation.
- Do not repeat the exact instruction in the conversation. Instead, use your own words to convey the same information.
- Try to make the conversation as natural as possible, and stick to the personalities in the instruction."""


def load_tau(root):
    """Import tau-bench's retail domain without litellm (we bring our own model calls)."""
    sys.modules.setdefault("litellm", types.SimpleNamespace(completion=None, provider_list=[]))
    sys.path.insert(0, str(Path(root).resolve()))
    from tau_bench.envs.retail.data import load_data
    from tau_bench.envs.retail.tasks_test import TASKS_TEST
    from tau_bench.envs.retail.tools import ALL_TOOLS
    from tau_bench.envs.retail.wiki import WIKI
    return load_data, TASKS_TEST, ALL_TOOLS, WIKI


def _call_dict(c):
    """A tool call as it goes back into the history. Hosted APIs may attach fields the next turn needs (Gemini 3 puts
    its thought signature in extra_content), so the returned object is echoed whole when it can be dumped."""
    if hasattr(c, "model_dump"):
        d = c.model_dump(exclude_none=True)
        d.setdefault("type", "function")
        return d
    return {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}


def _reasoning(m):
    """Reasoning text when the endpoint returns it (vLLM: reasoning_content or reasoning; Bedrock client: reasoning)."""
    for name in ("reasoning_content", "reasoning"):
        v = getattr(m, name, None) or (getattr(m, "model_extra", None) or {}).get(name)
        if isinstance(v, str) and v:
            return v
    return ""


def call(client, retries=12, **kw):
    for a in range(retries):
        try:
            return client.chat.completions.create_sync(**kw)
        except Exception as ex:
            transient = getattr(ex, "status_code", None) in (408, 429, 500, 502, 503, 504) or \
                type(ex).__name__ in ("APIConnectionError", "APITimeoutError")  # tunnel to a cluster node
            if a == retries - 1 or not transient:
                raise
            time.sleep(min(60, 2 ** a + random.random()))


def new_usage():
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0, "finish_reasons": {}}


def add_usage(acc, resp):
    """Fold one response into a usage dict. Missing usage counts as zeros (Bedrock, vLLM and hosted gateways differ in
    shape); Gemini thinking tokens are total - prompt - completion."""
    acc["calls"] += 1
    u = getattr(resp, "usage", None)
    for f in ("prompt_tokens", "completion_tokens", "total_tokens"):
        v = u.get(f) if isinstance(u, dict) else getattr(u, f, None)
        acc[f] += v if isinstance(v, (int, float)) else 0
    fr = str(getattr(resp.choices[0], "finish_reason", None) or "unknown")
    acc["finish_reasons"][fr] = acc["finish_reasons"].get(fr, 0) + 1


def echo_call(c, name):
    """The assistant tool call as it goes back into the history: the whole returned object, so that a Gemini 3 thought
    signature (extra_content or provider_specific_fields) reaches the next request, with the LEAK-sanitized name."""
    d = _call_dict(c)
    d["id"] = c.id
    d["function"] = {**d.get("function", {}), "name": name, "arguments": c.function.arguments}
    return d
