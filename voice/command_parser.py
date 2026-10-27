"""Turn a transcribed voice command into a robot plan with an LLM (Gemini, OpenAI GPT or DeepSeek).

Needs GEMINI_API_KEY (free from https://aistudio.google.com/apikey), or OPENAI_API_KEY / DEEPSEEK_API_KEY
with --llm openai / --llm deepseek. Try it without a mic:
    python voice/command_parser.py "go to the left table and get the pen"
    python voice/command_parser.py            # type commands interactively
    python voice/command_parser.py --llm deepseek "..."
Set LLM_MODEL to override the provider's default model.
"""
import argparse
import json
import os
import re
import time
from typing import Literal

import openai
from pydantic import BaseModel, ValidationError

# Gemini and DeepSeek both speak the OpenAI API, so everything goes through the openai client.
PROVIDERS = {
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "key_env": "GEMINI_API_KEY",
               "model": "gemini-3.5-flash-lite"},
    "openai": {"base_url": None, "key_env": "OPENAI_API_KEY", "model": "gpt-4.1-mini"},
    "deepseek": {"base_url": "https://api.deepseek.com", "key_env": "DEEPSEEK_API_KEY", "model": "deepseek-chat"},
}
TABLES = ["left", "middle", "right"]
ACTIONS = ["go_to_table", "pick_up", "bring_to_user", "stop"]
# Stop must work instantly and even without network, so it never goes through the LLM.
STOP_WORDS = re.compile(r"\b(stop|halt|freeze|emergency)\b", re.IGNORECASE)

SYSTEM_PROMPT = f"""You turn spoken commands for a mobile robot with an arm into a step-by-step plan.

The robot works in a room with three fixed tables: {", ".join(TABLES)}. Objects on the tables are everyday
items such as a pen, a book or a phone. The user gives the robot commands like "go to the left table and
bring me the pen".

The command text comes from speech recognition and can contain mis-heard words. Read it as what the user
most likely said in this setting (for example "throne" is probably "phone", "the middle tape" is probably
"the middle table").

Plan with these actions only:
- go_to_table: drive to a table (set table)
- pick_up: pick up an object at the current table (set object)
- bring_to_user: drive back to the user with what the robot is holding
- stop: stop everything

Use table "none" and object "" for steps that don't need them. If the command is unclear, not a robot
task, or names a table that doesn't exist, return no steps, set understood to false, and use reply to ask
a short question. Otherwise reply is a short confirmation the robot can say out loud.

Answer with JSON only, in this shape:
{{"understood": true, "steps": [{{"action": "go_to_table", "table": "left", "object": ""}}], "reply": "..."}}"""


class Step(BaseModel):
    action: Literal["go_to_table", "pick_up", "bring_to_user", "stop"]
    table: Literal["left", "middle", "right", "none"]
    object: str


class CommandPlan(BaseModel):
    understood: bool
    steps: list[Step]
    reply: str


PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "understood": {"type": "boolean"},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ACTIONS},
                    "table": {"type": "string", "enum": TABLES + ["none"]},
                    "object": {"type": "string"},
                },
                "required": ["action", "table", "object"],
                "additionalProperties": False,
            },
        },
        "reply": {"type": "string"},
    },
    "required": ["understood", "steps", "reply"],
    "additionalProperties": False,
}

provider = "gemini"
_client = None


def _ask_llm(text):
    global _client
    cfg = PROVIDERS[provider]
    if _client is None:
        key = os.environ.get(cfg["key_env"])
        if not key:
            raise RuntimeError(f"{cfg['key_env']} is not set")
        _client = openai.OpenAI(api_key=key, base_url=cfg["base_url"], timeout=6, max_retries=2)
    # OpenAI and Gemini enforce the schema; DeepSeek only guarantees valid JSON, so it relies on the prompt + validation.
    if provider != "deepseek":
        response_format = {"type": "json_schema", "json_schema": {"name": "plan", "strict": True, "schema": PLAN_SCHEMA}}
    else:
        response_format = {"type": "json_object"}
    response = _client.chat.completions.create(
        model=os.environ.get("LLM_MODEL", cfg["model"]),
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}],
        response_format=response_format,
    )
    return response.choices[0].message.content


def parse_command(text):
    """Return a CommandPlan for one transcribed command."""
    if STOP_WORDS.search(text):
        return CommandPlan(understood=True, steps=[Step(action="stop", table="none", object="")], reply="Stopping.")
    return CommandPlan.model_validate(json.loads(_ask_llm(text)))


def dispatch(plan):
    """Hand each step to the robot. The real modules don't exist yet, so this only prints."""
    for i, step in enumerate(plan.steps, 1):
        args = {k: v for k, v in (("table", step.table), ("object", step.object)) if v and v != "none"}
        print(f"  [{i}] {step.action}({', '.join(f'{k}={v!r}' for k, v in args.items())})")


def handle(text):
    t = time.time()
    try:
        plan = parse_command(text)
    except openai.AuthenticationError:
        print(f"  LLM error: invalid API key (check {PROVIDERS[provider]['key_env']})")
        return None
    except openai.APIConnectionError:
        print("  LLM error: no connection to the API")
        return None
    except (openai.APIError, RuntimeError, json.JSONDecodeError, ValidationError) as e:
        print(f"  LLM error: {e}")
        return None
    print(f"  plan in {time.time() - t:.1f}s, understood={plan.understood}: {plan.reply}")
    dispatch(plan)
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", choices=PROVIDERS, default="gemini")
    parser.add_argument("command", nargs="*")
    args = parser.parse_args()
    provider = args.llm
    if args.command:
        handle(" ".join(args.command))
    else:
        print("Type a command (empty line to quit).")
        while line := input("> ").strip():
            handle(line)
