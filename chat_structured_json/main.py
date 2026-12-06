"""
Chat API that returns structured JSON
=====================================
POST /chat takes a conversation and returns a reply that is guaranteed to match
a Pydantic schema - or an explicit error, never malformed JSON.

The pattern:
  1. Put the JSON schema of the reply into the system prompt.
  2. Validate whatever the LLM writes with Pydantic.
  3. If it fails, show the LLM its own output plus the validation error, and ask once more.
  4. If it still fails, return HTTP 502 instead of passing bad data to the client.

Run as a server:   uvicorn main:app --port 8000
Run as a demo:     python main.py   (sends a few chats in-process and prints the JSON)
"""

import json
from typing import List, Literal

import torch
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"  # small enough for CPU, ~1 GB download
MAX_ATTEMPTS = 2                         # first try + one repair


# ---------------------------------------------------------------------------
# Schemas: what the client sends, and what the LLM must produce
# ---------------------------------------------------------------------------

class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    # Stateless, like the OpenAI / Anthropic APIs: the client sends the whole history.
    messages: List[Message]


class ChatReply(BaseModel):
    """The structure the LLM must answer in."""
    answer: str
    intent: Literal["question", "greeting", "complaint", "request", "other"]
    needs_human: bool  # should a support agent take over?


class ChatResponse(BaseModel):
    reply: ChatReply
    attempts: int      # 1 = valid on the first try, 2 = needed the repair turn


SYSTEM_PROMPT = (
    "You are a customer support assistant behind an API. "
    "Reply with ONLY a JSON object, no other text, that matches this JSON schema:\n"
    + json.dumps(ChatReply.model_json_schema())
)


# ---------------------------------------------------------------------------
# The LLM
# ---------------------------------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID)


def generate(messages: List[dict]) -> str:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=200, do_sample=False)  # greedy = reproducible
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# The API
# ---------------------------------------------------------------------------

app = FastAPI(title="Structured JSON Chat API")


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += [m.model_dump() for m in request.messages]

    for attempt in range(1, MAX_ATTEMPTS + 1):
        raw = generate(messages)
        try:
            reply = ChatReply.model_validate_json(raw)  # the only gate between LLM text and the client
            return ChatResponse(reply=reply, attempts=attempt)
        except ValidationError as e:
            error = e
            print(f"  [attempt {attempt} rejected] {raw!r}")
            # Repair turn: show the model what it wrote and why it was rejected.
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content":
                             f"That was not valid. Errors: {e.errors(include_url=False)}. "
                             "Reply again with ONLY the JSON object."})

    raise HTTPException(status_code=502, detail={"error": "LLM did not return valid JSON",
                                                 "last_output": raw,
                                                 "validation": error.errors(include_url=False)})


# ---------------------------------------------------------------------------
# Demo: call the API in-process and print what comes back
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    client = TestClient(app)

    conversations = [
        [{"role": "user", "content": "Hi there!"}],
        [{"role": "user", "content": "What are your opening hours?"}],
        [{"role": "user", "content": "My order arrived broken and nobody answers my emails. This is ridiculous."}],
        [{"role": "user", "content": "Please cancel my subscription."}],
        [{"role": "user", "content": "I want to return a jacket."},
         {"role": "assistant", "content": "Sure. Do you have the order number?"},
         {"role": "user", "content": "Yes, it's 48213. How long does the refund take?"}],
        [{"role": "user", "content": "Tell me a joke about databases."}],
    ]

    attempts = []
    for conv in conversations:
        r = client.post("/chat", json={"messages": conv})
        print(f"\n> {conv[-1]['content']}")
        print(f"  HTTP {r.status_code}")
        print("  " + json.dumps(r.json(), indent=2).replace("\n", "\n  "))
        attempts.append(r.json()["attempts"] if r.status_code == 200 else "failed")

    print("\nValid on first try:", attempts.count(1), "/", len(attempts))
    print("Needed the repair turn:", attempts.count(2))
    print("Failed (HTTP 502):", attempts.count("failed"))
