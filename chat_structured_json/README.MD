# LLM – Chat API with Structured JSON Responses

One FastAPI file. `POST /chat` takes a conversation and returns a reply that is
**guaranteed** to match a Pydantic schema, or an explicit HTTP 502. The client never
receives malformed JSON.

```
request ──► Pydantic (ChatRequest) ──► LLM ──► Pydantic (ChatReply) ──► 200
              │ invalid                         │ invalid
              ▼                                 ▼
             422                     repair turn: "that was not valid, errors: ..."
                                                │ still invalid
                                                ▼
                                               502
```

The reply schema:

```python
class ChatReply(BaseModel):
    answer: str
    intent: Literal["question", "greeting", "complaint", "request", "other"]
    needs_human: bool
```

How it works:

1. `ChatReply.model_json_schema()` is pasted into the system prompt.
2. Whatever the LLM writes goes through `ChatReply.model_validate_json(...)`. That is
   the only gate between LLM text and the client.
3. If validation fails, the LLM is shown its own output plus Pydantic's error list,
   and asked once more.
4. If the second attempt also fails, the endpoint returns **502** with the last
   output and the validation errors. Bad LLM output is a failure of an upstream
   dependency, so it is not a 500 and not a 200.

The API is stateless, like the OpenAI and Anthropic APIs: the client sends the whole
`messages` history every time. The response includes `attempts` (1 or 2), so you can
see how often the repair turn was needed.

The LLM is **Qwen2.5-0.5B-Instruct**, running locally on CPU (~1 GB download, no API
key). It was picked because it is small, not because it is good. A bigger model would
fail less often, but it would still need the same validation.

Left out on purpose: provider-side structured output (OpenAI `response_format`,
Anthropic tool use, grammar-constrained decoding), streaming, session storage, auth.

## Run

```bash
cd chat_structured_json
python main.py                    # demo: 6 chats in-process, prints the JSON
uvicorn main:app --port 8000      # or as a server; Swagger UI at /docs
```

```bash
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
     -d '{"messages": [{"role": "user", "content": "Hi there!"}]}'
# {"reply":{"answer":"Hello!","intent":"greeting","needs_human":false},"attempts":1}
```

Needs `torch`, `transformers`, `fastapi`, `uvicorn` (and `httpx` for the demo's
`TestClient`). The demo takes about 2 minutes on CPU. If TensorFlow is installed
and broken, set `USE_TF=0` so `transformers` does not import it.

## Results (as measured)

Greedy decoding, so the run is reproducible.

| User message | HTTP | intent | needs_human | attempts |
|---|---|---|---|---|
| Hi there! | 200 | greeting | false | 1 |
| What are your opening hours? | 200 | greeting | false | 1 |
| My order arrived broken and nobody answers my emails... | 200 | request | true | 1 |
| Please cancel my subscription. | 200 | request | false | 1 |
| *(3-turn chat)* ...How long does the refund take? | 200 | request | true | **2** |
| Tell me a joke about databases. | **502** | — | — | failed |

**4 / 6 valid on the first try, 1 fixed by the repair turn, 1 rejected with 502.**

The two rejected outputs:

- **Multi-turn chat, attempt 1** — plain text, no JSON at all:
  `"The refund time for a jacket returned within 7 days is typically 5-7 business days. ..."`
  The repair turn fixed it.
- **Joke, both attempts** — valid JSON, but `"intent": "joke"`, which is not one of the
  allowed values. After being shown the error, the model kept `"joke"` and flipped
  `needs_human` from false to true instead.

Sending an invalid request (`"role": "robot"`) returns **422**, from the same kind of
`Literal` check that guards the LLM's output.

## What was learned

- **"Valid JSON" is not the same as "matches the schema".** The joke reply parsed as
  JSON fine. Only the `Literal` type caught that `"joke"` is not an allowed intent. A
  plain `json.loads` would have passed it straight to the client.
- **The chat history teaches the format more than the system prompt does.** The only
  reply that came back as plain text was in the multi-turn chat, where the earlier
  assistant turn was plain text (`"Sure. Do you have the order number?"`). The model
  copied what it saw in the conversation. If clients send history back, store the
  assistant turns in the same JSON format.
- **The repair turn helps with format errors, not with content.** It fixed the
  plain-text reply. It did not fix the wrong `intent`: shown the exact list of
  allowed values, the model repeated `"joke"` and changed a different field. That is
  why there is a hard limit (2 attempts) and a 502 at the end, not a loop.
- **Schema-valid is not the same as correct.** "What are your opening hours?" came
  back as `greeting`, the complaint as `request`, and the model made up opening
  hours and a refund time. Validation checks the shape of the answer, not whether
  it is true. The `intent` and `needs_human` fields are only as good as the model.
- **Pydantic guards both sides.** The same mechanism turns a bad request into a 422
  and a bad LLM reply into a 502. In a structured-output API, the LLM is treated
  like any other untrusted input.
