# Scrapybara OSS - Act API

Minimal unified LLM service exposing a /v1/act endpoint compatible with existing Scrapybara SDKs ([Python](https://github.com/Scrapybara/scrapybara-python), [TS](https://github.com/Scrapybara/scrapybara-ts)).

## Quickstart

1. Install

```bash
uv sync
```

2. Set API keys (optional if you pass per-request keys)

```bash
export OPENAI_API_KEY=...
export ANTHROPIC_API_KEY=...
```

3. Run the server

```bash
uv run uvicorn src.main:app --reload
```

4. Call /v1/act

```bash
curl -X POST http://localhost:8000/v1/act \
  -H 'Content-Type: application/json' \
  -d '{
    "model": {"provider": "openai", "name": "gpt-4o-mini"},
    "system": "You are helpful.",
    "messages": [
      {"role": "user", "content": [{"type":"text","text":"Hello!"}]}
    ]
  }'
```
