# agent-multi-model-router

Route agent tasks to the right model: easy jobs go to a cheap model, hard jobs go to a strong one, and every decision is logged so you can see what it saved you.

No API calls, no network, no model is ever invoked. The router only *decides* and *records*. It works with any agent setup: Claude Code, Codex, Gemini CLI, or anything else.

## Why

Running every task on the strongest model is like taking a taxi to the corner shop. A typo fix does not need the best model in the world, and a production refactor should not go to the cheapest one. This tool makes that choice explicit, repeatable, and measurable.

## Install

Python 3.10+, no dependencies.

```bash
git clone https://github.com/prajwalsinha-ai/agent-multi-model-router
cd agent-multi-model-router
```

## Use

Route one task:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000
```

```text
task: fix the typo in the README
difficulty: easy (easy keyword: typo)
model: cheap-model
estimated cost: $0.0015
saved vs always-strong: $0.0165
logged to router-log.jsonl
```

A hard task goes the other way:

```bash
python3 router.py route --task "refactor the auth module to fix the race condition" --tokens 8000
```

```text
difficulty: hard (hard keyword: refactor, race condition)
model: strong-model
```

See the totals:

```bash
python3 router.py stats
```

```text
tasks routed: 2
  cheap-model: 1
  strong-model: 1
spend by model:
  cheap-model: $0.0015 (2000 tokens)
  strong-model: $0.0720 (8000 tokens)
estimated spent: $0.0735
estimated saved vs always using the strong model: $0.0165
```

List your models and prices:

```bash
python3 router.py models
```

Route a whole list at once, one task per line in a file:

```bash
cat tasks.txt
```

```text
# sprint backlog
fix the typo in the README
refactor the auth module to fix the race condition
```

```bash
python3 router.py route-batch --file tasks.txt --tokens 2000
```

```text
fix the typo in the README -> cheap-model (easy)
refactor the auth module to fix the race condition -> strong-model (hard)
routed: 2 tasks
  cheap-model: 1
  strong-model: 1
estimated spent: $0.0180
estimated saved vs always-strong: $0.0165
logged to router-log.jsonl
```

Blank lines and lines starting with `#` are skipped. `--tokens` applies to every task in the file, and `--dry-run` prints the decisions without logging them. A task refused by the monthly budget or the per-request token cap is reported as an error and the batch carries on with the rest; the batch exits 1 if any task failed.

## JSON output for scripts

Other agents and scripts should not have to parse the human-readable
text. Add `--json` to `route` or `stats` to get one JSON object on
stdout instead:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --json
python3 router.py stats --json
```

`route --json` prints the log record (task, difficulty, reasons,
model, tokens, estimated cost and saving) plus `"logged": true`, or
`false` on a `--dry-run`. `stats --json` prints the summary (task
counts, spend and tokens by model, weekly breakdown, totals), plus
the monthly budget and per-request token cap when they are set in
`router.json`. Errors still go to stderr with a non-zero exit, so a
failed route never looks like a decision.

## Fallback chain

A single named model is a single point of failure: if that provider
is down or rate-limiting you, the task fails. Every routing decision
therefore carries a fallback chain, the other configured models in
the order to try them:

```text
model: cheap-model
fallback: medium-model -> strong-model
```

Stronger tiers come first, so falling back preserves quality; weaker
tiers follow as a last resort, so even a strong-model outage still
gets an answer (a hard task falls back to `medium-model -> cheap-model`).
Tiers you have not configured are skipped. The chain is in the log
record and in `route --json` output as `"fallback"`, so the agent
calling the model can walk it on any error without re-routing.

## Context-window escalation

Difficulty says how smart the model must be; the context window says how much it can hold. A trivial task carrying 300k tokens of session history still cannot go to a 128k-window model. Declare each model's window in `router.json` and the router escalates before dispatch instead of letting the provider return a context-length error:

```json
{
  "models": {
    "cheap":  {"name": "cheap-model",  "context_window_tokens": 128000},
    "medium": {"name": "medium-model", "context_window_tokens": 200000},
    "strong": {"name": "strong-model", "context_window_tokens": 1000000}
  }
}
```

```bash
python3 router.py route --task "fix the typo in the README" --tokens 150000
```

```text
difficulty: easy (easy keyword: typo; context window: 150000 tokens exceeds cheap-model window of 128000, escalated to medium-model)
model: medium-model
context: escalated from cheap tier, task does not fit its context window
```

The decision moves to the cheapest stronger tier that fits, never further than it must. Models without a declared window are left alone, unknown token counts never escalate, and if no configured tier can hold the task the route is refused with a clean error and nothing is logged. Escalation applies even with `--override` and `--dry-run`: the window is a physical limit, not a preference. The log record carries `"context_escalated_from"` so you can see how often size, not difficulty, picked the model. `models` lists each declared window.

## Max-output escalation

The context window is how much a model can read; the max output is how much it can write back in one response, and the two are separate limits that often differ by an order of magnitude: a 128k window with a 16k output cap, a 1M window with a 64k or 128k cap. A task needing a 40k-token answer fits the cheap model's window and still gets cut off mid-answer there. Declare each model's cap in `router.json` and the router escalates before dispatch:

```json
{
  "models": {
    "cheap":  {"name": "cheap-model",  "max_output_tokens": 16384},
    "medium": {"name": "medium-model", "max_output_tokens": 65536},
    "strong": {"name": "strong-model", "max_output_tokens": 128000}
  }
}
```

```bash
python3 router.py route --task "fix the typo in the README" --input-tokens 1000 --output-tokens 20000
```

```text
model: medium-model
max output: escalated from cheap tier, answer does not fit its output cap
```

Hidden reasoning counts against the cap on reasoning models, so `--reasoning-tokens` is added to the visible output before judging. The decision moves to the cheapest stronger tier that can write the answer, never further than it must, and both physical limits (window and output cap) must hold on the final tier. Models without a declared cap are left alone, a task with no input/output split has an unknown answer size and never escalates for output, and if no configured tier can write the answer the route is refused with a clean error and nothing is logged. Escalation applies even with `--override` and `--dry-run`. The log record carries `"output_escalated_from"`, `models` lists each declared cap, and `stats` counts output-escalated tasks.

## Input and output tokens

Providers bill output tokens at several times the input price, so a single total can hide the real cost: 2,000 tokens that are mostly input cost far less than 2,000 tokens that are mostly output. Pass the split instead of a total and the estimate uses each side's own price:

```bash
python3 router.py route --task "summarise the 80k-token report" --input-tokens 80000 --output-tokens 4000
```

```text
tokens: 80000 in / 4000 out
estimated cost: $0.0400
```

The log records `input_tokens` and `output_tokens` alongside `tokens` (the total), and the per-request token cap applies to the total. `--tokens` and the split flags cannot be used together; mixing them is refused with a clean error. Either half may be given on its own, the missing half counts as 0. `route-batch` takes the same flags, applied to every task in the file.

### Cached input tokens

Most of an agent prompt repeats every call: the system prompt, tool definitions, project docs. Providers serve that repeated prefix from a prompt cache and bill cache reads at roughly a tenth of the input price, so pricing a mostly-cached prompt at the full input rate overstates its cost several times over. Say how much of the input is cached and the estimate prices that part at the cached rate:

```bash
python3 router.py route --task "fix the typo in the README" --input-tokens 80000 --cached-input-tokens 64000 --output-tokens 4000
```

```text
tokens: 80000 in (64000 cached) / 4000 out
estimated cost: $0.0106
```

Cached tokens are a subset of the input, so `--cached-input-tokens` needs `--input-tokens` and cannot pass it; both mistakes are refused with a clean error and nothing is logged. Set each model's cached rate with `price_per_1m_cached_input_usd` in `router.json` (the shipped values are a tenth of the input price); a model without one is assumed to bill cache reads at a tenth of its input rate. Cached tokens still count toward the per-request token cap and the context window, because the model still holds them; they are just billed cheaper. The log records `cached_input_tokens`, `route-batch` takes the flag too, and `models` lists each declared cached price.

The call that warms the cache is the exception: writing a prefix into the cache bills *above* the input rate, 1.25x at Anthropic and OpenAI (2x for a one-hour Anthropic cache), so pricing that first call as plain input understates it. Say how much of the input this call writes and that part is priced at the write rate:

```bash
python3 router.py route --task "fix the typo in the README" --input-tokens 80000 --cached-input-tokens 64000 --cache-write-input-tokens 8000 --output-tokens 4000
```

```text
tokens: 80000 in (64000 cached, 8000 cache write) / 4000 out
estimated cost: $0.0111
```

Cache reads and writes are disjoint subsets of the input, so together they cannot pass `--input-tokens`; that and a write count without `--input-tokens` are refused with a clean error. Set each model's write rate with `price_per_1m_cache_write_input_usd` in `router.json` (the shipped values are 1.25x the input price); a model without one is assumed to bill writes at 1.25x its input rate. The log records `cache_write_input_tokens`, `route-batch` takes the flag too, and `models` lists each declared write price.

The lifetime matters too: Anthropic bills a five-minute cache write at 1.25x the input rate and a one-hour write at 2x, so the same call can cost more just for keeping the prefix alive longer. Say which lifetime this call writes with `--cache-write-ttl 5m|1h` and that part is priced at the matching rate:

```bash
python3 router.py route --task "fix the typo in the README" --input-tokens 80000 --cached-input-tokens 64000 --cache-write-input-tokens 8000 --cache-write-ttl 1h --output-tokens 4000
```

```text
tokens: 80000 in (64000 cached, 8000 cache write (1h)) / 4000 out
estimated cost: $0.0126
```

Set each model's one-hour write rate with `price_per_1m_cache_write_1h_input_usd` (the shipped values are 2x the input price); a model without one is assumed to bill one-hour writes at 2x its input rate. `--cache-write-ttl` needs `--cache-write-input-tokens`, since a lifetime with no write prices nothing. The log records `cache_write_ttl`, `route-batch` takes the flag too, `models` lists each declared one-hour write price, and `stats` counts tasks per cache-write lifetime.

### Reasoning tokens

Reasoning models think before they answer, and those hidden thinking tokens are billed at the output rate on top of the visible answer, so a short reply can still cost several times what its length suggests. Say how much thinking you expect and it is priced as extra output:

```bash
python3 router.py route --task "fix the typo in the README" --input-tokens 2000 --output-tokens 1000 --reasoning-tokens 4000
```

```text
tokens: 2000 in / 1000 out + 4000 reasoning
estimated cost: $0.0067
```

`--reasoning-tokens` sits on top of `--output-tokens`, so it needs that flag (visible and hidden output are never double-counted) and a negative count is refused with a clean error. Reasoning tokens count toward the token total, the per-request cap and the context window, and the batch-API discount stacks on them. The log records `reasoning_tokens`, `route-batch` takes the flag too, and `stats` totals reasoning tokens across the log, which is how you spot a tier quietly thinking its way through the budget.

### Audio tokens

Voice models do not bill speech at text rates: a flagship realtime model lists $32 per 1M audio input tokens and $64 per 1M audio output against $4 per 1M text input, so a voice call priced as plain text understates its cost several times over. Say how much of the input and visible output is audio and those parts are priced at the audio rates:

```bash
python3 router.py route --task "fix the typo in the README" --input-tokens 10000 --audio-input-tokens 8000 --output-tokens 2000 --audio-output-tokens 1000
```

```text
tokens: 10000 in (8000 audio) / 2000 out (1000 audio)
estimated cost: $0.0227
```

Audio input is a subset of `--input-tokens`, disjoint from cached reads and cache writes, and audio output is a subset of the visible `--output-tokens` (never of reasoning); counts without their parent, past it, or negative are refused with a clean error. Set each model's rates with `price_per_1m_audio_input_usd` and `price_per_1m_audio_output_usd` in `router.json` (the shipped values are 8x the input price and 4x the output price); a model without them is assumed to bill audio at those multiples. The always-strong baseline pays its own audio rates, so the saving still isolates routing. The log records `audio_input_tokens` and `audio_output_tokens`, `route-batch` takes both flags, `models` lists each declared audio price, and `stats` totals audio tokens in and out.

### Image tokens

Image models do not bill pictures at text rates: one current schedule lists $8 per 1M image input tokens and $30 per 1M image output against $5 per 1M text input, and a reference image on an edit bills as image input on top of the picture written back. Say how much of the input and visible output is image and those parts are priced at the image rates:

```bash
python3 router.py route --task "fix the typo in the README" --input-tokens 10000 --image-input-tokens 8000 --output-tokens 2000 --image-output-tokens 1000
```

```text
tokens: 10000 in (8000 image) / 2000 out (1000 image)
estimated cost: $0.0075
```

Image input is a subset of `--input-tokens`, disjoint from cached reads, cache writes and audio, and image output is a subset of the visible `--output-tokens`, disjoint from audio output and never part of reasoning; counts without their parent, past it, or negative are refused with a clean error. Set each model's rates with `price_per_1m_image_input_usd` and `price_per_1m_image_output_usd` in `router.json` (the shipped values are 1.6x the input price and 2x the output price); a model without them is assumed to bill image tokens at those multiples. The always-strong baseline pays its own image rates, so the saving still isolates routing. The log records `image_input_tokens` and `image_output_tokens`, `route-batch` takes both flags, `models` lists each declared image price, and `stats` totals image tokens in and out.

### Batch API pricing

Work that can wait (translations, summaries, tagging, evaluations) can run on a provider's async batch lane instead of synchronously: OpenAI, Anthropic and Google all bill batch usage at about half the standard rate, in exchange for results within hours rather than seconds. Price a task that way with `--batch-api`:

```bash
python3 router.py route --task "translate the changelog" --tokens 2000 --batch-api
```

```text
batch API: async lane, 50% discount applied
estimated cost: $0.0008
```

The discount is `batch_api_discount_percent` in `router.json` (50 by default; set it lower for a provider that discounts less, or `null`/`0` for no discount). It stacks with cached-input, cache-write (including the one-hour lifetime), reasoning-token, audio-token and image-token pricing, and the always-strong baseline gets the same discount, so "saved vs always-strong" still measures the routing saving alone. The log records `batch_api` and the discount used, `route-batch` takes the flag for every task in the file, and `stats` counts batch API tasks. The router never chooses the batch lane for you: only you know whether the task can wait.

### Service tiers

The same model also sells at different speeds. Flex runs slower, can be throttled when the provider is busy, and bills at about half the standard rate. Priority runs faster and bills at about double (OpenAI now calls this tier fast, and standard is often spelled default, so both spellings are accepted and logged under one name). Price a task on a tier with `--service-tier`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --service-tier priority
```

```text
service tier: priority (2x standard rate)
estimated cost: $0.0030
```

The multipliers are `service_tier_multipliers` in `router.json` (`flex` 0.5, `standard` 1.0, `priority` 2.0 by default; set 1.75 if that is what your provider charges for priority, and a tier you leave out keeps its usual multiplier). The tier multiplies every rate, cached input and reasoning included, and the always-strong baseline uses the same tier, so the saving still measures routing alone. A service tier cannot combine with `--batch-api`: batch is its own async lane, flex already bills at batch rates, and priority is synchronous. The log records `service_tier` and the multiplier used, `route-batch` takes the flag for every task in the file, and `stats` counts tasks per tier.

### Web search fees

Hosted web search bills per call on top of tokens: OpenAI and Anthropic both list $10 per 1,000 searches, Gemini grounding is $14 per 1,000 after a free monthly allowance, and the retrieved content then bills again as input tokens. For a small task the search fee can dwarf the token cost, so count the searches a task will run with `--web-searches`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --web-searches 3
```

```text
web searches: 3 ($0.0300 in search fees)
estimated cost: $0.0315
```

The rate is `web_search_price_per_1k_usd` in `router.json` (10 by default; set 14 for Gemini grounding, or `null`/`0` if your searches carry no per-call fee). The fee is flat per search, so the batch discount and service-tier multiplier change the token part only, and it is owed even when the token count is unknown, which also means it counts toward the monthly budget. The always-strong baseline pays the same fee, so the saving still measures routing alone. Count the retrieved content in `--input-tokens` as well, since providers bill it as input. The log records `web_searches` and `web_search_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals searches and search fees.

### File search fees

Retrieval over your own documents bills per call too: OpenAI lists $2.50 per 1,000 hosted file search calls, and the retrieved chunks then bill again as input tokens. Count the searches a task will run with `--file-searches`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --file-searches 4
```

```text
file searches: 4 ($0.0100 in search fees)
estimated cost: $0.0115
```

The rate is `file_search_price_per_1k_usd` in `router.json` (2.5 by default; set `null`/`0` if your retrieval carries no per-call fee). Like the web-search fee it is flat per search, so the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the token count is unknown, and it counts toward the monthly budget. The always-strong baseline pays the same fee, so the saving still measures routing alone, and web and file search fees stack when a task runs both. Count the retrieved chunks in `--input-tokens` as well, since providers bill them as input. The log records `file_searches` and `file_search_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals file searches and their fees.

### Rerank fees

Retrieval is only half a RAG pipeline: a reranker then reorders the candidate chunks before they reach the model, and that bills per search too. Cohere lists $2.00 per 1,000 searches for its fast reranker and $2.50 for the pro one, where one search is a query plus up to 100 documents, and Google's Vertex ranking is $1.00 per 1,000 queries. On a short grounded answer the rerank fee can outweigh the tokens, so count the queries a task will rerank with `--rerank-searches`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --rerank-searches 5
```

```text
rerank searches: 5 ($0.0100 in rerank fees)
estimated cost: $0.0115
```

The rate is `rerank_price_per_1k_usd` in `router.json` (2.0 by default; set 2.5 for a pro reranker, 1.0 for Vertex ranking, or `null`/`0` if reranking is free or self-hosted). Like the search fees it is flat per search, so the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the token count is unknown, and it counts toward the monthly budget. The always-strong baseline pays the same fee, so the saving still measures routing alone, and file-search and rerank fees stack when a task runs both, since retrieval finds the candidates and reranking orders them. The log records `rerank_searches` and `rerank_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals rerank searches and their fees.

### Embedding fees

A RAG pipeline pays to turn text into vectors before it can search or rerank anything, and that embedding runs on its own model with its own per-token price: OpenAI lists $0.02 per 1M tokens for text-embedding-3-small and $0.13 for the large one, and Cohere Embed 5 lists $0.08 per 1M for Fast and $0.12 for Pro. Embedding a query is trivial, but indexing or re-indexing a corpus is not, so count the tokens a task will embed with `--embedding-tokens`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --embedding-tokens 500000
```

```text
embedding tokens: 500000 ($0.0100 in embedding fees)
estimated cost: $0.0115
```

The rate is `embedding_price_per_1m_usd` in `router.json` (0.02 by default; set 0.13 for a large embedding model, 0.08 or 0.12 for Cohere Embed 5, or `null`/`0` if embedding is free or self-hosted). Unlike the flat search fees, the batch discount does apply here, because the batch lane halves embedding rates just like chat tokens, which is exactly the lane bulk indexing should run on; the service-tier multiplier and data-residency uplift are chat-model lanes and leave it unchanged. It is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline embeds on the same embedding model, so the saving still measures routing alone, and embedding, file-search and rerank fees stack when a task runs all three. Attribute a corpus indexing run once rather than to every query against that index, or the same corpus gets counted again and again. The log records `embedding_tokens` and `embedding_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals embedding tokens and their fees.

### Transcription fees

Turning recorded audio into text bills by the minute on its own model, not by chat tokens: OpenAI lists $0.0045 per minute for its current file transcription model, $0.006 for whisper-1 and $0.017 for live transcription, so an hour of call recording costs $0.27 before the routed model reads a word of the transcript. Count the minutes a task will transcribe with `--transcription-minutes`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --transcription-minutes 10
```

```text
transcription minutes: 10 ($0.0450 in transcription fees)
estimated cost: $0.0465
```

The rate is `transcription_price_per_minute_usd` in `router.json` (0.0045 by default; set 0.006 for whisper-1, 0.017 for a live lane, or `null`/`0` if transcription is free or self-hosted). Fractional minutes bill pro rata. Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline transcribes on the same model, so the saving still measures routing alone, and transcription and embedding fees stack when a task transcribes a call and then embeds the transcript. The log records `transcription_minutes` and `transcription_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals transcription minutes and their fees.

### Speech (text-to-speech) fees

Speaking text aloud bills per character on its own model, not by chat tokens: OpenAI lists $15 per 1M characters for tts-1 and $30 for tts-1-hd, and premium voices run $40 to $80 per 1M, so narrating a 200,000-character report costs $3.00 before the routed model writes a word of it. Count the characters a task will speak with `--tts-characters`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --tts-characters 10000
```

```text
tts characters: 10000 ($0.1500 in speech fees)
estimated cost: $0.1515
```

The rate is `tts_price_per_1m_characters_usd` in `router.json` (15 by default; set 30 for an HD lane, 40 to 80 for a premium voice, or `null`/`0` if speech is free or self-hosted). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline speaks on the same model, so the saving still measures routing alone, and speech and transcription fees stack when a voice task listens to the caller and then speaks its reply. The log records `tts_characters` and `tts_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals speech characters and their fees.

### Video generation fees

Generating video bills by the output second on its own model, not by chat tokens: Veo 3.1 Fast lists $0.10 per second at 720p with audio ($0.05 for Lite, $0.40 for Standard) and Runway lists $0.05 per second for Gen-4 Turbo and $0.12 for Gen-4.5, so a 30-second clip costs $3.00 before the routed model writes a word of the script. Count the seconds a task will generate with `--video-seconds`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --video-seconds 8
```

```text
video seconds: 8 ($0.8000 in video fees)
estimated cost: $0.8015
```

The rate is `video_price_per_second_usd` in `router.json` (0.10 by default; set 0.05 for a budget lane, 0.40 for a flagship lane, or `null`/`0` if video is free or self-hosted). Fractional seconds bill pro rata. Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline generates on the same model, so the saving still measures routing alone, and video and speech fees stack when a task generates a clip and then narrates it. The log records `video_seconds` and `video_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals video seconds and their fees.

### Image generation fees

Generating a picture bills per image on its own model, not by chat tokens and not by the image tokens a chat call bills inline: Imagen 4 and FLUX list $0.04 per image at standard quality ($0.02 for Fast, $0.06 for Ultra) and Grok Imagine lists $0.02, so 25 launch stills cost $1.00 before the routed model writes a word of the prompts. Count the pictures a task will generate with `--generated-images`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --generated-images 10
```

```text
generated images: 10 ($0.4000 in image generation fees)
estimated cost: $0.4015
```

The rate is `image_generation_price_per_image_usd` in `router.json` (0.04 by default; set 0.02 for a fast lane, 0.06 for an ultra lane, or `null`/`0` if image generation is free or self-hosted). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline generates on the same model, so the saving still measures routing alone, and image and video fees stack when a task makes the stills and then the clip. The log records `generated_images` and `image_generation_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals generated images and their fees.

### OCR fees

Reading scanned documents bills per page on its own model, not by chat tokens and not by the input tokens the extracted text later bills: Mistral OCR lists $4 per 1,000 pages for structured markdown ($5 with schema annotations), while plain-text OCR at AWS Textract, Azure Document Intelligence and Google Document AI lists $1.50 per 1,000 pages, so a 250-page archive costs $1.00 before the routed model reads a word of it. Count the pages a task will read with `--ocr-pages`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --ocr-pages 250
```

```text
ocr pages: 250 ($1.0000 in OCR fees)
estimated cost: $1.0015
```

The rate is `ocr_price_per_1k_pages_usd` in `router.json` (4 by default; set 1.5 for a plain-text lane, 5 for annotated extraction, or `null`/`0` if OCR is free or self-hosted). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline reads on the same OCR model, so the saving still measures routing alone, and OCR and embedding fees stack when a task reads a corpus and then indexes it. The log records `ocr_pages` and `ocr_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals OCR pages and their fees.

### Translation fees

Translating text bills per source character on its own model, not by chat tokens and not by the speech characters a task later reads aloud: Google Cloud Translation lists $20 per 1M characters for its neural model, Azure AI Translator $10, and DeepL $27.50 past its included volume, so a 50,000-character document costs $1.00 before the routed model sees a word of it. Count the source characters a task will translate with `--translation-characters`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --translation-characters 50000
```

```text
translation characters: 50000 ($1.0000 in translation fees)
estimated cost: $1.0015
```

The rate is `translation_price_per_1m_characters_usd` in `router.json` (20 by default; set 10 for a cheaper lane, 27.5 for a DeepL-style lane, or `null`/`0` if translation is free or self-hosted). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline translates on the same model, so the saving still measures routing alone, and OCR and translation fees stack when a task reads a document and then translates it. The log records `translation_characters` and `translation_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals translation characters and their fees.

### Music generation fees

Composing music bills per minute of audio on its own model, not by chat tokens and not by the speech characters a task reads aloud or the video seconds it generates: ElevenLabs Music lists $0.15 per minute direct ($0.60 via fal.ai), while Google Lyria lists $0.08 per song, so a two-minute track costs $0.30 before the routed model writes a word of the brief. Count the minutes of music a task will generate with `--music-minutes` (fractions bill pro rata, so a 30-second sting is 0.5):

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --music-minutes 2
```

```text
music minutes: 2.0 ($0.3000 in music generation fees)
estimated cost: $0.3015
```

The rate is `music_price_per_minute_usd` in `router.json` (0.15 by default; set 0.60 for a hosted lane that rounds up, or `null`/`0` if music generation is free or self-hosted). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline composes on the same model, so the saving still measures routing alone, and video and music fees stack when a task makes a clip and then scores it. The log records `music_minutes` and `music_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals music minutes and their fees.

### Dubbing fees

Dubbing a video or podcast into another language bills per billed minute on its own model, not by chat tokens and not by the translation characters or speech a task also pays for: ElevenLabs Dubbing v1 lists $0.50 per minute without a watermark ($0.33 with), while Dubbing v2 lists $2.20. Billed minutes are source minutes times target languages, so a 10-minute video in three languages is 30 billed minutes. Count them with `--dubbing-minutes` (fractions bill pro rata):

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --dubbing-minutes 2
```

```text
dubbing minutes: 2.0 ($1.0000 in dubbing fees)
estimated cost: $1.0015
```

The rate is `dubbing_price_per_minute_usd` in `router.json` (0.50 by default; set 2.20 for an expressive lane, or `null`/`0` if dubbing is free or self-hosted). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline dubs on the same model, so the saving still measures routing alone, and translation and dubbing fees stack when a task translates a script and then dubs it. The log records `dubbing_minutes` and `dubbing_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals dubbing minutes and their fees.

### Sound effect fees

Generating sound effects bills per minute of audio on its own model, not by chat tokens and not by the music minutes or speech a task also pays for: ElevenLabs Sound Effects lists $0.12 per minute via its API ($0.002 per second). Count them with `--sound-effect-minutes` (fractions bill pro rata):

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --sound-effect-minutes 2
```

```text
sound effect minutes: 2.0 ($0.2400 in sound effect fees)
estimated cost: $0.2415
```

The rate is `sound_effect_price_per_minute_usd` in `router.json` (0.12 by default; set `null`/`0` if sound effects are free or self-hosted). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline generates effects on the same model, so the saving still measures routing alone, and music and sound effect fees stack when a task scores a clip and adds foley. The log records `sound_effect_minutes` and `sound_effect_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals sound effect minutes and their fees.

### Avatar video fees

An avatar presenter bills per minute of finished video on its own engine, not by chat tokens and not by the generated clip seconds or speech a task also pays for: HeyGen lists $0.99 per minute for a standard photo or studio avatar, from $0.60 for its cheapest digital twin to $7.20 for the highest-fidelity engine, charged by the actual seconds generated. Count them with `--avatar-minutes` (fractions bill pro rata):

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --avatar-minutes 1
```

```text
avatar minutes: 1.0 ($0.9900 in avatar video fees)
estimated cost: $0.9915
```

The rate is `avatar_price_per_minute_usd` in `router.json` (0.99 by default; set 7.20 for a premium engine, or `null`/`0` if avatar video is free or self-hosted). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline renders the avatar on the same engine, so the saving still measures routing alone, and avatar and video fees stack when a task cuts generated clips into a presenter video. The log records `avatar_minutes` and `avatar_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals avatar minutes and their fees.

### Browser session fees

A hosted browser rents by session time, apart from the tokens driving it and any code container a task also rents: Steel and Hyperbrowser list $0.10 per browser hour, Browserbase $0.12 on Developer and $0.10 on Startup after included hours, and Steel $0.08 on Scale, with a 1-minute minimum per session. A web agent that holds a session open while it thinks pays for the idle minutes too, so count them with `--browser-minutes`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --browser-minutes 30
```

```text
browser minutes: 30.0 (30.0 billed, $0.0500 in browser session fees)
estimated cost: $0.0515
```

The rate is `browser_price_per_hour_usd` in `router.json` (0.10 by default; set 0.08 for a scale plan, or `null`/`0` if the browser is free or runs on your own machine). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline holds the same session, so the saving still measures routing alone, and browser and code-execution fees stack when a task browses and then runs code. The log records `browser_minutes`, `browser_billed_minutes` and `browser_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals browser minutes, billed minutes and their fees.

### Voice call fees

A live voice-agent call bills per minute of call time on its own platform, apart from the chat tokens driving it and any transcription or speech a task also pays for: Retell lists $0.07 to $0.31 per minute all in (voice infrastructure $0.055, billed per second, with calls under 10 seconds that start with a greeting billing as 10), while Vapi charges $0.05 per minute for hosting plus the transcriber, model and voice at provider cost, about $0.08 to $0.13 per minute all in before telephony. A support agent that talks for ten minutes pays for the whole call, silence included, so count it with `--voice-call-minutes` (fractions bill pro rata past the minimum):

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --voice-call-minutes 10
```

```text
voice call minutes: 10.0 (10.0 billed, $0.7000 in voice call fees)
estimated cost: $0.7015
```

The rate is `voice_call_price_per_minute_usd` in `router.json` (0.07 by default; set 0.12 for a typical all-in lane with telephony, or `null`/`0` if calls are free or self-hosted). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline takes the same call, so the saving still measures routing alone, and voice call and browser session fees stack when a task calls a customer and then checks a page. The log records `voice_call_minutes`, `voice_call_billed_minutes` and `voice_call_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals voice call minutes, billed minutes and their fees.

### SMS fees

An agent that texts a customer pays per SMS segment on the messaging platform, apart from the chat tokens driving it: Twilio lists $0.0083 per 160-character segment in the US, the same inbound and outbound, plus a carrier fee on every segment. One emoji drops a segment to 70 characters, so a long confirmation text is several segments and each one bills. Count the segments a task will send with `--sms-segments`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --sms-segments 100
```

```text
sms segments: 100 ($0.8300 in SMS fees)
estimated cost: $0.8315
```

The rate is `sms_price_per_segment_usd` in `router.json` (0.0083 by default; set about 0.0125 for an all-in lane with the carrier fee, or `null`/`0` if texts are free or sent another way). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline sends the same texts, so the saving still measures routing alone, and SMS and voice call fees stack when a task calls a customer and then texts the summary. The log records `sms_segments` and `sms_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals SMS segments and their fees.

### Email fees

An agent that emails a customer pays per recipient on the sending platform, apart from the chat tokens driving it: Amazon SES lists $0.10 per 1,000 recipients a la carte and $0.16 on the Essentials plan new accounts start on, while Resend overage runs $0.90 per 1,000. Sending bills per recipient, so one message to three people is three sends. Count the recipients a task will send to with `--email-sends`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --email-sends 10000
```

```text
email sends: 10000 ($1.0000 in email fees)
estimated cost: $1.0015
```

The rate is `email_price_per_1k_usd` in `router.json` (0.10 by default; set 0.16 for an Essentials-plan lane, or `null`/`0` if email is free or sent another way). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline sends the same email, so the saving still measures routing alone, and email and SMS fees stack when a task emails a customer and then texts the summary. The log records `email_sends` and `email_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals email sends and their fees.

### WhatsApp fees

An agent that messages a customer on WhatsApp pays per delivered message, apart from the chat tokens driving it: Meta lists $0.0034 per utility, authentication or service message to North America and $0.025 per marketing message, with rates varying by the recipient's country and the message category. Billing moved from per-conversation to per-message, so each reply an agent sends bills on its own. Count the messages a task will send with `--whatsapp-messages`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --whatsapp-messages 1000
```

```text
whatsapp messages: 1000 ($3.4000 in WhatsApp fees)
estimated cost: $3.4015
```

The rate is `whatsapp_price_per_message_usd` in `router.json` (0.0034 by default; set 0.025 for a marketing lane, or `null`/`0` if WhatsApp is free or sent another way). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline sends the same messages, so the saving still measures routing alone, and WhatsApp and email fees stack when a task messages a customer and then emails the receipt. The log records `whatsapp_messages` and `whatsapp_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals WhatsApp messages and their fees.

### OTP verification fees

An agent that verifies a user with a one-time code pays per successful verification, apart from the chat tokens driving it and on top of the channel fee for sending the code: Twilio Verify lists $0.05 per successful verification plus channel fees, so a US SMS verification also pays the $0.0083 segment fee, while failed or expired attempts pay no verification fee. The verification fee is usually bigger than the message carrying the code, so count the successful verifications a task will complete with `--otp-verifications`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --otp-verifications 100
```

```text
otp verifications: 100 ($5.0000 in OTP fees)
estimated cost: $5.0015
```

The rate is `otp_price_per_verification_usd` in `router.json` (0.05 by default; set your provider's per-success rate, or `null`/`0` if verification is free or done another way). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline verifies the same users, so the saving still measures routing alone, and OTP and SMS or WhatsApp fees stack when a task sends the codes and then verifies them. The log records `otp_verifications` and `otp_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals OTP verifications and their fees.

### Geocoding fees

An agent that turns addresses into coordinates, or coordinates back into addresses, pays per geocoding request, apart from the chat tokens driving it: Google Maps lists $5.00 per 1,000 Geocoding requests in the first paid band, after 10,000 free a month and cheaper at volume, and a lookup that finds nothing still bills. Forward and reverse lookups share the one meter, so count both with `--geocoding-requests`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --geocoding-requests 200
```

```text
geocoding requests: 200 ($1.0000 in geocoding fees)
estimated cost: $1.0015
```

The rate is `geocoding_price_per_1k_usd` in `router.json` (5 by default; set your provider's per-1,000 rate, or `null`/`0` if geocoding is free or done another way). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline makes the same lookups, so the saving still measures routing alone, and geocoding and OTP fees stack when a task maps an address and then verifies the user there. The log records `geocoding_requests` and `geocoding_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals geocoding requests and their fees.

### Identity check fees

An onboarding agent that checks a government ID against a selfie pays per completed identity check, apart from the chat tokens driving it: Stripe Identity lists $1.50 per completed document and selfie verification, with the first 50 free, and a completed check bills whether it verifies or not while an abandoned session does not. Count completed checks with `--identity-checks`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --identity-checks 2
```

```text
identity checks: 2 ($3.0000 in identity fees)
estimated cost: $3.0015
```

The rate is `identity_price_per_check_usd` in `router.json` (1.5 by default; set your provider's per-check rate, or `null`/`0` if identity checks are free or done another way). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline runs the same checks, so the saving still measures routing alone, and identity, OTP and geocoding fees stack when a task verifies who a user is, where they are, and that they hold the phone. The log records `identity_checks` and `identity_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals identity checks and their fees.

### Signature envelope fees

A contract agent that sends documents for e-signature pays per envelope sent, apart from the chat tokens driving it: DocuSign's Starter API plan is $50 a month for 40 envelopes, which is $1.25 each at full use, and an envelope counts when it is sent whether it is signed or not, while Dropbox Sign Essentials is $75 a month for 50 requests ($1.50 each). Count envelopes sent, not documents completed, with `--signature-envelopes`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --signature-envelopes 2
```

```text
signature envelopes: 2 ($2.5000 in signature fees)
estimated cost: $2.5015
```

The rate is `signature_price_per_envelope_usd` in `router.json` (1.25 by default; set your provider's per-envelope rate, or `null`/`0` if signing is free or done another way). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline sends the same envelopes, so the saving still measures routing alone, and signature and identity fees stack when a task verifies a signer and then sends them the contract. The log records `signature_envelopes` and `signature_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals signature envelopes and their fees.

### Shipping label fees

A fulfilment agent that buys postage through a shipping API pays a platform fee per label, apart from the chat tokens driving it and apart from the postage itself: EasyPost charges $0.08 a label after 3,000 free wallet labels a month (and on bring-your-own-carrier accounts), while Shippo charges $0.07 a label after 30 free. Count labels bought, not parcels delivered, with `--shipping-labels`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --shipping-labels 10
```

```text
shipping labels: 10 ($0.8000 in shipping label fees)
estimated cost: $0.8015
```

The rate is `shipping_label_price_per_label_usd` in `router.json` (0.08 by default; set your provider's per-label rate, or `null`/`0` if labels are free or bought another way; if you are still inside a free allowance, set it to `0` until you pass it). This is the platform fee only, so add the postage itself separately if you need the full parcel cost. Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline buys the same labels, so the saving still measures routing alone, and shipping label and signature fees stack when a task sends a contract and then posts the signed copy. The log records `shipping_labels` and `shipping_label_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals shipping labels and their fees.

### Tax transaction fees

A checkout agent that calculates sales tax through a tax API pays per transaction, apart from the chat tokens driving it and apart from the tax itself: Stripe Tax lists $0.50 per transaction through its API (10 calculation calls included, then $0.05 a call), or 0.5% of volume on its no-code integrations. Count transactions taxed, not calculation calls, with `--tax-transactions`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --tax-transactions 4
```

```text
tax transactions: 4 ($2.0000 in tax fees)
estimated cost: $2.0015
```

The rate is `tax_price_per_transaction_usd` in `router.json` (0.5 by default; set your provider's per-transaction rate, or `null`/`0` if tax is calculated free or another way). This is the calculation fee only, so add the tax collected itself separately if you need the full checkout cost. Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline taxes the same transactions, so the saving still measures routing alone, and tax and shipping label fees stack when a task taxes an order and then posts it. The log records `tax_transactions` and `tax_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals tax transactions and their fees.

### Address validation fees

A checkout or fulfilment agent that validates postal addresses before shipping pays per validation, apart from the chat tokens driving it, apart from geocoding the address and apart from the shipping label itself: Google Address Validation Pro lists $17 per 1,000 requests after 5,000 free a month, and its Enterprise SKU $25 per 1,000 after 1,000 free. Count addresses validated, not addresses that pass, with `--address-validations`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --address-validations 100
```

```text
address validations: 100 ($1.7000 in address validation fees)
estimated cost: $1.7015
```

The rate is `address_validation_price_per_1k_usd` in `router.json` (17 by default; set your provider's per-1,000 rate, or `null`/`0` if validation is free or done another way; if you are still inside a free allowance, set it to `0` until you pass it). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline validates the same addresses, so the saving still measures routing alone, and address validation and tax fees stack when a task checks the delivery address and then taxes the order. The log records `address_validations` and `address_validation_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals address validations and their fees.

### Email verification fees

An outreach or signup agent that checks email addresses before sending pays per verification, apart from the chat tokens driving it and apart from sending the email itself: NeverBounce lists $8 per 1,000 credits pay as you go, and ZeroBounce starts at $39 for 2,000. Count addresses checked, not addresses that pass, with `--email-verifications`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --email-verifications 100
```

```text
email verifications: 100 ($0.8000 in email verification fees)
estimated cost: $0.8015
```

The rate is `email_verification_price_per_1k_usd` in `router.json` (8 by default; set your provider's per-1,000 rate, or `null`/`0` if verification is free or done another way). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline verifies the same addresses, so the saving still measures routing alone, and email verification and email sending fees stack when a task cleans a list and then sends to it. The log records `email_verifications` and `email_verification_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals email verifications and their fees.

### Directions fees

A delivery or trip agent that asks a maps platform for a route pays per directions request, apart from the chat tokens driving it and apart from geocoding the addresses at each end: Google Compute Routes Essentials lists $5 per 1,000 requests after 10,000 free a month, and its Pro SKU, with live traffic, $10 per 1,000 after 5,000 free. Count route requests made, not legs or waypoints returned, with `--directions-requests`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --directions-requests 200
```

```text
directions requests: 200 ($1.0000 in directions fees)
estimated cost: $1.0015
```

The rate is `directions_price_per_1k_usd` in `router.json` (5 by default; set your provider's per-1,000 rate, or `null`/`0` if routing is free or done another way; if you are still inside a free allowance, set it to `0` until you pass it). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline requests the same routes, so the saving still measures routing alone, and directions and geocoding fees stack when a task geocodes addresses and then routes between them. The log records `directions_requests` and `directions_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals directions requests and their fees.

### Places search fees

A local-business or trip agent that searches for places pays per places search, apart from the chat tokens driving it and apart from geocoding or routing to what it finds: Google Places Text Search and Nearby Search Pro list $32 per 1,000 requests after 5,000 free a month, and asking for Enterprise fields such as phone, website or rating raises it to $35 per 1,000, or $40 with reviews, after 1,000 free. Count search requests made, not places returned (one search can return up to 20), with `--places-searches`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --places-searches 25
```

```text
places searches: 25 ($0.8000 in places search fees)
estimated cost: $0.8015
```

The rate is `places_search_price_per_1k_usd` in `router.json` (32 by default; set your provider's per-1,000 rate, or `null`/`0` if searching is free or done another way; if you are still inside a free allowance, set it to `0` until you pass it). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline searches the same places, so the saving still measures routing alone, and places search and directions fees stack when a task finds places and then routes to them. The log records `places_searches` and `places_search_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals places searches and their fees.

### Phone lookup fees

An outreach or signup agent that checks a phone number before texting or calling it pays per paid lookup, apart from the chat tokens driving it and apart from the message or code itself: Twilio Lookup's basic format and validity check is free, but line type intelligence (line type and carrier) lists $0.008 per request, and extra packages bill on top per request, such as caller name at $0.01 and line status at $0.007. A text to a landline is paid for and still fails, so checking a list first is its own meter. Count paid lookups made, not numbers that pass a free validity check, with `--phone-lookups`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --phone-lookups 100
```

```text
phone lookups: 100 ($0.8000 in phone lookup fees)
estimated cost: $0.8015
```

The rate is `phone_lookup_price_per_lookup_usd` in `router.json` (0.008 by default; set your provider's per-lookup rate, adding any extra packages you request, or `null`/`0` if lookups are free or done another way). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline looks up the same numbers, so the saving still measures routing alone, and phone lookup, SMS and OTP fees stack when a task checks numbers and then messages them. The log records `phone_lookups` and `phone_lookup_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals phone lookups and their fees.

### Proxy traffic fees

A scraping or web agent routed through residential proxies pays per gigabyte of traffic, apart from the chat tokens driving it and apart from any hosted browser session carrying it: Bright Data lists $8.00 per GB pay as you go for residential traffic, and Oxylabs lists $5.00 per GB on its smallest plan, falling to $2.00 at enterprise volume. A page-heavy crawl can move more money through the proxy than through the model, and fractional gigabytes bill pro rata. Count gigabytes that pass through the proxy, not requests made, with `--proxy-gb`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --proxy-gb 0.1
```

```text
proxy traffic: 0.1 GB ($0.8000 in proxy fees)
estimated cost: $0.8015
```

The rate is `proxy_price_per_gb_usd` in `router.json` (8 by default; set your provider's per-GB rate at your volume, or `null`/`0` if traffic is direct, on a flat-rate datacentre proxy, or proxied another way). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline moves the same traffic, so the saving still measures routing alone, and proxy and browser fees stack when a hosted browser session runs through a residential proxy. The log records `proxy_gb` and `proxy_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals proxy traffic and its fees.

### Meeting bot fees

A meeting notetaker agent pays a bot to join and record the call by the hour, apart from the chat tokens summarising it and apart from transcribing the recording: Recall.ai lists $0.50 per recording hour pay as you go for its Meeting Bot API, prorated to the second, with built-in transcription $0.15 an hour on top, and eligible startups pay $0.25 an hour for their first 10,000 hours. An hour-long meeting can cost more to record than to summarise, and fractional minutes bill pro rata. Count minutes the bot records, not participants on the call, with `--meeting-bot-minutes`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --meeting-bot-minutes 96
```

```text
meeting bot: 96.0 minutes ($0.8000 in meeting bot fees)
estimated cost: $0.8015
```

The rate is `meeting_bot_price_per_hour_usd` in `router.json` (0.5 by default; set your provider's per-hour rate, or `null`/`0` if recording is free or self-hosted). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline records the same meeting, so the saving still measures routing alone, and meeting bot and transcription fees stack when a task records a call and then transcribes it. The log records `meeting_bot_minutes` and `meeting_bot_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals meeting bot minutes and their fees.

### Screenshot capture fees

A visual QA or web agent that captures page screenshots through a hosted API pays per capture, apart from the chat tokens judging the images and apart from any hosted browser session visiting the pages: ScreenshotOne Basic lists $17 a month for 2,000 screenshots ($8.50 per 1,000, extras $0.009 each, and failed renders are not counted), and Urlbox Hi-Fi lists $49 for 5,000 ($9.80 per 1,000). Checking a hundred pages visually can cost more in captures than in tokens, so count successful captures rendered, not pages visited, with `--screenshot-captures`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --screenshot-captures 100
```

```text
screenshot captures: 100 ($0.8500 in screenshot fees)
estimated cost: $0.8515
```

The rate is `screenshot_price_per_1k_usd` in `router.json` (8.5 by default; set your provider's per-1,000 rate at your volume, or `null`/`0` if captures are free or taken locally). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline captures the same pages, so the saving still measures routing alone, and screenshot and browser fees stack when a hosted browser session visits pages that are then captured. The log records `screenshot_captures` and `screenshot_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals screenshot captures and their fees.

### PDF document fees

A report or invoice agent that renders PDFs through a hosted HTML-to-PDF API pays per document, apart from the chat tokens writing the content and apart from any screenshot captures of the same pages: PDFShift Growth lists $39 a month for 5,000 credits ($7.80 per 1,000, one credit per document up to 5 MB of output), and Starter lists $9 for 500. Rendering a hundred invoices can cost more in documents than in tokens, so count documents rendered, not pages in them, with `--pdf-documents`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --pdf-documents 100
```

```text
pdf documents: 100 ($0.7800 in pdf fees)
estimated cost: $0.7815
```

The rate is `pdf_price_per_1k_usd` in `router.json` (7.8 by default; set your provider's per-1,000 rate at your volume, or `null`/`0` if rendering is free or self-hosted). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline renders the same documents, so the saving still measures routing alone, and PDF and screenshot fees stack when pages are both captured and rendered. The log records `pdf_documents` and `pdf_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals PDF documents and their fees.

### Weather call fees

A travel or logistics agent that checks forecasts through a hosted weather API pays per call, apart from the chat tokens planning around the forecast and apart from geocoding the place first: OpenWeather One Call lists 1,000 free calls a day, then $0.0015 per additional call ($1.50 per 1,000), with no fixed monthly fee. A thousand paid forecast checks can cost far more than the tokens, so count paid calls past any free allowance with `--weather-calls`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --weather-calls 1000
```

```text
weather calls: 1000 ($1.5000 in weather fees)
estimated cost: $1.5015
```

The rate is `weather_price_per_1k_usd` in `router.json` (1.5 by default; set your provider's per-1,000 rate at your volume, or `null`/`0` if calls are free). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline makes the same calls, so the saving still measures routing alone, and weather and geocoding fees stack when a place is looked up and then forecast. The log records `weather_calls` and `weather_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals weather calls and their fees.

### Exchange-rate call fees

A finance or invoicing agent that converts amounts through a hosted exchange-rate API pays per call, apart from the chat tokens planning around the conversion and apart from any weather check for the same trip: Open Exchange Rates lists Developer at $12 a month for 10,000 calls ($1.20 per 1,000) and Enterprise at $47 for 100,000 ($0.47 per 1,000). A thousand paid rate lookups can cost far more than the tokens, so count paid calls past any free allowance with `--fx-calls`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --fx-calls 1000
```

```text
fx calls: 1000 ($1.2000 in fx fees)
estimated cost: $1.2015
```

The rate is `fx_price_per_1k_usd` in `router.json` (1.2 by default; set your provider's per-1,000 rate at your volume, or `null`/`0` if calls are free). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline makes the same calls, so the saving still measures routing alone, and fx and weather fees stack when a trip is forecast and priced in another currency. The log records `fx_calls` and `fx_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals fx calls and their fees.

### IP geolocation lookup fees

A fraud, signup or localisation agent that looks up where an IP address sits pays per lookup, apart from the chat tokens planning around it and apart from any exchange-rate call for the same visitor: MaxMind lists City Plus at $0.0003 a query ($0.30 per 1,000) and IPinfo bills Core overage at $0.34 per 1,000 past 150,000 included lookups. A thousand paid lookups can cost far more than the tokens, so count paid lookups past any free allowance with `--ip-lookups`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --ip-lookups 1000
```

```text
ip lookups: 1000 ($0.3000 in ip lookup fees)
estimated cost: $0.3015
```

The rate is `ip_lookup_price_per_1k_usd` in `router.json` (0.3 by default; set your provider's per-1,000 rate at your volume, or `null`/`0` if lookups are free). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline makes the same lookups, so the saving still measures routing alone, and ip lookup and fx fees stack when a visitor is located and then priced in their own currency. The log records `ip_lookups` and `ip_lookup_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals ip lookups and their fees.

### News API call fees

A research or monitoring agent that pulls headlines through a hosted news API pays per call, apart from the chat tokens summarising them and apart from any IP lookup for the same reader: mediastack lists Standard at $24.99 a month for 10,000 calls ($2.50 per 1,000) and NewsAPI bills Business at $449 for 250,000 requests ($1.80 per 1,000), while the free plans are usually development-only or delayed. A few hundred paid calls can cost far more than the tokens, so count paid calls past any free allowance with `--news-calls`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --news-calls 400
```

```text
news calls: 400 ($1.0000 in news fees)
estimated cost: $1.0015
```

The rate is `news_price_per_1k_usd` in `router.json` (2.5 by default; set your provider's per-1,000 rate at your volume, or `null`/`0` if calls are free). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline makes the same calls, so the saving still measures routing alone, and news and ip lookup fees stack when headlines are localised for a reader. The log records `news_calls` and `news_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals news calls and their fees.

### CAPTCHA solve fees

A web agent that has to get past a CAPTCHA challenge on a site it is allowed to use pays per successful solve, apart from the chat tokens planning the task, apart from browser minutes and proxy traffic, and apart from any news call for the same task: CapSolver lists reCAPTCHA v2 at $0.80 per 1,000 solves, v3 at $1.00 and Cloudflare Turnstile at $1.20, while 2Captcha lists reCAPTCHA v2 at $1 to $2.99 per 1,000. Unsolved challenges are not charged, so count successful solves only with `--captcha-solves`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --captcha-solves 1000
```

```text
captcha solves: 1000 ($0.8000 in captcha fees)
estimated cost: $0.8015
```

The rate is `captcha_price_per_1k_usd` in `router.json` (0.8 by default; set your provider's per-1,000 rate for the challenge type you hit, or `null`/`0` if solves are free). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline needs the same solves, so the saving still measures routing alone, and captcha and news fees stack when a task reads headlines behind a challenge. The log records `captcha_solves` and `captcha_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals captcha solves and their fees.

### Market data fees

A finance agent pulling quotes or fundamentals pays its market data provider per API call, apart from the chat tokens reading the numbers and apart from any news call for the same task: entry plans work out around $0.29 to $0.50 per 1,000 calls (FMP Starter about $0.29, Alpha Vantage about $0.50), with free tiers capped at a few calls a minute or 25 a day. Count paid calls past any free allowance, not rows returned, with `--market-data-calls`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --market-data-calls 1000
```

```text
market data calls: 1000 ($0.5000 in market data fees)
estimated cost: $0.5015
```

The rate is `market_data_price_per_1k_usd` in `router.json` (0.5 by default; set your provider's per-1,000 rate at your volume, or `null`/`0` if calls are free). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline makes the same calls, so the saving still measures routing alone, and market data and captcha fees stack when a quote sits behind a challenge. The log records `market_data_calls` and `market_data_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals market data calls and their fees.

### Egress fees

An agent that ships files, media or datasets out of a cloud account pays egress per gigabyte sent to the internet, apart from the chat tokens preparing them and apart from any proxy traffic fetching inputs: AWS lists $0.09 per GB for the first 10 TB a month after a 100 GB free allowance, Azure $0.087 and Google Cloud $0.12, while Cloudflare R2 charges nothing. Count paid gigabytes past any free allowance, fractional gigabytes pro rata, with `--egress-gb`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --egress-gb 10
```

```text
egress traffic: 10.0 GB ($0.9000 in egress fees)
estimated cost: $0.9015
```

The rate is `egress_price_per_gb_usd` in `router.json` (0.09 by default; set your cloud's per-GB rate at your volume, or `null`/`0` if egress is free). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline ships the same gigabytes, so the saving still measures routing alone, and egress and market data fees stack when a finance report is delivered out of the cloud account. The log records `egress_gb` and `egress_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals egress traffic and its fees.

### Serverless function fees

An agent backend running as serverless functions pays for duration times memory, apart from the chat tokens and apart from any egress shipping its output: AWS Lambda lists $0.0000166667 per GB-second on x86 (about 20% less on Arm), after a free tier of 400,000 GB-seconds and 1M requests a month, so a 1 GB function running for a minute costs about $0.001 before any model call. Count paid GB-seconds past any free allowance, fractional GB-seconds pro rata, with `--function-gb-seconds`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --function-gb-seconds 60000
```

```text
function time: 60000.0 GB-seconds ($1.0000 in function fees)
estimated cost: $1.0015
```

The rate is `function_price_per_1m_gb_seconds_usd` in `router.json` (16.666667 by default; set your platform's per-1M GB-second rate, or `null`/`0` if functions are free or self-hosted). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline runs the same function time, so the saving still measures routing alone, and function and egress fees stack when a backend job ships its output out of the cloud account. The log records `function_gb_seconds` and `function_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals function time and its fees.

### Object storage fees

An agent that keeps files, media or datasets in object storage pays rent per GB-month, apart from the chat tokens, apart from any function time producing them and apart from any egress shipping them out: AWS S3 Standard lists $0.023 per GB-month for the first 50 TB a month, Google Cloud Storage about $0.020 and Azure Blob Hot $0.0208, so keeping 100 GB for a month costs $2.30 before any model call. Count paid GB-months past any free allowance, one GB kept for half a month being half a GB-month, fractional pro rata, with `--storage-gb-months`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --storage-gb-months 100
```

```text
object storage: 100.0 GB-months ($2.3000 in storage fees)
estimated cost: $2.3015
```

The rate is `storage_price_per_gb_month_usd` in `router.json` (0.023 by default; set your provider's per-GB-month rate at your volume and storage class, or `null`/`0` if storage is free or local). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline keeps the same gigabytes, so the saving still measures routing alone, and storage and function fees stack when a backend job keeps its output in a bucket. The log records `storage_gb_months` and `storage_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals object storage and its fees.

### API gateway fees

An agent behind a managed API gateway pays per request received, apart from the chat tokens, apart from any function time handling them and apart from any storage or egress behind them: AWS API Gateway lists $3.50 per million REST API requests for the first 333 million a month and $1.00 per million for HTTP APIs, after a free tier of one million calls a month for 12 months, so a million paid REST requests cost $3.50 before any model call. Count paid requests past any free allowance with `--api-gateway-requests`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --api-gateway-requests 1000000
```

```text
api gateway: 1000000 requests ($3.5000 in gateway fees)
estimated cost: $3.5015
```

The rate is `api_gateway_price_per_1m_requests_usd` in `router.json` (3.5 by default; set 1.0 for HTTP APIs, your provider's per-million rate at your volume, or `null`/`0` if the gateway is free or self-hosted). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline receives the same requests, so the saving still measures routing alone, and gateway and storage fees stack when an endpoint keeps its output in a bucket. The log records `api_gateway_requests` and `api_gateway_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals gateway requests and their fees.

### Message queue fees

An agent that dispatches work through a managed message queue pays per queue request, apart from the chat tokens and apart from any gateway or function handling the job: AWS SQS lists $0.40 per million standard queue requests and $0.50 per million for FIFO queues, after one million free requests a month, and every send, receive and delete counts as a request, with each 64 KB chunk of a payload counting again, so one delivered message usually bills three requests before any model call. Count paid requests past any free allowance with `--queue-requests`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --queue-requests 2500000
```

```text
message queue: 2500000 requests ($1.0000 in queue fees)
estimated cost: $1.0015
```

The rate is `queue_price_per_1m_requests_usd` in `router.json` (0.4 by default; set 0.5 for FIFO queues, your provider's per-million rate at your volume, or `null`/`0` if the queue is free or self-hosted). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline makes the same queue requests, so the saving still measures routing alone, and queue and gateway fees stack when requests arrive through a gateway and are dispatched to workers. The log records `queue_requests` and `queue_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals queue requests and their fees.

### Log ingestion fees

An agent that logs its runs to a hosted log service pays per gigabyte ingested, apart from the chat tokens and apart from any queue or function doing the work: AWS CloudWatch Logs lists $0.50 per GB ingested in the Standard class and $0.25 per GB in Infrequent Access, after 5 GB free a month, billed on the uncompressed bytes written, so verbose agent traces can cost more to log than to run. Count paid gigabytes past any free allowance, fractional gigabytes pro rata, with `--log-gb`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --log-gb 2
```

```text
log ingestion: 2.0 GB ($1.0000 in log fees)
estimated cost: $1.0015
```

The rate is `log_ingestion_price_per_gb_usd` in `router.json` (0.5 by default; set 0.25 for Infrequent Access, your provider's per-GB rate, or `null`/`0` if logs are free or self-hosted). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline logs the same gigabytes, so the saving still measures routing alone, and log and queue fees stack when dispatched jobs log their traces. The log records `log_gb` and `log_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals log ingestion and its fees.

### Database write fees

An agent that keeps its state or memory in a hosted database pays per write, apart from the chat tokens and apart from any logs it writes: AWS DynamoDB on-demand lists $0.625 per million write request units in us-east-1 (one unit per write up to 1 KB, index writes counted again, transactional writes double) and $0.125 per million read request units, so a chatty agent saving every step can spend more on writes than on tokens. Count paid write units past any free allowance, whole units only, with `--db-write-units`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --db-write-units 1600000
```

```text
database writes: 1600000 units ($1.0000 in database write fees)
estimated cost: $1.0015
```

The rate is `db_write_price_per_1m_units_usd` in `router.json` (0.625 by default; set your provider's per-million write rate, or `null`/`0` if the database is free or self-hosted). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline makes the same writes, so the saving still measures routing alone, and database write and log fees stack when a run saves state and logs its traces. The log records `db_write_units` and `db_write_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals database write units and their fees.

### Database read fees

Reading that state back pays per read too, apart from the chat tokens and apart from the writes that saved it: AWS DynamoDB on-demand lists $0.125 per million read request units in us-east-1 (one unit per strongly consistent read up to 4 KB, half a unit eventually consistent, two units transactional), so an agent that reloads its memory every step pays on reads as well as writes. Count paid read units past any free allowance, fractional units included since eventual reads bill half, with `--db-read-units`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --db-read-units 8000000
```

```text
database reads: 8000000.0 units ($1.0000 in database read fees)
estimated cost: $1.0015
```

The rate is `db_read_price_per_1m_units_usd` in `router.json` (0.125 by default; set your provider's per-million read rate, or `null`/`0` if the database is free or self-hosted). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline makes the same reads, so the saving still measures routing alone, and database read and write fees stack when a run reloads state and saves it again. The log records `db_read_units` and `db_read_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals database read units and their fees.

### DNS query fees

Every hostname an agent looks up can bill per query, apart from the chat tokens and apart from the database reads behind the service: AWS Route 53 lists $0.40 per million standard queries for the first billion a month ($0.20 after, latency routing $0.60, geolocation $0.70), while alias queries to AWS resources and private-zone queries are free, so an agent resolving service names all day pays on lookups as well as reads. Count paid queries only, whole queries only, with `--dns-queries`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --dns-queries 2500000
```

```text
dns queries: 2500000 queries ($1.0000 in dns fees)
estimated cost: $1.0015
```

The rate is `dns_price_per_1m_queries_usd` in `router.json` (0.4 by default; set your provider's per-million query rate, or `null`/`0` if DNS is free). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline makes the same queries, so the saving still measures routing alone, and DNS and database read fees stack when a run resolves names and reloads state. The log records `dns_queries` and `dns_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals DNS queries and their fees.

### Event bus fees

Every event an agent publishes to a hosted event bus can bill per event, apart from the chat tokens and apart from the DNS lookups behind the service: AWS EventBridge lists $1.00 per million custom events on a classic bus, each 64 KB chunk of payload billed as one event (a 256 KB event counts as four), while AWS management events are free, so an agent fanning out run events all day pays on publishes as well as lookups. Count paid billed events only, whole events only, with `--event-bus-events`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --event-bus-events 1000000
```

```text
event bus events: 1000000 events ($1.0000 in event bus fees)
estimated cost: $1.0015
```

The rate is `event_bus_price_per_1m_events_usd` in `router.json` (1.0 by default; set your provider's per-million event rate, or `null`/`0` if the bus is free or self-hosted). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline publishes the same events, so the saving still measures routing alone, and event bus and DNS fees stack when a run resolves names and publishes events. The log records `event_bus_events` and `event_bus_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals event bus events and their fees.

### Push notification fees

Every mobile push notification an agent sends its users can bill per delivery, apart from the chat tokens and apart from the event-bus events behind the run: AWS SNS lists $0.50 per million mobile push notifications after the first million a month free, while HTTP deliveries bill $0.60 per million and email $2.00 per 100,000, so an agent pinging users all day pays on deliveries as well as publishes. Count paid notifications past the free allowance only, whole notifications only, with `--push-notifications`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --push-notifications 2000000
```

```text
push notifications: 2000000 notifications ($1.0000 in push fees)
estimated cost: $1.0015
```

The rate is `push_price_per_1m_notifications_usd` in `router.json` (0.5 by default; set your provider's per-million notification rate, or `null`/`0` if push is free). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline sends the same notifications, so the saving still measures routing alone, and push and event bus fees stack when a run publishes events and pings users. The log records `push_notifications` and `push_notification_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals push notifications and their fees.

### WAF request fees

Every web request in front of an agent can bill for firewall inspection, apart from the chat tokens and apart from the push notifications behind the run: AWS WAF lists $0.60 per million requests its web ACLs inspect, allowed or blocked alike, while premium protections add $5.00 per million, so a public agent endpoint pays on inspected traffic as well as tokens. Count inspected requests only, whole requests only, with `--waf-requests`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --waf-requests 5000000
```

```text
waf requests: 5000000 requests ($3.0000 in waf fees)
estimated cost: $3.0015
```

The rate is `waf_price_per_1m_requests_usd` in `router.json` (0.6 by default; set 5.6 for premium-inspected requests, your provider's per-million rate, or `null`/`0` if there is no firewall fee). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline inspects the same requests, so the saving still measures routing alone, and WAF and push fees stack when a run serves traffic and pings users. The log records `waf_requests` and `waf_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals WAF requests and their fees.

### Workflow transition fees

Every step an agent workflow runs can bill per state transition, apart from the chat tokens and apart from the firewall inspection in front of the run: AWS Step Functions Standard lists $0.025 per 1,000 state transitions ($25.00 per million) after 4,000 free a month, with each retry counting again, so a long orchestrated run pays on steps as well as tokens. Count paid transitions past the free allowance only, whole transitions only, with `--workflow-transitions`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --workflow-transitions 40000
```

```text
workflow transitions: 40000 transitions ($1.0000 in workflow fees)
estimated cost: $1.0015
```

The rate is `workflow_price_per_1m_transitions_usd` in `router.json` (25.0 by default; set your provider's per-million transition rate, or `null`/`0` if orchestration is free or self-hosted). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline runs the same transitions, so the saving still measures routing alone, and workflow and WAF fees stack when a run is orchestrated and serves traffic. The log records `workflow_transitions` and `workflow_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals workflow transitions and their fees.

### Storage write request fees

Every object an agent writes to hosted storage can bill per write request, apart from the chat tokens, apart from the workflow steps in the run and apart from the storage rent for keeping the objects: AWS S3 Standard lists $0.005 per 1,000 PUT, COPY, POST and LIST requests ($5.00 per million), while GET reads list far less at $0.0004 per 1,000, so an agent writing many small files pays on writes as well as tokens. Count write requests only, whole requests only, with `--storage-write-requests`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --storage-write-requests 200000
```

```text
storage write requests: 200000 requests ($1.0000 in storage write fees)
estimated cost: $1.0015
```

The rate is `storage_write_price_per_1m_requests_usd` in `router.json` (5.0 by default; set your provider's per-million write rate, or `null`/`0` if writes are free or local). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline writes the same objects, so the saving still measures routing alone, and storage write and workflow fees stack when an orchestrated run writes its outputs. The log records `storage_write_requests` and `storage_write_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals storage write requests and their fees.

### Storage read request fees

Every object an agent reads from hosted storage can bill per read request, apart from the chat tokens, apart from the write requests that stored the objects and apart from the storage rent for keeping them: AWS S3 Standard lists $0.0004 per 1,000 GET and other read requests ($0.40 per million), against $0.005 per 1,000 PUT, COPY, POST and LIST writes, and DELETE requests are free, so an agent reloading many small files, checkpoints or dataset shards pays on reads as well as tokens. Count read requests only, whole requests only, with `--storage-read-requests`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --storage-read-requests 2500000
```

```text
storage read requests: 2500000 requests ($1.0000 in storage read fees)
estimated cost: $1.0015
```

The rate is `storage_read_price_per_1m_requests_usd` in `router.json` (0.4 by default; set your provider's per-million read rate, or `null`/`0` if reads are free or local). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline reads the same objects, so the saving still measures routing alone, and storage read and write fees stack when a run reads its inputs and writes its outputs. The log records `storage_read_requests` and `storage_read_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals storage read requests and their fees.

### Function request fees

Every serverless function invocation can bill per request, apart from the chat tokens, apart from the storage reads feeding it and apart from the duration-times-memory meter for how long it runs: AWS Lambda lists $0.20 per million requests on x86 and Arm alike, after one million free requests a month, and every invocation counts, failed ones included, so an agent split into many small function calls pays per call as well as per GB-second. Count paid requests past the free allowance only, whole requests only, with `--function-requests`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --function-requests 5000000
```

```text
function requests: 5000000 requests ($1.0000 in function request fees)
estimated cost: $1.0015
```

The rate is `function_request_price_per_1m_requests_usd` in `router.json` (0.2 by default; set your provider's per-million request rate, or `null`/`0` if invocations are free or self-hosted). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline invokes the same functions, so the saving still measures routing alone, and function request and storage read fees stack when a run is invoked per file it reads. The log records `function_requests` and `function_request_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals function requests and their fees.

### CDN request fees

Every CDN viewer request can bill per request, apart from the chat tokens, apart from the function invocations behind it and apart from the per-GB egress meter for the bytes delivered: AWS CloudFront lists $0.0100 per 10,000 HTTPS requests for US viewers ($1.00 per million; plain HTTP is $0.0075 per 10,000 and HTTPS in Europe $0.0120), after ten million free requests a month, and every viewer request counts, cache hit or miss alike, so an agent serving many small files or API responses through a CDN pays per request as well as per GB. Count paid requests past the free allowance only, whole requests only, with `--cdn-requests`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --cdn-requests 1000000
```

```text
cdn requests: 1000000 requests ($1.0000 in cdn request fees)
estimated cost: $1.0015
```

The rate is `cdn_request_price_per_1m_requests_usd` in `router.json` (1.0 by default; set 0.75 for plain HTTP in the US or 1.2 for HTTPS in Europe, or `null`/`0` if requests are free or there is no CDN). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline serves the same viewer requests, so the saving still measures routing alone, and CDN and function request fees stack when each viewer request invokes a function behind the CDN. The log records `cdn_requests` and `cdn_request_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals CDN requests and their fees.

### Load balancer fees

A load balancer bills for every hour or partial hour it exists, apart from the chat tokens, apart from the CDN requests in front of it and apart from the capacity units for its traffic: AWS lists $0.0225 per Application or Network Load Balancer hour in us-east-1, about $16.43 a month before a single request, plus $0.008 per LCU-hour on an Application Load Balancer for the traffic itself, so an agent behind a load balancer pays the hourly rent even when it is idle. Count whole billed hours only, rounding partial hours up, with `--load-balancer-hours`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --load-balancer-hours 40
```

```text
load balancer hours: 40 hours ($0.9000 in load balancer fees)
estimated cost: $0.9015
```

The rate is `load_balancer_price_per_hour_usd` in `router.json` (0.0225 by default; set your provider's hourly rate, or `null`/`0` if there is no load balancer). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline runs behind the same load balancer, so the saving still measures routing alone, and load balancer and CDN request fees stack when viewer requests arrive through both. The log records `load_balancer_hours` and `load_balancer_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals load balancer hours and their fees.

### NAT gateway fees

A NAT gateway bills for every hour or partial hour it exists, apart from the chat tokens and apart from the data it processes: AWS lists $0.045 per NAT gateway hour in us-east-1, about $32.85 a month before a single byte, plus $0.045 per GB processed in either direction, so an agent in a private subnet calling a model API through a NAT gateway pays the hourly rent even when it is idle. Count whole billed hours only, rounding partial hours up, with `--nat-gateway-hours`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --nat-gateway-hours 20
```

```text
NAT gateway hours: 20 hours ($0.9000 in NAT gateway fees)
estimated cost: $0.9015
```

The rate is `nat_gateway_price_per_hour_usd` in `router.json` (0.045 by default; set your provider's hourly rate, or `null`/`0` if there is no NAT gateway). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline runs behind the same NAT gateway, so the saving still measures routing alone, and NAT gateway and load balancer fees stack when traffic passes through both. The log records `nat_gateway_hours` and `nat_gateway_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals NAT gateway hours and their fees.

### Public IPv4 address fees

A public IPv4 address bills for every hour it is held, in use or idle, apart from the chat tokens and apart from the NAT gateway or load balancer using it: AWS lists $0.005 per public IPv4 address hour, about $3.65 a month per address, the same whether it is attached to a resource or sitting idle as a forgotten Elastic IP, so an agent with a public address pays the hourly rent even when it is idle. Count whole billed address-hours only, rounding partial hours up, with `--public-ipv4-hours`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --public-ipv4-hours 180
```

```text
public IPv4 hours: 180 hours ($0.9000 in public IPv4 fees)
estimated cost: $0.9015
```

The rate is `public_ipv4_price_per_hour_usd` in `router.json` (0.005 by default; set your provider's hourly rate, or `null`/`0` if there is no public IPv4 address). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline holds the same public IPv4 address, so the saving still measures routing alone, and public IPv4 and NAT gateway fees stack when the gateway holds the address. The log records `public_ipv4_hours` and `public_ipv4_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals public IPv4 hours and their fees.

### VPN connection fees

A site-to-site VPN connection bills for every hour it is up, traffic or not, apart from the chat tokens and apart from the public IPv4 addresses on its two tunnels: AWS lists $0.05 per VPN connection hour, about $36.50 a month, with a partial hour billed as a full one, so an agent reaching private systems over a VPN pays the hourly rent even when no traffic crosses it. Count whole billed connection-hours only, rounding partial hours up, with `--vpn-connection-hours`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --vpn-connection-hours 18
```

```text
VPN connection hours: 18 hours ($0.9000 in VPN connection fees)
estimated cost: $0.9015
```

The rate is `vpn_connection_price_per_hour_usd` in `router.json` (0.05 by default; set your provider's hourly rate, 0.6 for a 5 Gbps connection, or `null`/`0` if there is no VPN connection). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline uses the same VPN connection, so the saving still measures routing alone, and VPN connection and public IPv4 fees stack when the tunnels hold public addresses. The log records `vpn_connection_hours` and `vpn_connection_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals VPN connection hours and their fees.

### VPC endpoint fees

An interface VPC endpoint (AWS PrivateLink) bills for every hour it stays provisioned in each Availability Zone, traffic or not, apart from the chat tokens and apart from the VPN or NAT path beside it: AWS lists $0.01 per endpoint per AZ-hour, about $7.30 a month per AZ, with a partial hour billed as a full one, so an agent reaching private model or service endpoints pays the hourly rent in every AZ even when no traffic crosses it. Count whole billed endpoint-AZ-hours only, rounding partial hours up and counting each AZ separately, with `--vpc-endpoint-hours`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --vpc-endpoint-hours 90
```

```text
VPC endpoint hours: 90 hours ($0.9000 in VPC endpoint fees)
estimated cost: $0.9015
```

The rate is `vpc_endpoint_price_per_hour_usd` in `router.json` (0.01 by default; set your provider's hourly rate, or `null`/`0` if there is no interface endpoint). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline uses the same endpoint, so the saving still measures routing alone, and VPC endpoint and VPN connection fees stack when both paths are provisioned. The log records `vpc_endpoint_hours` and `vpc_endpoint_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals VPC endpoint hours and their fees.

### Transit gateway attachment fees

A transit gateway attachment (AWS Transit Gateway) bills for every hour each VPC, VPN, Direct Connect or peering attachment exists, traffic or not, apart from the chat tokens and apart from the VPC endpoint or VPN beside it: AWS lists $0.05 per attachment-hour, about $36.50 a month per attachment, with a partial hour billed as a full one, so an agent whose traffic crosses a hub-and-spoke network pays the hourly rent for every attachment even when nothing flows, on top of the per-GB data processing fee. Count whole billed attachment-hours only, rounding partial hours up and counting each attachment separately, with `--transit-gateway-attachment-hours`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --transit-gateway-attachment-hours 18
```

```text
transit gateway attachment hours: 18 hours ($0.9000 in transit gateway attachment fees)
estimated cost: $0.9015
```

The rate is `transit_gateway_attachment_price_per_hour_usd` in `router.json` (0.05 by default; set your provider's hourly rate, or `null`/`0` if there is no transit gateway attachment). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline uses the same attachments, so the saving still measures routing alone, and transit gateway attachment and VPC endpoint fees stack when both are provisioned. The log records `transit_gateway_attachment_hours` and `transit_gateway_attachment_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals transit gateway attachment hours and their fees.

### EKS cluster fees

A managed Kubernetes cluster (AWS EKS) bills for every hour its control plane exists, pods or not, apart from the chat tokens and apart from the worker nodes and transit gateway attachments beside it: AWS lists $0.10 per cluster-hour in standard support, about $73 a month per cluster, with a partial hour billed as a full one, so an agent running on Kubernetes pays the hourly control-plane rent for every cluster and environment even when nothing is scheduled. Count whole billed cluster-hours only, rounding partial hours up and counting each cluster separately, with `--eks-cluster-hours`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --eks-cluster-hours 9
```

```text
EKS cluster hours: 9 hours ($0.9000 in EKS cluster fees)
estimated cost: $0.9015
```

The rate is `eks_cluster_price_per_hour_usd` in `router.json` (0.1 by default; set your provider's hourly rate, 0.6 for a cluster in extended support, or `null`/`0` if there is no managed cluster). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline uses the same cluster, so the saving still measures routing alone, and EKS cluster and transit gateway attachment fees stack when both are provisioned. The log records `eks_cluster_hours` and `eks_cluster_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals EKS cluster hours and their fees.

### Stored secret fees

A stored secret (AWS Secrets Manager) bills for every month it exists, read or not, apart from the chat tokens and apart from the EKS clusters beside it: AWS lists $0.40 per secret per month, prorated by the hour for part months, with each replica billed as a separate secret, so an agent holding API keys and database passwords for every environment and region pays the monthly rent even when nothing reads them. Count billed secret-months, prorating part months (2.25 below is nine secrets for a quarter of a month, or the same total any other way) and counting each replica separately, with `--secret-months`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --secret-months 2.25
```

```text
Stored secrets: 2.25 secret-months ($0.9000 in stored secret fees)
estimated cost: $0.9015
```

The rate is `secret_price_per_month_usd` in `router.json` (0.4 by default; set your provider's monthly rate, or `null`/`0` if there are no stored secrets). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline uses the same secrets, so the saving still measures routing alone, and stored secret and EKS cluster fees stack when both are provisioned. The log records `secret_months` and `secret_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals secret-months and their fees.

### KMS key fees

A customer managed encryption key (AWS KMS) bills for every month it exists, used or not, apart from the chat tokens and apart from the stored secrets beside it: AWS lists $1 per key per month, prorated hourly, with each replica billed separately and each of the first two rotations adding another $1 a month, plus $0.03 per 10,000 requests after 20,000 free a month, so an agent encrypting its stored data with its own keys in every environment and region pays the monthly key rent even when nothing is encrypted or decrypted. Count billed key-months, prorating part months (0.9 below is nine keys for a tenth of a month, or the same total any other way) and counting each key, replica and billed rotation separately, with `--kms-key-months`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --kms-key-months 0.9
```

```text
KMS keys: 0.9 key-months ($0.9000 in KMS key fees)
estimated cost: $0.9015
```

The rate is `kms_key_price_per_month_usd` in `router.json` (1.0 by default; set your provider's monthly rate, or `null`/`0` if there are no customer managed keys). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline uses the same keys, so the saving still measures routing alone, and KMS key and stored secret fees stack when both are provisioned. The log records `kms_key_months` and `kms_key_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals key-months and their fees.

### DNS hosted zone fees

A DNS hosted zone (AWS Route 53) bills for every month it exists, queried or not, apart from the chat tokens and apart from the DNS queries beside it: AWS lists $0.50 per standard hosted zone per month for the first 25 zones and $0.10 for each additional zone, and the monthly price is not prorated for partial months, so an agent keeping a public zone per domain and a private zone per environment pays the monthly zone rent even when no query arrives. Count whole billed zone-months, counting public and private zones separately, with `--hosted-zone-months`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --hosted-zone-months 2
```

```text
DNS hosted zones: 2 zone-months ($1.0000 in hosted zone fees)
estimated cost: $1.0015
```

The rate is `hosted_zone_price_per_month_usd` in `router.json` (0.5 by default; set 0.10 for zones past the first 25, your provider's monthly rate, or `null`/`0` if there are no hosted zones). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline uses the same zones, so the saving still measures routing alone, and hosted zone and KMS key fees stack when both are provisioned. The log records `hosted_zone_months` and `hosted_zone_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals zone-months and their fees.

### Block volume fees

A block volume (AWS EBS) bills for the size provisioned, whether the space is used or the volume is even attached, apart from the chat tokens and apart from the object storage beside it: AWS lists $0.08 per GB-month for gp3 in us-east-1, $0.10 for gp2 and $0.125 for io2, so an agent keeping a disk per environment pays the monthly volume rent even when nothing is written. Count billed GB-months, prorating part months and counting each volume separately, with `--volume-gb-months`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --volume-gb-months 12.5
```

```text
Block volumes: 12.5 GB-months ($1.0000 in block volume fees)
estimated cost: $1.0015
```

The rate is `volume_price_per_gb_month_usd` in `router.json` (0.08 by default; set 0.10 for gp2, 0.125 for io2, your provider's per-GB-month rate, or `null`/`0` if there are no block volumes). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline uses the same volumes, so the saving still measures routing alone, and block volume and hosted zone fees stack when both are provisioned. The log records `volume_gb_months` and `volume_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals GB-months and their fees.

### Disk snapshot fees

A disk snapshot (AWS EBS) bills for the snapshot data stored, apart from the chat tokens and apart from the live volume beside it: AWS lists $0.05 per GB-month in the standard tier, stored incrementally so only changed blocks count, and $0.0125 per GB-month in the archive tier, which stores a full copy with a 90-day minimum, so an agent keeping daily backups of its environment disk pays the monthly snapshot rent even after the volume itself is deleted. Count billed GB-months of stored snapshot data, prorating part months, with `--snapshot-gb-months`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --snapshot-gb-months 20
```

```text
Disk snapshots: 20.0 GB-months ($1.0000 in disk snapshot fees)
estimated cost: $1.0015
```

The rate is `snapshot_price_per_gb_month_usd` in `router.json` (0.05 by default; set 0.0125 for the archive tier, your provider's per-GB-month rate, or `null`/`0` if there are no snapshots). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline keeps the same snapshots, so the saving still measures routing alone, and disk snapshot and block volume fees stack when both are provisioned. The log records `snapshot_gb_months` and `snapshot_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals GB-months and their fees.

### Shared file storage fees

Shared file storage (AWS EFS) bills for the data stored on a file system several machines mount at once, apart from the chat tokens and apart from the volumes and snapshots beside it: AWS lists $0.30 per GB-month for Standard storage in us-east-1, $0.16 per GB-month for One Zone, $0.016 for Infrequent Access with Elastic throughput and $0.008 for Archive, so an agent team sharing one workspace directory pays the monthly file storage rent whether anything mounts it or not, at about thirteen times the object storage rate. Count billed GB-months of stored file data, prorating part months, with `--file-storage-gb-months`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --file-storage-gb-months 3
```

```text
Shared file storage: 3.0 GB-months ($0.9000 in shared file storage fees)
estimated cost: $0.9015
```

The rate is `file_storage_price_per_gb_month_usd` in `router.json` (0.3 by default; set 0.16 for One Zone, 0.016 for Infrequent Access, your provider's per-GB-month rate, or `null`/`0` if there is no shared file storage). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline keeps the same file storage, so the saving still measures routing alone, and shared file storage and disk snapshot fees stack when both are provisioned. The log records `file_storage_gb_months` and `file_storage_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals GB-months and their fees.

### Container registry storage fees

Container registry storage (AWS ECR) bills for the image layers stored in a private registry, apart from the chat tokens and apart from the file storage beside it: AWS lists $0.10 per GB-month for Standard storage, and $0.04 per GB-month for Archive with a 90-day minimum and $0.03 per GB to retrieve, so an agent keeping every image it ever pushed pays the monthly registry rent whether anything pulls those images or not. Count billed GB-months of stored image layers, prorating part months and counting only paid GB-months past any free allowance, with `--registry-storage-gb-months`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --registry-storage-gb-months 9
```

```text
Container registry storage: 9.0 GB-months ($0.9000 in container registry storage fees)
estimated cost: $0.9015
```

The rate is `registry_storage_price_per_gb_month_usd` in `router.json` (0.1 by default; set 0.04 for Archive, your provider's per-GB-month rate, or `null`/`0` if there is no registry storage). Like the flat search fees, the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the chat token count is unknown, and it counts toward the monthly budget. The always-strong baseline keeps the same registry storage, so the saving still measures routing alone, and container registry storage and shared file storage fees stack when both are provisioned. The log records `registry_storage_gb_months` and `registry_storage_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals GB-months and their fees.

### Code execution fees

Hosted code execution rents a container by time, not tokens: OpenAI lists $0.03 per 20-minute 1 GB session ($0.09 per hour, larger containers cost more) and Anthropic $0.05 per container-hour after a free monthly allowance, both with a 5-minute minimum per session. For a short analysis job the container can cost more than the tokens, so count the minutes a task will run code with `--code-execution-minutes`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --code-execution-minutes 20
```

```text
code execution: 20 minutes (20 billed, $0.0300 in container fees)
estimated cost: $0.0315
```

The rate is `code_execution_price_per_hour_usd` in `router.json` (0.09 by default; set 0.05 for Anthropic's rate, more for a larger container, or `null`/`0` if execution is free or runs on your own machine). A session under 5 minutes bills as 5, which the log shows as `code_execution_billed_minutes` next to the minutes you passed. Like the search fees it is flat per minute, so the batch discount, service-tier multiplier and data-residency uplift change the token part only, it is owed even when the token count is unknown, and it counts toward the monthly budget. The always-strong baseline pays the same fee, so the saving still measures routing alone, and search and container fees stack when a task runs both. The log records `code_execution_minutes`, `code_execution_billed_minutes` and `code_execution_cost_usd`, `route-batch` takes the flag for every task in the file, and `stats` totals container minutes, billed minutes and their fees.

### Vector storage fees

File search has a second meter besides the per-call fee: the vector store holding your parsed chunks and embeddings rents by size and time, billed whether or not anyone searches. OpenAI lists $0.10 per GB per day with the first 1 GB across all stores free, so a 10 GB handbook index costs about $27 a month before a single search runs. Attribute a period of that rent to a task with `--vector-store-gb` and `--vector-store-days` (days defaults to 1):

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --vector-store-gb 11 --vector-store-days 7
```

```text
vector storage: 11 GB for 7 days (10 billed GB, $7.0000 in storage fees)
estimated cost: $7.0015
```

The rate is `vector_storage_price_per_gb_day_usd` in `router.json` (0.10 by default; set `null`/`0` if storage is free) and the allowance is `vector_storage_free_gb` (1 by default; set `0` or `null` if your provider gives none). Only the excess over the allowance rents. The allowance is account-wide, so pass the total across your stores, and attribute a period's rent once rather than to every task that searches, or the same index gets counted again and again. Like the other flat fees it is unchanged by the batch discount, service-tier multiplier and data-residency uplift, it is owed even when the token count is unknown, and it counts toward the monthly budget. The always-strong baseline pays the same rent, so the saving still measures routing alone, and file-search calls, container time and storage rent stack when a task carries all three. The log records `vector_store_gb`, `vector_store_days`, `vector_store_billed_gb` and `vector_storage_cost_usd`, `route-batch` takes the flags for every task in the file, and `stats` totals billed GB-days and their fees.

### Cache storage fees

Cached reads bill cheap, but an explicit prompt cache also rents by size and time: Gemini lists $1.00 per 1M cached tokens per hour on Flash models and $4.50 on Pro, billed whether or not the cache is read, while implicit caching carries no storage charge. A 500k-token handbook cache kept alive all day can cost more in rent than the reads save, so attribute a period of that rent to a task with `--cache-storage-tokens` and `--cache-storage-hours` (hours defaults to 1):

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --cache-storage-tokens 50000 --cache-storage-hours 2
```

```text
cache storage: 50000 tokens for 2 hours ($0.0750 in cache rent)
estimated cost: $0.0765
```

The rate is per model, `price_per_1m_cache_storage_hour_usd` in `router.json` (the shipped values are 3x each model's input price; a model without one is assumed to bill storage at that multiple, and `null`/`0` means implicit caching with no storage charge). Unlike the other flat fees the always-strong baseline pays the strong model's own storage rate, so keeping a cache on a cheap tier saves rent as well as tokens. The rent is unchanged by the batch discount, service-tier multiplier and data-residency uplift, it is owed even when the token count is unknown, and it counts toward the monthly budget. Attribute a period's rent once rather than to every task that reads the cache, or the same cache gets counted again and again. The log records `cache_storage_tokens`, `cache_storage_hours` and `cache_storage_cost_usd`, `route-batch` takes both flags, `models` lists each declared storage price, and `stats` totals cache token-hours and their rent.

### Per-request fees

Search-grounded models bill every request twice: once for tokens and once flat per call, scaled by how much web context the call pulls in. Perplexity's Sonar lists $5/$8/$12 per 1,000 requests at low/medium/high search context and Sonar Pro $6/$10/$14, charged however short the answer is, so on a short lookup the fee can outweigh the tokens several times over. Price a grounded task with `--search-context-size`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 2000 --search-context-size medium
```

```text
search context: medium ($0.0080 per-request fee)
estimated cost: $0.0095
```

The schedule is per model, `request_fee_per_1k_usd` in `router.json` by context size (the shipped cheap tier uses the Sonar schedule and the stronger tiers the Sonar Pro one; a model without a schedule falls back to Sonar's, a missing size falls back for that size alone, and `null` means no per-request fee). Unlike the other flat fees the always-strong baseline pays the strong model's own fee for the same context size, so a cheap tier saves on the fee as well as the tokens. The fee is unchanged by the batch discount, service-tier multiplier and data-residency uplift, it is owed even when the token count is unknown, and it counts toward the monthly budget. The log records `search_context_size` and `request_fee_cost_usd`, `route-batch` takes the flag for every task, `models` lists each declared schedule, and `stats` counts tasks per context size and totals their fees.

### Data residency pricing

Global routing is the cheap default. Pinning inference to one geography costs more: OpenAI regional processing endpoints add a 10% uplift, and Anthropic US-only inference (`inference_geo`) multiplies every token category, cache reads and writes included, by 1.1. Price a pinned task with `--data-residency`:

```bash
python3 router.py route --task "fix the typo in the README" --tokens 20000 --data-residency
```

```text
data residency: inference pinned to one geography, 1.1x token rate
estimated cost: $0.0165
```

The multiplier is `data_residency_multiplier` in `router.json` (1.1 by default; set `null` or `1` if your provider charges no residency premium). It multiplies the token cost only, so the flat web-search fee is unchanged, and it stacks with cached-input, reasoning, batch and service-tier pricing. The always-strong baseline pays the same uplift, so the saving still measures routing alone. The log records `data_residency` and the multiplier used, `route-batch` takes the flag for every task in the file, and `stats` counts data residency tasks.

### Long-context price cliffs

A big context window does not mean one flat rate. Several providers re-rate the whole request once the prompt passes a size line far below the window: Gemini Pro and Grok double the input rate past 200k prompt tokens, OpenAI does the same past 272k input tokens, output rises 1.5x to 2x, and the higher rate covers every token in the request, not just the ones past the line. A prompt 1% over the line can cost twice a prompt 1% under it. Other models price flat across the full window.

Declare the cliff per model in `router.json` and the estimate applies it whenever the input passes the threshold, cached reads and cache writes included at the input multiplier, reasoning at the output one:

```json
"strong": {
  "name": "strong-model",
  "price_per_1m_input_usd": 3.00,
  "price_per_1m_output_usd": 15.00,
  "long_context_threshold_tokens": 200000,
  "long_context_input_multiplier": 2.0,
  "long_context_output_multiplier": 1.5
}
```

```bash
python3 router.py route --task "refactor the auth module" --input-tokens 210000 --output-tokens 10000 --dry-run
```

```text
long context: input past 200000 tokens, whole request re-rated at 2x input / 1.5x output
estimated cost: $1.4850
```

Leave the threshold out for a flat-priced model, and leave the multipliers out to get the common 2x input / 1.5x output. Without an input/output split, the assumed half of `--tokens` is judged against the threshold. The always-strong baseline is judged against the strong model's own threshold, so routing a huge prompt to a flat-priced cheap tier saves more than the headline rates suggest. The log records `long_context` with the threshold and multipliers, `models` lists each cliff, and `stats` counts long-context tasks.

## How routing works

1. **Hard keywords** (refactor, debug, race condition, security, performance, migrate, production, incident...) send a task to the strong model.
2. **Medium keywords** (update, review, check, investigate, document, explain...) send a task to the medium model, even when it is long: the keyword says the work is ordinary, so length alone cannot push it to the strong model. If your config has no medium model, medium tasks use the default model instead.
3. **Long tasks** (40+ words by default) go to the strong model too.
4. **Easy keywords** (typo, rename, format, comment, readme, sort...) send a task to the cheap model.
5. Everything else is **medium** and goes to the medium model when one is configured, otherwise the **default model** (cheap, unless you change it).

Hard beats medium, and medium beats length. Hard beats easy when both match. Every rule is in `router.json`, so edit the keywords, the word limit, the models, and the prices to match your own setup.

## Configure your own models

Edit `router.json`. The prices shipped are **example values only**, set them to your real prices:

```json
{
  "models": {
    "cheap": {
      "name": "claude-haiku-4-5",
      "price_per_1m_input_usd": 1.00,
      "price_per_1m_output_usd": 5.00
    },
    "medium": {
      "name": "claude-sonnet-4-5",
      "price_per_1m_input_usd": 3.00,
      "price_per_1m_output_usd": 15.00
    },
    "strong": {
      "name": "claude-opus-4-5",
      "price_per_1m_input_usd": 5.00,
      "price_per_1m_output_usd": 25.00
    }
  },
  "default_model": "cheap",
  "long_task_words": 40
}
```

Cost estimates assume half the tokens are input and half are output unless you pass the real split with `--input-tokens` / `--output-tokens` (see above). They are a planning aid, not a bill. Run `stats` weekly and compare with your real provider bill.

## Monthly budget

Set `monthly_budget_usd` in `router.json` and the router stops spending once the cap is reached:

```json
{
  "monthly_budget_usd": 10.0
}
```

A real `route` is refused with a clean error when this month's estimated spend plus the new task's cost would pass the cap, and nothing is logged. At 80% of the cap the route still goes through but prints a warning. Dry runs never spend, so the cap does not apply to them, and `stats` shows the month's spend against the cap. Leave the value out (or `null`) for no cap: that is the default.

## Per-request token cap

Set `max_tokens_per_request` in `router.json` and the router refuses any single request bigger than that, before it is routed or logged:

```json
{
  "max_tokens_per_request": 100000
}
```

A real `route` over the cap is refused with a clean error and exit 1, and nothing is logged. A request exactly at the cap is allowed, and a request with an unknown token count (`--tokens` left out, so 0) is never refused. Dry runs are planning only, so the cap does not apply to them, and `stats` shows the cap. Leave the value out (or `null`) for no cap: that is the default.

## The log

Every `route` call appends one JSON line to `router-log.jsonl`:

```json
{"timestamp": "2026-12-09T05:45:00+00:00", "task": "fix the typo in the README", "difficulty": "easy", "reasons": ["easy keyword: typo"], "model": "cheap-model", "model_key": "cheap", "tokens": 2000, "estimated_cost_usd": 0.0015, "saved_vs_strong_usd": 0.0165}
```

Keep the log in git or back it up, it is your savings record.

## Tests

```bash
python3 -m pytest test_router.py -v
```

601 tests: routing decisions, hard-beats-easy, medium keywords and the long-task rule, the medium model tier and its fallback, cost maths, the input/output token split and cached-input, cache-write (including the one-hour lifetime), reasoning-token, audio-token and image-token pricing, batch-API discount, service-tier, web-search, file-search, rerank, embedding, transcription, speech, video, image-generation, OCR, translation, music-generation, dubbing, sound-effect, avatar-video, browser-session, voice-call (including the ten-second minimum), SMS-segment, email-send, WhatsApp-message, OTP-verification, geocoding-request, identity-check, signature-envelope, shipping-label, tax-transaction, address-validation, email-verification, directions-request, places-search, phone-lookup, proxy-traffic, meeting-bot, screenshot-capture, pdf-document, weather-call, fx-call, ip-lookup, news-call, captcha-solve, market-data-call, egress-traffic, serverless-function, object-storage, api-gateway-request, message-queue-request, log-ingestion, database-write, database-read, dns-query, event-bus-event, push-notification, waf-request, workflow-transition, storage-write-request, storage-read-request, function-request, cdn-request, load-balancer, nat-gateway, public-ipv4, vpn-connection, vpc-endpoint, transit-gateway-attachment, eks-cluster, stored-secret, kms-key, dns-hosted-zone, block-volume, disk-snapshot, shared-file-storage, container-registry-storage, code-execution (including the five-minute minimum) vector-storage fee pricing (including the free allowance) cache-storage rent and per-request fee pricing, the monthly budget cap and its warning, the per-request token cap, context-window and max-output escalation, batch routing from a file, log round-trip, stats and savings, per-model spend breakdown, the fallback chain, JSON output, config validation, and the CLI end to end.

## Limits

- Keyword routing is a heuristic, not intelligence. A task can say "refactor" and still be trivial, or say "fix the typo" and hide a real bug. The router gives you a default, you can always override it.
- Cost estimates depend on the prices you enter and the token counts you pass. Unknown tokens mean unknown cost.
- The router never calls a model, so it cannot know if the chosen model actually succeeded. Pair it with a failure log if you want that signal.

## License

MIT
