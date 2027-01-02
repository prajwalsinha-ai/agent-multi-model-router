#!/usr/bin/env python3
"""agent-multi-model-router: send easy agent tasks to a cheap model,
hard tasks to a strong model, and log what it saved you.

Stdlib only. No API calls, no network. The router only *decides* which
model a task should go to and records the decision; it never calls a
model itself, so it works with any agent setup.

Usage:
    python3 router.py route --task "fix the typo in README" [--tokens 2000]
    python3 router.py route --task "refactor the auth module" --tokens 8000
    python3 router.py route --task "fix the typo in README" --override strong
    python3 router.py route --task "fix the typo in README" --dry-run
    python3 router.py route --task "summarise the 80k-token report" \
        --input-tokens 80000 --output-tokens 4000
    python3 router.py route --task "review the guide" \
        --input-tokens 80000 --cached-input-tokens 64000 \
        --output-tokens 4000
    python3 router.py route --task "translate the changelog" \
        --tokens 2000 --batch-api
    python3 router.py route --task "fix the typo in README" \
        --tokens 2000 --service-tier priority
    python3 router.py route --task "fix the typo in README" \
        --tokens 2000 --data-residency
    python3 router.py route --task "transcribe the call" \
        --input-tokens 10000 --audio-input-tokens 8000 \
        --output-tokens 2000 --audio-output-tokens 1000
    python3 router.py route --task "edit the product photo" \
        --input-tokens 10000 --image-input-tokens 8000 \
        --output-tokens 2000 --image-output-tokens 1000
    python3 router.py route --task "fix the typo in the README" \
        --input-tokens 80000 --cached-input-tokens 64000 \
        --cache-write-input-tokens 8000 --output-tokens 4000
    python3 router.py route --task "what changed in the release" \
        --tokens 2000 --search-context-size medium
    python3 router.py route-batch --file tasks.txt [--tokens 2000]
    python3 router.py route --task "fix the typo in README" --json
    python3 router.py stats [--config router.json] [--log router-log.jsonl] [--json]
    python3 router.py export --format csv [--log router-log.jsonl] [--out log.csv]
    python3 router.py models [--config router.json]
"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone

DEFAULT_CONFIG = "router.json"
DEFAULT_LOG = "router-log.jsonl"

# Difficulty signals. A task is "hard" if it matches a hard keyword or is
# long; "easy" if it matches an easy keyword and is short. A task matching
# a medium keyword is "medium" and goes to the mid-priced model when one
# is configured (otherwise the default model), even when it is long: the
# keyword is an explicit statement that the work is ordinary, so length
# alone must not push it to the strong model.
# Anything with no signal is "medium" and goes to the medium model when
# configured, else the default model.
HARD_KEYWORDS = [
    "refactor", "architect", "design", "debug", "race condition",
    "security", "performance", "migrate", "redesign", "optimise",
    "optimize", "deadlock", "memory leak", "production", "incident",
]
EASY_KEYWORDS = [
    "typo", "rename", "format", "comment", "docstring", "readme",
    "spell", "whitespace", "sort", "lint fix", "bump version",
    "changelog", "add test for", "translate",
]
MEDIUM_KEYWORDS = [
    "update", "review", "check", "investigate", "document", "explain",
    "summarise", "summarize", "improve", "clean up",
]
LONG_TASK_WORDS = 40


def load_config(path):
    """Load router.json. Missing file -> built-in example config."""
    if not os.path.exists(path):
        return default_config()
    with open(path, encoding="utf-8") as f:
        config = json.load(f)
    validate_config(config)
    return config


def default_config():
    return {
        "models": {
            "cheap": {
                "name": "cheap-model",
                "price_per_1m_input_usd": 0.25,
                "price_per_1m_output_usd": 1.25,
                "price_per_1m_cached_input_usd": 0.025,
                "price_per_1m_cache_write_input_usd": 0.3125,
                "price_per_1m_cache_write_1h_input_usd": 0.50,
                "price_per_1m_audio_input_usd": 2.00,
                "price_per_1m_audio_output_usd": 5.00,
                "price_per_1m_image_input_usd": 0.40,
                "price_per_1m_image_output_usd": 2.50,
                "price_per_1m_cache_storage_hour_usd": 0.75,
                "request_fee_per_1k_usd": {
                    "low": 5, "medium": 8, "high": 12},
                # Search-grounded models also bill a flat fee
                # per request on top of tokens, scaled by how
                # much web context the call pulls in (see
                # request_fee_cost).
                # Max output is a separate limit from the context
                # window: a model can read far more than it can
                # write back in one response, and hidden reasoning
                # counts against this cap (see escalate_for_output).
                "max_output_tokens": 16384,
            },
            "medium": {
                "name": "medium-model",
                "price_per_1m_input_usd": 1.00,
                "price_per_1m_output_usd": 5.00,
                "price_per_1m_cached_input_usd": 0.10,
                "price_per_1m_cache_write_input_usd": 1.25,
                "price_per_1m_cache_write_1h_input_usd": 2.00,
                "price_per_1m_audio_input_usd": 8.00,
                "price_per_1m_audio_output_usd": 20.00,
                "price_per_1m_image_input_usd": 1.60,
                "price_per_1m_image_output_usd": 10.00,
                "price_per_1m_cache_storage_hour_usd": 3.00,
                "request_fee_per_1k_usd": {
                    "low": 6, "medium": 10, "high": 14},
                "max_output_tokens": 65536,
            },
            "strong": {
                "name": "strong-model",
                "price_per_1m_input_usd": 3.00,
                "price_per_1m_output_usd": 15.00,
                "price_per_1m_cached_input_usd": 0.30,
                "price_per_1m_cache_write_input_usd": 3.75,
                "price_per_1m_cache_write_1h_input_usd": 6.00,
                "price_per_1m_audio_input_usd": 24.00,
                "price_per_1m_audio_output_usd": 60.00,
                "price_per_1m_image_input_usd": 4.80,
                "price_per_1m_image_output_usd": 30.00,
                "price_per_1m_cache_storage_hour_usd": 9.00,
                "request_fee_per_1k_usd": {
                    "low": 6, "medium": 10, "high": 14},
                "max_output_tokens": 128000,
                # Long-context cliff: past this many input tokens
                # the whole request re-rates (see
                # long_context_rates). Delete for flat pricing.
                "long_context_threshold_tokens": 200000,
                "long_context_input_multiplier": 2.0,
                "long_context_output_multiplier": 1.5,
            },
        },
        "default_model": "cheap",
        "long_task_words": LONG_TASK_WORDS,
        "hard_keywords": HARD_KEYWORDS,
        "easy_keywords": EASY_KEYWORDS,
        "medium_keywords": MEDIUM_KEYWORDS,
        # No cap by default: set a number (USD) to stop routing once
        # this month's estimated spend would pass it.
        "monthly_budget_usd": None,
        # No cap by default: set a whole number of tokens to refuse
        # any single request bigger than that. 0 means "unknown", so
        # an uncounted request is never refused by the cap.
        "max_tokens_per_request": None,
        # Async batch APIs (OpenAI, Anthropic, Google) bill about
        # half the synchronous rate in exchange for results later;
        # some providers discount less, so this is configurable.
        # Set to null or 0 for no batch discount.
        "batch_api_discount_percent": 50,
        # Service tiers price the same model by speed: flex runs
        # slower at about half the standard rate, priority (now
        # also called fast) runs faster at about double. Providers
        # vary by model, so the multipliers are configurable.
        "service_tier_multipliers": {
            "flex": 0.5,
            "standard": 1.0,
            "priority": 2.0,
        },
        # Hosted web search bills per call on top of tokens:
        # OpenAI and Anthropic both list $10 per 1,000 searches
        # (Gemini grounding is $14 after a free allowance), and
        # the retrieved content then bills again as input tokens.
        # Set to null or 0 if your searches are free.
        "web_search_price_per_1k_usd": 10,
        # Hosted file search (retrieval over your own documents)
        # also bills per call on top of tokens: OpenAI lists
        # $2.50 per 1,000 file search calls, and the retrieved
        # chunks then bill again as input tokens. Set to null
        # or 0 if your retrieval carries no per-call fee.
        "file_search_price_per_1k_usd": 2.5,
        # Reranking the retrieved candidates bills per search
        # too: Cohere lists $2.00 per 1,000 searches for its
        # fast reranker and $2.50 for the pro one (one search
        # is a query plus up to 100 documents), and Google's
        # Vertex ranking is $1.00 per 1,000 queries. Set to
        # null or 0 if reranking is free or self-hosted.
        "rerank_price_per_1k_usd": 2.0,
        # Embedding the query (and, when indexing, the corpus)
        # bills per token on its own model, apart from the
        # routed chat model: OpenAI lists $0.02 per 1M tokens
        # for text-embedding-3-small and $0.13 for the large
        # one, Cohere Embed 5 $0.08 fast / $0.12 pro. The
        # batch lane halves the OpenAI rates, like chat. Set
        # to null or 0 if embeddings are free or self-hosted.
        "embedding_price_per_1m_usd": 0.02,
        # Transcribing recorded audio bills by the minute on
        # its own model, apart from the routed chat model:
        # OpenAI lists $0.0045 per minute for its current
        # file transcription model ($0.006 for whisper-1,
        # $0.017 live). Set to null or 0 if transcription is
        # free or self-hosted, or 0.017 for a live lane.
        "transcription_price_per_minute_usd": 0.0045,
        # Speaking text aloud bills per character on its own
        # model, apart from the routed chat model: OpenAI
        # lists $15 per 1M characters for tts-1 and $30 for
        # tts-1-hd (ElevenLabs $40-$80 per 1M). Set to null
        # or 0 if speech is free or self-hosted, or 30 for
        # an HD lane.
        "tts_price_per_1m_characters_usd": 15,
        # Generating video bills by the output second on its
        # own model, apart from the routed chat model: Veo
        # 3.1 Fast lists $0.10 per second at 720p with audio
        # ($0.05 Lite, $0.40 Standard) and Runway Gen-4
        # Turbo $0.05, Gen-4.5 $0.12. Set to null or 0 if
        # video is free or self-hosted, or 0.40 for a
        # flagship lane.
        "video_price_per_second_usd": 0.10,
        # Generating a picture bills per image on its own
        # model, apart from the routed chat model and apart
        # from image tokens in a chat call: Imagen 4 and
        # FLUX list $0.04 per image ($0.02 Fast, $0.06
        # Ultra), Grok Imagine $0.02. Set to null or 0 if
        # image generation is free or self-hosted, or 0.06
        # for an ultra lane.
        "image_generation_price_per_image_usd": 0.04,
        # Reading scanned documents bills per page on its
        # own model, apart from the routed chat model and
        # apart from the tokens the extracted text later
        # bills as input: Mistral OCR lists $4 per 1,000
        # pages for structured markdown ($5 with schema
        # annotations), while plain-text OCR at AWS
        # Textract, Azure Document Intelligence and Google
        # Document AI lists $1.50 per 1,000 pages. Set to
        # null or 0 if OCR is free or self-hosted, or 1.5
        # for a plain-text lane.
        "ocr_price_per_1k_pages_usd": 4,
        # Translating text bills per source character on
        # its own model, apart from the routed chat model
        # and apart from speech characters: Google Cloud
        # Translation lists $20 per 1M characters for its
        # neural model, Azure AI Translator $10, and
        # DeepL $27.50 past its included volume. Set to
        # null or 0 if translation is free or self-hosted,
        # or 10 for a cheaper lane.
        "translation_price_per_1m_characters_usd": 20,
        # Generating music bills per minute of audio on
        # its own model, apart from the routed chat model
        # and apart from speech characters or video
        # seconds: ElevenLabs Music lists $0.15 per
        # minute direct ($0.60 via fal.ai), while Google
        # Lyria lists $0.08 per song. Set to null or 0 if
        # music generation is free or self-hosted, or
        # 0.60 for a hosted lane that rounds up.
        "music_price_per_minute_usd": 0.15,
        # Dubbing bills per billed minute (source minutes
        # times target languages) on its own model, apart
        # from translation characters or speech: ElevenLabs
        # Dubbing v1 lists $0.50 per minute without a
        # watermark ($0.33 with), Dubbing v2 $2.20. Set to
        # null or 0 if dubbing is free or self-hosted, or
        # 2.20 for the expressive lane.
        "dubbing_price_per_minute_usd": 0.50,
        # Sound effects bill per minute of generated audio
        # on their own model, apart from music minutes or
        # speech: ElevenLabs Sound Effects lists $0.12 per
        # minute via its API ($0.002 per second). Set to
        # null or 0 if sound effects are free or
        # self-hosted.
        "sound_effect_price_per_minute_usd": 0.12,
        # Avatar presenter video bills per minute of
        # finished video on its own engine, apart from
        # generated clip seconds or speech: HeyGen lists
        # $0.99 per minute for a standard photo or studio
        # avatar ($0.60 for its cheapest digital twin,
        # $7.20 for the highest-fidelity engine), charged
        # by the actual seconds generated. Set to null or
        # 0 if avatar video is free or self-hosted, or
        # 7.20 for a premium engine.
        "avatar_price_per_minute_usd": 0.99,
        # A hosted browser session rents by time, apart
        # from the tokens driving it or any code container:
        # Steel and Hyperbrowser list $0.10 per browser
        # hour, Browserbase $0.12 on Developer and $0.10
        # on Startup after included hours, with a 1-minute
        # minimum per session. Set to null or 0 if the
        # browser is free or runs on your own machine, or
        # 0.08 for a scale plan.
        "browser_price_per_hour_usd": 0.10,
        # A live voice-agent call bills per minute of
        # call time on its own platform, apart from the
        # chat tokens, transcription or speech a task
        # also pays for: Retell lists $0.07 to $0.31 per
        # minute all in (voice infrastructure $0.055,
        # billed per second, calls under 10 seconds with
        # a greeting billing as 10), while Vapi charges
        # $0.05 per minute hosting plus providers at cost
        # (about $0.08 to $0.13 all in). Set to null or 0
        # if calls are free or self-hosted, or 0.12 for
        # a typical all-in lane with telephony.
        "voice_call_price_per_minute_usd": 0.07,
        # An agent that texts a customer pays per SMS
        # segment on the messaging platform, apart from
        # the chat tokens it also pays for: Twilio lists
        # $0.0083 per 160-character segment in the US
        # (70 characters once an emoji forces UCS-2),
        # plus a carrier fee per segment, so set about
        # 0.0125 for an all-in lane. Set to null or 0 if
        # texts are free or sent another way.
        "sms_price_per_segment_usd": 0.0083,
        # An agent that emails a customer pays per
        # recipient on the sending platform, apart from
        # the chat tokens it also pays for: Amazon SES
        # lists $0.10 per 1,000 recipients a la carte
        # ($0.16 on the Essentials plan new accounts
        # start on), Resend overage is $0.90 per 1,000.
        # Set to null or 0 if email is free or sent
        # another way.
        "email_price_per_1k_usd": 0.10,
        # An agent that messages a customer on WhatsApp
        # pays per delivered message, apart from the chat
        # tokens it also pays for: Meta lists $0.0034 per
        # utility, authentication or service message to
        # North America and $0.025 per marketing message
        # (rates vary by recipient country and category),
        # so set 0.025 for a marketing lane. Set to null
        # or 0 if WhatsApp is free or sent another way.
        "whatsapp_price_per_message_usd": 0.0034,
        # An agent that verifies a user with a one-time
        # code pays per successful verification, on top
        # of the channel fee for sending the code:
        # Twilio Verify lists $0.05 per successful
        # verification plus channel fees (a US SMS adds
        # $0.0083), and failed or expired attempts pay
        # no verification fee. Set to null or 0 if
        # verification is free or done another way.
        "otp_price_per_verification_usd": 0.05,
        # An agent that turns addresses into coordinates
        # (or back) pays per geocoding request, apart
        # from the chat tokens driving it: Google Maps
        # lists $5.00 per 1,000 Geocoding requests in
        # the first paid band (10,000 free a month,
        # cheaper at volume, empty results still bill).
        # Set to null or 0 if geocoding is free or
        # done another way.
        "geocoding_price_per_1k_usd": 5.0,
        # An onboarding agent that checks a government ID
        # against a selfie pays per completed identity
        # check, apart from chat tokens: Stripe Identity
        # lists $1.50 per completed document and selfie
        # verification (first 50 free, a completed check
        # bills whether it verifies or not, an abandoned
        # session does not). Set to null or 0 if identity
        # checks are free or done another way.
        "identity_price_per_check_usd": 1.5,
        # A contract agent that sends documents for
        # e-signature pays per envelope sent, apart from
        # chat tokens: DocuSign's Starter API plan is
        # $50 a month for 40 envelopes ($1.25 each at
        # full use, an envelope counts when sent whether
        # it is signed or not), Dropbox Sign Essentials
        # $75 for 50 requests ($1.50 each). Set to null
        # or 0 if signing is free or done another way.
        "signature_price_per_envelope_usd": 1.25,
        # A fulfilment agent that buys postage through a
        # shipping API pays a platform fee per label,
        # apart from chat tokens and apart from the
        # postage itself: EasyPost charges $0.08 a label
        # after 3,000 free wallet labels a month (and on
        # bring-your-own-carrier accounts), Shippo $0.07
        # after 30 free. Set to null or 0 if labels are
        # free or bought another way.
        "shipping_label_price_per_label_usd": 0.08,
        # A checkout agent that calculates sales tax
        # through a tax API pays per transaction, apart
        # from chat tokens and apart from the tax
        # itself: Stripe Tax lists $0.50 per transaction
        # through its API (10 calculation calls included,
        # then $0.05 a call), or 0.5% of volume on its
        # no-code integrations. Set to null or 0 if tax
        # is calculated free or another way.
        "tax_price_per_transaction_usd": 0.5,
        # A checkout or fulfilment agent that validates
        # postal addresses before shipping pays per
        # validation, apart from chat tokens, geocoding
        # and the shipping label itself: Google Address
        # Validation Pro lists $17 per 1,000 requests
        # after 5,000 free a month (Enterprise $25 per
        # 1,000 after 1,000 free). Set to null or 0 if
        # validation is free, in a free allowance, or
        # done another way.
        "address_validation_price_per_1k_usd": 17.0,
        # An outreach or signup agent that checks email
        # addresses before sending pays per verification,
        # apart from chat tokens and apart from sending
        # the email itself: NeverBounce lists $8 per
        # 1,000 credits pay as you go (ZeroBounce starts
        # at $39 for 2,000). Set to null or 0 if
        # verification is free or done another way.
        "email_verification_price_per_1k_usd": 8.0,
        # A delivery or trip agent that asks a maps
        # platform for a route pays per directions
        # request, apart from chat tokens and apart
        # from geocoding the addresses: Google Compute
        # Routes Essentials lists $5 per 1,000 requests
        # after 10,000 free a month (Pro, with live
        # traffic, $10 per 1,000 after 5,000 free). Set
        # to null or 0 if routing is free, in a free
        # allowance, or done another way.
        "directions_price_per_1k_usd": 5.0,
        # A local-business or trip agent that searches
        # for places pays per places search, apart from
        # chat tokens and apart from geocoding or
        # routing to what it finds: Google Places Text
        # Search and Nearby Search Pro list $32 per
        # 1,000 requests after 5,000 free a month
        # (Enterprise fields $35, reviews $40). Set to
        # null or 0 if searching is free, in a free
        # allowance, or done another way.
        "places_search_price_per_1k_usd": 32.0,
        # An outreach or signup agent that checks a
        # phone number before texting or calling it
        # pays per paid lookup, apart from chat tokens
        # and apart from the message or code itself:
        # Twilio Lookup line type intelligence (line
        # type and carrier) lists $0.008 per request,
        # while basic format/validity lookup is free
        # and extra packages (caller name, line
        # status) bill on top. Set to null or 0 if
        # lookups are free or done another way.
        "phone_lookup_price_per_lookup_usd": 0.008,
        # A scraping or web agent routed through
        # residential proxies pays per gigabyte of
        # traffic, apart from chat tokens and apart
        # from hosted browser minutes: Bright Data
        # lists $8.00 per GB pay as you go for
        # residential traffic, Oxylabs $5.00 per GB
        # on its smallest plan, falling with volume.
        # Fractional gigabytes bill pro rata. Set to
        # null or 0 if traffic is direct, datacentre
        # flat-rate, or proxied another way.
        "proxy_price_per_gb_usd": 8.0,
        # A meeting notetaker agent pays a bot to join
        # and record the call by the hour, apart from
        # chat tokens and apart from transcribing the
        # recording: Recall.ai lists $0.50 per recording
        # hour pay as you go, prorated to the second,
        # with built-in transcription $0.15 an hour on
        # top. Fractional minutes bill pro rata. Set to
        # null or 0 if recording is free or self-hosted.
        "meeting_bot_price_per_hour_usd": 0.5,
        # A visual QA or web agent that captures
        # page screenshots through a hosted API
        # pays per capture, apart from chat tokens
        # and apart from hosted browser minutes:
        # ScreenshotOne Basic lists $17 a month
        # for 2,000 screenshots ($8.50 per 1,000,
        # extras $0.009 each, failed renders not
        # counted), Urlbox Hi-Fi $49 for 5,000
        # ($9.80 per 1,000). Set to null or 0 if
        # captures are free or taken locally.
        "screenshot_price_per_1k_usd": 8.5,
        # A report or invoice agent that renders
        # PDFs through a hosted HTML-to-PDF API
        # pays per document, apart from chat tokens
        # and apart from screenshots of the pages:
        # PDFShift Growth lists $39 a month for
        # 5,000 credits ($7.80 per 1,000, one credit
        # per document up to 5 MB of output),
        # Starter $9 for 500. Set to null or 0 if
        # rendering is free or self-hosted.
        "pdf_price_per_1k_usd": 7.8,
        # A travel or logistics agent that checks
        # forecasts through a hosted weather API
        # pays per call, apart from chat tokens and
        # geocoding: OpenWeather One Call lists
        # 1,000 free calls a day, then $0.0015 per
        # additional call ($1.50 per 1,000). Count
        # paid calls past any free allowance. Set
        # to null or 0 if calls are free.
        "weather_price_per_1k_usd": 1.5,
        # A finance or invoicing agent that converts
        # amounts through a hosted exchange-rate API
        # pays per call, apart from chat tokens and
        # weather checks: Open Exchange Rates lists
        # Developer at $12 a month for 10,000 calls
        # ($1.20 per 1,000), Enterprise $47 for
        # 100,000 ($0.47 per 1,000). Count paid calls
        # past any free allowance. Set to null or 0
        # if calls are free.
        "fx_price_per_1k_usd": 1.2,
        # A fraud, signup or localisation agent that
        # looks up where an IP address sits pays per
        # lookup, apart from chat tokens and any
        # exchange-rate call for the same visitor:
        # MaxMind lists City Plus at $0.0003 a query
        # ($0.30 per 1,000), IPinfo Core overage at
        # $0.34 per 1,000 past 150,000 included.
        # Count paid lookups past any free allowance.
        # Set to null or 0 if lookups are free.
        "ip_lookup_price_per_1k_usd": 0.3,
        # A research or monitoring agent that pulls
        # headlines through a hosted news API pays
        # per call, apart from chat tokens and any
        # IP lookup for the same reader: mediastack
        # lists Standard at $24.99 a month for
        # 10,000 calls ($2.50 per 1,000), NewsAPI
        # Business $449 for 250,000 ($1.80 per
        # 1,000). Count paid calls past any free
        # allowance. Set to null or 0 if free.
        "news_price_per_1k_usd": 2.5,
        # A web agent that has to get past a CAPTCHA
        # challenge on a site it is allowed to use
        # pays per successful solve, apart from chat
        # tokens, browser minutes and proxy traffic:
        # CapSolver lists reCAPTCHA v2 at $0.80 per
        # 1,000 solves, v3 at $1.00 and Cloudflare
        # Turnstile at $1.20, and 2Captcha lists
        # reCAPTCHA v2 at $1 to $2.99 per 1,000.
        # Count successful solves only; unsolved
        # challenges are not charged. Set to null
        # or 0 if solves are free.
        "captcha_price_per_1k_usd": 0.8,
        # A finance agent pulling quotes or
        # fundamentals pays its market data
        # provider per API call, apart from chat
        # tokens and any news call: entry plans
        # work out around $0.29 to $0.50 per
        # 1,000 calls (FMP Starter about $0.29,
        # Alpha Vantage about $0.50), with free
        # tiers capped at a few calls a minute
        # or 25 a day. Count paid calls past any
        # free allowance. Set to null or 0 if
        # calls are free.
        "market_data_price_per_1k_usd": 0.5,
        # An agent that ships files, media or
        # datasets out of a cloud account pays
        # egress per gigabyte sent to the
        # internet, apart from chat tokens and
        # proxy traffic: AWS lists $0.09 per GB
        # for the first 10 TB a month after a
        # 100 GB free allowance, Azure $0.087
        # and Google Cloud $0.12, while
        # Cloudflare R2 charges nothing. Count
        # paid gigabytes past any free
        # allowance, fractional pro rata. Set
        # to null or 0 if egress is free.
        "egress_price_per_gb_usd": 0.09,
        # An agent backend running as serverless
        # functions pays for duration times memory,
        # apart from chat tokens and egress: AWS
        # Lambda lists $0.0000166667 per GB-second
        # on x86 (about 20% less on Arm), after a
        # free tier of 400,000 GB-seconds and 1M
        # requests a month. Count paid GB-seconds
        # past any free allowance, fractional pro
        # rata. Set to null or 0 if functions are
        # free or self-hosted. Price is per 1M
        # GB-seconds.
        "function_price_per_1m_gb_seconds_usd": 16.666667,
        # An agent that keeps files, media or
        # datasets in object storage pays rent
        # per GB-month, apart from chat tokens,
        # function time and egress shipping them
        # out: AWS S3 Standard lists $0.023 per
        # GB-month for the first 50 TB a month,
        # Google Cloud Storage about $0.020 and
        # Azure Blob Hot $0.0208. Count paid
        # GB-months past any free allowance (one
        # GB kept for half a month is half a
        # GB-month), fractional pro rata. Set to
        # null or 0 if storage is free or local.
        "storage_price_per_gb_month_usd": 0.023,
        # An agent behind a managed API gateway
        # pays per request received, apart from
        # chat tokens, function time, storage and
        # egress: AWS API Gateway lists $3.50 per
        # million REST API requests for the first
        # 333 million a month ($1.00 for HTTP
        # APIs), after a free tier of one million
        # calls a month for 12 months. Count paid
        # requests past any free allowance. Set
        # to null or 0 if the gateway is free or
        # self-hosted. Price is per 1M requests.
        "api_gateway_price_per_1m_requests_usd": 3.5,
        # An agent that dispatches work through
        # a managed message queue pays per queue
        # request, apart from chat tokens and
        # any gateway or function handling the
        # job: AWS SQS lists $0.40 per million
        # standard queue requests ($0.50 for
        # FIFO), after one million free requests
        # a month, and every send, receive and
        # delete counts, each 64 KB chunk of a
        # payload counting again. Count paid
        # requests past any free allowance. Set
        # to null or 0 if the queue is free or
        # self-hosted. Price is per 1M requests.
        "queue_price_per_1m_requests_usd": 0.4,
        # An agent that logs its runs to a
        # hosted log service pays per gigabyte
        # ingested, apart from chat tokens and
        # any queue or function doing the work:
        # AWS CloudWatch Logs lists $0.50 per
        # GB ingested in the Standard class
        # ($0.25 in Infrequent Access), after
        # 5 GB free a month, billed on the
        # uncompressed bytes written. Count
        # paid gigabytes past any free
        # allowance, fractional pro rata. Set
        # to null or 0 if logs are free or
        # self-hosted. Price is per GB.
        "log_ingestion_price_per_gb_usd": 0.5,
        # An agent that keeps its state or
        # memory in a hosted database pays per
        # write, apart from chat tokens and any
        # logs it writes: AWS DynamoDB on-demand
        # lists $0.625 per million write request
        # units in us-east-1 (one unit per write
        # up to 1 KB, index writes counted
        # again, transactional writes double),
        # reads at $0.125 per million. Count
        # paid write units past any free
        # allowance, whole units only. Set to
        # null or 0 if the database is free or
        # self-hosted. Price is per 1M units.
        "db_write_price_per_1m_units_usd": 0.625,
        # Reading that state back pays per
        # read too: AWS DynamoDB on-demand
        # lists $0.125 per million read request
        # units in us-east-1 (one unit per
        # strongly consistent read up to 4 KB,
        # half a unit eventually consistent,
        # two units transactional), so an agent
        # that reloads its memory every step
        # pays on reads as well as writes.
        # Count paid read units past any free
        # allowance; fractional units count,
        # since eventual reads bill half. Set
        # to null or 0 if the database is free
        # or self-hosted. Price is per 1M units.
        "db_read_price_per_1m_units_usd": 0.125,
        # Every hostname an agent looks up
        # can bill per DNS query, apart from
        # chat tokens and the database reads
        # behind the service: AWS Route 53
        # lists $0.40 per million standard
        # queries for the first billion a
        # month ($0.20 after, latency routing
        # $0.60, geolocation $0.70), while
        # alias queries to AWS resources and
        # private-zone queries are free.
        # Count paid queries only, whole
        # queries only. Set to null or 0 if
        # DNS is free. Price is per 1M queries.
        "dns_price_per_1m_queries_usd": 0.4,
        # Every event an agent publishes to a
        # hosted event bus can bill per event,
        # apart from chat tokens and DNS:
        # AWS EventBridge lists $1.00 per
        # million custom events on a classic
        # bus, each 64 KB chunk of payload
        # billed as one event, while AWS
        # management events are free. Count
        # paid billed events only (a 256 KB
        # event counts as four), whole events
        # only. Set to null or 0 if the bus
        # is free or self-hosted. Price is
        # per 1M events.
        "event_bus_price_per_1m_events_usd": 1.0,
        # Every mobile push notification an
        # agent sends its users can bill per
        # delivery, apart from chat tokens and
        # event-bus publishes: AWS SNS lists
        # $0.50 per million mobile push
        # notifications after the first million
        # a month free (HTTP deliveries $0.60
        # per million, email $2.00 per 100,000).
        # Count paid notifications past the free
        # allowance only, whole notifications
        # only. Set to null or 0 if push is
        # free. Price is per 1M notifications.
        "push_price_per_1m_notifications_usd": 0.5,
        # Every web request in front of an
        # agent can bill for firewall
        # inspection, apart from chat tokens
        # and push deliveries: AWS WAF lists
        # $0.60 per million requests it
        # inspects, allowed or blocked alike,
        # with premium protections adding
        # $5.00 per million. Count inspected
        # requests only, whole requests only.
        # Set the price to 5.6 for premium
        # requests, or null or 0 if there is
        # no firewall fee. Price is per 1M
        # requests.
        "waf_price_per_1m_requests_usd": 0.6,
        # Every step an agent workflow runs
        # can bill per state transition, apart
        # from chat tokens and firewall
        # inspection: AWS Step Functions
        # Standard lists $0.025 per 1,000
        # state transitions ($25.00 per
        # million) after 4,000 free a month,
        # retries counting again. Count paid
        # transitions past the free allowance
        # only, whole transitions only. Set
        # to null or 0 if orchestration is
        # free or self-hosted. Price is per
        # 1M transitions.
        "workflow_price_per_1m_transitions_usd": 25.0,
        # Every object an agent writes to
        # hosted storage can bill per write
        # request, apart from chat tokens,
        # workflow steps and the storage
        # rent: AWS S3 Standard lists $0.005
        # per 1,000 PUT, COPY, POST and LIST
        # requests ($5.00 per million), with
        # GET reads far cheaper at $0.0004
        # per 1,000. Count write requests
        # only, whole requests only. Set to
        # null or 0 if writes are free or
        # local. Price is per 1M requests.
        "storage_write_price_per_1m_requests_usd": 5.0,
        # Every object an agent reads from
        # hosted storage can bill per read
        # request, apart from chat tokens,
        # storage writes and the storage
        # rent: AWS S3 Standard lists
        # $0.0004 per 1,000 GET and other
        # read requests ($0.40 per million),
        # against $0.005 per 1,000 writes,
        # and DELETE requests are free.
        # Count read requests only, whole
        # requests only. Set to null or 0
        # if reads are free or local. Price
        # is per 1M requests.
        "storage_read_price_per_1m_requests_usd": 0.4,
        # Every serverless function invocation
        # can bill per request, apart from chat
        # tokens, storage reads and the
        # duration-times-memory meter: AWS
        # Lambda lists $0.20 per 1M requests
        # on x86 and Arm alike, after one
        # million free requests a month, and
        # every invocation counts, failed ones
        # included. Count paid requests past
        # the free allowance only, whole
        # requests only. Set to null or 0 if
        # invocations are free or self-hosted.
        # Price is per 1M requests.
        "function_request_price_per_1m_requests_usd": 0.2,
        # Every CDN viewer request can bill per
        # request, apart from chat tokens, the
        # function invocations behind it and
        # the per-GB egress meter: AWS
        # CloudFront lists $0.0100 per 10,000
        # HTTPS requests for US viewers
        # ($1.00 per million; plain HTTP is
        # $0.0075 per 10,000, Europe HTTPS
        # $0.0120), after ten million free
        # requests a month, hit or miss alike.
        # Count paid requests past the free
        # allowance only, whole requests only.
        # Set to null or 0 if requests are
        # free or there is no CDN. Price is
        # per 1M requests.
        "cdn_request_price_per_1m_requests_usd": 1.0,
        # A load balancer bills for every hour
        # or partial hour it exists, apart from
        # chat tokens, CDN requests and the
        # capacity units for its traffic: AWS
        # lists $0.0225 per Application or
        # Network Load Balancer hour in
        # us-east-1 (about $16.43 a month
        # before any traffic), plus $0.008
        # per LCU-hour on an ALB. Count whole
        # billed hours only, rounding partial
        # hours up. Set to null or 0 if there
        # is no load balancer. Price is per
        # hour.
        "load_balancer_price_per_hour_usd": 0.0225,
        # A NAT gateway bills for every hour
        # or partial hour it exists, apart from
        # chat tokens and apart from the data
        # it processes: AWS lists $0.045 per
        # NAT gateway hour in us-east-1 (about
        # $32.85 a month before any traffic),
        # plus $0.045 per GB processed. Count
        # whole billed hours only, rounding
        # partial hours up. Set to null or 0
        # if there is no NAT gateway. Price is
        # per hour.
        "nat_gateway_price_per_hour_usd": 0.045,
        # A public IPv4 address bills for
        # every hour it is held, in use or
        # idle, apart from chat tokens and
        # apart from the NAT gateway or load
        # balancer using it: AWS lists
        # $0.005 per public IPv4 address
        # hour (about $3.65 a month per
        # address), the same in use or idle.
        # Count whole billed address-hours
        # only, rounding partial hours up.
        # Set to null or 0 if there is no
        # public IPv4 address. Price is per
        # hour.
        "public_ipv4_price_per_hour_usd": 0.005,
        # A site-to-site VPN connection bills
        # for every hour it is up, traffic or
        # not, apart from chat tokens and the
        # public IPv4 addresses on its
        # tunnels: AWS lists $0.05 per VPN
        # connection hour (about $36.50 a
        # month, partial hours billed as
        # full). Count whole billed
        # connection-hours only, rounding
        # partial hours up. Set to null or 0
        # if there is no VPN connection, or
        # 0.6 for a 5 Gbps connection. Price
        # is per hour.
        "vpn_connection_price_per_hour_usd": 0.05,
        # An interface VPC endpoint (AWS
        # PrivateLink) bills for every hour
        # it stays provisioned in each
        # Availability Zone, traffic or not,
        # apart from chat tokens and the VPN
        # or NAT path beside it: AWS lists
        # $0.01 per endpoint per AZ-hour
        # (about $7.30 a month per AZ,
        # partial hours billed as full).
        # Count whole billed endpoint-AZ-
        # hours only, rounding partial hours
        # up and counting each AZ separately.
        # Set to null or 0 if there is no
        # interface endpoint. Price is per
        # hour.
        "vpc_endpoint_price_per_hour_usd": 0.01,
        # A transit gateway attachment (AWS
        # Transit Gateway) bills for every
        # hour each VPC, VPN, Direct Connect
        # or peering attachment exists,
        # traffic or not, apart from chat
        # tokens and the endpoint or VPN
        # beside it: AWS lists $0.05 per
        # attachment-hour (about $36.50 a
        # month per attachment, partial
        # hours billed as full), plus a
        # per-GB data processing fee priced
        # through egress. Count whole billed
        # attachment-hours only, rounding
        # partial hours up and counting each
        # attachment separately. Set to null
        # or 0 if there is no transit gateway
        # attachment. Price is per hour.
        "transit_gateway_attachment_price_per_hour_usd": 0.05,
        # A managed Kubernetes cluster (AWS
        # EKS) bills for every hour its
        # control plane exists, pods or not,
        # apart from chat tokens and the
        # worker nodes beside it: AWS lists
        # $0.10 per cluster-hour in standard
        # support (about $73 a month per
        # cluster, partial hours billed as
        # full; set 0.6 in extended
        # support). Count whole billed
        # cluster-hours only, rounding
        # partial hours up and counting each
        # cluster separately. Set to null
        # or 0 if there is no managed
        # cluster. Price is per hour.
        "eks_cluster_price_per_hour_usd": 0.1,
        # A stored secret (AWS Secrets
        # Manager) bills for every month it
        # exists, read or not, apart from
        # chat tokens: AWS lists $0.40 per
        # secret per month, prorated by the
        # hour for part months, and each
        # replica counts as a separate
        # secret. Count billed secret-months,
        # prorating part months and counting
        # each replica separately. Set to
        # null or 0 if there are no stored
        # secrets. Price is per month.
        "secret_price_per_month_usd": 0.4,
        # A customer managed KMS key bills
        # for every month it exists, used
        # or not, apart from chat tokens:
        # AWS lists $1 per key per month,
        # prorated hourly, each replica
        # billed separately and each of
        # the first two rotations adding
        # another $1 a month. Count billed
        # key-months, prorating part
        # months and counting each key,
        # replica and billed rotation
        # separately. Set to null or 0 if
        # there are no customer managed
        # keys. Price is per month.
        "kms_key_price_per_month_usd": 1.0,
        # A DNS hosted zone (AWS Route 53)
        # bills for every month it exists,
        # queried or not, apart from chat
        # tokens and the DNS queries beside
        # it: AWS lists $0.50 per standard
        # hosted zone per month for the
        # first 25 zones ($0.10 after that),
        # not prorated for partial months.
        # Count whole billed zone-months,
        # counting public and private zones
        # separately. Set to null or 0 if
        # there are no hosted zones. Price
        # is per month.
        "hosted_zone_price_per_month_usd": 0.5,
        # A block volume (AWS EBS) bills
        # for the size provisioned, used
        # or not and attached or not,
        # apart from chat tokens and the
        # object storage beside it: AWS
        # lists $0.08 per GB-month for
        # gp3 in us-east-1 ($0.10 for
        # gp2, $0.125 for io2). Count
        # billed GB-months, prorating
        # part months and counting each
        # volume separately. Set to null
        # or 0 if there are no block
        # volumes. Price is per GB-month.
        "volume_price_per_gb_month_usd": 0.08,
        # A disk snapshot (AWS EBS) bills
        # for the snapshot data stored,
        # apart from chat tokens and the
        # live volume beside it: AWS lists
        # $0.05 per GB-month in the
        # standard tier, stored
        # incrementally so only changed
        # blocks count ($0.0125 in the
        # archive tier, a full copy with
        # a 90-day minimum). Count billed
        # GB-months of stored snapshot
        # data, prorating part months.
        # Set to null or 0 if there are
        # no snapshots. Price is per
        # GB-month.
        "snapshot_price_per_gb_month_usd": 0.05,
        # Shared file storage (AWS EFS)
        # bills for the data stored on a
        # file system several machines
        # mount at once, apart from chat
        # tokens and the volumes and
        # snapshots beside it: AWS lists
        # $0.30 per GB-month for Standard
        # in us-east-1 ($0.16 for One
        # Zone, $0.016 for Infrequent
        # Access with Elastic throughput,
        # $0.008 for Archive). Count
        # billed GB-months of stored file
        # data, prorating part months.
        # Set to null or 0 if there is
        # no shared file storage. Price
        # is per GB-month.
        "file_storage_price_per_gb_month_usd": 0.30,
        # Container registry storage (AWS
        # ECR) bills for the image layers
        # stored, apart from chat tokens
        # and the file storage beside it:
        # AWS lists $0.10 per GB-month for
        # Standard storage ($0.04 for
        # Archive, with a 90-day minimum
        # and $0.03 per GB to retrieve).
        # Count billed GB-months of stored
        # image layers, prorating part
        # months and counting only paid
        # GB-months past any free
        # allowance. Set to null or 0 if
        # there is no registry storage.
        # Price is per GB-month.
        "registry_storage_price_per_gb_month_usd": 0.10,
        # Hosted code execution rents a container by time, not
        # tokens: OpenAI lists $0.03 per 20-minute 1 GB session
        # ($0.09/hour, larger containers cost more) and Anthropic
        # $0.05 per container-hour after a free allowance, both
        # with a 5-minute minimum per session. Set to null or 0
        # if execution is free or runs on your own machine.
        "code_execution_price_per_hour_usd": 0.09,
        # Hosted file search has a second meter besides the
        # per-call fee: the vector store holding your parsed
        # chunks and embeddings rents by size and time.
        # OpenAI lists $0.10 per GB per day with the first
        # 1 GB across all stores free, billed whether or not
        # anyone searches. Set the price to null or 0 if
        # storage is free, and the free allowance to 0 if
        # your provider gives none.
        "vector_storage_price_per_gb_day_usd": 0.10,
        "vector_storage_free_gb": 1,
        # Pinning inference to one geography costs more: OpenAI
        # regional processing endpoints add a 10% uplift and
        # Anthropic US-only inference (inference_geo) multiplies
        # every token category by 1.1. Set to null or 1 if your
        # provider charges no residency premium.
        "data_residency_multiplier": 1.1,
    }


SEARCH_CONTEXT_SIZES = ("low", "medium", "high")
DEFAULT_REQUEST_FEE_PER_1K_USD = {"low": 5, "medium": 8, "high": 12}


def validate_config(config):
    models = config.get("models", {})
    if "cheap" not in models or "strong" not in models:
        raise ValueError("config must define 'cheap' and 'strong' models")
    for key in ("cheap", "medium", "strong"):
        if key not in models:
            continue
        model = models[key]
        for field in ("name", "price_per_1m_input_usd", "price_per_1m_output_usd"):
            if field not in model:
                raise ValueError(f"model '{key}' is missing '{field}'")
        for field in ("price_per_1m_cached_input_usd",
                      "price_per_1m_cache_write_input_usd",
                      "price_per_1m_cache_write_1h_input_usd",
                      "price_per_1m_audio_input_usd",
                      "price_per_1m_audio_output_usd",
                      "price_per_1m_image_input_usd",
                      "price_per_1m_image_output_usd",
                      "price_per_1m_cache_storage_hour_usd"):
            price = model.get(field)
            if price is not None and (
                isinstance(price, bool)
                or not isinstance(price, (int, float))
                or price < 0
            ):
                raise ValueError(
                    f"model '{key}' {field} must be "
                    "a non-negative number"
                )
        fees = model.get("request_fee_per_1k_usd")
        if fees is not None:
            if not isinstance(fees, dict):
                raise ValueError(
                    f"model '{key}' request_fee_per_1k_usd must "
                    "be an object by search context size, or null"
                )
            for size, fee in fees.items():
                if size not in SEARCH_CONTEXT_SIZES:
                    raise ValueError(
                        f"model '{key}' request_fee_per_1k_usd "
                        f"has unknown search context size {size!r} "
                        f"(use {', '.join(SEARCH_CONTEXT_SIZES)})"
                    )
                if fee is not None and (
                    isinstance(fee, bool)
                    or not isinstance(fee, (int, float))
                    or fee < 0
                ):
                    raise ValueError(
                        f"model '{key}' request_fee_per_1k_usd"
                        f"[{size!r}] must be a non-negative number"
                    )
        threshold = model.get("long_context_threshold_tokens")
        if threshold is not None and (
            isinstance(threshold, bool)
            or not isinstance(threshold, int)
            or threshold <= 0
        ):
            raise ValueError(
                f"model '{key}' long_context_threshold_tokens must "
                "be a positive whole number"
            )
        for field in ("long_context_input_multiplier",
                      "long_context_output_multiplier"):
            multiplier = model.get(field)
            if multiplier is not None and (
                isinstance(multiplier, bool)
                or not isinstance(multiplier, (int, float))
                or multiplier <= 0
            ):
                raise ValueError(
                    f"model '{key}' {field} must be a positive number"
                )
        window = model.get("context_window_tokens")
        if window is not None and (
            isinstance(window, bool) or not isinstance(window, int)
            or window <= 0
        ):
            raise ValueError(
                f"model '{key}' context_window_tokens must be a "
                "positive whole number"
            )
        max_output = model.get("max_output_tokens")
        if max_output is not None and (
            isinstance(max_output, bool)
            or not isinstance(max_output, int)
            or max_output <= 0
        ):
            raise ValueError(
                f"model '{key}' max_output_tokens must be a "
                "positive whole number"
            )
    if config.get("default_model", "cheap") not in models:
        raise ValueError("default_model must be one of the configured models")
    budget = config.get("monthly_budget_usd")
    if budget is not None and (
        not isinstance(budget, (int, float)) or budget <= 0
    ):
        raise ValueError("monthly_budget_usd must be a positive number")
    discount = config.get("batch_api_discount_percent", 50)
    if discount is not None and (
        isinstance(discount, bool)
        or not isinstance(discount, (int, float))
        or discount < 0 or discount >= 100
    ):
        raise ValueError(
            "batch_api_discount_percent must be a number from 0 "
            "to under 100"
        )
    tiers = config.get("service_tier_multipliers")
    if tiers is not None:
        if not isinstance(tiers, dict) or not tiers:
            raise ValueError(
                "service_tier_multipliers must be a non-empty object"
            )
        for tier, multiplier in tiers.items():
            if tier not in SERVICE_TIERS:
                raise ValueError(
                    f"unknown service tier in "
                    f"service_tier_multipliers: {tier!r} "
                    f"(use {', '.join(SERVICE_TIERS)})"
                )
            if (
                isinstance(multiplier, bool)
                or not isinstance(multiplier, (int, float))
                or multiplier <= 0
            ):
                raise ValueError(
                    f"service_tier_multipliers[{tier!r}] must be "
                    "a positive number"
                )
    search_price = config.get("web_search_price_per_1k_usd", 10)
    if search_price is not None and (
        isinstance(search_price, bool)
        or not isinstance(search_price, (int, float))
        or search_price < 0
    ):
        raise ValueError(
            "web_search_price_per_1k_usd must be a non-negative number"
        )
    file_price = config.get("file_search_price_per_1k_usd", 2.5)
    if file_price is not None and (
        isinstance(file_price, bool)
        or not isinstance(file_price, (int, float))
        or file_price < 0
    ):
        raise ValueError(
            "file_search_price_per_1k_usd must be a non-negative number"
        )
    rerank_price = config.get("rerank_price_per_1k_usd", 2.0)
    if rerank_price is not None and (
        isinstance(rerank_price, bool)
        or not isinstance(rerank_price, (int, float))
        or rerank_price < 0
    ):
        raise ValueError(
            "rerank_price_per_1k_usd must be a non-negative number"
        )
    embedding_price = config.get("embedding_price_per_1m_usd", 0.02)
    if embedding_price is not None and (
        isinstance(embedding_price, bool)
        or not isinstance(embedding_price, (int, float))
        or embedding_price < 0
    ):
        raise ValueError(
            "embedding_price_per_1m_usd must be a non-negative number"
        )
    transcription_price = config.get(
        "transcription_price_per_minute_usd", 0.0045)
    if transcription_price is not None and (
        isinstance(transcription_price, bool)
        or not isinstance(transcription_price, (int, float))
        or transcription_price < 0
    ):
        raise ValueError(
            "transcription_price_per_minute_usd must be a "
            "non-negative number"
        )
    tts_price = config.get("tts_price_per_1m_characters_usd", 15)
    if tts_price is not None and (
        isinstance(tts_price, bool)
        or not isinstance(tts_price, (int, float))
        or tts_price < 0
    ):
        raise ValueError(
            "tts_price_per_1m_characters_usd must be a "
            "non-negative number"
        )
    video_price = config.get("video_price_per_second_usd", 0.10)
    if video_price is not None and (
        isinstance(video_price, bool)
        or not isinstance(video_price, (int, float))
        or video_price < 0
    ):
        raise ValueError(
            "video_price_per_second_usd must be a "
            "non-negative number"
        )
    image_generation_price = config.get(
        "image_generation_price_per_image_usd", 0.04)
    if image_generation_price is not None and (
        isinstance(image_generation_price, bool)
        or not isinstance(image_generation_price, (int, float))
        or image_generation_price < 0
    ):
        raise ValueError(
            "image_generation_price_per_image_usd must be a "
            "non-negative number"
        )
    ocr_price = config.get("ocr_price_per_1k_pages_usd", 4)
    if ocr_price is not None and (
        isinstance(ocr_price, bool)
        or not isinstance(ocr_price, (int, float))
        or ocr_price < 0
    ):
        raise ValueError(
            "ocr_price_per_1k_pages_usd must be a "
            "non-negative number"
        )
    translation_price = config.get(
        "translation_price_per_1m_characters_usd", 20)
    if translation_price is not None and (
        isinstance(translation_price, bool)
        or not isinstance(translation_price, (int, float))
        or translation_price < 0
    ):
        raise ValueError(
            "translation_price_per_1m_characters_usd must be a "
            "non-negative number"
        )
    music_price = config.get("music_price_per_minute_usd", 0.15)
    if music_price is not None and (
        isinstance(music_price, bool)
        or not isinstance(music_price, (int, float))
        or music_price < 0
    ):
        raise ValueError(
            "music_price_per_minute_usd must be a "
            "non-negative number"
        )
    dubbing_price = config.get(
        "dubbing_price_per_minute_usd", 0.50)
    if dubbing_price is not None and (
        isinstance(dubbing_price, bool)
        or not isinstance(dubbing_price, (int, float))
        or dubbing_price < 0
    ):
        raise ValueError(
            "dubbing_price_per_minute_usd must be a "
            "non-negative number"
        )
    sound_effect_price = config.get(
        "sound_effect_price_per_minute_usd", 0.12)
    if sound_effect_price is not None and (
        isinstance(sound_effect_price, bool)
        or not isinstance(sound_effect_price, (int, float))
        or sound_effect_price < 0
    ):
        raise ValueError(
            "sound_effect_price_per_minute_usd must be a "
            "non-negative number"
        )
    avatar_price = config.get(
        "avatar_price_per_minute_usd", 0.99)
    if avatar_price is not None and (
        isinstance(avatar_price, bool)
        or not isinstance(avatar_price, (int, float))
        or avatar_price < 0
    ):
        raise ValueError(
            "avatar_price_per_minute_usd must be a "
            "non-negative number"
        )
    browser_price = config.get(
        "browser_price_per_hour_usd", 0.10)
    if browser_price is not None and (
        isinstance(browser_price, bool)
        or not isinstance(browser_price, (int, float))
        or browser_price < 0
    ):
        raise ValueError(
            "browser_price_per_hour_usd must be a "
            "non-negative number"
        )
    voice_call_price = config.get(
        "voice_call_price_per_minute_usd", 0.07)
    if voice_call_price is not None and (
        isinstance(voice_call_price, bool)
        or not isinstance(voice_call_price, (int, float))
        or voice_call_price < 0
    ):
        raise ValueError(
            "voice_call_price_per_minute_usd must be a "
            "non-negative number"
        )
    sms_price = config.get(
        "sms_price_per_segment_usd", 0.0083)
    if sms_price is not None and (
        isinstance(sms_price, bool)
        or not isinstance(sms_price, (int, float))
        or sms_price < 0
    ):
        raise ValueError(
            "sms_price_per_segment_usd must be a "
            "non-negative number"
        )
    email_price = config.get(
        "email_price_per_1k_usd", 0.10)
    if email_price is not None and (
        isinstance(email_price, bool)
        or not isinstance(email_price, (int, float))
        or email_price < 0
    ):
        raise ValueError(
            "email_price_per_1k_usd must be a "
            "non-negative number"
        )
    whatsapp_price = config.get(
        "whatsapp_price_per_message_usd", 0.0034)
    if whatsapp_price is not None and (
        isinstance(whatsapp_price, bool)
        or not isinstance(whatsapp_price, (int, float))
        or whatsapp_price < 0
    ):
        raise ValueError(
            "whatsapp_price_per_message_usd must be a "
            "non-negative number"
        )
    otp_price = config.get(
        "otp_price_per_verification_usd", 0.05)
    if otp_price is not None and (
        isinstance(otp_price, bool)
        or not isinstance(otp_price, (int, float))
        or otp_price < 0
    ):
        raise ValueError(
            "otp_price_per_verification_usd must be a "
            "non-negative number"
        )
    geocoding_price = config.get(
        "geocoding_price_per_1k_usd", 5.0)
    if geocoding_price is not None and (
        isinstance(geocoding_price, bool)
        or not isinstance(geocoding_price, (int, float))
        or geocoding_price < 0
    ):
        raise ValueError(
            "geocoding_price_per_1k_usd must be a "
            "non-negative number"
        )
    identity_price = config.get(
        "identity_price_per_check_usd", 1.5)
    if identity_price is not None and (
        isinstance(identity_price, bool)
        or not isinstance(identity_price, (int, float))
        or identity_price < 0
    ):
        raise ValueError(
            "identity_price_per_check_usd must be a "
            "non-negative number"
        )
    signature_price = config.get(
        "signature_price_per_envelope_usd", 1.25)
    if signature_price is not None and (
        isinstance(signature_price, bool)
        or not isinstance(signature_price, (int, float))
        or signature_price < 0
    ):
        raise ValueError(
            "signature_price_per_envelope_usd must be a "
            "non-negative number"
        )
    shipping_label_price = config.get(
        "shipping_label_price_per_label_usd", 0.08)
    if shipping_label_price is not None and (
        isinstance(shipping_label_price, bool)
        or not isinstance(shipping_label_price, (int, float))
        or shipping_label_price < 0
    ):
        raise ValueError(
            "shipping_label_price_per_label_usd must be a "
            "non-negative number"
        )
    tax_price = config.get(
        "tax_price_per_transaction_usd", 0.5)
    if tax_price is not None and (
        isinstance(tax_price, bool)
        or not isinstance(tax_price, (int, float))
        or tax_price < 0
    ):
        raise ValueError(
            "tax_price_per_transaction_usd must be a "
            "non-negative number"
        )
    address_validation_price = config.get(
        "address_validation_price_per_1k_usd", 17.0)
    if address_validation_price is not None and (
        isinstance(address_validation_price, bool)
        or not isinstance(address_validation_price, (int, float))
        or address_validation_price < 0
    ):
        raise ValueError(
            "address_validation_price_per_1k_usd must be a "
            "non-negative number"
        )
    email_verification_price = config.get(
        "email_verification_price_per_1k_usd", 8.0)
    if email_verification_price is not None and (
        isinstance(email_verification_price, bool)
        or not isinstance(email_verification_price, (int, float))
        or email_verification_price < 0
    ):
        raise ValueError(
            "email_verification_price_per_1k_usd must be a "
            "non-negative number"
        )
    directions_price = config.get(
        "directions_price_per_1k_usd", 5.0)
    if directions_price is not None and (
        isinstance(directions_price, bool)
        or not isinstance(directions_price, (int, float))
        or directions_price < 0
    ):
        raise ValueError(
            "directions_price_per_1k_usd must be a "
            "non-negative number"
        )
    places_search_price = config.get(
        "places_search_price_per_1k_usd", 32.0)
    if places_search_price is not None and (
        isinstance(places_search_price, bool)
        or not isinstance(places_search_price, (int, float))
        or places_search_price < 0
    ):
        raise ValueError(
            "places_search_price_per_1k_usd must be a "
            "non-negative number"
        )
    phone_lookup_price = config.get(
        "phone_lookup_price_per_lookup_usd", 0.008)
    if phone_lookup_price is not None and (
        isinstance(phone_lookup_price, bool)
        or not isinstance(phone_lookup_price, (int, float))
        or phone_lookup_price < 0
    ):
        raise ValueError(
            "phone_lookup_price_per_lookup_usd must be a "
            "non-negative number"
        )
    proxy_price = config.get(
        "proxy_price_per_gb_usd", 8.0)
    if proxy_price is not None and (
        isinstance(proxy_price, bool)
        or not isinstance(proxy_price, (int, float))
        or proxy_price < 0
    ):
        raise ValueError(
            "proxy_price_per_gb_usd must be a "
            "non-negative number"
        )
    meeting_bot_price = config.get(
        "meeting_bot_price_per_hour_usd", 0.5)
    if meeting_bot_price is not None and (
        isinstance(meeting_bot_price, bool)
        or not isinstance(meeting_bot_price, (int, float))
        or meeting_bot_price < 0
    ):
        raise ValueError(
            "meeting_bot_price_per_hour_usd must be a "
            "non-negative number"
        )
    screenshot_price = config.get(
        "screenshot_price_per_1k_usd", 8.5)
    if screenshot_price is not None and (
        isinstance(screenshot_price, bool)
        or not isinstance(screenshot_price, (int, float))
        or screenshot_price < 0
    ):
        raise ValueError(
            "screenshot_price_per_1k_usd must be a "
            "non-negative number"
        )
    pdf_price = config.get(
        "pdf_price_per_1k_usd", 7.8)
    if pdf_price is not None and (
        isinstance(pdf_price, bool)
        or not isinstance(pdf_price, (int, float))
        or pdf_price < 0
    ):
        raise ValueError(
            "pdf_price_per_1k_usd must be a "
            "non-negative number"
        )
    weather_price = config.get(
        "weather_price_per_1k_usd", 1.5)
    if weather_price is not None and (
        isinstance(weather_price, bool)
        or not isinstance(weather_price, (int, float))
        or weather_price < 0
    ):
        raise ValueError(
            "weather_price_per_1k_usd must be a "
            "non-negative number"
        )
    fx_price = config.get(
        "fx_price_per_1k_usd", 1.2)
    if fx_price is not None and (
        isinstance(fx_price, bool)
        or not isinstance(fx_price, (int, float))
        or fx_price < 0
    ):
        raise ValueError(
            "fx_price_per_1k_usd must be a "
            "non-negative number"
        )
    ip_lookup_price = config.get(
        "ip_lookup_price_per_1k_usd", 0.3)
    if ip_lookup_price is not None and (
        isinstance(ip_lookup_price, bool)
        or not isinstance(ip_lookup_price, (int, float))
        or ip_lookup_price < 0
    ):
        raise ValueError(
            "ip_lookup_price_per_1k_usd must be a "
            "non-negative number"
        )
    news_price = config.get(
        "news_price_per_1k_usd", 2.5)
    if news_price is not None and (
        isinstance(news_price, bool)
        or not isinstance(news_price, (int, float))
        or news_price < 0
    ):
        raise ValueError(
            "news_price_per_1k_usd must be a "
            "non-negative number"
        )
    captcha_price = config.get(
        "captcha_price_per_1k_usd", 0.8)
    if captcha_price is not None and (
        isinstance(captcha_price, bool)
        or not isinstance(captcha_price, (int, float))
        or captcha_price < 0
    ):
        raise ValueError(
            "captcha_price_per_1k_usd must be a "
            "non-negative number"
        )
    market_data_price = config.get(
        "market_data_price_per_1k_usd", 0.5)
    if market_data_price is not None and (
        isinstance(market_data_price, bool)
        or not isinstance(market_data_price, (int, float))
        or market_data_price < 0
    ):
        raise ValueError(
            "market_data_price_per_1k_usd must be a "
            "non-negative number"
        )
    egress_price = config.get(
        "egress_price_per_gb_usd", 0.09)
    if egress_price is not None and (
        isinstance(egress_price, bool)
        or not isinstance(egress_price, (int, float))
        or egress_price < 0
    ):
        raise ValueError(
            "egress_price_per_gb_usd must be a "
            "non-negative number"
        )
    function_price = config.get(
        "function_price_per_1m_gb_seconds_usd",
        16.666667)
    if function_price is not None and (
        isinstance(function_price, bool)
        or not isinstance(function_price, (int, float))
        or function_price < 0
    ):
        raise ValueError(
            "function_price_per_1m_gb_seconds_usd "
            "must be a non-negative number"
        )
    storage_price = config.get(
        "storage_price_per_gb_month_usd", 0.023)
    if storage_price is not None and (
        isinstance(storage_price, bool)
        or not isinstance(storage_price, (int, float))
        or storage_price < 0
    ):
        raise ValueError(
            "storage_price_per_gb_month_usd must be a "
            "non-negative number"
        )
    api_gateway_price = config.get(
        "api_gateway_price_per_1m_requests_usd", 3.5)
    if api_gateway_price is not None and (
        isinstance(api_gateway_price, bool)
        or not isinstance(api_gateway_price, (int, float))
        or api_gateway_price < 0
    ):
        raise ValueError(
            "api_gateway_price_per_1m_requests_usd "
            "must be a non-negative number"
        )
    queue_price = config.get(
        "queue_price_per_1m_requests_usd", 0.4)
    if queue_price is not None and (
        isinstance(queue_price, bool)
        or not isinstance(queue_price, (int, float))
        or queue_price < 0
    ):
        raise ValueError(
            "queue_price_per_1m_requests_usd "
            "must be a non-negative number"
        )
    log_price = config.get(
        "log_ingestion_price_per_gb_usd", 0.5)
    if log_price is not None and (
        isinstance(log_price, bool)
        or not isinstance(log_price, (int, float))
        or log_price < 0
    ):
        raise ValueError(
            "log_ingestion_price_per_gb_usd "
            "must be a non-negative number"
        )
    db_write_price = config.get(
        "db_write_price_per_1m_units_usd", 0.625)
    if db_write_price is not None and (
        isinstance(db_write_price, bool)
        or not isinstance(db_write_price, (int, float))
        or db_write_price < 0
    ):
        raise ValueError(
            "db_write_price_per_1m_units_usd "
            "must be a non-negative number"
        )
    db_read_price = config.get(
        "db_read_price_per_1m_units_usd", 0.125)
    if db_read_price is not None and (
        isinstance(db_read_price, bool)
        or not isinstance(db_read_price, (int, float))
        or db_read_price < 0
    ):
        raise ValueError(
            "db_read_price_per_1m_units_usd "
            "must be a non-negative number"
        )
    dns_price = config.get(
        "dns_price_per_1m_queries_usd", 0.4)
    if dns_price is not None and (
        isinstance(dns_price, bool)
        or not isinstance(dns_price, (int, float))
        or dns_price < 0
    ):
        raise ValueError(
            "dns_price_per_1m_queries_usd "
            "must be a non-negative number"
        )
    event_bus_price = config.get(
        "event_bus_price_per_1m_events_usd", 1.0)
    if event_bus_price is not None and (
        isinstance(event_bus_price, bool)
        or not isinstance(event_bus_price, (int, float))
        or event_bus_price < 0
    ):
        raise ValueError(
            "event_bus_price_per_1m_events_usd "
            "must be a non-negative number"
        )
    push_price = config.get(
        "push_price_per_1m_notifications_usd", 0.5)
    if push_price is not None and (
        isinstance(push_price, bool)
        or not isinstance(push_price, (int, float))
        or push_price < 0
    ):
        raise ValueError(
            "push_price_per_1m_notifications_usd "
            "must be a non-negative number"
        )
    waf_price = config.get(
        "waf_price_per_1m_requests_usd", 0.6)
    if waf_price is not None and (
        isinstance(waf_price, bool)
        or not isinstance(waf_price, (int, float))
        or waf_price < 0
    ):
        raise ValueError(
            "waf_price_per_1m_requests_usd "
            "must be a non-negative number"
        )
    workflow_price = config.get(
        "workflow_price_per_1m_transitions_usd", 25.0)
    if workflow_price is not None and (
        isinstance(workflow_price, bool)
        or not isinstance(workflow_price, (int, float))
        or workflow_price < 0
    ):
        raise ValueError(
            "workflow_price_per_1m_transitions_usd "
            "must be a non-negative number"
        )
    storage_write_price = config.get(
        "storage_write_price_per_1m_requests_usd", 5.0)
    if storage_write_price is not None and (
        isinstance(storage_write_price, bool)
        or not isinstance(storage_write_price, (int, float))
        or storage_write_price < 0
    ):
        raise ValueError(
            "storage_write_price_per_1m_requests_usd "
            "must be a non-negative number"
        )
    storage_read_price = config.get(
        "storage_read_price_per_1m_requests_usd", 0.4)
    if storage_read_price is not None and (
        isinstance(storage_read_price, bool)
        or not isinstance(storage_read_price, (int, float))
        or storage_read_price < 0
    ):
        raise ValueError(
            "storage_read_price_per_1m_requests_usd "
            "must be a non-negative number"
        )
    function_request_price = config.get(
        "function_request_price_per_1m_requests_usd", 0.2)
    if function_request_price is not None and (
        isinstance(function_request_price, bool)
        or not isinstance(function_request_price, (int, float))
        or function_request_price < 0
    ):
        raise ValueError(
            "function_request_price_per_1m_requests_usd "
            "must be a non-negative number"
        )
    cdn_request_price = config.get(
        "cdn_request_price_per_1m_requests_usd", 1.0)
    if cdn_request_price is not None and (
        isinstance(cdn_request_price, bool)
        or not isinstance(cdn_request_price, (int, float))
        or cdn_request_price < 0
    ):
        raise ValueError(
            "cdn_request_price_per_1m_requests_usd "
            "must be a non-negative number"
        )
    load_balancer_price = config.get(
        "load_balancer_price_per_hour_usd", 0.0225)
    if load_balancer_price is not None and (
        isinstance(load_balancer_price, bool)
        or not isinstance(load_balancer_price, (int, float))
        or load_balancer_price < 0
    ):
        raise ValueError(
            "load_balancer_price_per_hour_usd "
            "must be a non-negative number"
        )
    nat_gateway_price = config.get(
        "nat_gateway_price_per_hour_usd", 0.045)
    if nat_gateway_price is not None and (
        isinstance(nat_gateway_price, bool)
        or not isinstance(nat_gateway_price, (int, float))
        or nat_gateway_price < 0
    ):
        raise ValueError(
            "nat_gateway_price_per_hour_usd "
            "must be a non-negative number"
        )
    public_ipv4_price = config.get(
        "public_ipv4_price_per_hour_usd", 0.005)
    if public_ipv4_price is not None and (
        isinstance(public_ipv4_price, bool)
        or not isinstance(public_ipv4_price, (int, float))
        or public_ipv4_price < 0
    ):
        raise ValueError(
            "public_ipv4_price_per_hour_usd "
            "must be a non-negative number"
        )
    vpn_connection_price = config.get(
        "vpn_connection_price_per_hour_usd", 0.05)
    if vpn_connection_price is not None and (
        isinstance(vpn_connection_price, bool)
        or not isinstance(vpn_connection_price, (int, float))
        or vpn_connection_price < 0
    ):
        raise ValueError(
            "vpn_connection_price_per_hour_usd "
            "must be a non-negative number"
        )
    vpc_endpoint_price = config.get(
        "vpc_endpoint_price_per_hour_usd", 0.01)
    if vpc_endpoint_price is not None and (
        isinstance(vpc_endpoint_price, bool)
        or not isinstance(vpc_endpoint_price, (int, float))
        or vpc_endpoint_price < 0
    ):
        raise ValueError(
            "vpc_endpoint_price_per_hour_usd "
            "must be a non-negative number"
        )
    transit_gateway_attachment_price = config.get(
        "transit_gateway_attachment_price_per_hour_usd",
        0.05)
    if transit_gateway_attachment_price is not None and (
        isinstance(transit_gateway_attachment_price, bool)
        or not isinstance(
            transit_gateway_attachment_price, (int, float))
        or transit_gateway_attachment_price < 0
    ):
        raise ValueError(
            "transit_gateway_attachment_price_per_hour_usd "
            "must be a non-negative number"
        )
    eks_cluster_price = config.get(
        "eks_cluster_price_per_hour_usd", 0.1)
    if eks_cluster_price is not None and (
        isinstance(eks_cluster_price, bool)
        or not isinstance(eks_cluster_price, (int, float))
        or eks_cluster_price < 0
    ):
        raise ValueError(
            "eks_cluster_price_per_hour_usd "
            "must be a non-negative number"
        )
    secret_price = config.get(
        "secret_price_per_month_usd", 0.4)
    if secret_price is not None and (
        isinstance(secret_price, bool)
        or not isinstance(secret_price, (int, float))
        or secret_price < 0
    ):
        raise ValueError(
            "secret_price_per_month_usd "
            "must be a non-negative number"
        )
    kms_key_price = config.get(
        "kms_key_price_per_month_usd", 1.0)
    if kms_key_price is not None and (
        isinstance(kms_key_price, bool)
        or not isinstance(kms_key_price, (int, float))
        or kms_key_price < 0
    ):
        raise ValueError(
            "kms_key_price_per_month_usd "
            "must be a non-negative number"
        )
    hosted_zone_price = config.get(
        "hosted_zone_price_per_month_usd", 0.5)
    if hosted_zone_price is not None and (
        isinstance(hosted_zone_price, bool)
        or not isinstance(hosted_zone_price, (int, float))
        or hosted_zone_price < 0
    ):
        raise ValueError(
            "hosted_zone_price_per_month_usd "
            "must be a non-negative number"
        )
    volume_price = config.get(
        "volume_price_per_gb_month_usd", 0.08)
    if volume_price is not None and (
        isinstance(volume_price, bool)
        or not isinstance(volume_price, (int, float))
        or volume_price < 0
    ):
        raise ValueError(
            "volume_price_per_gb_month_usd "
            "must be a non-negative number"
        )
    snapshot_price = config.get(
        "snapshot_price_per_gb_month_usd", 0.05)
    if snapshot_price is not None and (
        isinstance(snapshot_price, bool)
        or not isinstance(snapshot_price, (int, float))
        or snapshot_price < 0
    ):
        raise ValueError(
            "snapshot_price_per_gb_month_usd "
            "must be a non-negative number"
        )
    file_storage_price = config.get(
        "file_storage_price_per_gb_month_usd", 0.30)
    if file_storage_price is not None and (
        isinstance(file_storage_price, bool)
        or not isinstance(file_storage_price, (int, float))
        or file_storage_price < 0
    ):
        raise ValueError(
            "file_storage_price_per_gb_month_usd "
            "must be a non-negative number"
        )
    registry_storage_price = config.get(
        "registry_storage_price_per_gb_month_usd", 0.10)
    if registry_storage_price is not None and (
        isinstance(registry_storage_price, bool)
        or not isinstance(registry_storage_price, (int, float))
        or registry_storage_price < 0
    ):
        raise ValueError(
            "registry_storage_price_per_gb_month_usd "
            "must be a non-negative number"
        )
    code_price = config.get("code_execution_price_per_hour_usd", 0.09)
    if code_price is not None and (
        isinstance(code_price, bool)
        or not isinstance(code_price, (int, float))
        or code_price < 0
    ):
        raise ValueError(
            "code_execution_price_per_hour_usd must be a "
            "non-negative number"
        )
    for field, usual in (
        ("vector_storage_price_per_gb_day_usd", 0.10),
        ("vector_storage_free_gb", 1),
    ):
        value = config.get(field, usual)
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or value < 0
        ):
            raise ValueError(f"{field} must be a non-negative number")
    residency = config.get("data_residency_multiplier", 1.1)
    if residency is not None and (
        isinstance(residency, bool)
        or not isinstance(residency, (int, float))
        or residency <= 0
    ):
        raise ValueError(
            "data_residency_multiplier must be a positive number"
        )
    cap = config.get("max_tokens_per_request")
    if cap is not None and (
        isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0
    ):
        raise ValueError(
            "max_tokens_per_request must be a positive whole number"
        )


def score_task(task, config):
    """Return (difficulty, reasons). Difficulty is easy, medium or hard."""
    lowered = task.lower()
    reasons = []
    hard_hits = [k for k in config.get("hard_keywords", []) if k in lowered]
    easy_hits = [k for k in config.get("easy_keywords", []) if k in lowered]
    medium_hits = [
        k for k in config.get("medium_keywords", []) if k in lowered
    ]
    words = len(task.split())

    if hard_hits:
        reasons.append(f"hard keyword: {', '.join(hard_hits)}")
    if medium_hits:
        reasons.append(f"medium keyword: {', '.join(medium_hits)}")
    if words >= config.get("long_task_words", LONG_TASK_WORDS):
        reasons.append(f"long task ({words} words)")
    if easy_hits and not hard_hits:
        reasons.append(f"easy keyword: {', '.join(easy_hits)}")

    if hard_hits:
        return "hard", reasons
    if medium_hits:
        # A medium keyword is an explicit medium signal: it caps the
        # task at the default model, so length alone cannot push it
        # to the strong model.
        return "medium", reasons
    if words >= config.get("long_task_words", LONG_TASK_WORDS):
        return "hard", reasons
    if easy_hits:
        return "easy", reasons
    return "medium", ["no strong signal"]


def pick_model(difficulty, config):
    if difficulty == "hard":
        return "strong"
    if difficulty == "easy":
        return "cheap"
    # Medium tasks go to the mid-priced tier when one is configured.
    # Configs without a medium model keep the old behaviour and use
    # the default model.
    if "medium" in config.get("models", {}):
        return "medium"
    return config.get("default_model", "cheap")


TIER_ORDER = ("cheap", "medium", "strong")


def fallback_chain(model_key, config):
    """Ordered model names to try if the chosen model fails.

    Stronger tiers come first, so a fallback preserves (or improves)
    quality; weaker tiers follow as a last resort, so an outage on
    the strong model still gets an answer instead of an error.
    Tiers not present in the config are skipped.
    """
    models = config.get("models", {})
    idx = TIER_ORDER.index(model_key)
    keys = list(TIER_ORDER[idx + 1:]) + list(reversed(TIER_ORDER[:idx]))
    return [models[k]["name"] for k in keys if k in models]


def escalate_for_context(model_key, tokens, config):
    """Move a decision up a tier when the task cannot fit the window.

    Difficulty says how smart the model must be; the context window
    says how much it can hold. A trivial task carrying 300k tokens of
    session history still cannot go to a 128k-window model, so when a
    model declares context_window_tokens and the token count passes
    it, the decision escalates to the cheapest stronger tier that
    fits (a stronger tier with no declared window is assumed to fit:
    the gate acts only on a provable mismatch). Unknown token counts
    (0) and undeclared windows are left alone. If every stronger tier
    provably cannot fit the task either, ValueError: sending it
    anyway would just buy a context-length error.

    Returns (model_key, reason) where reason is None when the
    original tier already fits.
    """
    models = config.get("models", {})
    window = models[model_key].get("context_window_tokens")
    if not tokens or not window or tokens <= window:
        return model_key, None
    idx = TIER_ORDER.index(model_key)
    for key in TIER_ORDER[idx + 1:]:
        if key not in models:
            continue
        tier_window = models[key].get("context_window_tokens")
        if not tier_window or tokens <= tier_window:
            return key, (
                f"context window: {tokens} tokens exceeds "
                f"{models[model_key]['name']} window of {window}, "
                f"escalated to {models[key]['name']}"
            )
    raise ValueError(
        f"context window exceeded: {tokens} tokens fits no configured "
        f"model (chosen {models[model_key]['name']} window is {window})"
    )


def escalate_for_output(model_key, output_tokens, config):
    """Move a decision up a tier when the answer cannot fit the cap.

    The context window is how much a model can read; max output is
    how much it can write back in one response, and the two differ
    by an order of magnitude on many models (a 128k window with a
    16k output cap, a 1M window with a 64k or 128k cap). A task
    needing a 40k-token answer fits the cheap window and still gets
    cut off mid-answer there, so when a model declares
    max_output_tokens and the known output passes it, the decision
    escalates to the cheapest stronger tier that can write it (a
    stronger tier with no declared cap is assumed to fit). Hidden
    reasoning counts against the cap on reasoning models, so the
    caller passes visible output plus reasoning. Unknown output
    (no split given) and undeclared caps are left alone: the gate
    acts only on a provable mismatch. If every stronger tier
    provably cannot write it either, ValueError.

    Returns (model_key, reason) where reason is None when the
    original tier can already write the answer.
    """
    models = config.get("models", {})
    cap = models[model_key].get("max_output_tokens")
    if not output_tokens or not cap or output_tokens <= cap:
        return model_key, None
    idx = TIER_ORDER.index(model_key)
    for key in TIER_ORDER[idx + 1:]:
        if key not in models:
            continue
        tier_cap = models[key].get("max_output_tokens")
        if not tier_cap or output_tokens <= tier_cap:
            return key, (
                f"max output: {output_tokens} output tokens exceeds "
                f"{models[model_key]['name']} cap of {cap}, "
                f"escalated to {models[key]['name']}"
            )
    raise ValueError(
        f"max output exceeded: {output_tokens} output tokens fits no "
        f"configured model (chosen {models[model_key]['name']} cap "
        f"is {cap})"
    )


def batch_discount_percent(config):
    """Configured batch-API discount; missing means the usual 50%,
    null means the provider gives no batch discount."""
    discount = config.get("batch_api_discount_percent", 50)
    return 0 if discount is None else discount


SERVICE_TIERS = ("flex", "standard", "priority")
SERVICE_TIER_ALIASES = {"fast": "priority", "default": "standard"}
DEFAULT_SERVICE_TIER_MULTIPLIERS = {
    "flex": 0.5,
    "standard": 1.0,
    "priority": 2.0,
}


def normalise_service_tier(service_tier):
    """Canonical tier name, or None. Providers spell the same tiers
    differently (priority is now fast at OpenAI, standard is often
    default), so aliases collapse to one name in the log."""
    if service_tier is None:
        return None
    tier = SERVICE_TIER_ALIASES.get(
        str(service_tier).lower(), str(service_tier).lower()
    )
    if tier not in SERVICE_TIERS:
        raise ValueError(
            "service_tier must be 'flex', 'standard' or 'priority'"
        )
    return tier


def service_tier_multiplier(config, service_tier):
    tier = normalise_service_tier(service_tier)
    if tier is None:
        return 1.0
    multipliers = config.get("service_tier_multipliers") or {}
    return multipliers.get(
        tier, DEFAULT_SERVICE_TIER_MULTIPLIERS[tier]
    )


def web_search_cost(config, web_searches):
    """Flat per-call fee for hosted web searches, in USD.

    Missing price means the usual $10 per 1,000 searches; null
    means the provider does not charge per search.
    """
    price = config.get("web_search_price_per_1k_usd", 10)
    if not web_searches or not price:
        return 0.0
    return round(web_searches / 1000 * price, 6)


def file_search_cost(config, file_searches):
    """Flat per-call fee for hosted file searches, in USD.

    Missing price means the usual $2.50 per 1,000 searches; null
    means the provider does not charge per search.
    """
    price = config.get("file_search_price_per_1k_usd", 2.5)
    if not file_searches or not price:
        return 0.0
    return round(file_searches / 1000 * price, 6)


def rerank_cost(config, rerank_searches):
    """Flat per-search fee for reranking candidates, in USD.

    Missing price means the usual $2.00 per 1,000 searches;
    null means reranking carries no per-search fee. One
    search is a query plus its candidate documents, so the
    fee follows the number of queries reranked, not the
    tokens the answer then uses.
    """
    price = config.get("rerank_price_per_1k_usd", 2.0)
    if not rerank_searches or not price:
        return 0.0
    return round(rerank_searches / 1000 * price, 6)


def embedding_cost(config, embedding_tokens, batch_api=False):
    """Per-token fee for embedding text, in USD.

    Missing price means the usual $0.02 per 1M tokens
    (text-embedding-3-small); null means embedding carries
    no fee. Embeddings run on their own model, so the fee
    follows the tokens embedded (query, or corpus when
    indexing), not the routed model's tokens. Unlike the
    flat search fees, the batch lane does discount it:
    OpenAI halves embedding rates on the batch API, so
    batch_api applies batch_api_discount_percent here too.
    """
    price = config.get("embedding_price_per_1m_usd", 0.02)
    if not embedding_tokens or not price:
        return 0.0
    cost = embedding_tokens / 1_000_000 * price
    if batch_api:
        cost *= 1 - batch_discount_percent(config) / 100
    return round(cost, 6)


def transcription_cost(config, transcription_minutes):
    """Per-minute fee for transcribing audio, in USD.

    Missing price means the usual $0.0045 per minute (the
    current file-transcription rate; whisper-1 lists
    $0.006 and live transcription $0.017); null means
    transcription carries no fee. It runs on its own
    model, so the fee follows the minutes of audio, not
    the routed model's tokens, and neither the batch
    lane, service tier nor data residency changes it.
    """
    price = config.get("transcription_price_per_minute_usd", 0.0045)
    if not transcription_minutes or not price:
        return 0.0
    return round(transcription_minutes * price, 6)


def tts_cost(config, tts_characters):
    """Per-character fee for speaking text aloud, in USD.

    Missing price means the usual $15 per 1M characters
    (tts-1; the HD lane lists $30 and premium voices
    $40-$80); null means speech carries no fee. It runs
    on its own model, so the fee follows the characters
    spoken, not the routed model's tokens, and neither
    the batch lane, service tier nor data residency
    changes it.
    """
    price = config.get("tts_price_per_1m_characters_usd", 15)
    if not tts_characters or not price:
        return 0.0
    return round(tts_characters / 1_000_000 * price, 6)


def video_cost(config, video_seconds):
    """Per-second fee for generating video, in USD.

    Missing price means the usual $0.10 per second (Veo
    3.1 Fast at 720p with audio; Lite lists $0.05 and
    Standard $0.40, Runway Gen-4 Turbo $0.05 and
    Gen-4.5 $0.12); null means video carries no fee.
    It runs on its own model, so the fee follows the
    seconds of video generated, not the routed model's
    tokens, and neither the batch lane, service tier
    nor data residency changes it.
    """
    price = config.get("video_price_per_second_usd", 0.10)
    if not video_seconds or not price:
        return 0.0
    return round(video_seconds * price, 6)


def image_generation_cost(config, generated_images):
    """Per-image fee for generating pictures, in USD.

    Missing price means the usual $0.04 per image (Imagen
    4 and FLUX at standard quality; Fast lists $0.02 and
    Ultra $0.06, Grok Imagine $0.02); null means image
    generation carries no fee. It runs on its own model,
    so the fee follows the pictures generated, not the
    routed model's tokens, and neither the batch lane,
    service tier nor data residency changes it. This is
    the flat per-picture meter, apart from the image
    tokens a chat call bills for pictures it reads or
    writes inline.
    """
    price = config.get(
        "image_generation_price_per_image_usd", 0.04)
    if not generated_images or not price:
        return 0.0
    return round(generated_images * price, 6)


def ocr_cost(config, ocr_pages):
    """Per-page fee for OCR/document parsing, in USD.

    Missing price means the usual $4 per 1,000 pages
    (Mistral OCR structured markdown; plain-text OCR at
    AWS, Azure and Google lists $1.50 per 1,000 and
    schema annotations $5); null means OCR carries no
    fee. It runs on its own model, so the fee follows
    the pages read, not the routed model's tokens, and
    neither the batch lane, service tier nor data
    residency changes it. This is the flat per-page
    meter, apart from the input tokens the extracted
    text bills when the chat model later reads it.
    """
    price = config.get("ocr_price_per_1k_pages_usd", 4)
    if not ocr_pages or not price:
        return 0.0
    return round(ocr_pages / 1_000 * price, 6)


def translation_cost(config, translation_characters):
    """Per-character fee for translation, in USD.

    Missing price means the usual $20 per 1M source
    characters (Google Cloud Translation neural model;
    Azure AI Translator lists $10 and DeepL $27.50 past
    its included volume); null means translation carries
    no fee. It runs on its own model, so the fee follows
    the characters translated, not the routed model's
    tokens, and neither the batch lane, service tier nor
    data residency changes it. This is the flat
    per-character meter, apart from the speech
    characters a task later reads aloud.
    """
    price = config.get(
        "translation_price_per_1m_characters_usd", 20)
    if not translation_characters or not price:
        return 0.0
    return round(translation_characters / 1_000_000 * price, 6)


def music_cost(config, music_minutes):
    """Per-minute fee for generating music, in USD.

    Missing price means the usual $0.15 per minute
    (ElevenLabs Music direct; $0.60 via fal.ai, Google
    Lyria $0.08 per song); null means music generation
    carries no fee. It runs on its own model, so the
    fee follows the minutes of music generated, not
    the routed model's tokens, and neither the batch
    lane, service tier nor data residency changes it.
    This is the flat per-minute meter, apart from the
    speech characters a task reads aloud and the
    seconds of video it generates.
    """
    price = config.get("music_price_per_minute_usd", 0.15)
    if not music_minutes or not price:
        return 0.0
    return round(music_minutes * price, 6)


def dubbing_cost(config, dubbing_minutes):
    """Per-minute fee for dubbing audio/video, in USD.

    Missing price means the usual $0.50 per billed
    minute (ElevenLabs Dubbing v1 without a watermark;
    $0.33 with, Dubbing v2 $2.20); null means dubbing
    carries no fee. Billed minutes are source minutes
    times target languages, so a 10-minute video in
    three languages is 30. It runs on its own model,
    so neither the batch lane, service tier nor data
    residency changes it, apart from the translation
    characters and speech a task also pays for.
    """
    price = config.get("dubbing_price_per_minute_usd", 0.50)
    if not dubbing_minutes or not price:
        return 0.0
    return round(dubbing_minutes * price, 6)


def sound_effect_cost(config, sound_effect_minutes):
    """Per-minute fee for generated sound effects, in USD.

    Missing price means the usual $0.12 per minute
    (ElevenLabs Sound Effects via its API, $0.002 per
    second); null means sound effects carry no fee.
    They run on their own model, so neither the batch
    lane, service tier nor data residency changes the
    fee, apart from the music minutes and speech a
    task also pays for.
    """
    price = config.get(
        "sound_effect_price_per_minute_usd", 0.12)
    if not sound_effect_minutes or not price:
        return 0.0
    return round(sound_effect_minutes * price, 6)


def avatar_cost(config, avatar_minutes):
    """Per-minute fee for avatar presenter video, in USD.

    Missing price means the usual $0.99 per minute
    (HeyGen standard photo or studio avatar; $0.60 for
    its cheapest digital twin, $7.20 for the
    highest-fidelity engine, charged by actual seconds
    generated); null means avatar video carries no
    fee. It runs on its own engine, so neither the
    batch lane, service tier nor data residency
    changes the fee, apart from the clip seconds and
    dubbing a task also pays for.
    """
    price = config.get(
        "avatar_price_per_minute_usd", 0.99)
    if not avatar_minutes or not price:
        return 0.0
    return round(avatar_minutes * price, 6)


BROWSER_MINIMUM_MINUTES = 1


def browser_billed_minutes(browser_minutes):
    """Minutes actually billed for one browser session.

    Hosted browsers bill a 1-minute minimum per session,
    so a 20-second page check costs the same browser
    time as a 1-minute one; no session bills nothing.
    """
    if not browser_minutes:
        return 0
    return max(BROWSER_MINIMUM_MINUTES, browser_minutes)


def browser_cost(config, browser_minutes):
    """Session-time fee for a hosted browser, in USD.

    Missing price means the usual $0.10 per browser
    hour (Steel and Hyperbrowser list $0.10, Browserbase
    $0.12 on Developer and $0.10 on Startup, Steel
    $0.08 on Scale); null means the browser carries no
    fee. The 1-minute minimum applies before the rate
    (see browser_billed_minutes). It rents apart from
    the model, so neither the batch lane, service tier
    nor data residency changes the fee, apart from the
    code container and search fees a task also pays.
    """
    price = config.get("browser_price_per_hour_usd", 0.10)
    billed = browser_billed_minutes(browser_minutes)
    if not billed or not price:
        return 0.0
    return round(billed / 60 * price, 6)


VOICE_CALL_MINIMUM_MINUTES = 1 / 6


def voice_call_billed_minutes(voice_call_minutes):
    """Minutes actually billed for one voice call.

    Voice platforms bill per second, with a 10-second
    minimum on a call that starts with a greeting, so
    a 6-second hang-up costs the same call time as a
    10-second one; no call bills nothing.
    """
    if not voice_call_minutes:
        return 0
    return round(
        max(VOICE_CALL_MINIMUM_MINUTES, voice_call_minutes), 6)


def voice_call_cost(config, voice_call_minutes):
    """Per-minute fee for a live voice-agent call, in USD.

    Missing price means the usual $0.07 per minute
    (Retell lists $0.07 to $0.31 all in, Vapi $0.05
    hosting plus providers at cost, about $0.08 to
    $0.13 all in); null means calls carry no fee.
    The 10-second minimum applies before the rate
    (see voice_call_billed_minutes). It runs on its
    own platform, so neither the batch lane, service
    tier nor data residency changes the fee, apart
    from the transcription and speech a task also
    pays for.
    """
    price = config.get(
        "voice_call_price_per_minute_usd", 0.07)
    billed = voice_call_billed_minutes(voice_call_minutes)
    if not billed or not price:
        return 0.0
    return round(billed * price, 6)


def sms_cost(config, sms_segments):
    """Per-segment fee for SMS an agent sends, in USD.

    Missing price means the usual $0.0083 per segment
    (Twilio's US rate per 160-character segment, 70
    characters in UCS-2, before the carrier fee each
    segment also carries); null means texts carry no
    fee. A long text is several segments and each one
    bills, so the count is segments, not messages. It
    runs on the messaging platform, so neither the
    batch lane, service tier nor data residency
    changes the fee.
    """
    price = config.get("sms_price_per_segment_usd", 0.0083)
    if not sms_segments or not price:
        return 0.0
    return round(sms_segments * price, 6)


def email_cost(config, email_sends):
    """Per-recipient fee for email an agent sends, in USD.

    Missing price means the usual $0.10 per 1,000
    recipients (Amazon SES a la carte; $0.16 on the
    Essentials plan new accounts start on, Resend
    overage $0.90 per 1,000); null means email carries
    no fee. Sending bills per recipient, so one message
    to three people is three sends. It runs on the
    sending platform, so neither the batch lane,
    service tier nor data residency changes the fee.
    """
    price = config.get("email_price_per_1k_usd", 0.10)
    if not email_sends or not price:
        return 0.0
    return round(email_sends / 1000 * price, 6)


def whatsapp_cost(config, whatsapp_messages):
    """Per-message fee for WhatsApp messages, in USD.

    Missing price means the usual $0.0034 per delivered
    utility, authentication or service message to North
    America (Meta lists $0.025 per marketing message,
    and rates vary by recipient country and category);
    null means WhatsApp carries no fee. Billing is per
    delivered message, not per conversation as it used
    to be, so each reply an agent sends bills. It runs
    on the messaging platform, so neither the batch
    lane, service tier nor data residency changes it.
    """
    price = config.get(
        "whatsapp_price_per_message_usd", 0.0034)
    if not whatsapp_messages or not price:
        return 0.0
    return round(whatsapp_messages * price, 6)


def otp_cost(config, otp_verifications):
    """Per-verification fee for one-time codes, in USD.

    Missing price means the usual $0.05 per successful
    verification (Twilio Verify lists that plus the
    channel fee for sending the code, so a US SMS
    verification also pays the SMS segment fee);
    null means verification carries no fee. Only a
    successful verification bills, so count successes,
    not attempts: failed or expired codes pay no
    verification fee, though their channel attempts
    may still bill. It runs on the verification
    platform, so neither the batch lane, service tier
    nor data residency changes it.
    """
    price = config.get(
        "otp_price_per_verification_usd", 0.05)
    if not otp_verifications or not price:
        return 0.0
    return round(otp_verifications * price, 6)


def geocoding_cost(config, geocoding_requests):
    """Per-request fee for geocoding, in USD.

    Missing price means the usual $5.00 per 1,000
    requests (Google Maps lists that for Geocoding
    in the first paid band, after 10,000 free a
    month and cheaper at volume, with empty results
    still billing); null means geocoding carries no
    fee. Forward and reverse lookups share the one
    meter, so count both. It runs on the maps
    platform, so neither the batch lane, service
    tier nor data residency changes it.
    """
    price = config.get(
        "geocoding_price_per_1k_usd", 5.0)
    if not geocoding_requests or not price:
        return 0.0
    return round(geocoding_requests * price / 1000, 6)


def identity_cost(config, identity_checks):
    """Per-check fee for identity verification, in USD.

    Missing price means the usual $1.50 per completed
    document and selfie check (Stripe Identity lists
    that, first 50 free, billing a completed check
    whether it verifies or not and never an abandoned
    session); null means identity checks carry no fee.
    Count completed checks only. It runs on the
    identity platform, so neither the batch lane,
    service tier nor data residency changes it.
    """
    price = config.get(
        "identity_price_per_check_usd", 1.5)
    if not identity_checks or not price:
        return 0.0
    return round(identity_checks * price, 6)


def signature_cost(config, signature_envelopes):
    """Per-envelope fee for e-signature, in USD.

    Missing price means the usual $1.25 per envelope
    sent (DocuSign's Starter API plan is $50 a month
    for 40 envelopes, and an envelope counts when it
    is sent whether it is signed or not; Dropbox Sign
    Essentials works out at $1.50 a request); null
    means signature envelopes carry no fee. Count
    envelopes sent, not documents completed. It runs
    on the signature platform, so neither the batch
    lane, service tier nor data residency changes it.
    """
    price = config.get(
        "signature_price_per_envelope_usd", 1.25)
    if not signature_envelopes or not price:
        return 0.0
    return round(signature_envelopes * price, 6)


def shipping_label_cost(config, shipping_labels):
    """Per-label platform fee for shipping labels, in USD.

    Missing price means the usual $0.08 per label
    (EasyPost charges $0.08 a label after 3,000 free
    wallet labels a month, and on bring-your-own-carrier
    accounts; Shippo $0.07 after 30 free); null means
    shipping labels carry no fee. This is the platform
    fee only, not the postage on the label. Count
    labels bought. It runs on the shipping platform,
    so neither the batch lane, service tier nor data
    residency changes it.
    """
    price = config.get(
        "shipping_label_price_per_label_usd", 0.08)
    if not shipping_labels or not price:
        return 0.0
    return round(shipping_labels * price, 6)


def tax_cost(config, tax_transactions):
    """Per-transaction fee for tax calculation, in USD.

    Missing price means the usual $0.50 per
    transaction (Stripe Tax lists $0.50 per
    transaction through its API, 10 calculation calls
    included then $0.05 a call, or 0.5% of volume on
    no-code integrations); null means tax calculation
    carries no fee. This is the calculation fee only,
    not the tax collected. Count transactions taxed.
    It runs on the tax platform, so neither the batch
    lane, service tier nor data residency changes it.
    """
    price = config.get(
        "tax_price_per_transaction_usd", 0.5)
    if not tax_transactions or not price:
        return 0.0
    return round(tax_transactions * price, 6)


def address_validation_cost(config, address_validations):
    """Per-request fee for address validation, in USD.

    Missing price means the usual $17 per 1,000
    validations (Google Address Validation Pro lists
    $17 per 1,000 requests after 5,000 free a month,
    Enterprise $25 per 1,000 after 1,000 free); null
    means validation carries no fee. Count addresses
    validated, not addresses that pass. It runs on the
    maps platform, so neither the batch lane, service
    tier nor data residency changes it.
    """
    price = config.get(
        "address_validation_price_per_1k_usd", 17.0)
    if not address_validations or not price:
        return 0.0
    return round(address_validations * price / 1000, 6)


def email_verification_cost(config, email_verifications):
    """Per-check fee for email verification, in USD.

    Missing price means the usual $8 per 1,000 checks
    (NeverBounce lists $8 per 1,000 credits pay as
    you go, ZeroBounce starts at $39 for 2,000); null
    means verification carries no fee. Count addresses
    checked, not addresses that pass, and not emails
    sent. It runs on the verification platform, so
    neither the batch lane, service tier nor data
    residency changes it.
    """
    price = config.get(
        "email_verification_price_per_1k_usd", 8.0)
    if not email_verifications or not price:
        return 0.0
    return round(email_verifications * price / 1000, 6)



def directions_cost(config, directions_requests):
    """Per-request fee for directions, in USD.

    Missing price means the usual $5 per 1,000
    requests (Google Compute Routes Essentials lists
    $5 per 1,000 after 10,000 free a month, Pro with
    live traffic $10 per 1,000 after 5,000 free);
    null means routing carries no fee. Count route
    requests made, not legs or waypoints returned,
    and not addresses geocoded. It runs on the maps
    platform, so neither the batch lane, service
    tier nor data residency changes it.
    """
    price = config.get(
        "directions_price_per_1k_usd", 5.0)
    if not directions_requests or not price:
        return 0.0
    return round(directions_requests * price / 1000, 6)


def places_search_cost(config, places_searches):
    """Per-request fee for places searches, in USD.

    Missing price means the usual $32 per 1,000
    requests (Google Places Text Search and Nearby
    Search Pro list $32 per 1,000 after 5,000 free
    a month, Enterprise fields $35 per 1,000 and
    reviews $40 per 1,000 after 1,000 free); null
    means searching carries no fee. Count search
    requests made, not places returned (one search
    can return up to 20), and not addresses
    geocoded or routes requested. It runs on the
    maps platform, so neither the batch lane,
    service tier nor data residency changes it.
    """
    price = config.get(
        "places_search_price_per_1k_usd", 32.0)
    if not places_searches or not price:
        return 0.0
    return round(places_searches * price / 1000, 6)


def phone_lookup_cost(config, phone_lookups):
    """Per-lookup fee for phone number lookups, in USD.

    Missing price means the usual $0.008 per lookup
    (Twilio Lookup line type intelligence lists
    $0.008 per request for line type and carrier;
    basic format/validity lookup is free, and extra
    packages such as caller name at $0.01 or line
    status at $0.007 bill on top per request); null
    means lookups carry no fee. Count paid lookups
    made, not numbers that pass a free validity
    check, and not messages or codes sent to them.
    It runs on the carrier-data platform, so neither
    the batch lane, service tier nor data residency
    changes it.
    """
    price = config.get(
        "phone_lookup_price_per_lookup_usd", 0.008)
    if not phone_lookups or not price:
        return 0.0
    return round(phone_lookups * price, 6)


def proxy_cost(config, proxy_gb):
    """Per-gigabyte fee for residential proxy traffic, in USD.

    Missing price means the usual $8.00 per GB
    (Bright Data lists $8.00 per GB pay as you go
    for residential traffic; Oxylabs lists $5.00
    per GB on its smallest plan, falling to $2.00
    at enterprise volume); null means proxy traffic
    carries no fee. Count gigabytes that pass
    through the proxy, fractional gigabytes pro
    rata, not requests made or browser minutes
    rented. It runs on the proxy network, so
    neither the batch lane, service tier nor data
    residency changes it.
    """
    price = config.get(
        "proxy_price_per_gb_usd", 8.0)
    if not proxy_gb or not price:
        return 0.0
    return round(proxy_gb * price, 6)


def meeting_bot_cost(config, meeting_bot_minutes):
    """Per-hour fee for a meeting recording bot, in USD.

    Missing price means the usual $0.50 per recording
    hour (Recall.ai lists $0.50 per hour pay as you
    go for its Meeting Bot API, prorated to the
    second, with built-in transcription $0.15 an hour
    on top); null means recording carries no fee.
    Count minutes the bot records, fractional minutes
    pro rata, not participants on the call or minutes
    transcribed afterwards. It runs on the meeting
    platform, so neither the batch lane, service tier
    nor data residency changes it.
    """
    price = config.get(
        "meeting_bot_price_per_hour_usd", 0.5)
    if not meeting_bot_minutes or not price:
        return 0.0
    return round(meeting_bot_minutes / 60 * price, 6)


def screenshot_cost(config, screenshot_captures):
    """Per-capture fee for hosted screenshots, in USD.

    Missing price means the usual $8.50 per 1,000
    captures (ScreenshotOne Basic lists $17 a month
    for 2,000 screenshots, extras $0.009 each and
    failed renders not counted; Urlbox Hi-Fi lists
    $49 for 5,000, $9.80 per 1,000); null means
    captures carry no fee. Count successful
    captures rendered, not pages visited in a
    hosted browser session or images generated.
    It runs on the capture platform, so neither
    the batch lane, service tier nor data
    residency changes it.
    """
    price = config.get(
        "screenshot_price_per_1k_usd", 8.5)
    if not screenshot_captures or not price:
        return 0.0
    return round(screenshot_captures * price / 1000, 6)


def pdf_cost(config, pdf_documents):
    """Per-document fee for hosted PDF rendering, in USD.

    Missing price means the usual $7.80 per 1,000
    documents (PDFShift Growth lists $39 a month
    for 5,000 credits, one credit per document up
    to 5 MB of output; Starter lists $9 for 500);
    null means rendering carries no fee. Count
    documents rendered, not pages in them or
    screenshots captured of the same pages. It
    runs on the rendering platform, so neither
    the batch lane, service tier nor data
    residency changes it.
    """
    price = config.get(
        "pdf_price_per_1k_usd", 7.8)
    if not pdf_documents or not price:
        return 0.0
    return round(pdf_documents * price / 1000, 6)


def weather_cost(config, weather_calls):
    """Per-call fee for hosted weather data, in USD.

    Missing price means the usual $1.50 per 1,000
    calls (OpenWeather One Call lists 1,000 free
    calls a day, then $0.0015 per additional
    call); null means calls carry no fee. Count
    paid calls past any free allowance, not
    locations geocoded to find them. It runs on
    the weather platform, so neither the batch
    lane, service tier nor data residency
    changes it.
    """
    price = config.get(
        "weather_price_per_1k_usd", 1.5)
    if not weather_calls or not price:
        return 0.0
    return round(weather_calls * price / 1000, 6)


def fx_cost(config, fx_calls):
    """Per-call fee for hosted exchange rates, in USD.

    Missing price means the usual $1.20 per 1,000
    calls (Open Exchange Rates lists Developer at
    $12 a month for 10,000 calls, Enterprise $47
    for 100,000); null means calls carry no fee.
    Count paid calls past any free allowance, not
    amounts converted from one rate. It runs on
    the rates platform, so neither the batch
    lane, service tier nor data residency
    changes it.
    """
    price = config.get(
        "fx_price_per_1k_usd", 1.2)
    if not fx_calls or not price:
        return 0.0
    return round(fx_calls * price / 1000, 6)


def ip_lookup_cost(config, ip_lookups):
    """Per-lookup fee for hosted IP geolocation, in USD.

    Missing price means the usual $0.30 per 1,000
    lookups (MaxMind lists City Plus at $0.0003 a
    query, IPinfo Core overage at $0.34 per 1,000
    past 150,000 included); null means lookups
    carry no fee. Count paid lookups past any free
    allowance, not visitors already located from
    cache. It runs on the IP data platform, so
    neither the batch lane, service tier nor data
    residency changes it.
    """
    price = config.get(
        "ip_lookup_price_per_1k_usd", 0.3)
    if not ip_lookups or not price:
        return 0.0
    return round(ip_lookups * price / 1000, 6)


def news_cost(config, news_calls):
    """Per-call fee for hosted news data, in USD.

    Missing price means the usual $2.50 per 1,000
    calls (mediastack lists Standard at $24.99 a
    month for 10,000 calls, NewsAPI Business $449
    for 250,000); null means calls carry no fee.
    Count paid calls past any free allowance, not
    articles returned by one call. It runs on the
    news platform, so neither the batch lane,
    service tier nor data residency changes it.
    """
    price = config.get(
        "news_price_per_1k_usd", 2.5)
    if not news_calls or not price:
        return 0.0
    return round(news_calls * price / 1000, 6)


def captcha_cost(config, captcha_solves):
    """Per-solve fee for hosted CAPTCHA solving, in USD.

    Missing price means the usual $0.80 per 1,000
    successful solves (CapSolver lists reCAPTCHA
    v2 at $0.80 per 1,000, v3 at $1.00 and
    Cloudflare Turnstile at $1.20; 2Captcha lists
    reCAPTCHA v2 at $1 to $2.99 per 1,000); null
    means solves carry no fee. Count successful
    solves only, not attempts, because unsolved
    challenges are not charged. It runs on the
    solving service, so neither the batch lane,
    service tier nor data residency changes it.
    """
    price = config.get(
        "captcha_price_per_1k_usd", 0.8)
    if not captcha_solves or not price:
        return 0.0
    return round(captcha_solves * price / 1000, 6)


def market_data_cost(config, market_data_calls):
    """Per-call fee for hosted market data, in USD.

    Missing price means the usual $0.50 per 1,000
    calls (entry plans work out around $0.29 to
    $0.50 per 1,000 calls: FMP Starter about
    $0.29, Alpha Vantage about $0.50, with free
    tiers capped at a few calls a minute or 25 a
    day); null means calls carry no fee. Count
    paid calls past any free allowance, not rows
    or symbols returned by one call. It runs on
    the data provider, so neither the batch lane,
    service tier nor data residency changes it.
    """
    price = config.get(
        "market_data_price_per_1k_usd", 0.5)
    if not market_data_calls or not price:
        return 0.0
    return round(market_data_calls * price / 1000, 6)


def egress_cost(config, egress_gb):
    """Per-gigabyte cloud egress fee, in USD.

    Missing price means the usual $0.09 per GB
    (AWS lists $0.09 per GB for the first
    10 TB a month sent to the internet after
    a 100 GB free allowance, Azure $0.087
    and Google Cloud $0.12, while Cloudflare
    R2 charges nothing); null means egress
    carries no fee. Count paid gigabytes past
    any free allowance, fractional gigabytes
    pro rata. It runs on the cloud account,
    so neither the batch lane, service tier
    nor data residency changes it.
    """
    price = config.get(
        "egress_price_per_gb_usd", 0.09)
    if not egress_gb or not price:
        return 0.0
    return round(egress_gb * price, 6)


def function_cost(config, function_gb_seconds):
    """Per-GB-second serverless function fee, in USD.

    Missing price means the usual $16.666667
    per 1M GB-seconds (AWS Lambda lists
    $0.0000166667 per GB-second on x86, about
    20% less on Arm, after a free tier of
    400,000 GB-seconds a month); null means
    functions carry no fee. Count paid
    GB-seconds past any free allowance,
    fractional pro rata. It runs on the cloud
    account, so neither the batch lane,
    service tier nor data residency changes it.
    """
    price = config.get(
        "function_price_per_1m_gb_seconds_usd",
        16.666667)
    if not function_gb_seconds or not price:
        return 0.0
    return round(function_gb_seconds * price / 1000000, 6)


def storage_cost(config, storage_gb_months):
    """Per-GB-month object storage fee, in USD.

    Missing price means the usual $0.023 per
    GB-month (AWS S3 Standard lists $0.023 per
    GB-month for the first 50 TB a month,
    Google Cloud Storage about $0.020 and
    Azure Blob Hot $0.0208); null means
    storage carries no fee. Count paid
    GB-months past any free allowance, one GB
    kept for half a month being half a
    GB-month, fractional pro rata. It rents
    on the cloud account, so neither the
    batch lane, service tier nor data
    residency changes it.
    """
    price = config.get(
        "storage_price_per_gb_month_usd", 0.023)
    if not storage_gb_months or not price:
        return 0.0
    return round(storage_gb_months * price, 6)


def api_gateway_cost(config, api_gateway_requests):
    """Per-million API gateway request fee, in USD.

    Missing price means the usual $3.50 per
    1M requests (AWS API Gateway lists $3.50
    per million REST API requests for the
    first 333 million a month, $1.00 for HTTP
    APIs); null means the gateway carries no
    fee. Count paid requests past any free
    allowance. It bills on the cloud account,
    so neither the batch lane, service tier
    nor data residency changes it.
    """
    price = config.get(
        "api_gateway_price_per_1m_requests_usd", 3.5)
    if not api_gateway_requests or not price:
        return 0.0
    return round(api_gateway_requests * price / 1000000, 6)


def queue_cost(config, queue_requests):
    """Per-million message queue request fee, in USD.

    Missing price means the usual $0.40 per
    1M requests (AWS SQS lists $0.40 per
    million standard queue requests, $0.50
    for FIFO, after one million free a
    month; every send, receive and delete
    counts, each 64 KB chunk again); null
    means the queue carries no fee. Count
    paid requests past any free allowance.
    It bills on the cloud account, so
    neither the batch lane, service tier
    nor data residency changes it.
    """
    price = config.get(
        "queue_price_per_1m_requests_usd", 0.4)
    if not queue_requests or not price:
        return 0.0
    return round(queue_requests * price / 1000000, 6)


def log_ingestion_cost(config, log_gb):
    """Per-gigabyte log ingestion fee, in USD.

    Missing price means the usual $0.50 per
    GB (AWS CloudWatch Logs lists $0.50 per
    GB ingested in the Standard class,
    $0.25 in Infrequent Access, after 5 GB
    free a month, on uncompressed bytes);
    null means logging carries no fee.
    Count paid gigabytes past any free
    allowance, fractional pro rata. It
    bills on the cloud account, so neither
    the batch lane, service tier nor data
    residency changes it.
    """
    price = config.get(
        "log_ingestion_price_per_gb_usd", 0.5)
    if not log_gb or not price:
        return 0.0
    return round(log_gb * price, 6)


def db_write_cost(config, db_write_units):
    """Per-million database write fee, in USD.

    Missing price means the usual $0.625 per
    1M write request units (AWS DynamoDB
    on-demand lists $0.625 per million write
    request units in us-east-1, one unit per
    write up to 1 KB with index writes
    counted again and transactional writes
    double, reads $0.125 per million); null
    means writes carry no fee. Count paid
    write units past any free allowance,
    whole units only. It bills on the cloud
    account, so neither the batch lane,
    service tier nor data residency changes
    it.
    """
    price = config.get(
        "db_write_price_per_1m_units_usd", 0.625)
    if not db_write_units or not price:
        return 0.0
    return round(db_write_units * price / 1000000, 6)


def db_read_cost(config, db_read_units):
    """Per-million database read fee, in USD.

    Missing price means the usual $0.125 per
    1M read request units (AWS DynamoDB
    on-demand lists $0.125 per million read
    request units in us-east-1, one unit per
    strongly consistent read up to 4 KB, half
    a unit eventually consistent and two
    units transactional, writes $0.625 per
    million); null means reads carry no fee.
    Count paid read units past any free
    allowance; fractional units count, since
    eventual reads bill half a unit. It bills
    on the cloud account, so neither the
    batch lane, service tier nor data
    residency changes it.
    """
    price = config.get(
        "db_read_price_per_1m_units_usd", 0.125)
    if not db_read_units or not price:
        return 0.0
    return round(db_read_units * price / 1000000, 6)


def dns_cost(config, dns_queries):
    """Per-million DNS query fee, in USD.

    Missing price means the usual $0.40 per
    1M standard queries (AWS Route 53 lists
    $0.40 per million standard queries for
    the first billion a month, $0.20 after,
    latency routing $0.60 and geolocation
    $0.70, with alias queries to AWS
    resources and private-zone queries
    free); null means queries carry no
    fee. Count paid queries only, whole
    queries only. It bills on the cloud
    account, so neither the batch lane,
    service tier nor data residency
    changes it.
    """
    price = config.get(
        "dns_price_per_1m_queries_usd", 0.4)
    if not dns_queries or not price:
        return 0.0
    return round(dns_queries * price / 1000000, 6)


def event_bus_cost(config, event_bus_events):
    """Per-million event-bus event fee, in USD.

    Missing price means the usual $1.00 per
    1M custom events (AWS EventBridge lists
    $1.00 per million custom events on a
    classic bus, each 64 KB chunk of
    payload billed as one event, with AWS
    management events free); null means
    events carry no fee. Count paid billed
    events only, whole events only. It
    bills on the cloud account, so neither
    the batch lane, service tier nor data
    residency changes it.
    """
    price = config.get(
        "event_bus_price_per_1m_events_usd", 1.0)
    if not event_bus_events or not price:
        return 0.0
    return round(event_bus_events * price / 1000000, 6)


def push_notification_cost(config, push_notifications):
    """Per-million mobile push fee, in USD.

    Missing price means the usual $0.50 per
    1M notifications (AWS SNS lists $0.50
    per million mobile push notifications
    after the first million a month free,
    with HTTP deliveries at $0.60 per
    million and email at $2.00 per
    100,000); null means notifications
    carry no fee. Count paid notifications
    past the free allowance only, whole
    notifications only. It bills on the
    cloud account, so neither the batch
    lane, service tier nor data residency
    changes it.
    """
    price = config.get(
        "push_price_per_1m_notifications_usd", 0.5)
    if not push_notifications or not price:
        return 0.0
    return round(push_notifications * price / 1000000, 6)


def waf_cost(config, waf_requests):
    """Per-million WAF inspection fee, in USD.

    Missing price means the usual $0.60 per
    1M requests (AWS WAF lists $0.60 per
    million requests its web ACLs inspect,
    whatever action they take, so blocked
    requests bill too, and premium
    protections add $5.00 per million);
    null means inspected requests carry no
    fee. Count inspected requests only,
    whole requests only. It bills on the
    cloud account, so neither the batch
    lane, service tier nor data residency
    changes it.
    """
    price = config.get(
        "waf_price_per_1m_requests_usd", 0.6)
    if not waf_requests or not price:
        return 0.0
    return round(waf_requests * price / 1000000, 6)


CODE_EXECUTION_MINIMUM_MINUTES = 5


def workflow_cost(config, workflow_transitions):
    """Per-million workflow transition fee, in USD.

    Missing price means the usual $25.00
    per 1M transitions (AWS Step Functions
    Standard lists $0.025 per 1,000 state
    transitions after 4,000 free a month,
    each retry counting again); null means
    transitions carry no fee. Count paid
    transitions past the free allowance
    only, whole transitions only. It bills
    on the cloud account, so neither the
    batch lane, service tier nor data
    residency changes it.
    """
    price = config.get(
        "workflow_price_per_1m_transitions_usd", 25.0)
    if not workflow_transitions or not price:
        return 0.0
    return round(workflow_transitions * price / 1000000, 6)


def storage_write_cost(config, storage_write_requests):
    """Per-million storage write request fee, in USD.

    Missing price means the usual $5.00
    per 1M requests (AWS S3 Standard lists
    $0.005 per 1,000 PUT, COPY, POST and
    LIST requests, while GET reads list
    $0.0004 per 1,000); null means write
    requests carry no fee. Count write
    requests only, whole requests only.
    It bills on the cloud account, so
    neither the batch lane, service tier
    nor data residency changes it.
    """
    price = config.get(
        "storage_write_price_per_1m_requests_usd", 5.0)
    if not storage_write_requests or not price:
        return 0.0
    return round(storage_write_requests * price / 1000000, 6)


def storage_read_cost(config, storage_read_requests):
    """Per-million storage read request fee, in USD.

    Missing price means the usual $0.40
    per 1M requests (AWS S3 Standard lists
    $0.0004 per 1,000 GET and other read
    requests, while PUT, COPY, POST and
    LIST writes list $0.005 per 1,000 and
    DELETE requests are free); null means
    read requests carry no fee. Count read
    requests only, whole requests only.
    It bills on the cloud account, so
    neither the batch lane, service tier
    nor data residency changes it.
    """
    price = config.get(
        "storage_read_price_per_1m_requests_usd", 0.4)
    if not storage_read_requests or not price:
        return 0.0
    return round(storage_read_requests * price / 1000000, 6)


def function_request_cost(config, function_requests):
    """Per-million function request fee, in USD.

    Missing price means the usual $0.20
    per 1M requests (AWS Lambda lists
    $0.20 per 1M requests on x86 and Arm
    alike, after one million free
    requests a month, every invocation
    counting, failed ones included, on
    top of the per-GB-second duration
    charge); null means requests carry
    no fee. Count paid requests past the
    free allowance only, whole requests
    only. It bills on the cloud account,
    so neither the batch lane, service
    tier nor data residency changes it.
    """
    price = config.get(
        "function_request_price_per_1m_requests_usd", 0.2)
    if not function_requests or not price:
        return 0.0
    return round(function_requests * price / 1000000, 6)


def cdn_request_cost(config, cdn_requests):
    """Per-million CDN request fee, in USD.

    Missing price means the usual $1.00
    per 1M requests (AWS CloudFront lists
    $0.0100 per 10,000 HTTPS requests for
    US viewers, $0.0075 for plain HTTP
    and $0.0120 for HTTPS in Europe,
    after ten million free requests a
    month, hit or miss alike, on top of
    the per-GB data transfer charge);
    null means requests carry no fee.
    Count paid requests past the free
    allowance only, whole requests only.
    It bills on the cloud account, so
    neither the batch lane, service tier
    nor data residency changes it.
    """
    price = config.get(
        "cdn_request_price_per_1m_requests_usd", 1.0)
    if not cdn_requests or not price:
        return 0.0
    return round(cdn_requests * price / 1000000, 6)


def load_balancer_cost(config, load_balancer_hours):
    """Per-hour load balancer fee, in USD.

    Missing price means the usual $0.0225
    per hour (AWS lists $0.0225 for every
    hour or partial hour an Application
    or Network Load Balancer runs in
    us-east-1, about $16.43 a month
    before traffic, plus $0.008 per
    LCU-hour for the traffic itself);
    null means there is no load balancer
    fee. Count whole billed hours only,
    rounding partial hours up. It bills
    on the cloud account, so neither the
    batch lane, service tier nor data
    residency changes it.
    """
    price = config.get(
        "load_balancer_price_per_hour_usd", 0.0225)
    if not load_balancer_hours or not price:
        return 0.0
    return round(load_balancer_hours * price, 6)


def nat_gateway_cost(config, nat_gateway_hours):
    """Per-hour NAT gateway fee, in USD.

    Missing price means the usual $0.045
    per hour (AWS lists $0.045 for every
    hour or partial hour a NAT gateway
    runs in us-east-1, about $32.85 a
    month before traffic, plus $0.045
    per GB processed); null means there
    is no NAT gateway fee. Count whole
    billed hours only, rounding partial
    hours up. It bills on the cloud
    account, so neither the batch lane,
    service tier nor data residency
    changes it.
    """
    price = config.get(
        "nat_gateway_price_per_hour_usd", 0.045)
    if not nat_gateway_hours or not price:
        return 0.0
    return round(nat_gateway_hours * price, 6)


def public_ipv4_cost(config, public_ipv4_hours):
    """Per-hour public IPv4 address fee, in USD.

    Missing price means the usual $0.005
    per hour (AWS lists $0.005 for every
    hour a public IPv4 address is held,
    in use or idle, about $3.65 a month
    per address); null means there is no
    public IPv4 fee. Count whole billed
    address-hours only, rounding partial
    hours up. It bills on the cloud
    account, so neither the batch lane,
    service tier nor data residency
    changes it.
    """
    price = config.get(
        "public_ipv4_price_per_hour_usd", 0.005)
    if not public_ipv4_hours or not price:
        return 0.0
    return round(public_ipv4_hours * price, 6)


def vpn_connection_cost(config, vpn_connection_hours):
    """Per-hour VPN connection fee, in USD.

    Missing price means the usual $0.05
    per hour (AWS lists $0.05 for every
    hour a site-to-site VPN connection
    is up, traffic or not, about $36.50
    a month, partial hours billed as
    full, plus the public IPv4 addresses
    on its tunnels); null means there is
    no VPN connection fee. Count whole
    billed connection-hours only,
    rounding partial hours up. It bills
    on the cloud account, so neither the
    batch lane, service tier nor data
    residency changes it.
    """
    price = config.get(
        "vpn_connection_price_per_hour_usd", 0.05)
    if not vpn_connection_hours or not price:
        return 0.0
    return round(vpn_connection_hours * price, 6)


def vpc_endpoint_cost(config, vpc_endpoint_hours):
    """Per-hour interface VPC endpoint fee, in USD.

    Missing price means the usual $0.01
    per hour (AWS PrivateLink lists
    $0.01 for every hour an interface
    endpoint stays provisioned in each
    Availability Zone, traffic or not,
    about $7.30 a month per AZ, partial
    hours billed as full); null means
    there is no interface endpoint fee.
    Count whole billed endpoint-AZ-hours
    only, rounding partial hours up and
    counting each AZ separately. It
    bills on the cloud account, so
    neither the batch lane, service tier
    nor data residency changes it.
    """
    price = config.get(
        "vpc_endpoint_price_per_hour_usd", 0.01)
    if not vpc_endpoint_hours or not price:
        return 0.0
    return round(vpc_endpoint_hours * price, 6)


def transit_gateway_attachment_cost(
        config, transit_gateway_attachment_hours):
    """Per-hour transit gateway attachment fee, in USD.

    Missing price means the usual $0.05
    per hour (AWS Transit Gateway lists
    $0.05 for every hour each VPC, VPN,
    Direct Connect or peering attachment
    exists, traffic or not, about $36.50
    a month per attachment, partial
    hours billed as full); null means
    there is no transit gateway
    attachment fee. Count whole billed
    attachment-hours only, rounding
    partial hours up and counting each
    attachment separately. It bills on
    the cloud account, so neither the
    batch lane, service tier nor data
    residency changes it.
    """
    price = config.get(
        "transit_gateway_attachment_price_per_hour_usd",
        0.05)
    if not transit_gateway_attachment_hours or not price:
        return 0.0
    return round(
        transit_gateway_attachment_hours * price, 6)


def eks_cluster_cost(config, eks_cluster_hours):
    """Per-hour managed Kubernetes cluster fee, in USD.

    Missing price means the usual $0.10
    per hour (AWS EKS lists $0.10 for
    every hour a cluster control plane
    exists in standard support, pods or
    not, about $73 a month per cluster,
    partial hours billed as full; set
    0.6 in extended support); null means
    there is no managed cluster fee.
    Count whole billed cluster-hours
    only, rounding partial hours up and
    counting each cluster separately. It
    bills on the cloud account, so
    neither the batch lane, service tier
    nor data residency changes it.
    """
    price = config.get(
        "eks_cluster_price_per_hour_usd", 0.1)
    if not eks_cluster_hours or not price:
        return 0.0
    return round(eks_cluster_hours * price, 6)


def secret_cost(config, secret_months):
    """Per-month stored secret fee, in USD.

    Missing price means the usual $0.40
    per month (AWS Secrets Manager lists
    $0.40 for every secret stored for a
    month, prorated by the hour for part
    months, each replica billed as a
    separate secret); null means there
    is no stored secret fee. Count billed
    secret-months, prorating part months
    and counting each replica separately.
    It bills on the cloud account, so
    neither the batch lane, service tier
    nor data residency changes it.
    """
    price = config.get(
        "secret_price_per_month_usd", 0.4)
    if not secret_months or not price:
        return 0.0
    return round(secret_months * price, 6)


def kms_key_cost(config, kms_key_months):
    """Per-month KMS key fee, in USD.

    Missing price means the usual $1.00
    per month (AWS KMS lists $1 for
    every customer managed key kept for
    a month, prorated hourly, each
    replica billed separately and each
    of the first two rotations adding
    another $1 a month); null means
    there is no KMS key fee. Count
    billed key-months, prorating part
    months and counting each key,
    replica and billed rotation
    separately. It bills on the cloud
    account, so neither the batch lane,
    service tier nor data residency
    changes it.
    """
    price = config.get(
        "kms_key_price_per_month_usd", 1.0)
    if not kms_key_months or not price:
        return 0.0
    return round(kms_key_months * price, 6)


def hosted_zone_cost(config, hosted_zone_months):
    """Per-month DNS hosted zone fee, in USD.

    Missing price means the usual $0.50
    per month (AWS Route 53 lists $0.50
    for each of the first 25 standard
    hosted zones per month, $0.10 after
    that, not prorated for partial
    months); null means there is no
    hosted zone fee. Count whole billed
    zone-months, counting public and
    private zones separately. It bills
    on the cloud account, so neither
    the batch lane, service tier nor
    data residency changes it.
    """
    price = config.get(
        "hosted_zone_price_per_month_usd", 0.5)
    if not hosted_zone_months or not price:
        return 0.0
    return round(hosted_zone_months * price, 6)


def volume_cost(config, volume_gb_months):
    """Per-GB-month block volume fee, in USD.

    Missing price means the usual $0.08
    per GB-month (AWS EBS lists $0.08
    per GB-month for gp3 in us-east-1,
    $0.10 for gp2 and $0.125 for io2,
    billed on the provisioned size
    whether it is used or attached);
    null means there is no block
    volume fee. Count billed
    GB-months, prorating part months
    and counting each volume
    separately. It bills on the cloud
    account, so neither the batch
    lane, service tier nor data
    residency changes it.
    """
    price = config.get(
        "volume_price_per_gb_month_usd", 0.08)
    if not volume_gb_months or not price:
        return 0.0
    return round(volume_gb_months * price, 6)


def snapshot_cost(config, snapshot_gb_months):
    """Per-GB-month disk snapshot fee, in USD.

    Missing price means the usual $0.05
    per GB-month (AWS EBS lists $0.05
    per GB-month for standard tier
    snapshots, stored incrementally so
    only changed blocks count, and
    $0.0125 for the archive tier, a
    full copy with a 90-day minimum);
    null means there is no snapshot
    fee. Count billed GB-months of
    stored snapshot data, prorating
    part months. It bills on the cloud
    account, so neither the batch
    lane, service tier nor data
    residency changes it.
    """
    price = config.get(
        "snapshot_price_per_gb_month_usd", 0.05)
    if not snapshot_gb_months or not price:
        return 0.0
    return round(snapshot_gb_months * price, 6)


def file_storage_cost(config, file_storage_gb_months):
    """Per-GB-month shared file storage fee, in USD.

    Missing price means the usual $0.30
    per GB-month (AWS EFS lists $0.30
    per GB-month for Standard storage
    in us-east-1, $0.16 for One Zone,
    $0.016 for Infrequent Access with
    Elastic throughput and $0.008 for
    Archive); null means there is no
    file storage fee. Count billed
    GB-months of stored file data,
    prorating part months. It bills on
    the cloud account, so neither the
    batch lane, service tier nor data
    residency changes it.
    """
    price = config.get(
        "file_storage_price_per_gb_month_usd", 0.30)
    if not file_storage_gb_months or not price:
        return 0.0
    return round(file_storage_gb_months * price, 6)


def registry_storage_cost(config, registry_storage_gb_months):
    """Per-GB-month container registry storage fee, in USD.

    Missing price means the usual $0.10
    per GB-month (AWS ECR lists $0.10
    per GB-month for Standard storage,
    $0.04 for Archive with a 90-day
    minimum and $0.03 per GB to
    retrieve); null means there is no
    registry storage fee. Count billed
    GB-months of stored image layers,
    prorating part months and counting
    only paid GB-months past any free
    allowance. It bills on the cloud
    account, so neither the batch
    lane, service tier nor data
    residency changes it.
    """
    price = config.get(
        "registry_storage_price_per_gb_month_usd", 0.10)
    if not registry_storage_gb_months or not price:
        return 0.0
    return round(registry_storage_gb_months * price, 6)


def code_execution_billed_minutes(code_execution_minutes):
    """Minutes actually billed for one container session.

    Both major providers bill a 5-minute minimum per session,
    so a 1-minute run costs the same container time as a
    5-minute one; no session at all bills nothing.
    """
    if not code_execution_minutes:
        return 0
    return max(CODE_EXECUTION_MINIMUM_MINUTES, code_execution_minutes)


def code_execution_cost(config, code_execution_minutes):
    """Container-time fee for hosted code execution, in USD.

    Missing price means the usual $0.09 per hour (OpenAI's
    $0.03 per 20-minute 1 GB session); null means execution
    carries no container fee. The 5-minute minimum applies
    before the rate (see code_execution_billed_minutes).
    """
    price = config.get("code_execution_price_per_hour_usd", 0.09)
    billed = code_execution_billed_minutes(code_execution_minutes)
    if not billed or not price:
        return 0.0
    return round(billed / 60 * price, 6)


def vector_store_billed_gb(config, vector_store_gb):
    """GB actually billed for hosted vector storage.

    The free allowance (1 GB by default, across all stores)
    comes off first, so a small store bills nothing and a
    store at exactly the allowance still bills nothing.
    Null free_gb means the provider gives no allowance.
    """
    if not vector_store_gb:
        return 0
    free = config.get("vector_storage_free_gb", 1)
    return round(max(0, vector_store_gb - (free or 0)), 6)


def vector_storage_cost(config, vector_store_gb,
                        vector_store_days=None):
    """Storage rent for a hosted vector store, in USD.

    Missing price means the usual $0.10 per GB per day; null
    means storage carries no rent. Days defaults to one, so
    a bare size prices a single day of keeping the index.
    """
    price = config.get("vector_storage_price_per_gb_day_usd", 0.10)
    billed = vector_store_billed_gb(config, vector_store_gb)
    days = 1 if vector_store_days is None else vector_store_days
    if not billed or not days or not price:
        return 0.0
    return round(billed * days * price, 6)


def cache_storage_cost(config, model, cache_storage_tokens,
                       cache_storage_hours=None):
    """Rent for an explicit prompt cache, in USD.

    Cached reads bill cheap, but an explicit cache object also
    rents by size and time: Gemini lists $1.00 per 1M cached
    tokens per hour on Flash models and $4.50 on Pro, whether
    or not the cache is read, while implicit caching carries
    no storage charge. The rate is per model
    (price_per_1m_cache_storage_hour_usd); undeclared means
    3x the input rate, null or 0 means storage is free.
    Hours defaults to one.
    """
    if not cache_storage_tokens:
        return 0.0
    entry = config["models"][model]
    price = entry.get(
        "price_per_1m_cache_storage_hour_usd",
        3.0 * entry["price_per_1m_input_usd"],
    )
    hours = 1 if cache_storage_hours is None else cache_storage_hours
    if not price or not hours:
        return 0.0
    return round(cache_storage_tokens / 1_000_000 * hours * price, 6)


def normalise_search_context_size(search_context_size):
    """Canonical search context size, or None.

    Search-grounded APIs let the caller pick how much web
    context a call pulls in (low, medium or high) and price
    the flat per-request fee by that choice, so the size is
    a per-call pricing choice, not a model property. None
    means the call carries no per-request fee at all.
    """
    if search_context_size is None:
        return None
    size = str(search_context_size).lower()
    if size not in SEARCH_CONTEXT_SIZES:
        raise ValueError(
            "search_context_size must be 'low', 'medium' or 'high'"
        )
    return size


def request_fee_cost(config, model, search_context_size):
    """Flat per-request fee for a search-grounded call, in USD.

    Some providers bill every request twice: once for tokens
    and once flat per call, scaled by search context size.
    Perplexity's Sonar lists $5/$8/$12 per 1,000 requests at
    low/medium/high context and Sonar Pro $6/$10/$14, charged
    however short the answer is, so on a short lookup the fee
    can outweigh the tokens several times over. The rate is
    per model (request_fee_per_1k_usd by size); undeclared
    sizes fall back to the Sonar schedule, and a null model
    value means no per-request fee.
    """
    size = normalise_search_context_size(search_context_size)
    if size is None:
        return 0.0
    fees = config["models"][model].get(
        "request_fee_per_1k_usd", DEFAULT_REQUEST_FEE_PER_1K_USD
    )
    if not fees:
        return 0.0
    price = fees.get(size, DEFAULT_REQUEST_FEE_PER_1K_USD[size])
    if not price:
        return 0.0
    return round(price / 1000, 6)


def data_residency_multiplier(config):
    """Configured residency uplift; missing means the usual 1.1x,
    null means the provider charges no premium for pinning
    inference to one geography."""
    multiplier = config.get("data_residency_multiplier", 1.1)
    return 1.0 if multiplier is None else multiplier


def long_context_rates(entry, input_tokens):
    """(input, output) multipliers when a request crosses the
    model's long-context threshold, else None.

    Several providers re-rate the whole request once the prompt
    passes a size line far below the context window: Gemini Pro
    and Grok double input (1.5x or 2x output) past 200k prompt
    tokens, OpenAI does the same past 272k input tokens, and the
    higher rate covers every token, not just the ones past the
    line, so a prompt 1% over can cost twice a prompt 1% under.
    Other models price flat across the full window; leave the
    threshold out for those. Multipliers default to the common
    2x input / 1.5x output when a threshold is declared alone.
    """
    threshold = entry.get("long_context_threshold_tokens")
    if not threshold or not input_tokens or input_tokens <= threshold:
        return None
    input_multiplier = entry.get("long_context_input_multiplier")
    output_multiplier = entry.get("long_context_output_multiplier")
    return (
        2.0 if input_multiplier is None else input_multiplier,
        1.5 if output_multiplier is None else output_multiplier,
    )


CACHE_WRITE_TTLS = ("5m", "1h")


def normalise_cache_write_ttl(cache_write_ttl):
    """Canonical cache-write lifetime, or None.

    Anthropic prices the two lifetimes differently: a 5-minute
    cache write bills 1.25x the input rate and a 1-hour write
    bills 2x, so the lifetime is a per-call pricing choice, not
    a model property. None means the usual short lifetime.
    """
    if cache_write_ttl is None:
        return None
    ttl = str(cache_write_ttl).lower()
    if ttl not in CACHE_WRITE_TTLS:
        raise ValueError("cache_write_ttl must be '5m' or '1h'")
    return ttl


def estimate_cost(model, tokens, config, input_tokens=None,
                  output_tokens=None, cached_input_tokens=None,
                  batch_api=False, cache_write_input_tokens=None,
                  reasoning_tokens=None, service_tier=None,
                  web_searches=None, data_residency=False,
                  cache_write_ttl=None, audio_input_tokens=None,
                  audio_output_tokens=None, file_searches=None,
                  code_execution_minutes=None,
                  vector_store_gb=None, vector_store_days=None,
                  image_input_tokens=None, image_output_tokens=None,
                  cache_storage_tokens=None,
                  cache_storage_hours=None,
                  search_context_size=None, rerank_searches=None,
                  embedding_tokens=None,
                  transcription_minutes=None,
                  tts_characters=None, video_seconds=None,
                  generated_images=None, ocr_pages=None,
                  translation_characters=None,
                  music_minutes=None, dubbing_minutes=None,
          sound_effect_minutes=None,
          avatar_minutes=None,
          browser_minutes=None,
          voice_call_minutes=None,
          sms_segments=None,
          email_sends=None,
          whatsapp_messages=None,
          otp_verifications=None,
          geocoding_requests=None,
          identity_checks=None,
          signature_envelopes=None,
          shipping_labels=None,
          tax_transactions=None,
          address_validations=None,
          email_verifications=None,
          directions_requests=None,
          places_searches=None,
          phone_lookups=None,
          proxy_gb=None,
          meeting_bot_minutes=None,
          screenshot_captures=None,
          pdf_documents=None,
          weather_calls=None,
          fx_calls=None,
          ip_lookups=None,
          news_calls=None,
          captcha_solves=None,
          market_data_calls=None,
          egress_gb=None,
          function_gb_seconds=None,
          storage_gb_months=None,
          api_gateway_requests=None,
          queue_requests=None,
          log_gb=None,
          db_write_units=None,
          db_read_units=None,
          dns_queries=None,
          event_bus_events=None,
          push_notifications=None,
          waf_requests=None,
          workflow_transitions=None,
          storage_write_requests=None,
          storage_read_requests=None,
          function_requests=None,
          cdn_requests=None,
          load_balancer_hours=None,
          nat_gateway_hours=None,
          public_ipv4_hours=None,
          vpn_connection_hours=None,
          vpc_endpoint_hours=None,
          transit_gateway_attachment_hours=None,
          eks_cluster_hours=None,
          secret_months=None,
          kms_key_months=None,
          hosted_zone_months=None,
          volume_gb_months=None,
          snapshot_gb_months=None,
          file_storage_gb_months=None,
          registry_storage_gb_months=None):
    """Rough cost in USD. With a token split, input and output tokens
    are priced at their own rates; without one, half the tokens are
    assumed input and half output. Cached input tokens (a subset of
    input_tokens served from the provider's prompt cache) are priced
    at price_per_1m_cached_input_usd when declared, else at a tenth
    of the input rate: cache reads bill around 0.1x input at the
    major providers, so pricing a mostly-cached prompt at the full
    input rate overstates its cost several times over.
    cache_write_input_tokens are the part of the input written into
    the cache on this call, priced at
    price_per_1m_cache_write_input_usd when declared, else 1.25x
    the input rate: Anthropic and OpenAI bill a cache write above
    the plain input rate, so a first call that warms the cache
    costs more, not less, than no caching. cache_write_ttl="1h"
    prices the write at price_per_1m_cache_write_1h_input_usd
    when declared, else 2x the input rate, because Anthropic's
    one-hour cache bills 2x against 1.25x for five minutes; one
    config can then price both lifetimes per call.
    Cached reads and cache writes are disjoint subsets of the
    input. audio_input_tokens and audio_output_tokens are the
    spoken parts of the input and visible output, priced at
    price_per_1m_audio_input_usd / price_per_1m_audio_output_usd
    when declared, else 8x the input rate and 4x the output
    rate: realtime voice models bill audio far above text (one
    flagship lists $32 per 1M audio input and $64 audio output
    against $4 text input), so a voice call priced as text
    understates its cost several times over. Audio input is
    disjoint from cached reads and writes; audio output is part
    of the visible output, never of reasoning.
    image_input_tokens and image_output_tokens are the picture
    parts of the input and visible output, priced at
    price_per_1m_image_input_usd / price_per_1m_image_output_usd
    when declared, else 1.6x the input rate and 2x the output
    rate: image models bill image tokens apart from text (one
    current schedule lists $8 per 1M image input and $30 image
    output against $5 text input), so an image edit priced as
    text understates its cost. Image input is disjoint from
    cached reads, cache writes and audio; image output is
    disjoint from audio output and never part of reasoning.
    reasoning_tokens are hidden thinking tokens on top of
    the visible output, billed at the output rate (providers charge
    reasoning as output), so they are added to output_tokens here.
    With
    batch_api, the whole estimate (cached part included: the
    discounts stack) is cut by batch_api_discount_percent, 50 by
    default, because async batch lanes bill about half the
    synchronous rate. service_tier multiplies the whole estimate
    (cached and reasoning parts included, as providers apply the
    tier to every rate): flex is about 0.5x standard and priority
    about 2x, set per provider in service_tier_multipliers.
    web_searches adds the flat per-call search fee (see
    web_search_cost) after the batch and service-tier adjustments:
    the fee is per search, not per token, so neither lane changes
    it, and it is owed even when the token count is unknown. The
    retrieved content still bills as input tokens, so count it in
    input_tokens as well. file_searches adds the same kind of flat
    per-call fee for hosted file search over your own documents
    (see file_search_cost), also after the adjustments and also
    owed with unknown tokens; count the retrieved chunks in
    input_tokens too. code_execution_minutes adds the hosted
    container fee (see code_execution_cost): code runs in a
    rented sandbox billed by time with a 5-minute minimum, so
    a short analysis job can cost more in container time than
    in tokens. It is likewise flat, after the adjustments and
    owed with unknown tokens. vector_store_gb with
    vector_store_days adds the vector-storage rent (see
    vector_storage_cost): the index behind file search bills
    per GB per day after a free allowance whether or not it
    is searched, so a retrieval task can carry a month of
    rent on top of its calls. It is likewise flat, after the
    adjustments and owed with unknown tokens.
    cache_storage_tokens with cache_storage_hours adds the
    explicit prompt-cache rent (see cache_storage_cost): the
    cache object bills per token per hour on top of the cheap
    cached reads, at the chosen model's own storage rate, so
    keeping a large cache alive on a strong model costs far
    more than on a cheap one. It is likewise flat, after the
    adjustments and owed with unknown tokens.
    search_context_size adds the flat per-request fee of a
    search-grounded call (see request_fee_cost) at the chosen
    model's own schedule for that context size, likewise flat,
    after the adjustments and owed with unknown tokens: the
    fee is per request, so neither lane nor answer length
    changes it. rerank_searches adds the flat per-search
    reranking fee (see rerank_cost): ordering the retrieved
    candidates bills per query searched, on top of the file
    search that found them, likewise flat, after the
    adjustments and owed with unknown tokens.
    embedding_tokens adds the embedding fee (see
    embedding_cost): turning the query or corpus into
    vectors bills per token on a separate embedding model,
    owed with unknown chat tokens, and the batch lane
    discounts it like chat tokens while service tier and
    data residency (chat-model lanes) leave it unchanged.
    transcription_minutes adds the per-minute transcription
    fee (see transcription_cost): turning recorded audio
    into text bills by duration on a separate model, owed
    with unknown chat tokens, unchanged by batch lane,
    service tier and data residency.
    tts_characters adds the per-character speech fee (see
    tts_cost): speaking the answer aloud bills by character
    on a separate model, owed with unknown chat tokens,
    unchanged by batch lane, service tier and data
    residency, and stacks with the transcription fee when
    a voice task listens and then replies.
    video_seconds adds the per-second video generation
    fee (see video_cost): generating a clip bills by
    output second on a separate model, owed with
    unknown chat tokens, unchanged by batch lane,
    service tier and data residency, and stacks with
    the speech fee when a task narrates its clip.
    generated_images adds the per-image generation fee
    (see image_generation_cost): generating a picture
    bills flat per image on a separate model, apart
    from image tokens in the chat call, owed with
    unknown chat tokens, unchanged by batch lane,
    service tier and data residency, and stacks with
    the video fee when a task makes stills and a clip.
    ocr_pages adds the per-page OCR fee (see ocr_cost):
    reading scanned pages bills flat per page on a
    separate model, apart from the input tokens the
    extracted text later bills, owed with unknown chat
    tokens, unchanged by batch lane, service tier and
    data residency, and stacks with the embedding fee
    when a task reads a corpus and then indexes it.
    translation_characters adds the per-character
    translation fee (see translation_cost): translating
    text bills flat per source character on a separate
    model, apart from speech characters, owed with
    unknown chat tokens, unchanged by batch lane,
    service tier and data residency, and stacks with
    the OCR fee when a task reads a document and then
    translates it.
    music_minutes adds the per-minute music generation
    fee (see music_cost): composing a track bills flat
    per minute of audio on a separate model, apart
    from speech characters and video seconds, owed
    with unknown chat tokens, unchanged by batch lane,
    service tier and data residency, and stacks with
    the video fee when a task scores its clip.
    dubbing_minutes adds the per-minute dubbing fee
    (see dubbing_cost): dubbing bills flat per billed
    minute (source minutes times target languages) on
    a separate model, owed with unknown chat tokens,
    unchanged by batch lane, service tier and data
    residency, and stacks with the translation fee.
    sound_effect_minutes adds the per-minute sound
    effect fee (see sound_effect_cost): generating
    foley bills flat per minute of audio on a separate
    model, owed with unknown chat tokens, unchanged by
    batch lane, service tier and data residency, and
    stacks with the music fee.
    avatar_minutes adds the per-minute avatar video
    fee (see avatar_cost): a presenter clip bills flat
    per minute of finished video on a separate engine,
    owed with unknown chat tokens, unchanged by batch
    lane, service tier and data residency, and stacks
    with the video fee.
    browser_minutes adds the hosted browser session
    fee (see browser_cost): a cloud browser rents flat
    per hour with a 1-minute minimum, owed with unknown
    chat tokens, unchanged by batch lane, service tier
    and data residency, and stacks with the container
    fee.
    voice_call_minutes adds the per-minute voice call
    fee (see voice_call_cost): a live voice-agent call
    bills flat per minute with a 10-second minimum,
    owed with unknown chat tokens, unchanged by batch
    lane, service tier and data residency, and stacks
    with the browser fee.
    sms_segments adds the per-segment SMS fee (see
    sms_cost): each 160-character segment bills flat,
    owed with unknown chat tokens, unchanged by batch
    lane, service tier and data residency, and stacks
    with the voice call fee.
    email_sends adds the per-recipient email fee (see
    email_cost): each recipient bills flat per 1,000,
    owed with unknown chat tokens, unchanged by batch
    lane, service tier and data residency, and stacks
    with the SMS fee.
    whatsapp_messages adds the per-message WhatsApp fee
    (see whatsapp_cost): each delivered message bills
    flat, owed with unknown chat tokens, unchanged by
    batch lane, service tier and data residency, and
    stacks with the email fee.
    otp_verifications adds the per-verification one-time
    code fee (see otp_cost): each successful verification
    bills flat, owed with unknown chat tokens, unchanged
    by batch lane, service tier and data residency, and
    stacks with the SMS and WhatsApp channel fees.
    geocoding_requests adds the per-request geocoding
    fee (see geocoding_cost): each address lookup bills
    flat per 1,000, owed with unknown chat tokens,
    unchanged by batch lane, service tier and data
    residency, and stacks with the OTP fee.
    identity_checks adds the per-check identity fee
    (see identity_cost): each completed document and
    selfie check bills flat, owed with unknown chat
    tokens, unchanged by batch lane, service tier and
    data residency, and stacks with the OTP and
    geocoding fees.
    signature_envelopes adds the per-envelope
    e-signature fee (see signature_cost): each
    envelope sent bills flat whether it is signed or
    not, owed with unknown chat tokens, unchanged by
    batch lane, service tier and data residency, and
    stacks with the identity fee.
    shipping_labels adds the per-label shipping
    platform fee (see shipping_label_cost): each label
    bought bills flat apart from its postage, owed
    with unknown chat tokens, unchanged by batch lane,
    service tier and data residency, and stacks with
    the signature fee.
    tax_transactions adds the per-transaction tax
    calculation fee (see tax_cost): each transaction
    taxed bills flat apart from the tax itself, owed
    with unknown chat tokens, unchanged by batch lane,
    service tier and data residency, and stacks with
    shipping label fee.
    address_validations adds the per-request address
    validation fee (see address_validation_cost): each
    address checked bills flat apart from geocoding and
    the shipping label, owed with unknown chat tokens,
    unchanged by batch lane, service tier and data
    residency, and stacks with the tax fee and the address validation fee.
    email_verifications adds the per-check email
    verification fee (see email_verification_cost):
    each address checked bills flat apart from sending
    the email, owed with unknown chat tokens, unchanged
    by batch lane, service tier and data residency, and
    stacks with the email fee.
    directions_requests adds the per-request directions
    fee (see directions_cost): each route requested
    bills flat apart from geocoding its addresses, owed
    with unknown chat tokens, unchanged by batch lane,
    service tier and data residency, and stacks with
    the geocoding fee.
    places_searches adds the per-request places search
    fee (see places_search_cost): each search requested
    bills flat apart from geocoding or routing to the
    places found, owed with unknown chat tokens,
    unchanged by batch lane, service tier and data
    residency, and stacks with the directions fee.
    phone_lookups adds the per-lookup phone lookup fee
    (see phone_lookup_cost): each paid lookup bills
    flat apart from any message or code sent to the
    number, owed with unknown chat tokens, unchanged
    by batch lane, service tier and data residency,
    and stacks with the SMS and OTP fees.
    proxy_gb adds the per-gigabyte residential
    proxy fee (see proxy_cost): traffic through
    the proxy bills flat apart from any hosted
    browser session carrying it, owed with unknown
    chat tokens, unchanged by batch lane, service
    tier and data residency, and stacks with the
    browser fee.
    meeting_bot_minutes adds the per-hour meeting
    recording bot fee (see meeting_bot_cost): time
    the bot records bills flat apart from any
    transcription of the recording, owed with
    unknown chat tokens, unchanged by batch lane,
    service tier and data residency, and stacks
    with the transcription fee.
    screenshot_captures adds the per-capture
    screenshot fee (see screenshot_cost): each
    capture rendered bills flat apart from any
    hosted browser session visiting the page,
    owed with unknown chat tokens, unchanged by
    batch lane, service tier and data residency,
    and stacks with the browser fee.
    pdf_documents adds the per-document PDF
    rendering fee (see pdf_cost): each document
    rendered bills flat apart from any screenshot
    captures of the same pages, owed with unknown
    chat tokens, unchanged by batch lane, service
    tier and data residency, and stacks with the
    screenshot fee.
    weather_calls adds the per-call weather
    data fee (see weather_cost): each paid call
    bills flat apart from any geocoding of the
    place, owed with unknown chat tokens,
    unchanged by batch lane, service tier and
    data residency, and stacks with the
    geocoding fee.
    fx_calls adds the per-call exchange-rate
    fee (see fx_cost): each paid call bills
    flat apart from any weather check for the
    same trip or invoice, owed with unknown
    chat tokens, unchanged by batch lane,
    service tier and data residency, and
    stacks with the weather fee.
    ip_lookups adds the per-lookup IP
    geolocation fee (see ip_lookup_cost): each
    paid lookup bills flat apart from any
    exchange-rate call for the same visitor,
    owed with unknown chat tokens, unchanged
    by batch lane, service tier and data
    residency, and stacks with the fx fee.
    news_calls adds the per-call news data
    fee (see news_cost): each paid call bills
    flat apart from any IP lookup for the
    same reader, owed with unknown chat
    tokens, unchanged by batch lane, service
    tier and data residency, and stacks with
    the ip lookup fee.
    captcha_solves adds the per-solve CAPTCHA
    fee (see captcha_cost): each successful
    solve bills flat apart from any news call
    for the same task, owed with unknown chat
    tokens, unchanged by batch lane, service
    tier and data residency, and stacks with
    the news fee.
    market_data_calls adds the per-call market
    data fee (see market_data_cost): each paid
    call bills flat apart from any CAPTCHA
    solve for the same task, owed with unknown
    chat tokens, unchanged by batch lane,
    service tier and data residency, and stacks
    with the captcha fee.
    egress_gb adds the per-gigabyte cloud
    egress fee (see egress_cost): paid
    gigabytes sent to the internet bill flat
    apart from any market data call for the
    same task, owed with unknown chat tokens,
    unchanged by batch lane, service tier and
    data residency, and stacks with the
    market data fee.
    function_gb_seconds adds the per-GB-second
    serverless function fee (see
    function_cost): paid duration times memory
    bills flat apart from any egress for the
    same task, owed with unknown chat tokens,
    unchanged by batch lane, service tier and
    data residency, and stacks with the egress
    fee.
    storage_gb_months adds the per-GB-month
    object storage fee (see storage_cost):
    paid gigabytes kept over time bill flat
    apart from any function time for the same
    task, owed with unknown chat tokens,
    unchanged by batch lane, service tier and
    data residency, and stacks with the
    function fee.
    api_gateway_requests adds the per-million
    API gateway request fee (see
    api_gateway_cost): paid requests received
    bill flat apart from any storage for the
    same task, owed with unknown chat tokens,
    unchanged by batch lane, service tier and
    data residency, and stacks with the
    storage fee.
    queue_requests adds the per-million
    message queue request fee (see
    queue_cost): paid queue requests bill
    flat apart from any gateway requests for
    the same task, owed with unknown chat
    tokens, unchanged by batch lane, service
    tier and data residency, and stacks with
    the gateway fee.
    log_gb adds the per-gigabyte log
    ingestion fee (see log_ingestion_cost):
    paid gigabytes ingested bill flat apart
    from any queue requests for the same
    task, owed with unknown chat tokens,
    unchanged by batch lane, service tier
    and data residency, and stacks with the
    queue fee.
    db_write_units adds the per-million
    database write fee (see db_write_cost):
    paid write units bill flat apart from
    any logs for the same task, owed with
    unknown chat tokens, unchanged by batch
    lane, service tier and data residency,
    and stacks with the log fee.
    db_read_units adds the per-million
    database read fee (see db_read_cost):
    paid read units bill flat apart from
    any writes for the same task, owed with
    unknown chat tokens, unchanged by batch
    lane, service tier and data residency,
    and stacks with the write fee.
    dns_queries adds the per-million DNS
    query fee (see dns_cost): paid queries
    bill flat apart from any database reads
    for the same task, owed with unknown
    chat tokens, unchanged by batch lane,
    service tier and data residency, and
    stacks with the database read fee.
    event_bus_events adds the per-million
    event-bus fee (see event_bus_cost):
    paid billed events bill flat apart
    from any DNS queries for the same
    task, owed with unknown chat tokens,
    unchanged by batch lane, service tier
    and data residency, and stacks with
    the DNS fee.
    push_notifications adds the per-million
    mobile push fee (see
    push_notification_cost): paid
    notifications bill flat apart from
    any event-bus events for the same
    task, owed with unknown chat tokens,
    unchanged by batch lane, service tier
    and data residency, and stacks with
    the event-bus fee.
    waf_requests adds the per-million WAF
    inspection fee (see waf_cost):
    inspected requests bill flat apart
    from any push notifications for the
    same task, owed with unknown chat
    tokens, unchanged by batch lane,
    service tier and data residency, and
    stacks with the push fee.
    workflow_transitions adds the
    per-million workflow transition fee
    (see workflow_cost): paid state
    transitions bill flat apart from any
    WAF requests for the same task, owed
    with unknown chat tokens, unchanged
    by batch lane, service tier and data
    residency, and stacks with the WAF
    fee.
    storage_write_requests adds the
    per-million storage write request
    fee (see storage_write_cost): write
    requests bill flat apart from any
    workflow transitions for the same
    task, owed with unknown chat tokens,
    unchanged by batch lane, service
    tier and data residency, and stacks
    with the workflow fee.
    storage_read_requests adds the
    per-million storage read request
    fee (see storage_read_cost): read
    requests bill flat apart from any
    storage write requests for the same
    task, owed with unknown chat tokens,
    unchanged by batch lane, service
    tier and data residency, and stacks
    with the storage write fee.
    function_requests adds the
    per-million function request fee
    (see function_request_cost):
    invocations bill flat apart from any
    storage read requests for the same
    task, owed with unknown chat tokens,
    unchanged by batch lane, service
    tier and data residency, and stacks
    with the storage read fee.
    cdn_requests adds the per-million
    CDN request fee (see
    cdn_request_cost): viewer requests
    bill flat apart from any function
    requests for the same task, owed
    with unknown chat tokens, unchanged
    by batch lane, service tier and data
    residency, and stacks with the
    function request fee.
    load_balancer_hours adds the per-hour
    load balancer fee (see
    load_balancer_cost): the balancer
    bills for every hour it exists, owed
    with unknown chat tokens, unchanged
    by batch lane, service tier and data
    residency, and stacks with the CDN
    request fee.
    nat_gateway_hours adds the per-hour
    NAT gateway fee (see
    nat_gateway_cost): the gateway bills
    for every hour it exists, owed with
    unknown chat tokens, unchanged by
    batch lane, service tier and data
    residency, and stacks with the load
    balancer fee.
    public_ipv4_hours adds the per-hour
    public IPv4 address fee (see
    public_ipv4_cost): the address bills
    for every hour it is held, in use or
    idle, owed with unknown chat tokens,
    unchanged by batch lane, service
    tier and data residency, and stacks
    with the NAT gateway fee.
    vpn_connection_hours adds the per-hour
    VPN connection fee (see
    vpn_connection_cost): the connection
    bills for every hour it is up,
    traffic or not, owed with unknown
    chat tokens, unchanged by batch
    lane, service tier and data
    residency, and stacks with the
    public IPv4 fee.
    vpc_endpoint_hours adds the per-hour
    interface VPC endpoint fee (see
    vpc_endpoint_cost): the endpoint
    bills for every hour it stays
    provisioned in each Availability
    Zone, traffic or not, owed with
    unknown chat tokens, unchanged by
    batch lane, service tier and data
    residency, and stacks with the VPN
    connection fee.
    transit_gateway_attachment_hours
    adds the per-hour transit gateway
    attachment fee (see
    transit_gateway_attachment_cost):
    each attachment bills for every hour
    it exists, traffic or not, owed with
    unknown chat tokens, unchanged by
    batch lane, service tier and data
    residency, and stacks with the VPC
    endpoint fee.
    eks_cluster_hours adds the per-hour
    managed Kubernetes cluster fee (see
    eks_cluster_cost): the control plane
    bills for every hour it exists, pods
    or not, owed with unknown chat
    tokens, unchanged by batch lane,
    service tier and data residency, and
    stacks with the transit gateway
    attachment fee.
    secret_months adds the per-month
    stored secret fee (see secret_cost):
    each secret bills for every month it
    exists, read or not, owed with
    unknown chat tokens, unchanged by
    batch lane, service tier and data
    residency, and stacks with the EKS
    cluster fee.
    kms_key_months adds the per-month
    KMS key fee (see kms_key_cost):
    each customer managed key bills for
    every month it exists, used or not,
    owed with unknown chat tokens,
    unchanged by batch lane, service
    tier and data residency, and stacks
    with the stored secret fee.
    hosted_zone_months adds the
    per-month DNS hosted zone fee (see
    hosted_zone_cost): each zone bills
    for every month it exists, queried
    or not, owed with unknown chat
    tokens, unchanged by batch lane,
    service tier and data residency,
    and stacks with the KMS key fee.
    volume_gb_months adds the
    per-GB-month block volume fee (see
    volume_cost): each volume bills
    for the size provisioned, used or
    not, owed with unknown chat
    tokens, unchanged by batch lane,
    service tier and data residency,
    and stacks with the hosted zone
    fee.
    snapshot_gb_months adds the
    per-GB-month disk snapshot fee
    (see snapshot_cost): stored
    snapshot data bills for every
    month it is kept, owed with
    unknown chat tokens, unchanged by
    batch lane, service tier and data
    residency, and stacks with the
    block volume fee.
    file_storage_gb_months adds the
    per-GB-month shared file storage
    fee (see file_storage_cost):
    stored file data bills for every
    month it is kept, mounted or not,
    owed with unknown chat tokens,
    unchanged by batch lane, service
    tier and data residency, and
    stacks with the disk snapshot
    fee.
    registry_storage_gb_months adds
    the per-GB-month container
    registry storage fee (see
    registry_storage_cost): stored
    image layers bill for every month
    they are kept, pulled or not,
    owed with unknown chat tokens,
    unchanged by batch lane, service
    tier and data residency, and
    stacks with the shared file
    storage fee.
    A model declaring
    long_context_threshold_tokens re-rates the whole request when
    the input passes it (see long_context_rates): every input-side
    rate, cached reads and writes included, takes the input
    multiplier and output plus reasoning take the output one,
    before the batch and service-tier adjustments. Without a
    split the assumed half of tokens is the input judged against
    the threshold. data_residency multiplies the token cost by
    data_residency_multiplier (1.1 by default): regional
    processing and US-only inference bill about 10% over global
    routing on every token category, cached reads and writes
    included, while the flat web-search fee is not a token rate
    and stays unchanged, as do both flat search fees and the
    container fee, the vector-storage rent, the cache rent,
    the per-request fee, the rerank fee, the embedding
    fee, the transcription fee, the speech fee, the video fee
    the image generation fee, the OCR fee and the
    translation fee, the
    music fee, the dubbing fee, the sound effect fee
    and the avatar fee, the browser fee and the
    voice call fee, the SMS fee, the email fee and
    the WhatsApp fee, the OTP fee and
    the geocoding fee, the identity fee and the
    signature fee, the shipping label fee and
    the tax fee, the address validation fee and
    the email verification fee.
    Returns 0.0 when tokens is unknown and no searches,
    container time or storage are given; the
    estimate is a planning aid, not a bill."""
    if not tokens:
        return round(web_search_cost(config, web_searches)
                     + file_search_cost(config, file_searches)
                     + code_execution_cost(
                         config, code_execution_minutes)
                     + vector_storage_cost(
                         config, vector_store_gb,
                         vector_store_days)
                     + cache_storage_cost(
                         config, model, cache_storage_tokens,
                         cache_storage_hours)
                     + request_fee_cost(
                         config, model, search_context_size)
                     + rerank_cost(config, rerank_searches)
                     + embedding_cost(
                         config, embedding_tokens, batch_api)
                     + transcription_cost(
                         config, transcription_minutes)
                     + tts_cost(config, tts_characters)
                     + video_cost(config, video_seconds)
                     + image_generation_cost(
                         config, generated_images)
                     + ocr_cost(config, ocr_pages)
                     + translation_cost(
                         config, translation_characters)
                     + music_cost(config, music_minutes)
                 + dubbing_cost(config, dubbing_minutes)
                 + sound_effect_cost(
                     config, sound_effect_minutes)
                 + avatar_cost(config, avatar_minutes)
                 + browser_cost(config, browser_minutes)
                 + voice_call_cost(
                     config, voice_call_minutes)
                 + sms_cost(config, sms_segments)
                 + email_cost(config, email_sends)
                 + whatsapp_cost(
                     config, whatsapp_messages)
                 + otp_cost(
                     config, otp_verifications)
                 + geocoding_cost(
                     config, geocoding_requests)
                 + identity_cost(
                     config, identity_checks)
                 + signature_cost(
                     config, signature_envelopes)
                 + shipping_label_cost(
                     config, shipping_labels)
                 + tax_cost(
                     config, tax_transactions)
                 + address_validation_cost(
                     config, address_validations)
                 + email_verification_cost(
                     config, email_verifications)
                 + directions_cost(
                     config, directions_requests)
                 + places_search_cost(
                     config, places_searches)
                 + phone_lookup_cost(
                     config, phone_lookups)
                 + proxy_cost(
                     config, proxy_gb)
                 + meeting_bot_cost(
                     config, meeting_bot_minutes)
                 + screenshot_cost(
                     config, screenshot_captures)
                 + pdf_cost(
                     config, pdf_documents)
                 + weather_cost(
                     config, weather_calls)
                 + fx_cost(
                     config, fx_calls)
                 + ip_lookup_cost(
                     config, ip_lookups)
                 + news_cost(
                     config, news_calls)
                 + captcha_cost(
                     config, captcha_solves)
                 + market_data_cost(
                     config, market_data_calls)
                 + egress_cost(
                     config, egress_gb)
                 + function_cost(
                     config, function_gb_seconds)
                 + storage_cost(
                     config, storage_gb_months)
                 + api_gateway_cost(
                     config, api_gateway_requests)
                 + queue_cost(
                     config, queue_requests)
                 + log_ingestion_cost(
                     config, log_gb)
                 + db_write_cost(
                     config, db_write_units)
                 + db_read_cost(
                     config, db_read_units)
                 + dns_cost(
                     config, dns_queries)
                 + event_bus_cost(
                     config, event_bus_events)
                 + push_notification_cost(
                     config, push_notifications)
                 + waf_cost(
                     config, waf_requests)
                 + workflow_cost(
                     config, workflow_transitions)
                 + storage_write_cost(
                     config, storage_write_requests)
                 + storage_read_cost(
                     config, storage_read_requests)
                 + function_request_cost(
                     config, function_requests)
                 + cdn_request_cost(
                     config, cdn_requests)
                 + load_balancer_cost(
                     config, load_balancer_hours)
                 + nat_gateway_cost(
                     config, nat_gateway_hours)
                 + public_ipv4_cost(
                     config, public_ipv4_hours)
                 + vpn_connection_cost(
                     config, vpn_connection_hours)
                 + vpc_endpoint_cost(
                     config, vpc_endpoint_hours)
                 + transit_gateway_attachment_cost(
                     config,
                     transit_gateway_attachment_hours)
                 + eks_cluster_cost(
                     config, eks_cluster_hours)
                 + secret_cost(
                     config, secret_months)
                 + kms_key_cost(
                     config, kms_key_months)
                 + hosted_zone_cost(
                     config, hosted_zone_months)
                 + volume_cost(
                     config, volume_gb_months)
                 + snapshot_cost(
                     config, snapshot_gb_months)
                 + file_storage_cost(
                     config, file_storage_gb_months)
                 + registry_storage_cost(
                     config, registry_storage_gb_months), 6)
    entry = config["models"][model]
    if input_tokens is not None or output_tokens is not None:
        in_tokens = input_tokens or 0
        out_tokens = output_tokens or 0
        cached = cached_input_tokens or 0
        cache_write = cache_write_input_tokens or 0
        audio_in = audio_input_tokens or 0
        audio_out = audio_output_tokens or 0
        image_in = image_input_tokens or 0
        image_out = image_output_tokens or 0
        audio_in_price = entry.get(
            "price_per_1m_audio_input_usd",
            8.0 * entry["price_per_1m_input_usd"],
        )
        audio_out_price = entry.get(
            "price_per_1m_audio_output_usd",
            4.0 * entry["price_per_1m_output_usd"],
        )
        image_in_price = entry.get(
            "price_per_1m_image_input_usd",
            1.6 * entry["price_per_1m_input_usd"],
        )
        image_out_price = entry.get(
            "price_per_1m_image_output_usd",
            2.0 * entry["price_per_1m_output_usd"],
        )
        cached_price = entry.get(
            "price_per_1m_cached_input_usd",
            0.1 * entry["price_per_1m_input_usd"],
        )
        if normalise_cache_write_ttl(cache_write_ttl) == "1h":
            cache_write_price = entry.get(
                "price_per_1m_cache_write_1h_input_usd",
                2.0 * entry["price_per_1m_input_usd"],
            )
        else:
            cache_write_price = entry.get(
                "price_per_1m_cache_write_input_usd",
                1.25 * entry["price_per_1m_input_usd"],
            )
        input_cost = (
            (in_tokens - cached - cache_write - audio_in - image_in)
            / 1_000_000 * entry["price_per_1m_input_usd"]
            + cached / 1_000_000 * cached_price
            + cache_write / 1_000_000 * cache_write_price
            + audio_in / 1_000_000 * audio_in_price
            + image_in / 1_000_000 * image_in_price
        )
        output_cost = (
            (out_tokens - audio_out - image_out + (reasoning_tokens or 0))
            / 1_000_000 * entry["price_per_1m_output_usd"]
            + audio_out / 1_000_000 * audio_out_price
            + image_out / 1_000_000 * image_out_price
        )
        effective_input = in_tokens
    else:
        half = tokens / 2
        input_cost = half / 1_000_000 * entry["price_per_1m_input_usd"]
        output_cost = half / 1_000_000 * entry["price_per_1m_output_usd"]
        effective_input = half
    rates = long_context_rates(entry, effective_input)
    if rates is not None:
        input_cost *= rates[0]
        output_cost *= rates[1]
    cost = input_cost + output_cost
    if batch_api:
        cost *= 1 - batch_discount_percent(config) / 100
    if service_tier is not None:
        cost *= service_tier_multiplier(config, service_tier)
    if data_residency:
        cost *= data_residency_multiplier(config)
    return round(cost + web_search_cost(config, web_searches)
                 + file_search_cost(config, file_searches)
                 + code_execution_cost(
                     config, code_execution_minutes)
                 + vector_storage_cost(
                     config, vector_store_gb,
                     vector_store_days)
                 + cache_storage_cost(
                     config, model, cache_storage_tokens,
                     cache_storage_hours)
                 + request_fee_cost(
                     config, model, search_context_size)
                 + rerank_cost(config, rerank_searches)
                 + embedding_cost(
                     config, embedding_tokens, batch_api)
                 + transcription_cost(
                     config, transcription_minutes)
                 + tts_cost(config, tts_characters)
                 + video_cost(config, video_seconds)
                 + image_generation_cost(
                     config, generated_images)
                 + ocr_cost(config, ocr_pages)
                 + translation_cost(
                     config, translation_characters)
                 + music_cost(config, music_minutes)
                 + dubbing_cost(config, dubbing_minutes)
                 + sound_effect_cost(
                     config, sound_effect_minutes)
                 + avatar_cost(config, avatar_minutes)
                 + browser_cost(config, browser_minutes)
                 + voice_call_cost(
                     config, voice_call_minutes)
                 + sms_cost(config, sms_segments)
                 + email_cost(config, email_sends)
                 + whatsapp_cost(
                     config, whatsapp_messages)
                 + otp_cost(
                     config, otp_verifications)
                 + geocoding_cost(
                     config, geocoding_requests)
                 + identity_cost(
                     config, identity_checks)
                 + signature_cost(
                     config, signature_envelopes)
                 + shipping_label_cost(
                     config, shipping_labels)
                 + tax_cost(
                     config, tax_transactions)
                 + address_validation_cost(
                     config, address_validations)
                 + email_verification_cost(
                     config, email_verifications)
                 + directions_cost(
                     config, directions_requests)
                 + places_search_cost(
                     config, places_searches)
                 + phone_lookup_cost(
                     config, phone_lookups)
                 + proxy_cost(
                     config, proxy_gb)
                 + meeting_bot_cost(
                     config, meeting_bot_minutes)
                 + screenshot_cost(
                     config, screenshot_captures)
                 + pdf_cost(
                     config, pdf_documents)
                 + weather_cost(
                     config, weather_calls)
                 + fx_cost(
                     config, fx_calls)
                 + ip_lookup_cost(
                     config, ip_lookups)
                 + news_cost(
                     config, news_calls)
                 + captcha_cost(
                     config, captcha_solves)
                 + market_data_cost(
                     config, market_data_calls)
                 + egress_cost(
                     config, egress_gb)
                 + function_cost(
                     config, function_gb_seconds)
                 + storage_cost(
                     config, storage_gb_months)
                 + api_gateway_cost(
                     config, api_gateway_requests)
                 + queue_cost(
                     config, queue_requests)
                 + log_ingestion_cost(
                     config, log_gb)
                 + db_write_cost(
                     config, db_write_units)
                 + db_read_cost(
                     config, db_read_units)
                 + dns_cost(
                     config, dns_queries)
                 + event_bus_cost(
                     config, event_bus_events)
                 + push_notification_cost(
                     config, push_notifications)
                 + waf_cost(
                     config, waf_requests)
                 + workflow_cost(
                     config, workflow_transitions)
                 + storage_write_cost(
                     config, storage_write_requests)
                 + storage_read_cost(
                     config, storage_read_requests)
                 + function_request_cost(
                     config, function_requests)
                 + cdn_request_cost(
                     config, cdn_requests)
                 + load_balancer_cost(
                     config, load_balancer_hours)
                 + nat_gateway_cost(
                     config, nat_gateway_hours)
                 + public_ipv4_cost(
                     config, public_ipv4_hours)
                 + vpn_connection_cost(
                     config, vpn_connection_hours)
                 + vpc_endpoint_cost(
                     config, vpc_endpoint_hours)
                 + transit_gateway_attachment_cost(
                     config,
                     transit_gateway_attachment_hours)
                 + eks_cluster_cost(
                     config, eks_cluster_hours)
                 + secret_cost(
                     config, secret_months)
                 + kms_key_cost(
                     config, kms_key_months)
                 + hosted_zone_cost(
                     config, hosted_zone_months)
                 + volume_cost(
                     config, volume_gb_months)
                 + snapshot_cost(
                     config, snapshot_gb_months)
                 + file_storage_cost(
                     config, file_storage_gb_months)
                 + registry_storage_cost(
                     config, registry_storage_gb_months), 6)


def month_spent(records, now=None):
    """Estimated spend in the current UTC month, from log records.

    Records without a parseable timestamp are ignored: they cannot be
    placed in a month, so they must not block routing.
    """
    now = now or datetime.now(timezone.utc)
    spent = 0.0
    for r in records:
        try:
            dt = datetime.fromisoformat(r.get("timestamp", ""))
        except (TypeError, ValueError):
            continue
        if dt.year == now.year and dt.month == now.month:
            spent += r.get("estimated_cost_usd", 0.0)
    return round(spent, 6)


def route(task, tokens, config, log_path, override=None, dry_run=False,
          input_tokens=None, output_tokens=None,
          cached_input_tokens=None, batch_api=False,
          cache_write_input_tokens=None, reasoning_tokens=None,
          service_tier=None, web_searches=None,
          data_residency=False, cache_write_ttl=None,
          audio_input_tokens=None, audio_output_tokens=None,
          file_searches=None, code_execution_minutes=None,
          vector_store_gb=None, vector_store_days=None,
          image_input_tokens=None, image_output_tokens=None,
          cache_storage_tokens=None, cache_storage_hours=None,
          search_context_size=None, rerank_searches=None,
          embedding_tokens=None,
          transcription_minutes=None, tts_characters=None,
          video_seconds=None, generated_images=None, ocr_pages=None,
          translation_characters=None,
          music_minutes=None, dubbing_minutes=None,
          sound_effect_minutes=None,
          avatar_minutes=None,
          browser_minutes=None,
          voice_call_minutes=None,
          sms_segments=None,
          email_sends=None,
          whatsapp_messages=None,
          otp_verifications=None,
          geocoding_requests=None,
          identity_checks=None,
          signature_envelopes=None,
          shipping_labels=None,
          tax_transactions=None,
          address_validations=None,
          email_verifications=None,
          directions_requests=None,
          places_searches=None,
          phone_lookups=None,
          proxy_gb=None,
          meeting_bot_minutes=None,
          screenshot_captures=None,
          pdf_documents=None,
          weather_calls=None,
          fx_calls=None,
          ip_lookups=None,
          news_calls=None,
          captcha_solves=None,
          market_data_calls=None,
          egress_gb=None,
          function_gb_seconds=None,
          storage_gb_months=None,
          api_gateway_requests=None,
          queue_requests=None,
          log_gb=None,
          db_write_units=None,
          db_read_units=None,
          dns_queries=None,
          event_bus_events=None,
          push_notifications=None,
          waf_requests=None,
          workflow_transitions=None,
          storage_write_requests=None,
          storage_read_requests=None,
          function_requests=None,
          cdn_requests=None,
          load_balancer_hours=None,
          nat_gateway_hours=None,
          public_ipv4_hours=None,
          vpn_connection_hours=None,
          vpc_endpoint_hours=None,
          transit_gateway_attachment_hours=None,
          eks_cluster_hours=None,
          secret_months=None,
          kms_key_months=None,
          hosted_zone_months=None,
          volume_gb_months=None,
          snapshot_gb_months=None,
          file_storage_gb_months=None,
          registry_storage_gb_months=None):
    """Route one task and log the decision.

    override: None, or "cheap"/"medium"/"strong" to force that model
    regardless of the scored difficulty. An override is flagged in the
    log record. Overriding to "medium" needs a medium model in the
    config, otherwise it raises ValueError.
    dry_run: when True, return the decision without writing to the log.
    input_tokens/output_tokens: pass the split instead of a single
    token total. The two ways of counting are mutually exclusive:
    passing --tokens together with a split raises ValueError, and a
    negative split count does too. The log records the split and
    "tokens" holds the total (input + output); the cost uses the real
    split instead of the 50/50 assumption, and the per-request token
    cap applies to the total. Either split count may be given on its
    own; the missing half counts as 0.
    monthly_budget_usd: when set in the config, a real (non-dry-run)
    route is refused with ValueError once this month's estimated spend
    plus the new task's cost would pass the cap, and the record carries
    a budget_warning once 80% of the cap is used. Dry runs never spend,
    so the cap does not apply to them.
    max_tokens_per_request: when set in the config, a real (non-dry-run)
    route is refused with ValueError when the token count is over the
    cap; a request exactly at the cap is allowed, and a token count of
    0 (unknown) is never refused. Dry runs are planning only, so the
    cap does not apply to them either.
    The record carries "fallback": the ordered list of other model
    names to try if the chosen model errors or rate-limits
    (stronger tiers first, then weaker ones as a last resort).
    context_window_tokens: when a model declares one and the token
    count passes it, the decision escalates to the cheapest stronger
    tier that fits (see escalate_for_context), even on an override
    or a dry run: the window is a physical limit, not a preference.
    The record then carries "context_escalated_from" with the tier
    difficulty alone would have picked. If no tier fits, ValueError
    and nothing is logged.
    max_output_tokens: the same physical-limit logic for the answer
    side (see escalate_for_output). When the known output (visible
    --output-tokens plus --reasoning-tokens, which counts against
    the cap) passes the chosen tier's declared cap, the decision
    escalates to the cheapest stronger tier that can write it, even
    on an override or a dry run, and the record carries
    "output_escalated_from". Without an output split the answer
    size is unknown, so nothing escalates; if no tier can write it,
    ValueError and nothing is logged.
    cached_input_tokens: how many of input_tokens the provider
    serves from its prompt cache, priced at the cached rate instead
    of the full input rate (see estimate_cost). It is a subset of
    the input, so it needs --input-tokens and cannot pass it; the
    log records it as "cached_input_tokens". Cached tokens still
    count toward the token cap and the context window: the model
    still holds them, they are just billed cheaper.
    cache_write_input_tokens: how many of input_tokens this call
    writes into the prompt cache, priced above the input rate
    (see estimate_cost). Like cached reads it needs --input-tokens;
    reads and writes together cannot pass the input, since a token
    is read from cache, written to it, or neither. The log records
    it as "cache_write_input_tokens". cache_write_ttl ("5m" or
    "1h") picks the write lifetime priced for this call (see
    estimate_cost); it needs cache_write_input_tokens, since a
    lifetime with no write prices nothing, and the log records it
    as "cache_write_ttl".
    reasoning_tokens: hidden thinking tokens beyond the visible
    --output-tokens, billed at the output rate (see estimate_cost).
    Needs --output-tokens so visible and hidden output are never
    double-counted or confused; counts toward the token total, the
    per-request cap and the context window. The log records it as
    "reasoning_tokens".
    batch_api: the task will run on the provider's async batch
    lane instead of synchronously, so its cost is cut by
    batch_api_discount_percent (50 by default; see estimate_cost).
    The always-strong baseline gets the same discount, so
    saved_vs_strong_usd still isolates the routing saving. The log
    records "batch_api" and the discount used. Batch work can wait
    hours for results, so this is a pricing choice the caller
    makes, never one the router makes for them.
    service_tier: flex, standard or priority (fast and default are
    accepted aliases), pricing the same model by speed at the
    service_tier_multipliers rate (0.5x, 1x, 2x by default). The
    always-strong baseline uses the same tier, so the saving still
    isolates routing. It cannot combine with batch_api: batch is
    its own async lane, flex already bills at batch rates, and
    priority is a synchronous tier. The log records
    "service_tier" and the multiplier used.
    web_searches: how many hosted web searches the task will run,
    priced at web_search_price_per_1k_usd ($10 per 1,000 by
    default) on top of the token cost. The always-strong baseline
    pays the same fee, so the saving still isolates routing, and
    the fee counts toward the monthly budget even when the token
    count is unknown. The log records "web_searches" and
    "web_search_cost_usd".
    file_searches: how many hosted file searches over your own
    documents the task will run, priced at
    file_search_price_per_1k_usd ($2.50 per 1,000 by default) on
    top of the token cost, with the same baseline and budget
    treatment as web searches. The log records "file_searches"
    and "file_search_cost_usd".
    code_execution_minutes: how long the task will run code in
    the provider's hosted container, priced at
    code_execution_price_per_hour_usd ($0.09 per hour by
    default) with a 5-minute minimum per session, with the
    same baseline and budget treatment as the search fees.
    The log records "code_execution_minutes", the billed
    minutes after the minimum, and "code_execution_cost_usd".
    vector_store_gb/vector_store_days: size of the hosted
    vector store behind file search and how many days of
    rent to attribute to this task, priced at
    vector_storage_price_per_gb_day_usd ($0.10 per GB per
    day by default) after the vector_storage_free_gb
    allowance (1 GB by default), with the same baseline and
    budget treatment as the other flat fees. Days defaults
    to 1 and needs a size, since days alone rent nothing.
    The allowance is account-wide, so pass the total across
    stores and attribute a period's rent once, not to every
    task that searches. The log records "vector_store_gb",
    "vector_store_days", the billed GB after the allowance,
    and "vector_storage_cost_usd".
    A chosen model with a long_context_threshold_tokens the input
    passes re-rates the whole request (see long_context_rates);
    the always-strong baseline is judged against the strong
    model's own threshold, so a flat-priced cheap tier can save
    more than the headline rates suggest. The log records
    "long_context" with the threshold and multipliers used.
    audio_input_tokens/audio_output_tokens: the spoken parts of
    the input and visible output, priced at the audio rates
    (see estimate_cost). Each needs its parent count, audio
    input plus cached reads and writes cannot pass the input,
    and audio output cannot pass the visible output. The log
    records both counts.
    image_input_tokens/image_output_tokens: the picture parts
    of the input and visible output, priced at the image rates
    (see estimate_cost), with the same parent-count rules;
    image input plus cached reads, cache writes and audio
    cannot pass the input, and image plus audio output cannot
    pass the visible output. The log records both counts.
    cache_storage_tokens/cache_storage_hours: size of an
    explicit prompt cache and how many hours of its rent to
    attribute to this task, priced per model at
    price_per_1m_cache_storage_hour_usd (3x the input rate
    when undeclared, null/0 = free implicit caching), with
    the same budget treatment as the other flat fees. Hours
    defaults to 1 and needs a size. The always-strong
    baseline pays the strong model's own storage rate, so a
    cache kept on a cheap tier saves rent as well as tokens.
    Attribute a period's rent once, not to every task that
    reads the cache. The log records "cache_storage_tokens",
    "cache_storage_hours" and "cache_storage_cost_usd".
    search_context_size: low, medium or high web context for
    a search-grounded call, priced as the flat per-request
    fee at the chosen model's request_fee_per_1k_usd schedule
    (Sonar-style $5/$8/$12 per 1,000 by default; see
    request_fee_cost), with the same budget treatment as the
    other flat fees. The always-strong baseline pays the
    strong model's own fee for the same context size, so a
    cheap tier saves on the fee as well as the tokens. The
    log records "search_context_size" and
    "request_fee_cost_usd".
    rerank_searches: how many queries the task will rerank
    retrieved candidates for, priced at
    rerank_price_per_1k_usd ($2.00 per 1,000 by default) on
    top of the token cost, with the same baseline and budget
    treatment as the search fees. The log records
    "rerank_searches" and "rerank_cost_usd".
    embedding_tokens: tokens this task will embed (the
    query, or the corpus when indexing), priced at
    embedding_price_per_1m_usd ($0.02 per 1M by default)
    on top of the token cost, batch-discounted on the
    batch lane, with the same baseline and budget
    treatment as the search fees. The log records
    "embedding_tokens" and "embedding_cost_usd".
    transcription_minutes: minutes of recorded audio this
    task will transcribe, priced at
    transcription_price_per_minute_usd ($0.0045 per minute
    by default) on top of the token cost, with the same
    baseline and budget treatment as the search fees. The
    log records "transcription_minutes" and
    "transcription_cost_usd".
    tts_characters: characters of text this task will
    speak aloud, priced at tts_price_per_1m_characters_usd
    ($15 per 1M by default) on top of the token cost,
    with the same baseline and budget treatment as the
    search fees. The log records "tts_characters" and
    "tts_cost_usd".
    video_seconds: seconds of video this task will
    generate, priced at video_price_per_second_usd
    ($0.10 per second by default) on top of the token
    cost, with the same baseline and budget treatment
    as the search fees. The log records
    "video_seconds" and "video_cost_usd".
    generated_images: pictures this task will generate,
    priced at image_generation_price_per_image_usd
    ($0.04 per image by default) on top of the token
    cost, with the same baseline and budget treatment
    as the search fees. The log records
    "generated_images" and "image_generation_cost_usd".
    ocr_pages: scanned pages this task will read,
    priced at ocr_price_per_1k_pages_usd ($4 per 1,000
    pages by default) on top of the token cost, with
    the same baseline and budget treatment as the
    search fees. The log records "ocr_pages" and
    "ocr_cost_usd".
    translation_characters: source characters this task
    will translate, priced at
    translation_price_per_1m_characters_usd ($20 per
    1M by default) on top of the token cost, with the
    same baseline and budget treatment as the search
    fees. The log records "translation_characters" and
    "translation_cost_usd".
    music_minutes: minutes of music this task will
    generate, priced at music_price_per_minute_usd
    ($0.15 per minute by default) on top of the token
    cost, with the same baseline and budget treatment
    as the search fees. The log records
    "music_minutes" and "music_cost_usd".
    dubbing_minutes: billed minutes of dubbing (source
    minutes times target languages), priced at
    dubbing_price_per_minute_usd ($0.50 per minute by
    default) on top of the token cost, with the same
    baseline and budget treatment as the search fees.
    The log records "dubbing_minutes" and
    "dubbing_cost_usd".
    sound_effect_minutes: minutes of sound effects
    this task will generate, priced at
    sound_effect_price_per_minute_usd ($0.12 per
    minute by default) on top of the token cost, with
    the same baseline and budget treatment as the
    search fees. The log records
    "sound_effect_minutes" and
    "sound_effect_cost_usd".
    avatar_minutes: minutes of avatar presenter video
    this task will generate, priced at
    avatar_price_per_minute_usd ($0.99 per minute by
    default) on top of the token cost, with the same
    baseline and budget treatment as the search fees.
    The log records "avatar_minutes" and
    "avatar_cost_usd".
    browser_minutes: minutes this task will hold a
    hosted browser session, priced at
    browser_price_per_hour_usd ($0.10 per hour by
    default, 1-minute minimum) on top of the token
    cost, with the same baseline and budget treatment
    as the search fees. The log records
    "browser_minutes", the billed minutes after the
    minimum, and "browser_cost_usd".
    voice_call_minutes: minutes this task will spend
    on a live voice-agent call, priced at
    voice_call_price_per_minute_usd ($0.07 per minute
    by default, 10-second minimum) on top of the
    token cost, with the same baseline and budget
    treatment as the search fees. The log records
    "voice_call_minutes", the billed minutes after
    the minimum, and "voice_call_cost_usd".
    sms_segments: SMS segments this task will send,
    priced at sms_price_per_segment_usd ($0.0083 per
    segment by default) on top of the token cost,
    with the same baseline and budget treatment as
    the search fees. The log records "sms_segments"
    and "sms_cost_usd".
    email_sends: email recipients this task will send
    to, priced at email_price_per_1k_usd ($0.10 per
    1,000 by default) on top of the token cost, with
    the same baseline and budget treatment as the
    search fees. The log records "email_sends" and
    "email_cost_usd".
    whatsapp_messages: WhatsApp messages this task will
    send, priced at whatsapp_price_per_message_usd
    ($0.0034 per message by default) on top of the
    token cost, with the same baseline and budget
    treatment as the search fees. The log records
    "whatsapp_messages" and "whatsapp_cost_usd".
    otp_verifications: successful one-time code
    verifications this task will complete, priced at
    otp_price_per_verification_usd ($0.05 per successful
    verification by default) on top of the token cost
    and any SMS or WhatsApp channel fee, with the same
    baseline and budget treatment as the search fees.
    The log records "otp_verifications" and
    "otp_cost_usd".
    geocoding_requests: address lookups this task will
    make, priced at geocoding_price_per_1k_usd ($5.00
    per 1,000 by default) on top of the token cost,
    with the same baseline and budget treatment as
    the search fees. The log records
    "geocoding_requests" and "geocoding_cost_usd".
    identity_checks: completed identity checks this
    task will run, priced at
    identity_price_per_check_usd ($1.50 per completed
    check by default) on top of the token cost, with
    the same baseline and budget treatment as the
    search fees. The log records "identity_checks"
    and "identity_cost_usd".
    signature_envelopes: e-signature envelopes this
    task will send, priced at
    signature_price_per_envelope_usd ($1.25 per
    envelope sent by default) on top of the token
    cost, with the same baseline and budget treatment
    as the search fees. The log records
    "signature_envelopes" and "signature_cost_usd".
    shipping_labels: shipping labels this task will
    buy, priced at
    shipping_label_price_per_label_usd ($0.08 per
    label by default, postage itself not included) on
    top of the token cost, with the same baseline and
    budget treatment as the search fees. The log
    records "shipping_labels" and
    "shipping_label_cost_usd".
    tax_transactions: transactions this task will
    tax, priced at
    tax_price_per_transaction_usd ($0.50 per
    transaction by default, the tax itself not
    included) on top of the token cost, with the same
    baseline and budget treatment as the search fees.
    The log records "tax_transactions" and
    "tax_cost_usd".
    address_validations: addresses this task will
    validate, priced at
    address_validation_price_per_1k_usd ($17 per 1,000
    validations by default) on top of the token cost,
    with the same baseline and budget treatment as the
    search fees. The log records "address_validations"
    and "address_validation_cost_usd".
    email_verifications: email addresses this task
    will verify, priced at
    email_verification_price_per_1k_usd ($8 per 1,000
    checks by default) on top of the token cost, with
    the same baseline and budget treatment as the
    search fees. The log records "email_verifications"
    and "email_verification_cost_usd".
    directions_requests: route requests this task will
    make, priced at directions_price_per_1k_usd ($5
    per 1,000 requests by default) on top of the
    token cost, with the same baseline and budget
    treatment as the search fees. The log records
    "directions_requests" and "directions_cost_usd".
    places_searches: places searches this task will
    make, priced at places_search_price_per_1k_usd
    ($32 per 1,000 requests by default) on top of
    the token cost, with the same baseline and
    budget treatment as the search fees. The log
    records "places_searches" and
    "places_search_cost_usd".
    phone_lookups: paid phone number lookups this
    task will make, priced at
    phone_lookup_price_per_lookup_usd ($0.008 per
    lookup by default) on top of the token cost,
    with the same baseline and budget treatment as
    the search fees. The log records
    "phone_lookups" and "phone_lookup_cost_usd".
    proxy_gb: gigabytes of residential proxy
    traffic this task will use, priced at
    proxy_price_per_gb_usd ($8 per GB by default)
    on top of the token cost, with the same
    baseline and budget treatment as the search
    fees. The log records "proxy_gb" and
    "proxy_cost_usd".
    meeting_bot_minutes: minutes a recording bot
    will spend in meetings for this task, priced
    at meeting_bot_price_per_hour_usd ($0.50 per
    hour by default) on top of the token cost,
    with the same baseline and budget treatment
    as the search fees. The log records
    "meeting_bot_minutes" and
    "meeting_bot_cost_usd".
    screenshot_captures: hosted screenshots this
    task will capture, priced at
    screenshot_price_per_1k_usd ($8.50 per 1,000
    captures by default) on top of the token
    cost, with the same baseline and budget
    treatment as the search fees. The log
    records "screenshot_captures" and
    "screenshot_cost_usd".
    pdf_documents: hosted PDF documents this
    task will render, priced at
    pdf_price_per_1k_usd ($7.80 per 1,000
    documents by default) on top of the token
    cost, with the same baseline and budget
    treatment as the search fees. The log
    records "pdf_documents" and
    "pdf_cost_usd".
    weather_calls: paid hosted weather API
    calls this task will make, priced at
    weather_price_per_1k_usd ($1.50 per 1,000
    calls by default) on top of the token
    cost, with the same baseline and budget
    treatment as the search fees. The log
    records "weather_calls" and
    "weather_cost_usd".
    fx_calls: paid hosted exchange-rate API
    calls this task will make, priced at
    fx_price_per_1k_usd ($1.20 per 1,000
    calls by default) on top of the token
    cost, with the same baseline and budget
    treatment as the search fees. The log
    records "fx_calls" and
    "fx_cost_usd".
    ip_lookups: paid hosted IP geolocation
    lookups this task will make, priced at
    ip_lookup_price_per_1k_usd ($0.30 per
    1,000 lookups by default) on top of the
    token cost, with the same baseline and
    budget treatment as the search fees. The
    log records "ip_lookups" and
    "ip_lookup_cost_usd".
    news_calls: paid hosted news API calls
    this task will make, priced at
    news_price_per_1k_usd ($2.50 per 1,000
    calls by default) on top of the token
    cost, with the same baseline and budget
    treatment as the search fees. The log
    records "news_calls" and
    "news_cost_usd".
    captcha_solves: successful hosted CAPTCHA
    solves this task will need, priced at
    captcha_price_per_1k_usd ($0.80 per 1,000
    solves by default) on top of the token
    cost, with the same baseline and budget
    treatment as the search fees. The log
    records "captcha_solves" and
    "captcha_cost_usd".
    market_data_calls: paid hosted market data
    API calls this task will make, priced at
    market_data_price_per_1k_usd ($0.50 per
    1,000 calls by default) on top of the
    token cost, with the same baseline and
    budget treatment as the search fees. The
    log records "market_data_calls" and
    "market_data_cost_usd".
    egress_gb: paid gigabytes this task will
    send out of a cloud account to the
    internet, priced at
    egress_price_per_gb_usd ($0.09 per GB by
    default) on top of the token cost, with
    the same baseline and budget treatment
    as the search fees. The log records
    "egress_gb" and "egress_cost_usd".
    function_gb_seconds: paid serverless
    function duration times memory this task
    will use, priced at
    function_price_per_1m_gb_seconds_usd
    ($16.666667 per 1M GB-seconds by default)
    on top of the token cost, with the same
    baseline and budget treatment as the
    search fees. The log records
    "function_gb_seconds" and
    "function_cost_usd".
    storage_gb_months: paid object storage
    this task will keep, in GB-months, priced
    at storage_price_per_gb_month_usd ($0.023
    per GB-month by default) on top of the
    token cost, with the same baseline and
    budget treatment as the search fees. The
    log records "storage_gb_months" and
    "storage_cost_usd".
    api_gateway_requests: paid API gateway
    requests this task will receive, priced
    at api_gateway_price_per_1m_requests_usd
    ($3.50 per 1M requests by default) on
    top of the token cost, with the same
    baseline and budget treatment as the
    search fees. The log records
    "api_gateway_requests" and
    "api_gateway_cost_usd".
    queue_requests: paid message queue
    requests this task will make, priced
    at queue_price_per_1m_requests_usd
    ($0.40 per 1M requests by default) on
    top of the token cost, with the same
    baseline and budget treatment as the
    search fees. The log records
    "queue_requests" and "queue_cost_usd".
    log_gb: paid gigabytes of logs this
    task will ingest, priced at
    log_ingestion_price_per_gb_usd ($0.50
    per GB by default) on top of the token
    cost, with the same baseline and budget
    treatment as the search fees. The log
    records "log_gb" and "log_cost_usd".
    db_write_units: paid database write
    request units this task will make,
    priced at db_write_price_per_1m_units_usd
    ($0.625 per 1M units by default) on top
    of the token cost, with the same
    baseline and budget treatment as the
    search fees. The log records
    "db_write_units" and "db_write_cost_usd".
    db_read_units: paid database read
    request units this task will make,
    priced at db_read_price_per_1m_units_usd
    ($0.125 per 1M units by default) on top
    of the token cost, with the same
    baseline and budget treatment as the
    search fees. The log records
    "db_read_units" and "db_read_cost_usd".
    dns_queries: paid DNS queries this
    task will make, priced at
    dns_price_per_1m_queries_usd ($0.40
    per 1M queries by default) on top of
    the token cost, with the same baseline
    and budget treatment as the search
    fees. The log records "dns_queries"
    and "dns_cost_usd".
    event_bus_events: paid billed events
    this task will publish to a hosted
    event bus, priced at
    event_bus_price_per_1m_events_usd
    ($1.00 per 1M events by default) on
    top of the token cost, with the same
    baseline and budget treatment as the
    search fees. The log records
    "event_bus_events" and
    "event_bus_cost_usd".
    push_notifications: paid mobile push
    notifications this task will send,
    priced at
    push_price_per_1m_notifications_usd
    ($0.50 per 1M notifications by
    default) on top of the token cost,
    with the same baseline and budget
    treatment as the search fees. The
    log records "push_notifications" and
    "push_notification_cost_usd".
    waf_requests: web requests a firewall
    will inspect for this task, priced at
    waf_price_per_1m_requests_usd ($0.60
    per 1M requests by default) on top
    of the token cost, with the same
    baseline and budget treatment as the
    search fees. The log records
    "waf_requests" and "waf_cost_usd".
    workflow_transitions: paid workflow
    state transitions for this task,
    priced at
    workflow_price_per_1m_transitions_usd
    ($25.00 per 1M transitions by
    default) on top of the token cost,
    with the same baseline and budget
    treatment as the search fees. The
    log records "workflow_transitions"
    and "workflow_cost_usd".
    storage_write_requests: object
    storage write requests for this
    task, priced at
    storage_write_price_per_1m_requests_usd
    ($5.00 per 1M requests by default)
    on top of the token cost, with the
    same baseline and budget treatment
    as the search fees. The log records
    "storage_write_requests" and
    "storage_write_cost_usd".
    storage_read_requests: object
    storage read requests for this
    task, priced at
    storage_read_price_per_1m_requests_usd
    ($0.40 per 1M requests by default)
    on top of the token cost, with the
    same baseline and budget treatment
    as the search fees. The log records
    "storage_read_requests" and
    "storage_read_cost_usd".
    function_requests: serverless
    function requests for this task,
    priced at
    function_request_price_per_1m_requests_usd
    ($0.20 per 1M requests by default)
    on top of the token cost, with the
    same baseline and budget treatment
    as the search fees. The log records
    "function_requests" and
    "function_request_cost_usd".
    cdn_requests: CDN viewer requests
    for this task, priced at
    cdn_request_price_per_1m_requests_usd
    ($1.00 per 1M requests by default)
    on top of the token cost, with the
    same baseline and budget treatment
    as the search fees. The log records
    "cdn_requests" and
    "cdn_request_cost_usd".
    load_balancer_hours: whole billed
    load balancer hours for this task,
    priced at
    load_balancer_price_per_hour_usd
    ($0.0225 per hour by default) on top
    of the token cost, with the same
    baseline and budget treatment as the
    search fees. The log records
    "load_balancer_hours" and
    "load_balancer_cost_usd".
    nat_gateway_hours: whole billed NAT
    gateway hours for this task, priced
    at nat_gateway_price_per_hour_usd
    ($0.045 per hour by default) on top
    of the token cost, with the same
    baseline and budget treatment as the
    search fees. The log records
    "nat_gateway_hours" and
    "nat_gateway_cost_usd".
    public_ipv4_hours: whole billed
    public IPv4 address-hours for this
    task, priced at
    public_ipv4_price_per_hour_usd
    ($0.005 per hour by default) on top
    of the token cost, with the same
    baseline and budget treatment as the
    search fees. The log records
    "public_ipv4_hours" and
    "public_ipv4_cost_usd".
    vpn_connection_hours: whole billed
    VPN connection-hours for this task,
    priced at
    vpn_connection_price_per_hour_usd
    ($0.05 per hour by default) on top
    of the token cost, with the same
    baseline and budget treatment as the
    search fees. The log records
    "vpn_connection_hours" and
    "vpn_connection_cost_usd".
    vpc_endpoint_hours: whole billed
    interface VPC endpoint-AZ-hours for
    this task, priced at
    vpc_endpoint_price_per_hour_usd
    ($0.01 per hour by default) on top
    of the token cost, with the same
    baseline and budget treatment as the
    search fees. The log records
    "vpc_endpoint_hours" and
    "vpc_endpoint_cost_usd".
    transit_gateway_attachment_hours:
    whole billed transit gateway
    attachment-hours for this task,
    priced at
    transit_gateway_attachment_price_per_hour_usd
    ($0.05 per hour by default) on top
    of the token cost, with the same
    baseline and budget treatment as the
    search fees. The log records
    "transit_gateway_attachment_hours"
    and
    "transit_gateway_attachment_cost_usd".
    eks_cluster_hours: whole billed
    managed Kubernetes cluster-hours for
    this task, priced at
    eks_cluster_price_per_hour_usd
    ($0.10 per hour by default) on top
    of the token cost, with the same
    baseline and budget treatment as the
    search fees. The log records
    "eks_cluster_hours" and
    "eks_cluster_cost_usd".
    secret_months: billed stored
    secret-months for this task, priced
    at secret_price_per_month_usd
    ($0.40 per month by default) on top
    of the token cost, with the same
    baseline and budget treatment as the
    search fees. The log records
    "secret_months" and
    "secret_cost_usd".
    kms_key_months: billed KMS
    key-months for this task, priced at
    kms_key_price_per_month_usd
    ($1.00 per month by default) on top
    of the token cost, with the same
    baseline and budget treatment as the
    search fees. The log records
    "kms_key_months" and
    "kms_key_cost_usd".
    hosted_zone_months: whole billed
    DNS hosted zone-months for this
    task, priced at
    hosted_zone_price_per_month_usd
    ($0.50 per month by default) on top
    of the token cost, with the same
    baseline and budget treatment as the
    search fees. The log records
    "hosted_zone_months" and
    "hosted_zone_cost_usd".
    volume_gb_months: billed block
    volume GB-months for this task,
    priced at
    volume_price_per_gb_month_usd
    ($0.08 per GB-month by default) on
    top of the token cost, with the
    same baseline and budget treatment
    as the search fees. The log
    records "volume_gb_months" and
    "volume_cost_usd".
    snapshot_gb_months: billed disk
    snapshot GB-months for this task,
    priced at
    snapshot_price_per_gb_month_usd
    ($0.05 per GB-month by default) on
    top of the token cost, with the
    same baseline and budget treatment
    as the search fees. The log
    records "snapshot_gb_months" and
    "snapshot_cost_usd".
    file_storage_gb_months: billed
    shared file storage GB-months for
    this task, priced at
    file_storage_price_per_gb_month_usd
    ($0.30 per GB-month by default) on
    top of the token cost, with the
    same baseline and budget treatment
    as the search fees. The log
    records "file_storage_gb_months"
    and "file_storage_cost_usd".
    registry_storage_gb_months: billed
    container registry storage
    GB-months for this task, priced at
    registry_storage_price_per_gb_month_usd
    ($0.10 per GB-month by default) on
    top of the token cost, with the
    same baseline and budget treatment
    as the search fees. The log
    records "registry_storage_gb_months"
    and "registry_storage_cost_usd".
    data_residency: inference is pinned to one geography (a
    regional processing endpoint, US-only inference_geo), so
    the token cost takes data_residency_multiplier (1.1 by
    default; see estimate_cost). The always-strong baseline
    pays the same uplift, so the saving still isolates routing.
    The log records "data_residency" and the multiplier used.
    """
    service_tier = normalise_service_tier(service_tier)
    cache_write_ttl = normalise_cache_write_ttl(cache_write_ttl)
    search_context_size = normalise_search_context_size(
        search_context_size
    )
    if cache_write_ttl is not None and cache_write_input_tokens is None:
        raise ValueError(
            "--cache-write-ttl needs --cache-write-input-tokens: "
            "a lifetime with no cache write prices nothing"
        )
    if batch_api and service_tier not in (None, "standard"):
        raise ValueError(
            "--service-tier cannot combine with --batch-api: batch "
            "is its own lane and flex already bills at batch rates"
        )
    if web_searches is not None and (
        isinstance(web_searches, bool)
        or not isinstance(web_searches, int)
        or web_searches < 0
    ):
        raise ValueError("web_searches must be a non-negative whole number")
    if file_searches is not None and (
        isinstance(file_searches, bool)
        or not isinstance(file_searches, int)
        or file_searches < 0
    ):
        raise ValueError("file_searches must be a non-negative whole number")
    if rerank_searches is not None and (
        isinstance(rerank_searches, bool)
        or not isinstance(rerank_searches, int)
        or rerank_searches < 0
    ):
        raise ValueError(
            "rerank_searches must be a non-negative whole number"
        )
    if embedding_tokens is not None and (
        isinstance(embedding_tokens, bool)
        or not isinstance(embedding_tokens, int)
        or embedding_tokens < 0
    ):
        raise ValueError(
            "embedding_tokens must be a non-negative whole number"
        )
    if transcription_minutes is not None and (
        isinstance(transcription_minutes, bool)
        or not isinstance(transcription_minutes, (int, float))
        or transcription_minutes < 0
    ):
        raise ValueError(
            "transcription_minutes must be a non-negative number"
        )
    if tts_characters is not None and (
        isinstance(tts_characters, bool)
        or not isinstance(tts_characters, int)
        or tts_characters < 0
    ):
        raise ValueError(
            "tts_characters must be a non-negative whole number"
        )
    if video_seconds is not None and (
        isinstance(video_seconds, bool)
        or not isinstance(video_seconds, (int, float))
        or video_seconds < 0
    ):
        raise ValueError(
            "video_seconds must be a non-negative number"
        )
    if generated_images is not None and (
        isinstance(generated_images, bool)
        or not isinstance(generated_images, int)
        or generated_images < 0
    ):
        raise ValueError(
            "generated_images must be a non-negative whole number"
        )
    if ocr_pages is not None and (
        isinstance(ocr_pages, bool)
        or not isinstance(ocr_pages, int)
        or ocr_pages < 0
    ):
        raise ValueError(
            "ocr_pages must be a non-negative whole number"
        )
    if translation_characters is not None and (
        isinstance(translation_characters, bool)
        or not isinstance(translation_characters, int)
        or translation_characters < 0
    ):
        raise ValueError(
            "translation_characters must be a "
            "non-negative whole number"
        )
    if music_minutes is not None and (
        isinstance(music_minutes, bool)
        or not isinstance(music_minutes, (int, float))
        or music_minutes < 0
    ):
        raise ValueError(
            "music_minutes must be a non-negative number"
        )
    if dubbing_minutes is not None and (
        isinstance(dubbing_minutes, bool)
        or not isinstance(dubbing_minutes, (int, float))
        or dubbing_minutes < 0
    ):
        raise ValueError(
            "dubbing_minutes must be a non-negative number"
        )
    if sound_effect_minutes is not None and (
        isinstance(sound_effect_minutes, bool)
        or not isinstance(sound_effect_minutes, (int, float))
        or sound_effect_minutes < 0
    ):
        raise ValueError(
            "sound_effect_minutes must be a "
            "non-negative number"
        )
    if avatar_minutes is not None and (
        isinstance(avatar_minutes, bool)
        or not isinstance(avatar_minutes, (int, float))
        or avatar_minutes < 0
    ):
        raise ValueError(
            "avatar_minutes must be a "
            "non-negative number"
        )
    if browser_minutes is not None and (
        isinstance(browser_minutes, bool)
        or not isinstance(browser_minutes, (int, float))
        or browser_minutes < 0
    ):
        raise ValueError(
            "browser_minutes must be a "
            "non-negative number"
        )
    if voice_call_minutes is not None and (
        isinstance(voice_call_minutes, bool)
        or not isinstance(voice_call_minutes, (int, float))
        or voice_call_minutes < 0
    ):
        raise ValueError(
            "voice_call_minutes must be a "
            "non-negative number"
        )
    if sms_segments is not None and (
        isinstance(sms_segments, bool)
        or not isinstance(sms_segments, int)
        or sms_segments < 0
    ):
        raise ValueError(
            "sms_segments must be a "
            "non-negative whole number"
        )
    if email_sends is not None and (
        isinstance(email_sends, bool)
        or not isinstance(email_sends, int)
        or email_sends < 0
    ):
        raise ValueError(
            "email_sends must be a "
            "non-negative whole number"
        )
    if whatsapp_messages is not None and (
        isinstance(whatsapp_messages, bool)
        or not isinstance(whatsapp_messages, int)
        or whatsapp_messages < 0
    ):
        raise ValueError(
            "whatsapp_messages must be a "
            "non-negative whole number"
        )
    if otp_verifications is not None and (
        isinstance(otp_verifications, bool)
        or not isinstance(otp_verifications, int)
        or otp_verifications < 0
    ):
        raise ValueError(
            "otp_verifications must be a "
            "non-negative whole number"
        )
    if geocoding_requests is not None and (
        isinstance(geocoding_requests, bool)
        or not isinstance(geocoding_requests, int)
        or geocoding_requests < 0
    ):
        raise ValueError(
            "geocoding_requests must be a "
            "non-negative whole number"
        )
    if identity_checks is not None and (
        isinstance(identity_checks, bool)
        or not isinstance(identity_checks, int)
        or identity_checks < 0
    ):
        raise ValueError(
            "identity_checks must be a "
            "non-negative whole number"
        )
    if signature_envelopes is not None and (
        isinstance(signature_envelopes, bool)
        or not isinstance(signature_envelopes, int)
        or signature_envelopes < 0
    ):
        raise ValueError(
            "signature_envelopes must be a "
            "non-negative whole number"
        )
    if shipping_labels is not None and (
        isinstance(shipping_labels, bool)
        or not isinstance(shipping_labels, int)
        or shipping_labels < 0
    ):
        raise ValueError(
            "shipping_labels must be a "
            "non-negative whole number"
        )
    if tax_transactions is not None and (
        isinstance(tax_transactions, bool)
        or not isinstance(tax_transactions, int)
        or tax_transactions < 0
    ):
        raise ValueError(
            "tax_transactions must be a "
            "non-negative whole number"
        )
    if address_validations is not None and (
        isinstance(address_validations, bool)
        or not isinstance(address_validations, int)
        or address_validations < 0
    ):
        raise ValueError(
            "address_validations must be a "
            "non-negative whole number"
        )
    if email_verifications is not None and (
        isinstance(email_verifications, bool)
        or not isinstance(email_verifications, int)
        or email_verifications < 0
    ):
        raise ValueError(
            "email_verifications must be a "
            "non-negative whole number"
        )
    if directions_requests is not None and (
        isinstance(directions_requests, bool)
        or not isinstance(directions_requests, int)
        or directions_requests < 0
    ):
        raise ValueError(
            "directions_requests must be a "
            "non-negative whole number"
        )
    if places_searches is not None and (
        isinstance(places_searches, bool)
        or not isinstance(places_searches, int)
        or places_searches < 0
    ):
        raise ValueError(
            "places_searches must be a "
            "non-negative whole number"
        )
    if phone_lookups is not None and (
        isinstance(phone_lookups, bool)
        or not isinstance(phone_lookups, int)
        or phone_lookups < 0
    ):
        raise ValueError(
            "phone_lookups must be a "
            "non-negative whole number"
        )
    if proxy_gb is not None and (
        isinstance(proxy_gb, bool)
        or not isinstance(proxy_gb, (int, float))
        or proxy_gb < 0
    ):
        raise ValueError(
            "proxy_gb must be a non-negative number"
        )
    if meeting_bot_minutes is not None and (
        isinstance(meeting_bot_minutes, bool)
        or not isinstance(meeting_bot_minutes, (int, float))
        or meeting_bot_minutes < 0
    ):
        raise ValueError(
            "meeting_bot_minutes must be a non-negative number"
        )
    if screenshot_captures is not None and (
        isinstance(screenshot_captures, bool)
        or not isinstance(screenshot_captures, int)
        or screenshot_captures < 0
    ):
        raise ValueError(
            "screenshot_captures must be a "
            "non-negative whole number"
        )
    if pdf_documents is not None and (
        isinstance(pdf_documents, bool)
        or not isinstance(pdf_documents, int)
        or pdf_documents < 0
    ):
        raise ValueError(
            "pdf_documents must be a "
            "non-negative whole number"
        )
    if weather_calls is not None and (
        isinstance(weather_calls, bool)
        or not isinstance(weather_calls, int)
        or weather_calls < 0
    ):
        raise ValueError(
            "weather_calls must be a "
            "non-negative whole number"
        )
    if fx_calls is not None and (
        isinstance(fx_calls, bool)
        or not isinstance(fx_calls, int)
        or fx_calls < 0
    ):
        raise ValueError(
            "fx_calls must be a "
            "non-negative whole number"
        )
    if ip_lookups is not None and (
        isinstance(ip_lookups, bool)
        or not isinstance(ip_lookups, int)
        or ip_lookups < 0
    ):
        raise ValueError(
            "ip_lookups must be a "
            "non-negative whole number"
        )
    if news_calls is not None and (
        isinstance(news_calls, bool)
        or not isinstance(news_calls, int)
        or news_calls < 0
    ):
        raise ValueError(
            "news_calls must be a "
            "non-negative whole number"
        )
    if captcha_solves is not None and (
        isinstance(captcha_solves, bool)
        or not isinstance(captcha_solves, int)
        or captcha_solves < 0
    ):
        raise ValueError(
            "captcha_solves must be a "
            "non-negative whole number"
        )
    if market_data_calls is not None and (
        isinstance(market_data_calls, bool)
        or not isinstance(market_data_calls, int)
        or market_data_calls < 0
    ):
        raise ValueError(
            "market_data_calls must be a "
            "non-negative whole number"
        )
    if egress_gb is not None and (
        isinstance(egress_gb, bool)
        or not isinstance(egress_gb, (int, float))
        or egress_gb < 0
    ):
        raise ValueError(
            "egress_gb must be a non-negative number"
        )
    if function_gb_seconds is not None and (
        isinstance(function_gb_seconds, bool)
        or not isinstance(
            function_gb_seconds, (int, float))
        or function_gb_seconds < 0
    ):
        raise ValueError(
            "function_gb_seconds must be a "
            "non-negative number"
        )
    if storage_gb_months is not None and (
        isinstance(storage_gb_months, bool)
        or not isinstance(
            storage_gb_months, (int, float))
        or storage_gb_months < 0
    ):
        raise ValueError(
            "storage_gb_months must be a "
            "non-negative number"
        )
    if api_gateway_requests is not None and (
        isinstance(api_gateway_requests, bool)
        or not isinstance(api_gateway_requests, int)
        or api_gateway_requests < 0
    ):
        raise ValueError(
            "api_gateway_requests must be a "
            "non-negative whole number"
        )
    if queue_requests is not None and (
        isinstance(queue_requests, bool)
        or not isinstance(queue_requests, int)
        or queue_requests < 0
    ):
        raise ValueError(
            "queue_requests must be a "
            "non-negative whole number"
        )
    if log_gb is not None and (
        isinstance(log_gb, bool)
        or not isinstance(log_gb, (int, float))
        or log_gb < 0
    ):
        raise ValueError(
            "log_gb must be a "
            "non-negative number"
        )
    if db_write_units is not None and (
        isinstance(db_write_units, bool)
        or not isinstance(db_write_units, int)
        or db_write_units < 0
    ):
        raise ValueError(
            "db_write_units must be a "
            "non-negative whole number"
        )
    if db_read_units is not None and (
        isinstance(db_read_units, bool)
        or not isinstance(db_read_units, (int, float))
        or db_read_units < 0
    ):
        raise ValueError(
            "db_read_units must be a "
            "non-negative number"
        )
    if dns_queries is not None and (
        isinstance(dns_queries, bool)
        or not isinstance(dns_queries, int)
        or dns_queries < 0
    ):
        raise ValueError(
            "dns_queries must be a "
            "non-negative whole number"
        )
    if event_bus_events is not None and (
        isinstance(event_bus_events, bool)
        or not isinstance(event_bus_events, int)
        or event_bus_events < 0
    ):
        raise ValueError(
            "event_bus_events must be a "
            "non-negative whole number"
        )
    if push_notifications is not None and (
        isinstance(push_notifications, bool)
        or not isinstance(push_notifications, int)
        or push_notifications < 0
    ):
        raise ValueError(
            "push_notifications must be a "
            "non-negative whole number"
        )
    if waf_requests is not None and (
        isinstance(waf_requests, bool)
        or not isinstance(waf_requests, int)
        or waf_requests < 0
    ):
        raise ValueError(
            "waf_requests must be a "
            "non-negative whole number"
        )
    if workflow_transitions is not None and (
        isinstance(workflow_transitions, bool)
        or not isinstance(workflow_transitions, int)
        or workflow_transitions < 0
    ):
        raise ValueError(
            "workflow_transitions must be a "
            "non-negative whole number"
        )
    if storage_write_requests is not None and (
        isinstance(storage_write_requests, bool)
        or not isinstance(storage_write_requests, int)
        or storage_write_requests < 0
    ):
        raise ValueError(
            "storage_write_requests must be a "
            "non-negative whole number"
        )
    if storage_read_requests is not None and (
        isinstance(storage_read_requests, bool)
        or not isinstance(storage_read_requests, int)
        or storage_read_requests < 0
    ):
        raise ValueError(
            "storage_read_requests must be a "
            "non-negative whole number"
        )
    if function_requests is not None and (
        isinstance(function_requests, bool)
        or not isinstance(function_requests, int)
        or function_requests < 0
    ):
        raise ValueError(
            "function_requests must be a "
            "non-negative whole number"
        )
    if cdn_requests is not None and (
        isinstance(cdn_requests, bool)
        or not isinstance(cdn_requests, int)
        or cdn_requests < 0
    ):
        raise ValueError(
            "cdn_requests must be a "
            "non-negative whole number"
        )
    if load_balancer_hours is not None and (
        isinstance(load_balancer_hours, bool)
        or not isinstance(load_balancer_hours, int)
        or load_balancer_hours < 0
    ):
        raise ValueError(
            "load_balancer_hours must be a "
            "non-negative whole number"
        )
    if nat_gateway_hours is not None and (
        isinstance(nat_gateway_hours, bool)
        or not isinstance(nat_gateway_hours, int)
        or nat_gateway_hours < 0
    ):
        raise ValueError(
            "nat_gateway_hours must be a "
            "non-negative whole number"
        )
    if public_ipv4_hours is not None and (
        isinstance(public_ipv4_hours, bool)
        or not isinstance(public_ipv4_hours, int)
        or public_ipv4_hours < 0
    ):
        raise ValueError(
            "public_ipv4_hours must be a "
            "non-negative whole number"
        )
    if vpn_connection_hours is not None and (
        isinstance(vpn_connection_hours, bool)
        or not isinstance(vpn_connection_hours, int)
        or vpn_connection_hours < 0
    ):
        raise ValueError(
            "vpn_connection_hours must be a "
            "non-negative whole number"
        )
    if vpc_endpoint_hours is not None and (
        isinstance(vpc_endpoint_hours, bool)
        or not isinstance(vpc_endpoint_hours, int)
        or vpc_endpoint_hours < 0
    ):
        raise ValueError(
            "vpc_endpoint_hours must be a "
            "non-negative whole number"
        )
    if transit_gateway_attachment_hours is not None and (
        isinstance(
            transit_gateway_attachment_hours, bool)
        or not isinstance(
            transit_gateway_attachment_hours, int)
        or transit_gateway_attachment_hours < 0
    ):
        raise ValueError(
            "transit_gateway_attachment_hours "
            "must be a non-negative whole number"
        )
    if eks_cluster_hours is not None and (
        isinstance(eks_cluster_hours, bool)
        or not isinstance(eks_cluster_hours, int)
        or eks_cluster_hours < 0
    ):
        raise ValueError(
            "eks_cluster_hours must be a "
            "non-negative whole number"
        )
    if secret_months is not None and (
        isinstance(secret_months, bool)
        or not isinstance(secret_months, (int, float))
        or secret_months < 0
    ):
        raise ValueError(
            "secret_months must be a "
            "non-negative number"
        )
    if kms_key_months is not None and (
        isinstance(kms_key_months, bool)
        or not isinstance(kms_key_months, (int, float))
        or kms_key_months < 0
    ):
        raise ValueError(
            "kms_key_months must be a "
            "non-negative number"
        )
    if hosted_zone_months is not None and (
        isinstance(hosted_zone_months, bool)
        or not isinstance(hosted_zone_months, int)
        or hosted_zone_months < 0
    ):
        raise ValueError(
            "hosted_zone_months must be a "
            "non-negative whole number"
        )
    if volume_gb_months is not None and (
        isinstance(volume_gb_months, bool)
        or not isinstance(volume_gb_months, (int, float))
        or volume_gb_months < 0
    ):
        raise ValueError(
            "volume_gb_months must be a "
            "non-negative number"
        )
    if snapshot_gb_months is not None and (
        isinstance(snapshot_gb_months, bool)
        or not isinstance(snapshot_gb_months, (int, float))
        or snapshot_gb_months < 0
    ):
        raise ValueError(
            "snapshot_gb_months must be a "
            "non-negative number"
        )
    if file_storage_gb_months is not None and (
        isinstance(file_storage_gb_months, bool)
        or not isinstance(file_storage_gb_months, (int, float))
        or file_storage_gb_months < 0
    ):
        raise ValueError(
            "file_storage_gb_months must be a "
            "non-negative number"
        )
    if registry_storage_gb_months is not None and (
        isinstance(registry_storage_gb_months, bool)
        or not isinstance(registry_storage_gb_months, (int, float))
        or registry_storage_gb_months < 0
    ):
        raise ValueError(
            "registry_storage_gb_months must be a "
            "non-negative number"
        )
    if code_execution_minutes is not None and (
        isinstance(code_execution_minutes, bool)
        or not isinstance(code_execution_minutes, (int, float))
        or code_execution_minutes < 0
    ):
        raise ValueError(
            "code_execution_minutes must be a non-negative number"
        )
    if vector_store_gb is not None and (
        isinstance(vector_store_gb, bool)
        or not isinstance(vector_store_gb, (int, float))
        or vector_store_gb < 0
    ):
        raise ValueError(
            "vector_store_gb must be a non-negative number"
        )
    if vector_store_days is not None and (
        isinstance(vector_store_days, bool)
        or not isinstance(vector_store_days, (int, float))
        or vector_store_days <= 0
    ):
        raise ValueError(
            "vector_store_days must be a positive number"
        )
    if vector_store_days is not None and vector_store_gb is None:
        raise ValueError(
            "--vector-store-days needs --vector-store-gb: "
            "days alone rent nothing"
        )
    if cache_storage_tokens is not None and (
        isinstance(cache_storage_tokens, bool)
        or not isinstance(cache_storage_tokens, int)
        or cache_storage_tokens < 0
    ):
        raise ValueError(
            "cache_storage_tokens must be a non-negative whole number"
        )
    if cache_storage_hours is not None and (
        isinstance(cache_storage_hours, bool)
        or not isinstance(cache_storage_hours, (int, float))
        or cache_storage_hours <= 0
    ):
        raise ValueError(
            "cache_storage_hours must be a positive number"
        )
    if cache_storage_hours is not None and cache_storage_tokens is None:
        raise ValueError(
            "--cache-storage-hours needs --cache-storage-tokens: "
            "hours alone rent nothing"
        )
    if override is not None and override not in ("cheap", "medium", "strong"):
        raise ValueError("override must be 'cheap', 'medium' or 'strong'")
    if override == "medium" and "medium" not in config.get("models", {}):
        raise ValueError("config has no 'medium' model to override to")
    if input_tokens is not None or output_tokens is not None:
        if tokens:
            raise ValueError(
                "pass either --tokens or --input-tokens/--output-tokens, "
                "not both"
            )
        for name, value in (
            ("input_tokens", input_tokens),
            ("output_tokens", output_tokens),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{name} must not be negative")
        tokens = (input_tokens or 0) + (output_tokens or 0)
    if cached_input_tokens is not None:
        if input_tokens is None:
            raise ValueError(
                "--cached-input-tokens needs --input-tokens: cached "
                "tokens are a subset of the input"
            )
        if cached_input_tokens < 0:
            raise ValueError("cached_input_tokens must not be negative")
        if cached_input_tokens > input_tokens:
            raise ValueError(
                "cached_input_tokens cannot pass input_tokens"
            )
    if cache_write_input_tokens is not None:
        if input_tokens is None:
            raise ValueError(
                "--cache-write-input-tokens needs --input-tokens: "
                "cache-write tokens are a subset of the input"
            )
        if cache_write_input_tokens < 0:
            raise ValueError(
                "cache_write_input_tokens must not be negative"
            )
        if (cached_input_tokens or 0) + cache_write_input_tokens \
                > input_tokens:
            raise ValueError(
                "cached_input_tokens plus cache_write_input_tokens "
                "cannot pass input_tokens"
            )
    if audio_input_tokens is not None:
        if input_tokens is None:
            raise ValueError(
                "--audio-input-tokens needs --input-tokens: audio "
                "tokens are a subset of the input"
            )
        if audio_input_tokens < 0:
            raise ValueError("audio_input_tokens must not be negative")
        if (cached_input_tokens or 0) \
                + (cache_write_input_tokens or 0) \
                + audio_input_tokens > input_tokens:
            raise ValueError(
                "cached, cache-write and audio input tokens "
                "together cannot pass input_tokens"
            )
    if audio_output_tokens is not None:
        if output_tokens is None:
            raise ValueError(
                "--audio-output-tokens needs --output-tokens: "
                "audio tokens are a subset of the visible output"
            )
        if audio_output_tokens < 0:
            raise ValueError(
                "audio_output_tokens must not be negative"
            )
        if audio_output_tokens > output_tokens:
            raise ValueError(
                "audio_output_tokens cannot pass output_tokens"
            )
    if image_input_tokens is not None:
        if input_tokens is None:
            raise ValueError(
                "--image-input-tokens needs --input-tokens: image "
                "tokens are a subset of the input"
            )
        if image_input_tokens < 0:
            raise ValueError("image_input_tokens must not be negative")
        if (cached_input_tokens or 0) \
                + (cache_write_input_tokens or 0) \
                + (audio_input_tokens or 0) \
                + image_input_tokens > input_tokens:
            raise ValueError(
                "cached, cache-write, audio and image input tokens "
                "together cannot pass input_tokens"
            )
    if image_output_tokens is not None:
        if output_tokens is None:
            raise ValueError(
                "--image-output-tokens needs --output-tokens: "
                "image tokens are a subset of the visible output"
            )
        if image_output_tokens < 0:
            raise ValueError(
                "image_output_tokens must not be negative"
            )
        if (audio_output_tokens or 0) + image_output_tokens \
                > output_tokens:
            raise ValueError(
                "audio and image output tokens together cannot "
                "pass output_tokens"
            )
    if reasoning_tokens is not None:
        if output_tokens is None:
            raise ValueError(
                "--reasoning-tokens needs --output-tokens: reasoning "
                "tokens sit on top of the visible output"
            )
        if reasoning_tokens < 0:
            raise ValueError("reasoning_tokens must not be negative")
        tokens += reasoning_tokens
    cap = config.get("max_tokens_per_request")
    if cap and not dry_run and tokens and tokens > cap:
        raise ValueError(
            f"token cap exceeded: {tokens} tokens exceeds the "
            f"per-request cap of {cap} tokens"
        )
    difficulty, reasons = score_task(task, config)
    if override is not None:
        model_key = override
        reasons = reasons + [f"override: forced to {override}"]
    else:
        model_key = pick_model(difficulty, config)
    # Both physical limits must hold on the final tier, so apply
    # the gates until neither moves the decision (escalating for
    # output could land on a tier whose window is too small, and
    # the other way round). Each gate only ever moves up a tier,
    # so this settles in at most a few passes.
    known_output = (
        (output_tokens or 0) + (reasoning_tokens or 0)
        if output_tokens is not None else 0
    )
    context_escalated_from = None
    output_escalated_from = None
    for _ in range(len(TIER_ORDER) + 1):
        escalated_key, context_reason = escalate_for_context(
            model_key, tokens, config
        )
        if context_reason:
            if context_escalated_from is None:
                context_escalated_from = model_key
            model_key = escalated_key
            reasons = reasons + [context_reason]
            continue
        escalated_key, output_reason = escalate_for_output(
            model_key, known_output, config
        )
        if output_reason:
            if output_escalated_from is None:
                output_escalated_from = model_key
            model_key = escalated_key
            reasons = reasons + [output_reason]
            continue
        break
    model = config["models"][model_key]
    cost = estimate_cost(model_key, tokens, config,
                         input_tokens, output_tokens,
                         cached_input_tokens, batch_api=batch_api,
                         cache_write_input_tokens=cache_write_input_tokens,
                         reasoning_tokens=reasoning_tokens,
                         service_tier=service_tier,
                         web_searches=web_searches,
                         data_residency=data_residency,
                         cache_write_ttl=cache_write_ttl,
                         audio_input_tokens=audio_input_tokens,
                         audio_output_tokens=audio_output_tokens,
                         file_searches=file_searches,
                         code_execution_minutes=(
                             code_execution_minutes),
                         vector_store_gb=vector_store_gb,
                         vector_store_days=vector_store_days,
                         image_input_tokens=image_input_tokens,
                         image_output_tokens=image_output_tokens,
                         cache_storage_tokens=cache_storage_tokens,
                         cache_storage_hours=cache_storage_hours,
                         search_context_size=search_context_size,
                         rerank_searches=rerank_searches,
                         embedding_tokens=embedding_tokens,
                         transcription_minutes=transcription_minutes,
                         tts_characters=tts_characters,
                         video_seconds=video_seconds,
                         generated_images=generated_images,
                         ocr_pages=ocr_pages,
                         translation_characters=(
                             translation_characters),
                         music_minutes=music_minutes,
                         dubbing_minutes=dubbing_minutes,
                         sound_effect_minutes=(
                             sound_effect_minutes),
                         avatar_minutes=avatar_minutes,
                         browser_minutes=browser_minutes,
                         voice_call_minutes=voice_call_minutes,
                         sms_segments=sms_segments,
                         email_sends=email_sends,
                         whatsapp_messages=(
                             whatsapp_messages),
                         otp_verifications=(
                             otp_verifications),
                         geocoding_requests=(
                             geocoding_requests),
                         identity_checks=(
                             identity_checks),
                         signature_envelopes=(
                             signature_envelopes),
                         shipping_labels=(
                             shipping_labels),
                         tax_transactions=(
                             tax_transactions),
                         address_validations=(
                             address_validations),
                         email_verifications=(
                             email_verifications),
                         directions_requests=(
                             directions_requests),
                         places_searches=(
                             places_searches),
                         phone_lookups=(
                             phone_lookups),
                         proxy_gb=proxy_gb,
                         meeting_bot_minutes=meeting_bot_minutes,
                         screenshot_captures=screenshot_captures,
                         pdf_documents=pdf_documents,
                          weather_calls=weather_calls,
                          fx_calls=fx_calls,
                          ip_lookups=ip_lookups,
                          news_calls=news_calls,
                          captcha_solves=captcha_solves,
                          market_data_calls=market_data_calls,
                          egress_gb=egress_gb,
                          function_gb_seconds=function_gb_seconds,
                          storage_gb_months=storage_gb_months,
                          api_gateway_requests=api_gateway_requests,
                          queue_requests=queue_requests,
                          log_gb=log_gb,
                          db_write_units=db_write_units,
                          db_read_units=db_read_units,
                          dns_queries=dns_queries,
                          event_bus_events=event_bus_events,
                          push_notifications=push_notifications,
                          waf_requests=waf_requests,
                          workflow_transitions=workflow_transitions,
                          storage_write_requests=storage_write_requests,
                          storage_read_requests=storage_read_requests,
                          function_requests=function_requests,
                          cdn_requests=cdn_requests,
                          load_balancer_hours=load_balancer_hours,
                          nat_gateway_hours=nat_gateway_hours,
                          public_ipv4_hours=public_ipv4_hours,
                          vpn_connection_hours=vpn_connection_hours,
                          vpc_endpoint_hours=vpc_endpoint_hours,
                          transit_gateway_attachment_hours=(
                              transit_gateway_attachment_hours),
                          eks_cluster_hours=eks_cluster_hours,
                          secret_months=secret_months,
                          kms_key_months=kms_key_months,
                          hosted_zone_months=hosted_zone_months,
                          volume_gb_months=volume_gb_months,
                          snapshot_gb_months=snapshot_gb_months,
                          file_storage_gb_months=file_storage_gb_months,
                          registry_storage_gb_months=registry_storage_gb_months)
    strong_cost = estimate_cost("strong", tokens, config,
                                input_tokens, output_tokens,
                                cached_input_tokens,
                                batch_api=batch_api,
                                cache_write_input_tokens=(
                                    cache_write_input_tokens),
                                reasoning_tokens=reasoning_tokens,
                                service_tier=service_tier,
                                web_searches=web_searches,
                                data_residency=data_residency,
                                cache_write_ttl=cache_write_ttl,
                                audio_input_tokens=audio_input_tokens,
                                audio_output_tokens=(
                                    audio_output_tokens),
                                file_searches=file_searches,
                                code_execution_minutes=(
                                    code_execution_minutes),
                                vector_store_gb=vector_store_gb,
                                vector_store_days=(
                                    vector_store_days),
                                image_input_tokens=(
                                    image_input_tokens),
                                image_output_tokens=(
                                    image_output_tokens),
                                cache_storage_tokens=(
                                    cache_storage_tokens),
                                cache_storage_hours=(
                                    cache_storage_hours),
                                search_context_size=(
                                    search_context_size),
                                rerank_searches=rerank_searches,
                                embedding_tokens=embedding_tokens,
                         transcription_minutes=transcription_minutes,
                         tts_characters=tts_characters,
                         video_seconds=video_seconds,
                         generated_images=generated_images,
                         ocr_pages=ocr_pages,
                         translation_characters=(
                             translation_characters),
                         music_minutes=music_minutes,
                         dubbing_minutes=dubbing_minutes,
                         sound_effect_minutes=(
                             sound_effect_minutes),
                         avatar_minutes=avatar_minutes,
                         browser_minutes=browser_minutes,
                         voice_call_minutes=voice_call_minutes,
                         sms_segments=sms_segments,
                         email_sends=email_sends,
                         whatsapp_messages=(
                             whatsapp_messages),
                         otp_verifications=(
                             otp_verifications),
                         geocoding_requests=(
                             geocoding_requests),
                         identity_checks=(
                             identity_checks),
                         signature_envelopes=(
                             signature_envelopes),
                         shipping_labels=(
                             shipping_labels),
                         tax_transactions=(
                             tax_transactions),
                         address_validations=(
                             address_validations),
                         email_verifications=(
                             email_verifications),
                         directions_requests=(
                             directions_requests),
                         places_searches=(
                             places_searches),
                         phone_lookups=(
                             phone_lookups),
                         proxy_gb=proxy_gb,
                         meeting_bot_minutes=meeting_bot_minutes,
                         screenshot_captures=screenshot_captures,
                         pdf_documents=pdf_documents,
                          weather_calls=weather_calls,
                          fx_calls=fx_calls,
                          ip_lookups=ip_lookups,
                          news_calls=news_calls,
                          captcha_solves=captcha_solves,
                          market_data_calls=market_data_calls,
                          egress_gb=egress_gb,
                          function_gb_seconds=function_gb_seconds,
                          storage_gb_months=storage_gb_months,
                          api_gateway_requests=api_gateway_requests,
                          queue_requests=queue_requests,
                          log_gb=log_gb,
                          db_write_units=db_write_units,
                          db_read_units=db_read_units,
                          dns_queries=dns_queries,
                          event_bus_events=event_bus_events,
                          push_notifications=push_notifications,
                          waf_requests=waf_requests,
                          workflow_transitions=workflow_transitions,
                          storage_write_requests=storage_write_requests,
                          storage_read_requests=storage_read_requests,
                          function_requests=function_requests,
                          cdn_requests=cdn_requests,
                          load_balancer_hours=load_balancer_hours,
                          nat_gateway_hours=nat_gateway_hours,
                          public_ipv4_hours=public_ipv4_hours,
                          vpn_connection_hours=vpn_connection_hours,
                          vpc_endpoint_hours=vpc_endpoint_hours,
                          transit_gateway_attachment_hours=(
                              transit_gateway_attachment_hours),
                          eks_cluster_hours=eks_cluster_hours,
                          secret_months=secret_months,
                          kms_key_months=kms_key_months,
                          hosted_zone_months=hosted_zone_months,
                          volume_gb_months=volume_gb_months,
                          snapshot_gb_months=snapshot_gb_months,
                          file_storage_gb_months=file_storage_gb_months,
                          registry_storage_gb_months=registry_storage_gb_months)
    saved = round(strong_cost - cost, 6) if (
        tokens or cache_storage_tokens
        or search_context_size) else 0.0

    budget = config.get("monthly_budget_usd")
    budget_warning = None
    if budget and not dry_run:
        spent = month_spent(read_log(log_path))
        if spent + cost > budget:
            raise ValueError(
                f"monthly budget exceeded: ${spent:.4f} spent of "
                f"${budget:.2f} monthly budget; this task would cost "
                f"${cost:.4f}"
            )
        if spent + cost >= 0.8 * budget:
            budget_warning = (
                f"monthly budget {100 * (spent + cost) / budget:.0f}% used: "
                f"${spent + cost:.4f} of ${budget:.2f}"
            )

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "task": task,
        "difficulty": difficulty,
        "reasons": reasons,
        "model": model["name"],
        "model_key": model_key,
        "tokens": tokens,
        "estimated_cost_usd": cost,
        "saved_vs_strong_usd": saved,
        "fallback": fallback_chain(model_key, config),
    }
    if input_tokens is not None or output_tokens is not None:
        record["input_tokens"] = input_tokens or 0
        record["output_tokens"] = output_tokens or 0
    if cached_input_tokens is not None:
        record["cached_input_tokens"] = cached_input_tokens
    if cache_write_input_tokens is not None:
        record["cache_write_input_tokens"] = cache_write_input_tokens
    if cache_write_ttl is not None:
        record["cache_write_ttl"] = cache_write_ttl
    if audio_input_tokens is not None:
        record["audio_input_tokens"] = audio_input_tokens
    if audio_output_tokens is not None:
        record["audio_output_tokens"] = audio_output_tokens
    if image_input_tokens is not None:
        record["image_input_tokens"] = image_input_tokens
    if image_output_tokens is not None:
        record["image_output_tokens"] = image_output_tokens
    if reasoning_tokens is not None:
        record["reasoning_tokens"] = reasoning_tokens
    if batch_api:
        record["batch_api"] = True
        record["batch_discount_percent"] = batch_discount_percent(config)
    if service_tier is not None:
        record["service_tier"] = service_tier
        record["service_tier_multiplier"] = service_tier_multiplier(
            config, service_tier
        )
    effective_input = (
        input_tokens if input_tokens is not None else tokens / 2
    )
    rates = long_context_rates(model, effective_input)
    if rates is not None:
        record["long_context"] = True
        record["long_context_threshold_tokens"] = model[
            "long_context_threshold_tokens"
        ]
        record["long_context_input_multiplier"] = rates[0]
        record["long_context_output_multiplier"] = rates[1]
    if data_residency:
        record["data_residency"] = True
        record["data_residency_multiplier"] = (
            data_residency_multiplier(config)
        )
    if web_searches is not None:
        record["web_searches"] = web_searches
        record["web_search_cost_usd"] = web_search_cost(
            config, web_searches
        )
    if file_searches is not None:
        record["file_searches"] = file_searches
        record["file_search_cost_usd"] = file_search_cost(
            config, file_searches
        )
    if code_execution_minutes is not None:
        record["code_execution_minutes"] = code_execution_minutes
        record["code_execution_billed_minutes"] = (
            code_execution_billed_minutes(code_execution_minutes)
        )
        record["code_execution_cost_usd"] = code_execution_cost(
            config, code_execution_minutes
        )
    if vector_store_gb is not None:
        record["vector_store_gb"] = vector_store_gb
        record["vector_store_days"] = (
            1 if vector_store_days is None else vector_store_days
        )
        record["vector_store_billed_gb"] = vector_store_billed_gb(
            config, vector_store_gb
        )
        record["vector_storage_cost_usd"] = vector_storage_cost(
            config, vector_store_gb, vector_store_days
        )
    if cache_storage_tokens is not None:
        record["cache_storage_tokens"] = cache_storage_tokens
        record["cache_storage_hours"] = (
            1 if cache_storage_hours is None else cache_storage_hours
        )
        record["cache_storage_cost_usd"] = cache_storage_cost(
            config, model_key, cache_storage_tokens,
            cache_storage_hours
        )
    if search_context_size is not None:
        record["search_context_size"] = search_context_size
        record["request_fee_cost_usd"] = request_fee_cost(
            config, model_key, search_context_size
        )
    if rerank_searches is not None:
        record["rerank_searches"] = rerank_searches
        record["rerank_cost_usd"] = rerank_cost(
            config, rerank_searches
        )
    if embedding_tokens is not None:
        record["embedding_tokens"] = embedding_tokens
        record["embedding_cost_usd"] = embedding_cost(
            config, embedding_tokens, batch_api
        )
    if transcription_minutes is not None:
        record["transcription_minutes"] = transcription_minutes
        record["transcription_cost_usd"] = transcription_cost(
            config, transcription_minutes
        )
    if tts_characters is not None:
        record["tts_characters"] = tts_characters
        record["tts_cost_usd"] = tts_cost(config, tts_characters)
    if video_seconds is not None:
        record["video_seconds"] = video_seconds
        record["video_cost_usd"] = video_cost(config, video_seconds)
    if generated_images is not None:
        record["generated_images"] = generated_images
        record["image_generation_cost_usd"] = image_generation_cost(
            config, generated_images)
    if ocr_pages is not None:
        record["ocr_pages"] = ocr_pages
        record["ocr_cost_usd"] = ocr_cost(config, ocr_pages)
    if translation_characters is not None:
        record["translation_characters"] = translation_characters
        record["translation_cost_usd"] = translation_cost(
            config, translation_characters)
    if music_minutes is not None:
        record["music_minutes"] = music_minutes
        record["music_cost_usd"] = music_cost(
            config, music_minutes)
    if dubbing_minutes is not None:
        record["dubbing_minutes"] = dubbing_minutes
        record["dubbing_cost_usd"] = dubbing_cost(
            config, dubbing_minutes)
    if sound_effect_minutes is not None:
        record["sound_effect_minutes"] = sound_effect_minutes
        record["sound_effect_cost_usd"] = sound_effect_cost(
            config, sound_effect_minutes)
    if avatar_minutes is not None:
        record["avatar_minutes"] = avatar_minutes
        record["avatar_cost_usd"] = avatar_cost(
            config, avatar_minutes)
    if browser_minutes is not None:
        record["browser_minutes"] = browser_minutes
        record["browser_billed_minutes"] = (
            browser_billed_minutes(browser_minutes)
        )
        record["browser_cost_usd"] = browser_cost(
            config, browser_minutes)
    if voice_call_minutes is not None:
        record["voice_call_minutes"] = voice_call_minutes
        record["voice_call_billed_minutes"] = (
            voice_call_billed_minutes(voice_call_minutes)
        )
        record["voice_call_cost_usd"] = voice_call_cost(
            config, voice_call_minutes)
    if sms_segments is not None:
        record["sms_segments"] = sms_segments
        record["sms_cost_usd"] = sms_cost(
            config, sms_segments)
    if email_sends is not None:
        record["email_sends"] = email_sends
        record["email_cost_usd"] = email_cost(
            config, email_sends)
    if whatsapp_messages is not None:
        record["whatsapp_messages"] = whatsapp_messages
        record["whatsapp_cost_usd"] = whatsapp_cost(
            config, whatsapp_messages)
    if otp_verifications is not None:
        record["otp_verifications"] = otp_verifications
        record["otp_cost_usd"] = otp_cost(
            config, otp_verifications)
    if geocoding_requests is not None:
        record["geocoding_requests"] = geocoding_requests
        record["geocoding_cost_usd"] = geocoding_cost(
            config, geocoding_requests)
    if identity_checks is not None:
        record["identity_checks"] = identity_checks
        record["identity_cost_usd"] = identity_cost(
            config, identity_checks)
    if signature_envelopes is not None:
        record["signature_envelopes"] = signature_envelopes
        record["signature_cost_usd"] = signature_cost(
            config, signature_envelopes)
    if shipping_labels is not None:
        record["shipping_labels"] = shipping_labels
        record["shipping_label_cost_usd"] = shipping_label_cost(
            config, shipping_labels)
    if tax_transactions is not None:
        record["tax_transactions"] = tax_transactions
        record["tax_cost_usd"] = tax_cost(
            config, tax_transactions)
    if address_validations is not None:
        record["address_validations"] = address_validations
        record["address_validation_cost_usd"] = (
            address_validation_cost(
                config, address_validations))
    if email_verifications is not None:
        record["email_verifications"] = email_verifications
        record["email_verification_cost_usd"] = (
            email_verification_cost(
                config, email_verifications))
    if directions_requests is not None:
        record["directions_requests"] = directions_requests
        record["directions_cost_usd"] = (
            directions_cost(
                config, directions_requests))
    if places_searches is not None:
        record["places_searches"] = places_searches
        record["places_search_cost_usd"] = (
            places_search_cost(
                config, places_searches))
    if phone_lookups is not None:
        record["phone_lookups"] = phone_lookups
        record["phone_lookup_cost_usd"] = (
            phone_lookup_cost(
                config, phone_lookups))
    if proxy_gb is not None:
        record["proxy_gb"] = proxy_gb
        record["proxy_cost_usd"] = (
            proxy_cost(
                config, proxy_gb))
    if meeting_bot_minutes is not None:
        record["meeting_bot_minutes"] = meeting_bot_minutes
        record["meeting_bot_cost_usd"] = (
            meeting_bot_cost(
                config, meeting_bot_minutes))
    if screenshot_captures is not None:
        record["screenshot_captures"] = screenshot_captures
        record["screenshot_cost_usd"] = (
            screenshot_cost(
                config, screenshot_captures))
    if pdf_documents is not None:
        record["pdf_documents"] = pdf_documents
        record["pdf_cost_usd"] = (
            pdf_cost(
                config, pdf_documents))
    if weather_calls is not None:
        record["weather_calls"] = weather_calls
        record["weather_cost_usd"] = (
            weather_cost(
                config, weather_calls))
    if fx_calls is not None:
        record["fx_calls"] = fx_calls
        record["fx_cost_usd"] = (
            fx_cost(
                config, fx_calls))
    if ip_lookups is not None:
        record["ip_lookups"] = ip_lookups
        record["ip_lookup_cost_usd"] = (
            ip_lookup_cost(
                config, ip_lookups))
    if news_calls is not None:
        record["news_calls"] = news_calls
        record["news_cost_usd"] = (
            news_cost(
                config, news_calls))
    if captcha_solves is not None:
        record["captcha_solves"] = captcha_solves
        record["captcha_cost_usd"] = (
            captcha_cost(
                config, captcha_solves))
    if market_data_calls is not None:
        record["market_data_calls"] = market_data_calls
        record["market_data_cost_usd"] = (
            market_data_cost(
                config, market_data_calls))
    if egress_gb is not None:
        record["egress_gb"] = egress_gb
        record["egress_cost_usd"] = (
            egress_cost(
                config, egress_gb))
    if function_gb_seconds is not None:
        record["function_gb_seconds"] = (
            function_gb_seconds)
        record["function_cost_usd"] = (
            function_cost(
                config, function_gb_seconds))
    if storage_gb_months is not None:
        record["storage_gb_months"] = (
            storage_gb_months)
        record["storage_cost_usd"] = (
            storage_cost(
                config, storage_gb_months))
    if api_gateway_requests is not None:
        record["api_gateway_requests"] = (
            api_gateway_requests)
        record["api_gateway_cost_usd"] = (
            api_gateway_cost(
                config, api_gateway_requests))
    if queue_requests is not None:
        record["queue_requests"] = (
            queue_requests)
        record["queue_cost_usd"] = (
            queue_cost(
                config, queue_requests))
    if log_gb is not None:
        record["log_gb"] = log_gb
        record["log_cost_usd"] = (
            log_ingestion_cost(
                config, log_gb))
    if db_write_units is not None:
        record["db_write_units"] = (
            db_write_units)
        record["db_write_cost_usd"] = (
            db_write_cost(
                config, db_write_units))
    if db_read_units is not None:
        record["db_read_units"] = (
            db_read_units)
        record["db_read_cost_usd"] = (
            db_read_cost(
                config, db_read_units))
    if dns_queries is not None:
        record["dns_queries"] = (
            dns_queries)
        record["dns_cost_usd"] = (
            dns_cost(
                config, dns_queries))
    if event_bus_events is not None:
        record["event_bus_events"] = (
            event_bus_events)
        record["event_bus_cost_usd"] = (
            event_bus_cost(
                config, event_bus_events))
    if push_notifications is not None:
        record["push_notifications"] = (
            push_notifications)
        record["push_notification_cost_usd"] = (
            push_notification_cost(
                config, push_notifications))
    if waf_requests is not None:
        record["waf_requests"] = (
            waf_requests)
        record["waf_cost_usd"] = (
            waf_cost(
                config, waf_requests))
    if workflow_transitions is not None:
        record["workflow_transitions"] = (
            workflow_transitions)
        record["workflow_cost_usd"] = (
            workflow_cost(
                config, workflow_transitions))
    if storage_write_requests is not None:
        record["storage_write_requests"] = (
            storage_write_requests)
        record["storage_write_cost_usd"] = (
            storage_write_cost(
                config, storage_write_requests))
    if storage_read_requests is not None:
        record["storage_read_requests"] = (
            storage_read_requests)
        record["storage_read_cost_usd"] = (
            storage_read_cost(
                config, storage_read_requests))
    if function_requests is not None:
        record["function_requests"] = (
            function_requests)
        record["function_request_cost_usd"] = (
            function_request_cost(
                config, function_requests))
    if cdn_requests is not None:
        record["cdn_requests"] = (
            cdn_requests)
        record["cdn_request_cost_usd"] = (
            cdn_request_cost(
                config, cdn_requests))
    if load_balancer_hours is not None:
        record["load_balancer_hours"] = (
            load_balancer_hours)
        record["load_balancer_cost_usd"] = (
            load_balancer_cost(
                config, load_balancer_hours))
    if nat_gateway_hours is not None:
        record["nat_gateway_hours"] = (
            nat_gateway_hours)
        record["nat_gateway_cost_usd"] = (
            nat_gateway_cost(
                config, nat_gateway_hours))
    if public_ipv4_hours is not None:
        record["public_ipv4_hours"] = (
            public_ipv4_hours)
        record["public_ipv4_cost_usd"] = (
            public_ipv4_cost(
                config, public_ipv4_hours))
    if vpn_connection_hours is not None:
        record["vpn_connection_hours"] = (
            vpn_connection_hours)
        record["vpn_connection_cost_usd"] = (
            vpn_connection_cost(
                config, vpn_connection_hours))
    if vpc_endpoint_hours is not None:
        record["vpc_endpoint_hours"] = (
            vpc_endpoint_hours)
        record["vpc_endpoint_cost_usd"] = (
            vpc_endpoint_cost(
                config, vpc_endpoint_hours))
    if transit_gateway_attachment_hours is not None:
        record["transit_gateway_attachment_hours"] = (
            transit_gateway_attachment_hours)
        record["transit_gateway_attachment_cost_usd"] = (
            transit_gateway_attachment_cost(
                config,
                transit_gateway_attachment_hours))
    if eks_cluster_hours is not None:
        record["eks_cluster_hours"] = eks_cluster_hours
        record["eks_cluster_cost_usd"] = (
            eks_cluster_cost(config, eks_cluster_hours))
    if secret_months is not None:
        record["secret_months"] = secret_months
        record["secret_cost_usd"] = (
            secret_cost(config, secret_months))
    if kms_key_months is not None:
        record["kms_key_months"] = kms_key_months
        record["kms_key_cost_usd"] = (
            kms_key_cost(config, kms_key_months))
    if hosted_zone_months is not None:
        record["hosted_zone_months"] = hosted_zone_months
        record["hosted_zone_cost_usd"] = (
            hosted_zone_cost(config, hosted_zone_months))
    if volume_gb_months is not None:
        record["volume_gb_months"] = volume_gb_months
        record["volume_cost_usd"] = (
            volume_cost(config, volume_gb_months))
    if snapshot_gb_months is not None:
        record["snapshot_gb_months"] = snapshot_gb_months
        record["snapshot_cost_usd"] = (
            snapshot_cost(config, snapshot_gb_months))
    if file_storage_gb_months is not None:
        record["file_storage_gb_months"] = file_storage_gb_months
        record["file_storage_cost_usd"] = (
            file_storage_cost(config, file_storage_gb_months))
    if registry_storage_gb_months is not None:
        record["registry_storage_gb_months"] = registry_storage_gb_months
        record["registry_storage_cost_usd"] = (
            registry_storage_cost(config, registry_storage_gb_months))
    if override is not None:
        record["override"] = True
    if context_escalated_from:
        record["context_escalated_from"] = context_escalated_from
    if output_escalated_from:
        record["output_escalated_from"] = output_escalated_from
    if budget_warning:
        record["budget_warning"] = budget_warning
    if dry_run:
        record["dry_run"] = True
    else:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    return record


def read_task_file(path):
    """Read batch tasks: one task per line. Blank lines and lines
    starting with '#' are skipped."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"task file not found: {path}")
    tasks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tasks.append(line)
    return tasks


def route_batch(tasks, tokens, config, log_path, dry_run=False,
                input_tokens=None, output_tokens=None,
                cached_input_tokens=None, batch_api=False,
                cache_write_input_tokens=None, reasoning_tokens=None,
                service_tier=None, web_searches=None,
                data_residency=False, cache_write_ttl=None,
                audio_input_tokens=None, audio_output_tokens=None,
                file_searches=None, code_execution_minutes=None,
                vector_store_gb=None, vector_store_days=None,
                image_input_tokens=None, image_output_tokens=None,
                cache_storage_tokens=None, cache_storage_hours=None,
                search_context_size=None, rerank_searches=None,
                embedding_tokens=None,
                transcription_minutes=None, tts_characters=None,
                video_seconds=None, generated_images=None, ocr_pages=None,
          translation_characters=None,
          music_minutes=None, dubbing_minutes=None,
          sound_effect_minutes=None,
          avatar_minutes=None,
          browser_minutes=None,
          voice_call_minutes=None,
          sms_segments=None,
          email_sends=None,
          whatsapp_messages=None,
          otp_verifications=None,
          geocoding_requests=None,
          identity_checks=None,
          signature_envelopes=None,
          shipping_labels=None,
          tax_transactions=None,
          address_validations=None,
          email_verifications=None,
          directions_requests=None,
          places_searches=None,
          phone_lookups=None,
          proxy_gb=None,
          meeting_bot_minutes=None,
          screenshot_captures=None,
          pdf_documents=None,
          weather_calls=None,
          fx_calls=None,
          ip_lookups=None,
          news_calls=None,
          captcha_solves=None,
          market_data_calls=None,
          egress_gb=None,
          function_gb_seconds=None,
          storage_gb_months=None,
          api_gateway_requests=None,
          queue_requests=None,
          log_gb=None,
          db_write_units=None,
          db_read_units=None,
          dns_queries=None,
          event_bus_events=None,
          push_notifications=None,
          waf_requests=None,
          workflow_transitions=None,
          storage_write_requests=None,
          storage_read_requests=None,
          function_requests=None,
          cdn_requests=None,
          load_balancer_hours=None,
          nat_gateway_hours=None,
          public_ipv4_hours=None,
          vpn_connection_hours=None,
          vpc_endpoint_hours=None,
          transit_gateway_attachment_hours=None,
          eks_cluster_hours=None,
          secret_months=None,
          kms_key_months=None,
          hosted_zone_months=None,
          volume_gb_months=None,
          snapshot_gb_months=None,
          file_storage_gb_months=None,
          registry_storage_gb_months=None):
    """Route every task in the list and return a summary.

    Each task is routed through route(), so the budget and token caps
    apply per task. A task refused by a cap is recorded as failed and
    the batch continues with the rest; refused tasks are never logged.
    A token split (--input-tokens/--output-tokens) applies to every
    task, like --tokens does, and so does batch_api. Mixing
    --tokens with a split is refused
    up front, before any task is routed, and so is a cached count
    without an input count or past it.
    Returns {"routed": [records], "failed": [(task, error), ...]}.
    """
    if (input_tokens is not None or output_tokens is not None) and tokens:
        raise ValueError(
            "pass either --tokens or --input-tokens/--output-tokens, "
            "not both"
        )
    if cached_input_tokens is not None and (
        input_tokens is None or cached_input_tokens < 0
        or cached_input_tokens > input_tokens
    ):
        raise ValueError(
            "--cached-input-tokens needs --input-tokens and cannot "
            "pass it"
        )
    if cache_write_input_tokens is not None and (
        input_tokens is None or cache_write_input_tokens < 0
        or (cached_input_tokens or 0) + cache_write_input_tokens
        > input_tokens
    ):
        raise ValueError(
            "--cache-write-input-tokens needs --input-tokens and, "
            "with --cached-input-tokens, cannot pass it"
        )
    cache_write_ttl = normalise_cache_write_ttl(cache_write_ttl)
    if cache_write_ttl is not None and cache_write_input_tokens is None:
        raise ValueError(
            "--cache-write-ttl needs --cache-write-input-tokens: "
            "a lifetime with no cache write prices nothing"
        )
    search_context_size = normalise_search_context_size(
        search_context_size
    )
    service_tier = normalise_service_tier(service_tier)
    if batch_api and service_tier not in (None, "standard"):
        raise ValueError(
            "--service-tier cannot combine with --batch-api: batch "
            "is its own lane and flex already bills at batch rates"
        )
    if web_searches is not None and (
        isinstance(web_searches, bool)
        or not isinstance(web_searches, int)
        or web_searches < 0
    ):
        raise ValueError("web_searches must be a non-negative whole number")
    if file_searches is not None and (
        isinstance(file_searches, bool)
        or not isinstance(file_searches, int)
        or file_searches < 0
    ):
        raise ValueError("file_searches must be a non-negative whole number")
    if rerank_searches is not None and (
        isinstance(rerank_searches, bool)
        or not isinstance(rerank_searches, int)
        or rerank_searches < 0
    ):
        raise ValueError(
            "rerank_searches must be a non-negative whole number"
        )
    if embedding_tokens is not None and (
        isinstance(embedding_tokens, bool)
        or not isinstance(embedding_tokens, int)
        or embedding_tokens < 0
    ):
        raise ValueError(
            "embedding_tokens must be a non-negative whole number"
        )
    if transcription_minutes is not None and (
        isinstance(transcription_minutes, bool)
        or not isinstance(transcription_minutes, (int, float))
        or transcription_minutes < 0
    ):
        raise ValueError(
            "transcription_minutes must be a non-negative number"
        )
    if tts_characters is not None and (
        isinstance(tts_characters, bool)
        or not isinstance(tts_characters, int)
        or tts_characters < 0
    ):
        raise ValueError(
            "tts_characters must be a non-negative whole number"
        )
    if video_seconds is not None and (
        isinstance(video_seconds, bool)
        or not isinstance(video_seconds, (int, float))
        or video_seconds < 0
    ):
        raise ValueError(
            "video_seconds must be a non-negative number"
        )
    if generated_images is not None and (
        isinstance(generated_images, bool)
        or not isinstance(generated_images, int)
        or generated_images < 0
    ):
        raise ValueError(
            "generated_images must be a non-negative whole number"
        )
    if ocr_pages is not None and (
        isinstance(ocr_pages, bool)
        or not isinstance(ocr_pages, int)
        or ocr_pages < 0
    ):
        raise ValueError(
            "ocr_pages must be a non-negative whole number"
        )
    if translation_characters is not None and (
        isinstance(translation_characters, bool)
        or not isinstance(translation_characters, int)
        or translation_characters < 0
    ):
        raise ValueError(
            "translation_characters must be a "
            "non-negative whole number"
        )
    if music_minutes is not None and (
        isinstance(music_minutes, bool)
        or not isinstance(music_minutes, (int, float))
        or music_minutes < 0
    ):
        raise ValueError(
            "music_minutes must be a non-negative number"
        )
    if dubbing_minutes is not None and (
        isinstance(dubbing_minutes, bool)
        or not isinstance(dubbing_minutes, (int, float))
        or dubbing_minutes < 0
    ):
        raise ValueError(
            "dubbing_minutes must be a non-negative number"
        )
    if sound_effect_minutes is not None and (
        isinstance(sound_effect_minutes, bool)
        or not isinstance(sound_effect_minutes, (int, float))
        or sound_effect_minutes < 0
    ):
        raise ValueError(
            "sound_effect_minutes must be a "
            "non-negative number"
        )
    if avatar_minutes is not None and (
        isinstance(avatar_minutes, bool)
        or not isinstance(avatar_minutes, (int, float))
        or avatar_minutes < 0
    ):
        raise ValueError(
            "avatar_minutes must be a "
            "non-negative number"
        )
    if browser_minutes is not None and (
        isinstance(browser_minutes, bool)
        or not isinstance(browser_minutes, (int, float))
        or browser_minutes < 0
    ):
        raise ValueError(
            "browser_minutes must be a "
            "non-negative number"
        )
    if voice_call_minutes is not None and (
        isinstance(voice_call_minutes, bool)
        or not isinstance(voice_call_minutes, (int, float))
        or voice_call_minutes < 0
    ):
        raise ValueError(
            "voice_call_minutes must be a "
            "non-negative number"
        )
    if sms_segments is not None and (
        isinstance(sms_segments, bool)
        or not isinstance(sms_segments, int)
        or sms_segments < 0
    ):
        raise ValueError(
            "sms_segments must be a "
            "non-negative whole number"
        )
    if email_sends is not None and (
        isinstance(email_sends, bool)
        or not isinstance(email_sends, int)
        or email_sends < 0
    ):
        raise ValueError(
            "email_sends must be a "
            "non-negative whole number"
        )
    if whatsapp_messages is not None and (
        isinstance(whatsapp_messages, bool)
        or not isinstance(whatsapp_messages, int)
        or whatsapp_messages < 0
    ):
        raise ValueError(
            "whatsapp_messages must be a "
            "non-negative whole number"
        )
    if otp_verifications is not None and (
        isinstance(otp_verifications, bool)
        or not isinstance(otp_verifications, int)
        or otp_verifications < 0
    ):
        raise ValueError(
            "otp_verifications must be a "
            "non-negative whole number"
        )
    if geocoding_requests is not None and (
        isinstance(geocoding_requests, bool)
        or not isinstance(geocoding_requests, int)
        or geocoding_requests < 0
    ):
        raise ValueError(
            "geocoding_requests must be a "
            "non-negative whole number"
        )
    if identity_checks is not None and (
        isinstance(identity_checks, bool)
        or not isinstance(identity_checks, int)
        or identity_checks < 0
    ):
        raise ValueError(
            "identity_checks must be a "
            "non-negative whole number"
        )
    if signature_envelopes is not None and (
        isinstance(signature_envelopes, bool)
        or not isinstance(signature_envelopes, int)
        or signature_envelopes < 0
    ):
        raise ValueError(
            "signature_envelopes must be a "
            "non-negative whole number"
        )
    if shipping_labels is not None and (
        isinstance(shipping_labels, bool)
        or not isinstance(shipping_labels, int)
        or shipping_labels < 0
    ):
        raise ValueError(
            "shipping_labels must be a "
            "non-negative whole number"
        )
    if tax_transactions is not None and (
        isinstance(tax_transactions, bool)
        or not isinstance(tax_transactions, int)
        or tax_transactions < 0
    ):
        raise ValueError(
            "tax_transactions must be a "
            "non-negative whole number"
        )
    if address_validations is not None and (
        isinstance(address_validations, bool)
        or not isinstance(address_validations, int)
        or address_validations < 0
    ):
        raise ValueError(
            "address_validations must be a "
            "non-negative whole number"
        )
    if email_verifications is not None and (
        isinstance(email_verifications, bool)
        or not isinstance(email_verifications, int)
        or email_verifications < 0
    ):
        raise ValueError(
            "email_verifications must be a "
            "non-negative whole number"
        )
    if directions_requests is not None and (
        isinstance(directions_requests, bool)
        or not isinstance(directions_requests, int)
        or directions_requests < 0
    ):
        raise ValueError(
            "directions_requests must be a "
            "non-negative whole number"
        )
    if places_searches is not None and (
        isinstance(places_searches, bool)
        or not isinstance(places_searches, int)
        or places_searches < 0
    ):
        raise ValueError(
            "places_searches must be a "
            "non-negative whole number"
        )
    if phone_lookups is not None and (
        isinstance(phone_lookups, bool)
        or not isinstance(phone_lookups, int)
        or phone_lookups < 0
    ):
        raise ValueError(
            "phone_lookups must be a "
            "non-negative whole number"
        )
    if proxy_gb is not None and (
        isinstance(proxy_gb, bool)
        or not isinstance(proxy_gb, (int, float))
        or proxy_gb < 0
    ):
        raise ValueError(
            "proxy_gb must be a non-negative number"
        )
    if meeting_bot_minutes is not None and (
        isinstance(meeting_bot_minutes, bool)
        or not isinstance(meeting_bot_minutes, (int, float))
        or meeting_bot_minutes < 0
    ):
        raise ValueError(
            "meeting_bot_minutes must be a non-negative number"
        )
    if screenshot_captures is not None and (
        isinstance(screenshot_captures, bool)
        or not isinstance(screenshot_captures, int)
        or screenshot_captures < 0
    ):
        raise ValueError(
            "screenshot_captures must be a "
            "non-negative whole number"
        )
    if pdf_documents is not None and (
        isinstance(pdf_documents, bool)
        or not isinstance(pdf_documents, int)
        or pdf_documents < 0
    ):
        raise ValueError(
            "pdf_documents must be a "
            "non-negative whole number"
        )
    if weather_calls is not None and (
        isinstance(weather_calls, bool)
        or not isinstance(weather_calls, int)
        or weather_calls < 0
    ):
        raise ValueError(
            "weather_calls must be a "
            "non-negative whole number"
        )
    if fx_calls is not None and (
        isinstance(fx_calls, bool)
        or not isinstance(fx_calls, int)
        or fx_calls < 0
    ):
        raise ValueError(
            "fx_calls must be a "
            "non-negative whole number"
        )
    if ip_lookups is not None and (
        isinstance(ip_lookups, bool)
        or not isinstance(ip_lookups, int)
        or ip_lookups < 0
    ):
        raise ValueError(
            "ip_lookups must be a "
            "non-negative whole number"
        )
    if news_calls is not None and (
        isinstance(news_calls, bool)
        or not isinstance(news_calls, int)
        or news_calls < 0
    ):
        raise ValueError(
            "news_calls must be a "
            "non-negative whole number"
        )
    if captcha_solves is not None and (
        isinstance(captcha_solves, bool)
        or not isinstance(captcha_solves, int)
        or captcha_solves < 0
    ):
        raise ValueError(
            "captcha_solves must be a "
            "non-negative whole number"
        )
    if market_data_calls is not None and (
        isinstance(market_data_calls, bool)
        or not isinstance(market_data_calls, int)
        or market_data_calls < 0
    ):
        raise ValueError(
            "market_data_calls must be a "
            "non-negative whole number"
        )
    if egress_gb is not None and (
        isinstance(egress_gb, bool)
        or not isinstance(egress_gb, (int, float))
        or egress_gb < 0
    ):
        raise ValueError(
            "egress_gb must be a non-negative number"
        )
    if function_gb_seconds is not None and (
        isinstance(function_gb_seconds, bool)
        or not isinstance(
            function_gb_seconds, (int, float))
        or function_gb_seconds < 0
    ):
        raise ValueError(
            "function_gb_seconds must be a "
            "non-negative number"
        )
    if storage_gb_months is not None and (
        isinstance(storage_gb_months, bool)
        or not isinstance(
            storage_gb_months, (int, float))
        or storage_gb_months < 0
    ):
        raise ValueError(
            "storage_gb_months must be a "
            "non-negative number"
        )
    if api_gateway_requests is not None and (
        isinstance(api_gateway_requests, bool)
        or not isinstance(api_gateway_requests, int)
        or api_gateway_requests < 0
    ):
        raise ValueError(
            "api_gateway_requests must be a "
            "non-negative whole number"
        )
    if queue_requests is not None and (
        isinstance(queue_requests, bool)
        or not isinstance(queue_requests, int)
        or queue_requests < 0
    ):
        raise ValueError(
            "queue_requests must be a "
            "non-negative whole number"
        )
    if log_gb is not None and (
        isinstance(log_gb, bool)
        or not isinstance(log_gb, (int, float))
        or log_gb < 0
    ):
        raise ValueError(
            "log_gb must be a "
            "non-negative number"
        )
    if db_write_units is not None and (
        isinstance(db_write_units, bool)
        or not isinstance(db_write_units, int)
        or db_write_units < 0
    ):
        raise ValueError(
            "db_write_units must be a "
            "non-negative whole number"
        )
    if db_read_units is not None and (
        isinstance(db_read_units, bool)
        or not isinstance(db_read_units, (int, float))
        or db_read_units < 0
    ):
        raise ValueError(
            "db_read_units must be a "
            "non-negative number"
        )
    if dns_queries is not None and (
        isinstance(dns_queries, bool)
        or not isinstance(dns_queries, int)
        or dns_queries < 0
    ):
        raise ValueError(
            "dns_queries must be a "
            "non-negative whole number"
        )
    if event_bus_events is not None and (
        isinstance(event_bus_events, bool)
        or not isinstance(event_bus_events, int)
        or event_bus_events < 0
    ):
        raise ValueError(
            "event_bus_events must be a "
            "non-negative whole number"
        )
    if push_notifications is not None and (
        isinstance(push_notifications, bool)
        or not isinstance(push_notifications, int)
        or push_notifications < 0
    ):
        raise ValueError(
            "push_notifications must be a "
            "non-negative whole number"
        )
    if waf_requests is not None and (
        isinstance(waf_requests, bool)
        or not isinstance(waf_requests, int)
        or waf_requests < 0
    ):
        raise ValueError(
            "waf_requests must be a "
            "non-negative whole number"
        )
    if workflow_transitions is not None and (
        isinstance(workflow_transitions, bool)
        or not isinstance(workflow_transitions, int)
        or workflow_transitions < 0
    ):
        raise ValueError(
            "workflow_transitions must be a "
            "non-negative whole number"
        )
    if storage_write_requests is not None and (
        isinstance(storage_write_requests, bool)
        or not isinstance(storage_write_requests, int)
        or storage_write_requests < 0
    ):
        raise ValueError(
            "storage_write_requests must be a "
            "non-negative whole number"
        )
    if storage_read_requests is not None and (
        isinstance(storage_read_requests, bool)
        or not isinstance(storage_read_requests, int)
        or storage_read_requests < 0
    ):
        raise ValueError(
            "storage_read_requests must be a "
            "non-negative whole number"
        )
    if function_requests is not None and (
        isinstance(function_requests, bool)
        or not isinstance(function_requests, int)
        or function_requests < 0
    ):
        raise ValueError(
            "function_requests must be a "
            "non-negative whole number"
        )
    if cdn_requests is not None and (
        isinstance(cdn_requests, bool)
        or not isinstance(cdn_requests, int)
        or cdn_requests < 0
    ):
        raise ValueError(
            "cdn_requests must be a "
            "non-negative whole number"
        )
    if load_balancer_hours is not None and (
        isinstance(load_balancer_hours, bool)
        or not isinstance(load_balancer_hours, int)
        or load_balancer_hours < 0
    ):
        raise ValueError(
            "load_balancer_hours must be a "
            "non-negative whole number"
        )
    if nat_gateway_hours is not None and (
        isinstance(nat_gateway_hours, bool)
        or not isinstance(nat_gateway_hours, int)
        or nat_gateway_hours < 0
    ):
        raise ValueError(
            "nat_gateway_hours must be a "
            "non-negative whole number"
        )
    if public_ipv4_hours is not None and (
        isinstance(public_ipv4_hours, bool)
        or not isinstance(public_ipv4_hours, int)
        or public_ipv4_hours < 0
    ):
        raise ValueError(
            "public_ipv4_hours must be a "
            "non-negative whole number"
        )
    if vpn_connection_hours is not None and (
        isinstance(vpn_connection_hours, bool)
        or not isinstance(vpn_connection_hours, int)
        or vpn_connection_hours < 0
    ):
        raise ValueError(
            "vpn_connection_hours must be a "
            "non-negative whole number"
        )
    if vpc_endpoint_hours is not None and (
        isinstance(vpc_endpoint_hours, bool)
        or not isinstance(vpc_endpoint_hours, int)
        or vpc_endpoint_hours < 0
    ):
        raise ValueError(
            "vpc_endpoint_hours must be a "
            "non-negative whole number"
        )
    if transit_gateway_attachment_hours is not None and (
        isinstance(
            transit_gateway_attachment_hours, bool)
        or not isinstance(
            transit_gateway_attachment_hours, int)
        or transit_gateway_attachment_hours < 0
    ):
        raise ValueError(
            "transit_gateway_attachment_hours "
            "must be a non-negative whole number"
        )
    if eks_cluster_hours is not None and (
        isinstance(eks_cluster_hours, bool)
        or not isinstance(eks_cluster_hours, int)
        or eks_cluster_hours < 0
    ):
        raise ValueError(
            "eks_cluster_hours must be a "
            "non-negative whole number"
        )
    if secret_months is not None and (
        isinstance(secret_months, bool)
        or not isinstance(secret_months, (int, float))
        or secret_months < 0
    ):
        raise ValueError(
            "secret_months must be a "
            "non-negative number"
        )
    if kms_key_months is not None and (
        isinstance(kms_key_months, bool)
        or not isinstance(kms_key_months, (int, float))
        or kms_key_months < 0
    ):
        raise ValueError(
            "kms_key_months must be a "
            "non-negative number"
        )
    if hosted_zone_months is not None and (
        isinstance(hosted_zone_months, bool)
        or not isinstance(hosted_zone_months, int)
        or hosted_zone_months < 0
    ):
        raise ValueError(
            "hosted_zone_months must be a "
            "non-negative whole number"
        )
    if volume_gb_months is not None and (
        isinstance(volume_gb_months, bool)
        or not isinstance(volume_gb_months, (int, float))
        or volume_gb_months < 0
    ):
        raise ValueError(
            "volume_gb_months must be a "
            "non-negative number"
        )
    if snapshot_gb_months is not None and (
        isinstance(snapshot_gb_months, bool)
        or not isinstance(snapshot_gb_months, (int, float))
        or snapshot_gb_months < 0
    ):
        raise ValueError(
            "snapshot_gb_months must be a "
            "non-negative number"
        )
    if file_storage_gb_months is not None and (
        isinstance(file_storage_gb_months, bool)
        or not isinstance(file_storage_gb_months, (int, float))
        or file_storage_gb_months < 0
    ):
        raise ValueError(
            "file_storage_gb_months must be a "
            "non-negative number"
        )
    if registry_storage_gb_months is not None and (
        isinstance(registry_storage_gb_months, bool)
        or not isinstance(registry_storage_gb_months, (int, float))
        or registry_storage_gb_months < 0
    ):
        raise ValueError(
            "registry_storage_gb_months must be a "
            "non-negative number"
        )
    if code_execution_minutes is not None and (
        isinstance(code_execution_minutes, bool)
        or not isinstance(code_execution_minutes, (int, float))
        or code_execution_minutes < 0
    ):
        raise ValueError(
            "code_execution_minutes must be a non-negative number"
        )
    if vector_store_gb is not None and (
        isinstance(vector_store_gb, bool)
        or not isinstance(vector_store_gb, (int, float))
        or vector_store_gb < 0
    ):
        raise ValueError(
            "vector_store_gb must be a non-negative number"
        )
    if vector_store_days is not None and (
        isinstance(vector_store_days, bool)
        or not isinstance(vector_store_days, (int, float))
        or vector_store_days <= 0
    ):
        raise ValueError(
            "vector_store_days must be a positive number"
        )
    if vector_store_days is not None and vector_store_gb is None:
        raise ValueError(
            "--vector-store-days needs --vector-store-gb: "
            "days alone rent nothing"
        )
    if cache_storage_tokens is not None and (
        isinstance(cache_storage_tokens, bool)
        or not isinstance(cache_storage_tokens, int)
        or cache_storage_tokens < 0
    ):
        raise ValueError(
            "cache_storage_tokens must be a non-negative whole number"
        )
    if cache_storage_hours is not None and (
        isinstance(cache_storage_hours, bool)
        or not isinstance(cache_storage_hours, (int, float))
        or cache_storage_hours <= 0
    ):
        raise ValueError(
            "cache_storage_hours must be a positive number"
        )
    if cache_storage_hours is not None and cache_storage_tokens is None:
        raise ValueError(
            "--cache-storage-hours needs --cache-storage-tokens: "
            "hours alone rent nothing"
        )
    if audio_input_tokens is not None and (
        input_tokens is None or audio_input_tokens < 0
        or (cached_input_tokens or 0)
        + (cache_write_input_tokens or 0)
        + audio_input_tokens > input_tokens
    ):
        raise ValueError(
            "--audio-input-tokens needs --input-tokens and, with "
            "cached and cache-write tokens, cannot pass it"
        )
    if audio_output_tokens is not None and (
        output_tokens is None or audio_output_tokens < 0
        or audio_output_tokens > output_tokens
    ):
        raise ValueError(
            "--audio-output-tokens needs --output-tokens and "
            "cannot pass it"
        )
    if image_input_tokens is not None and (
        input_tokens is None or image_input_tokens < 0
        or (cached_input_tokens or 0)
        + (cache_write_input_tokens or 0)
        + (audio_input_tokens or 0)
        + image_input_tokens > input_tokens
    ):
        raise ValueError(
            "--image-input-tokens needs --input-tokens and, with "
            "cached, cache-write and audio tokens, cannot pass it"
        )
    if image_output_tokens is not None and (
        output_tokens is None or image_output_tokens < 0
        or (audio_output_tokens or 0) + image_output_tokens
        > output_tokens
    ):
        raise ValueError(
            "--image-output-tokens needs --output-tokens and, "
            "with audio output, cannot pass it"
        )
    if reasoning_tokens is not None and (
        output_tokens is None or reasoning_tokens < 0
    ):
        raise ValueError(
            "--reasoning-tokens needs --output-tokens and must not "
            "be negative"
        )
    routed = []
    failed = []
    for task in tasks:
        try:
            record = route(task, tokens, config, log_path, dry_run=dry_run,
                           input_tokens=input_tokens,
                           output_tokens=output_tokens,
                           cached_input_tokens=cached_input_tokens,
                           batch_api=batch_api,
                           cache_write_input_tokens=(
                               cache_write_input_tokens),
                           reasoning_tokens=reasoning_tokens,
                           service_tier=service_tier,
                           web_searches=web_searches,
                           data_residency=data_residency,
                           cache_write_ttl=cache_write_ttl,
                           audio_input_tokens=audio_input_tokens,
                           audio_output_tokens=audio_output_tokens,
                           file_searches=file_searches,
                           code_execution_minutes=(
                               code_execution_minutes),
                           vector_store_gb=vector_store_gb,
                           vector_store_days=vector_store_days,
                           image_input_tokens=image_input_tokens,
                           image_output_tokens=image_output_tokens,
                           cache_storage_tokens=cache_storage_tokens,
                           cache_storage_hours=cache_storage_hours,
                           search_context_size=search_context_size,
                           rerank_searches=rerank_searches,
                           embedding_tokens=embedding_tokens,
                         transcription_minutes=transcription_minutes,
                         tts_characters=tts_characters,
                         video_seconds=video_seconds,
                         generated_images=generated_images,
                         ocr_pages=ocr_pages,
                         translation_characters=(
                             translation_characters),
                         music_minutes=music_minutes,
                         dubbing_minutes=dubbing_minutes,
                         sound_effect_minutes=(
                             sound_effect_minutes),
                         avatar_minutes=avatar_minutes,
                         browser_minutes=browser_minutes,
                         voice_call_minutes=voice_call_minutes,
                         sms_segments=sms_segments,
                         email_sends=email_sends,
                         whatsapp_messages=(
                             whatsapp_messages),
                         otp_verifications=(
                             otp_verifications),
                         geocoding_requests=(
                             geocoding_requests),
                         identity_checks=(
                             identity_checks),
                         signature_envelopes=(
                             signature_envelopes),
                         shipping_labels=(
                             shipping_labels),
                         tax_transactions=(
                             tax_transactions),
                         address_validations=(
                             address_validations),
                         email_verifications=(
                             email_verifications),
                         directions_requests=(
                             directions_requests),
                         places_searches=(
                             places_searches),
                         phone_lookups=(
                             phone_lookups),
                         proxy_gb=proxy_gb,
                         meeting_bot_minutes=meeting_bot_minutes,
                         screenshot_captures=screenshot_captures,
                         pdf_documents=pdf_documents,
                          weather_calls=weather_calls,
                          fx_calls=fx_calls,
                          ip_lookups=ip_lookups,
                          news_calls=news_calls,
                          captcha_solves=captcha_solves,
                          market_data_calls=market_data_calls,
                          egress_gb=egress_gb,
                          function_gb_seconds=function_gb_seconds,
                          storage_gb_months=storage_gb_months,
                          api_gateway_requests=api_gateway_requests,
                          queue_requests=queue_requests,
                          log_gb=log_gb,
                          db_write_units=db_write_units,
                          db_read_units=db_read_units,
                          dns_queries=dns_queries,
                          event_bus_events=event_bus_events,
                          push_notifications=push_notifications,
                          waf_requests=waf_requests,
                          workflow_transitions=workflow_transitions,
                          storage_write_requests=storage_write_requests,
                          storage_read_requests=storage_read_requests,
                          function_requests=function_requests,
                          cdn_requests=cdn_requests,
                          load_balancer_hours=load_balancer_hours,
                          nat_gateway_hours=nat_gateway_hours,
                          public_ipv4_hours=public_ipv4_hours,
                          vpn_connection_hours=vpn_connection_hours,
                          vpc_endpoint_hours=vpc_endpoint_hours,
                          transit_gateway_attachment_hours=(
                              transit_gateway_attachment_hours),
                          eks_cluster_hours=eks_cluster_hours,
                          secret_months=secret_months,
                          kms_key_months=kms_key_months,
                          hosted_zone_months=hosted_zone_months,
                          volume_gb_months=volume_gb_months,
                          snapshot_gb_months=snapshot_gb_months,
                          file_storage_gb_months=file_storage_gb_months,
                          registry_storage_gb_months=registry_storage_gb_months)
        except ValueError as exc:
            failed.append((task, str(exc)))
            continue
        routed.append(record)
    return {"routed": routed, "failed": failed}


def read_log(log_path):
    records = []
    if not os.path.exists(log_path):
        return records
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def iso_week(timestamp):
    """Return the ISO week label 'YYYY-Www' for an ISO-8601 timestamp.

    Records without a parseable timestamp land in the 'unknown' week so
    they are still counted instead of silently dropped.
    """
    try:
        dt = datetime.fromisoformat(timestamp)
    except (TypeError, ValueError):
        return "unknown"
    iso = dt.isocalendar()
    return f"{iso[0]}-W{iso[1]:02d}"


def summarise(records):
    total = len(records)
    by_model = {}
    by_model_spend = {}
    by_model_tokens = {}
    by_week = {}
    spent = 0.0
    saved = 0.0
    for r in records:
        by_model[r["model"]] = by_model.get(r["model"], 0) + 1
        by_model_spend[r["model"]] = round(
            by_model_spend.get(r["model"], 0.0)
            + r.get("estimated_cost_usd", 0.0),
            4,
        )
        by_model_tokens[r["model"]] = (
            by_model_tokens.get(r["model"], 0) + r.get("tokens", 0)
        )
        spent += r.get("estimated_cost_usd", 0.0)
        saved += r.get("saved_vs_strong_usd", 0.0)
        week = by_week.setdefault(
            iso_week(r.get("timestamp", "")),
            {
                "tasks": 0,
                "by_model": {},
                "estimated_spent_usd": 0.0,
                "estimated_saved_vs_all_strong_usd": 0.0,
            },
        )
        week["tasks"] += 1
        week["by_model"][r["model"]] = week["by_model"].get(r["model"], 0) + 1
        week["estimated_spent_usd"] += r.get("estimated_cost_usd", 0.0)
        week["estimated_saved_vs_all_strong_usd"] += r.get(
            "saved_vs_strong_usd", 0.0
        )
    for week in by_week.values():
        week["estimated_spent_usd"] = round(week["estimated_spent_usd"], 4)
        week["estimated_saved_vs_all_strong_usd"] = round(
            week["estimated_saved_vs_all_strong_usd"], 4
        )
    return {
        "tasks": total,
        "by_model": by_model,
        "by_model_spend": by_model_spend,
        "by_model_tokens": by_model_tokens,
        "by_week": by_week,
        "estimated_spent_usd": round(spent, 4),
        "estimated_saved_vs_all_strong_usd": round(saved, 4),
        "audio_input_tokens": sum(
            r.get("audio_input_tokens", 0) for r in records
        ),
        "audio_output_tokens": sum(
            r.get("audio_output_tokens", 0) for r in records
        ),
        "image_input_tokens": sum(
            r.get("image_input_tokens", 0) for r in records
        ),
        "image_output_tokens": sum(
            r.get("image_output_tokens", 0) for r in records
        ),
        "reasoning_tokens": sum(
            r.get("reasoning_tokens", 0) for r in records
        ),
        "long_context_tasks": sum(
            1 for r in records if r.get("long_context")
        ),
        "output_escalated_tasks": sum(
            1 for r in records if r.get("output_escalated_from")
        ),
        "batch_api_tasks": sum(
            1 for r in records if r.get("batch_api")
        ),
        "by_cache_write_ttl": {
            ttl: sum(
                1 for r in records if r.get("cache_write_ttl") == ttl
            )
            for ttl in CACHE_WRITE_TTLS
            if any(r.get("cache_write_ttl") == ttl for r in records)
        },
        "data_residency_tasks": sum(
            1 for r in records if r.get("data_residency")
        ),
        "web_searches": sum(
            r.get("web_searches", 0) for r in records
        ),
        "web_search_cost_usd": round(sum(
            r.get("web_search_cost_usd", 0.0) for r in records
        ), 4),
        "file_searches": sum(
            r.get("file_searches", 0) for r in records
        ),
        "file_search_cost_usd": round(sum(
            r.get("file_search_cost_usd", 0.0) for r in records
        ), 4),
        "code_execution_minutes": round(sum(
            r.get("code_execution_minutes", 0) for r in records
        ), 4),
        "code_execution_billed_minutes": round(sum(
            r.get("code_execution_billed_minutes", 0)
            for r in records
        ), 4),
        "code_execution_cost_usd": round(sum(
            r.get("code_execution_cost_usd", 0.0) for r in records
        ), 4),
        "vector_store_billed_gb_days": round(sum(
            r.get("vector_store_billed_gb", 0)
            * r.get("vector_store_days", 0)
            for r in records
        ), 4),
        "vector_storage_cost_usd": round(sum(
            r.get("vector_storage_cost_usd", 0.0) for r in records
        ), 4),
        "cache_storage_token_hours": round(sum(
            r.get("cache_storage_tokens", 0)
            * r.get("cache_storage_hours", 0)
            for r in records
        ), 4),
        "cache_storage_cost_usd": round(sum(
            r.get("cache_storage_cost_usd", 0.0) for r in records
        ), 4),
        "by_search_context_size": {
            size: sum(
                1 for r in records
                if r.get("search_context_size") == size
            )
            for size in SEARCH_CONTEXT_SIZES
            if any(r.get("search_context_size") == size
                   for r in records)
        },
        "request_fee_cost_usd": round(sum(
            r.get("request_fee_cost_usd", 0.0) for r in records
        ), 4),
        "rerank_searches": sum(
            r.get("rerank_searches", 0) for r in records
        ),
        "rerank_cost_usd": round(sum(
            r.get("rerank_cost_usd", 0.0) for r in records
        ), 4),
        "embedding_tokens": sum(
            r.get("embedding_tokens", 0) for r in records
        ),
        "embedding_cost_usd": round(sum(
            r.get("embedding_cost_usd", 0.0) for r in records
        ), 4),
        "transcription_minutes": round(sum(
            r.get("transcription_minutes", 0) for r in records
        ), 4),
        "transcription_cost_usd": round(sum(
            r.get("transcription_cost_usd", 0.0) for r in records
        ), 4),
        "tts_characters": sum(
            r.get("tts_characters", 0) for r in records
        ),
        "tts_cost_usd": round(sum(
            r.get("tts_cost_usd", 0.0) for r in records
        ), 4),
        "video_seconds": round(sum(
            r.get("video_seconds", 0) for r in records
        ), 4),
        "video_cost_usd": round(sum(
            r.get("video_cost_usd", 0.0) for r in records
        ), 4),
        "generated_images": sum(
            r.get("generated_images", 0) for r in records
        ),
        "image_generation_cost_usd": round(sum(
            r.get("image_generation_cost_usd", 0.0) for r in records
        ), 4),
        "ocr_pages": sum(
            r.get("ocr_pages", 0) for r in records
        ),
        "ocr_cost_usd": round(sum(
            r.get("ocr_cost_usd", 0.0) for r in records
        ), 4),
        "translation_characters": sum(
            r.get("translation_characters", 0) for r in records
        ),
        "translation_cost_usd": round(sum(
            r.get("translation_cost_usd", 0.0) for r in records
        ), 4),
        "music_minutes": round(sum(
            r.get("music_minutes", 0) for r in records
        ), 6),
        "music_cost_usd": round(sum(
            r.get("music_cost_usd", 0.0) for r in records
        ), 4),
        "dubbing_minutes": round(sum(
            r.get("dubbing_minutes", 0) for r in records
        ), 6),
        "dubbing_cost_usd": round(sum(
            r.get("dubbing_cost_usd", 0.0) for r in records
        ), 4),
        "sound_effect_minutes": round(sum(
            r.get("sound_effect_minutes", 0) for r in records
        ), 6),
        "sound_effect_cost_usd": round(sum(
            r.get("sound_effect_cost_usd", 0.0) for r in records
        ), 4),
        "avatar_minutes": round(sum(
            r.get("avatar_minutes", 0) for r in records
        ), 6),
        "avatar_cost_usd": round(sum(
            r.get("avatar_cost_usd", 0.0) for r in records
        ), 4),
        "browser_minutes": round(sum(
            r.get("browser_minutes", 0) for r in records
        ), 6),
        "browser_billed_minutes": round(sum(
            r.get("browser_billed_minutes", 0)
            for r in records
        ), 6),
        "browser_cost_usd": round(sum(
            r.get("browser_cost_usd", 0.0) for r in records
        ), 4),
        "voice_call_minutes": round(sum(
            r.get("voice_call_minutes", 0) for r in records
        ), 6),
        "voice_call_billed_minutes": round(sum(
            r.get("voice_call_billed_minutes", 0)
            for r in records
        ), 6),
        "voice_call_cost_usd": round(sum(
            r.get("voice_call_cost_usd", 0.0) for r in records
        ), 4),
        "sms_segments": sum(
            r.get("sms_segments", 0) for r in records
        ),
        "sms_cost_usd": round(sum(
            r.get("sms_cost_usd", 0.0) for r in records
        ), 4),
        "email_sends": sum(
            r.get("email_sends", 0) for r in records
        ),
        "email_cost_usd": round(sum(
            r.get("email_cost_usd", 0.0) for r in records
        ), 4),
        "whatsapp_messages": sum(
            r.get("whatsapp_messages", 0) for r in records
        ),
        "whatsapp_cost_usd": round(sum(
            r.get("whatsapp_cost_usd", 0.0) for r in records
        ), 4),
        "otp_verifications": sum(
            r.get("otp_verifications", 0) for r in records
        ),
        "otp_cost_usd": round(sum(
            r.get("otp_cost_usd", 0.0) for r in records
        ), 4),
        "geocoding_requests": sum(
            r.get("geocoding_requests", 0) for r in records
        ),
        "geocoding_cost_usd": round(sum(
            r.get("geocoding_cost_usd", 0.0) for r in records
        ), 4),
        "identity_checks": sum(
            r.get("identity_checks", 0) for r in records
        ),
        "identity_cost_usd": round(sum(
            r.get("identity_cost_usd", 0.0) for r in records
        ), 4),
        "signature_envelopes": sum(
            r.get("signature_envelopes", 0) for r in records
        ),
        "signature_cost_usd": round(sum(
            r.get("signature_cost_usd", 0.0) for r in records
        ), 4),
        "shipping_labels": sum(
            r.get("shipping_labels", 0) for r in records
        ),
        "shipping_label_cost_usd": round(sum(
            r.get("shipping_label_cost_usd", 0.0) for r in records
        ), 4),
        "tax_transactions": sum(
            r.get("tax_transactions", 0) for r in records
        ),
        "tax_cost_usd": round(sum(
            r.get("tax_cost_usd", 0.0) for r in records
        ), 4),
        "address_validations": sum(
            r.get("address_validations", 0) for r in records
        ),
        "address_validation_cost_usd": round(sum(
            r.get("address_validation_cost_usd", 0.0)
            for r in records
        ), 4),
        "email_verifications": sum(
            r.get("email_verifications", 0) for r in records
        ),
        "email_verification_cost_usd": round(sum(
            r.get("email_verification_cost_usd", 0.0)
            for r in records
        ), 4),
        "directions_requests": sum(
            r.get("directions_requests", 0) for r in records
        ),
        "directions_cost_usd": round(sum(
            r.get("directions_cost_usd", 0.0)
            for r in records
        ), 4),
        "places_searches": sum(
            r.get("places_searches", 0) for r in records
        ),
        "places_search_cost_usd": round(sum(
            r.get("places_search_cost_usd", 0.0)
            for r in records
        ), 4),
        "phone_lookups": sum(
            r.get("phone_lookups", 0) for r in records
        ),
        "phone_lookup_cost_usd": round(sum(
            r.get("phone_lookup_cost_usd", 0.0)
            for r in records
        ), 4),
        "proxy_gb": round(sum(
            r.get("proxy_gb", 0) for r in records
        ), 6),
        "proxy_cost_usd": round(sum(
            r.get("proxy_cost_usd", 0.0)
            for r in records
        ), 4),
        "meeting_bot_minutes": round(sum(
            r.get("meeting_bot_minutes", 0) for r in records
        ), 6),
        "meeting_bot_cost_usd": round(sum(
            r.get("meeting_bot_cost_usd", 0.0)
            for r in records
        ), 4),
        "screenshot_captures": sum(
            r.get("screenshot_captures", 0) for r in records
        ),
        "screenshot_cost_usd": round(sum(
            r.get("screenshot_cost_usd", 0.0)
            for r in records
        ), 4),
        "pdf_documents": sum(
            r.get("pdf_documents", 0) for r in records
        ),
        "pdf_cost_usd": round(sum(
            r.get("pdf_cost_usd", 0.0)
            for r in records
        ), 4),
        "weather_calls": sum(
            r.get("weather_calls", 0) for r in records
        ),
        "weather_cost_usd": round(sum(
            r.get("weather_cost_usd", 0.0)
            for r in records
        ), 4),
        "fx_calls": sum(
            r.get("fx_calls", 0) for r in records
        ),
        "fx_cost_usd": round(sum(
            r.get("fx_cost_usd", 0.0)
            for r in records
        ), 4),
        "ip_lookups": sum(
            r.get("ip_lookups", 0) for r in records
        ),
        "ip_lookup_cost_usd": round(sum(
            r.get("ip_lookup_cost_usd", 0.0)
            for r in records
        ), 4),
        "news_calls": sum(
            r.get("news_calls", 0) for r in records
        ),
        "news_cost_usd": round(sum(
            r.get("news_cost_usd", 0.0)
            for r in records
        ), 4),
        "captcha_solves": sum(
            r.get("captcha_solves", 0) for r in records
        ),
        "captcha_cost_usd": round(sum(
            r.get("captcha_cost_usd", 0.0)
            for r in records
        ), 4),
        "market_data_calls": sum(
            r.get("market_data_calls", 0) for r in records
        ),
        "market_data_cost_usd": round(sum(
            r.get("market_data_cost_usd", 0.0)
            for r in records
        ), 4),
        "egress_gb": round(sum(
            r.get("egress_gb", 0) for r in records
        ), 6),
        "egress_cost_usd": round(sum(
            r.get("egress_cost_usd", 0.0)
            for r in records
        ), 4),
        "function_gb_seconds": round(sum(
            r.get("function_gb_seconds", 0)
            for r in records
        ), 6),
        "function_cost_usd": round(sum(
            r.get("function_cost_usd", 0.0)
            for r in records
        ), 4),
        "storage_gb_months": round(sum(
            r.get("storage_gb_months", 0)
            for r in records
        ), 6),
        "storage_cost_usd": round(sum(
            r.get("storage_cost_usd", 0.0)
            for r in records
        ), 4),
        "api_gateway_requests": sum(
            r.get("api_gateway_requests", 0)
            for r in records
        ),
        "api_gateway_cost_usd": round(sum(
            r.get("api_gateway_cost_usd", 0.0)
            for r in records
        ), 4),
        "queue_requests": sum(
            r.get("queue_requests", 0)
            for r in records
        ),
        "queue_cost_usd": round(sum(
            r.get("queue_cost_usd", 0.0)
            for r in records
        ), 4),
        "log_gb": round(sum(
            r.get("log_gb", 0) for r in records
        ), 6),
        "log_cost_usd": round(sum(
            r.get("log_cost_usd", 0.0)
            for r in records
        ), 4),
        "db_write_units": sum(
            r.get("db_write_units", 0)
            for r in records
        ),
        "db_write_cost_usd": round(sum(
            r.get("db_write_cost_usd", 0.0)
            for r in records
        ), 4),
        "db_read_units": round(sum(
            r.get("db_read_units", 0)
            for r in records
        ), 6),
        "db_read_cost_usd": round(sum(
            r.get("db_read_cost_usd", 0.0)
            for r in records
        ), 4),
        "dns_queries": sum(
            r.get("dns_queries", 0)
            for r in records
        ),
        "dns_cost_usd": round(sum(
            r.get("dns_cost_usd", 0.0)
            for r in records
        ), 4),
        "event_bus_events": sum(
            r.get("event_bus_events", 0)
            for r in records
        ),
        "event_bus_cost_usd": round(sum(
            r.get("event_bus_cost_usd", 0.0)
            for r in records
        ), 4),
        "push_notifications": sum(
            r.get("push_notifications", 0)
            for r in records
        ),
        "push_notification_cost_usd": round(sum(
            r.get("push_notification_cost_usd", 0.0)
            for r in records
        ), 4),
        "waf_requests": sum(
            r.get("waf_requests", 0)
            for r in records
        ),
        "waf_cost_usd": round(sum(
            r.get("waf_cost_usd", 0.0)
            for r in records
        ), 4),
        "workflow_transitions": sum(
            r.get("workflow_transitions", 0)
            for r in records
        ),
        "workflow_cost_usd": round(sum(
            r.get("workflow_cost_usd", 0.0)
            for r in records
        ), 4),
        "storage_write_requests": sum(
            r.get("storage_write_requests", 0)
            for r in records
        ),
        "storage_write_cost_usd": round(sum(
            r.get("storage_write_cost_usd", 0.0)
            for r in records
        ), 4),
        "storage_read_requests": sum(
            r.get("storage_read_requests", 0)
            for r in records
        ),
        "storage_read_cost_usd": round(sum(
            r.get("storage_read_cost_usd", 0.0)
            for r in records
        ), 4),
        "function_requests": sum(
            r.get("function_requests", 0)
            for r in records
        ),
        "function_request_cost_usd": round(sum(
            r.get("function_request_cost_usd", 0.0)
            for r in records
        ), 4),
        "cdn_requests": sum(
            r.get("cdn_requests", 0)
            for r in records
        ),
        "cdn_request_cost_usd": round(sum(
            r.get("cdn_request_cost_usd", 0.0)
            for r in records
        ), 4),
        "load_balancer_hours": sum(
            r.get("load_balancer_hours", 0)
            for r in records
        ),
        "load_balancer_cost_usd": round(sum(
            r.get("load_balancer_cost_usd", 0.0)
            for r in records
        ), 4),
        "nat_gateway_hours": sum(
            r.get("nat_gateway_hours", 0)
            for r in records
        ),
        "nat_gateway_cost_usd": round(sum(
            r.get("nat_gateway_cost_usd", 0.0)
            for r in records
        ), 4),
        "public_ipv4_hours": sum(
            r.get("public_ipv4_hours", 0)
            for r in records
        ),
        "public_ipv4_cost_usd": round(sum(
            r.get("public_ipv4_cost_usd", 0.0)
            for r in records
        ), 4),
        "vpn_connection_hours": sum(
            r.get("vpn_connection_hours", 0)
            for r in records
        ),
        "vpn_connection_cost_usd": round(sum(
            r.get("vpn_connection_cost_usd", 0.0)
            for r in records
        ), 4),
        "vpc_endpoint_hours": sum(
            r.get("vpc_endpoint_hours", 0)
            for r in records
        ),
        "vpc_endpoint_cost_usd": round(sum(
            r.get("vpc_endpoint_cost_usd", 0.0)
            for r in records
        ), 4),
        "transit_gateway_attachment_hours": sum(
            r.get(
                "transit_gateway_attachment_hours", 0)
            for r in records
        ),
        "transit_gateway_attachment_cost_usd": round(
            sum(
                r.get(
                    "transit_gateway_attachment_cost_usd",
                    0.0)
                for r in records
            ), 4),
        "eks_cluster_hours": sum(
            r.get("eks_cluster_hours", 0)
            for r in records
        ),
        "eks_cluster_cost_usd": round(sum(
            r.get("eks_cluster_cost_usd", 0.0)
            for r in records
        ), 4),
        "secret_months": round(sum(
            r.get("secret_months", 0)
            for r in records
        ), 6),
        "secret_cost_usd": round(sum(
            r.get("secret_cost_usd", 0.0)
            for r in records
        ), 4),
        "kms_key_months": round(sum(
            r.get("kms_key_months", 0)
            for r in records
        ), 6),
        "kms_key_cost_usd": round(sum(
            r.get("kms_key_cost_usd", 0.0)
            for r in records
        ), 4),
        "hosted_zone_months": sum(
            r.get("hosted_zone_months", 0)
            for r in records
        ),
        "hosted_zone_cost_usd": round(sum(
            r.get("hosted_zone_cost_usd", 0.0)
            for r in records
        ), 4),
        "volume_gb_months": round(sum(
            r.get("volume_gb_months", 0)
            for r in records
        ), 6),
        "volume_cost_usd": round(sum(
            r.get("volume_cost_usd", 0.0)
            for r in records
        ), 4),
        "snapshot_gb_months": round(sum(
            r.get("snapshot_gb_months", 0)
            for r in records
        ), 6),
        "snapshot_cost_usd": round(sum(
            r.get("snapshot_cost_usd", 0.0)
            for r in records
        ), 4),
        "file_storage_gb_months": round(sum(
            r.get("file_storage_gb_months", 0)
            for r in records
        ), 6),
        "file_storage_cost_usd": round(sum(
            r.get("file_storage_cost_usd", 0.0)
            for r in records
        ), 4),
        "registry_storage_gb_months": round(sum(
            r.get("registry_storage_gb_months", 0)
            for r in records
        ), 6),
        "registry_storage_cost_usd": round(sum(
            r.get("registry_storage_cost_usd", 0.0)
            for r in records
        ), 4),
        "by_service_tier": {
            tier: sum(
                1 for r in records if r.get("service_tier") == tier
            )
            for tier in SERVICE_TIERS
            if any(r.get("service_tier") == tier for r in records)
        },
    }


def cmd_route(args):
    config = load_config(args.config)
    try:
        record = route(args.task, args.tokens, config, args.log,
                       override=args.override, dry_run=args.dry_run,
                       input_tokens=args.input_tokens,
                       output_tokens=args.output_tokens,
                       cached_input_tokens=args.cached_input_tokens,
                       batch_api=args.batch_api,
                       cache_write_input_tokens=(
                           args.cache_write_input_tokens),
                       reasoning_tokens=args.reasoning_tokens,
                       service_tier=args.service_tier,
                       web_searches=args.web_searches,
                       data_residency=args.data_residency,
                       cache_write_ttl=args.cache_write_ttl,
                       audio_input_tokens=args.audio_input_tokens,
                       audio_output_tokens=args.audio_output_tokens,
                       file_searches=args.file_searches,
                       code_execution_minutes=(
                           args.code_execution_minutes),
                       vector_store_gb=args.vector_store_gb,
                       vector_store_days=args.vector_store_days,
                       image_input_tokens=args.image_input_tokens,
                       image_output_tokens=args.image_output_tokens,
                       cache_storage_tokens=args.cache_storage_tokens,
                       cache_storage_hours=args.cache_storage_hours,
                       search_context_size=args.search_context_size,
                       rerank_searches=args.rerank_searches,
                       embedding_tokens=args.embedding_tokens,
                       transcription_minutes=args.transcription_minutes,
                       tts_characters=args.tts_characters,
                       video_seconds=args.video_seconds,
                       generated_images=args.generated_images,
                       ocr_pages=args.ocr_pages,
                       translation_characters=(
                           args.translation_characters),
                       music_minutes=args.music_minutes,
                       dubbing_minutes=args.dubbing_minutes,
                       sound_effect_minutes=(
                           args.sound_effect_minutes),
                       avatar_minutes=args.avatar_minutes,
                       browser_minutes=args.browser_minutes,
                       voice_call_minutes=args.voice_call_minutes,
                       sms_segments=args.sms_segments,
                       email_sends=args.email_sends,
                       whatsapp_messages=(
                           args.whatsapp_messages),
                       otp_verifications=(
                           args.otp_verifications),
                       geocoding_requests=(
                           args.geocoding_requests),
                       identity_checks=(
                           args.identity_checks),
                       signature_envelopes=(
                           args.signature_envelopes),
                       shipping_labels=(
                           args.shipping_labels),
                       tax_transactions=(
                           args.tax_transactions),
                       address_validations=(
                           args.address_validations),
                       email_verifications=(
                           args.email_verifications),
                       directions_requests=(
                           args.directions_requests),
                       places_searches=(
                           args.places_searches),
                       phone_lookups=(
                           args.phone_lookups),
                       proxy_gb=args.proxy_gb,
                       meeting_bot_minutes=args.meeting_bot_minutes,
                       screenshot_captures=(
                           args.screenshot_captures),
                       pdf_documents=(
                           args.pdf_documents),
                       weather_calls=(
                           args.weather_calls),
                       fx_calls=(
                           args.fx_calls),
                       ip_lookups=(
                           args.ip_lookups),
                       news_calls=(
                           args.news_calls),
                       captcha_solves=(
                           args.captcha_solves),
                       market_data_calls=(
                           args.market_data_calls),
                       egress_gb=(
                           args.egress_gb),
                       function_gb_seconds=(
                           args.function_gb_seconds),
                       storage_gb_months=(
                           args.storage_gb_months),
                       api_gateway_requests=(
                           args.api_gateway_requests),
                       queue_requests=(
                           args.queue_requests),
                       log_gb=(
                           args.log_gb),
                       db_write_units=(
                           args.db_write_units),
                       db_read_units=(
                           args.db_read_units),
                       dns_queries=(
                           args.dns_queries),
                       event_bus_events=(
                           args.event_bus_events),
                       push_notifications=(
                           args.push_notifications),
                       waf_requests=(
                           args.waf_requests),
                       workflow_transitions=(
                           args.workflow_transitions),
                       storage_write_requests=(
                           args.storage_write_requests),
                       storage_read_requests=(
                           args.storage_read_requests),
                       function_requests=(
                           args.function_requests),
                       cdn_requests=(
                           args.cdn_requests),
                       load_balancer_hours=(
                           args.load_balancer_hours),
                       nat_gateway_hours=(
                           args.nat_gateway_hours),
                       public_ipv4_hours=(
                           args.public_ipv4_hours),
                       vpn_connection_hours=(
                           args.vpn_connection_hours),
                       vpc_endpoint_hours=(
                           args.vpc_endpoint_hours),
                       transit_gateway_attachment_hours=(
                           args.transit_gateway_attachment_hours),
                       eks_cluster_hours=(
                           args.eks_cluster_hours),
                       secret_months=(
                           args.secret_months),
                       kms_key_months=(
                           args.kms_key_months),
                       hosted_zone_months=(
                           args.hosted_zone_months),
                       volume_gb_months=(
                           args.volume_gb_months),
                       snapshot_gb_months=(
                           args.snapshot_gb_months),
                       file_storage_gb_months=(
                           args.file_storage_gb_months),
                       registry_storage_gb_months=(
                           args.registry_storage_gb_months))
    except ValueError as exc:
        # Bad override, a blown monthly budget or a token count over
        # the per-request cap, or --tokens mixed with a token split:
        # a clean error on stderr and a non-zero exit, not a traceback.
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        # Machine-readable decision for scripts and other agents:
        # the log record itself, plus whether it was written.
        print(json.dumps({**record, "logged": not args.dry_run}))
        return 0
    print(f"task: {record['task']}")
    print(f"difficulty: {record['difficulty']} ({'; '.join(record['reasons'])})")
    print(f"model: {record['model']}")
    if record.get("fallback"):
        print(f"fallback: {' -> '.join(record['fallback'])}")
    if record.get("override"):
        print(f"overridden: routing decision forced to {record['model']}")
    if record.get("context_escalated_from"):
        print(
            "context: escalated from "
            f"{record['context_escalated_from']} tier, task does not "
            "fit its context window"
        )
    if record.get("output_escalated_from"):
        print(
            "max output: escalated from "
            f"{record['output_escalated_from']} tier, answer does "
            "not fit its output cap"
        )
    if record.get("budget_warning"):
        print(f"warning: {record['budget_warning']}")
    if "input_tokens" in record:
        notes = []
        if "cached_input_tokens" in record:
            notes.append(f"{record['cached_input_tokens']} cached")
        if "audio_input_tokens" in record:
            notes.append(f"{record['audio_input_tokens']} audio")
        if "image_input_tokens" in record:
            notes.append(f"{record['image_input_tokens']} image")
        if "cache_write_input_tokens" in record:
            ttl_note = (
                f" ({record['cache_write_ttl']})"
                if record.get("cache_write_ttl") else ""
            )
            notes.append(
                f"{record['cache_write_input_tokens']} cache write"
                f"{ttl_note}")
        cached_note = f" ({', '.join(notes)})" if notes else ""
        reasoning_note = (
            f" + {record['reasoning_tokens']} reasoning"
            if "reasoning_tokens" in record else ""
        )
        out_notes = []
        if "audio_output_tokens" in record:
            out_notes.append(
                f"{record['audio_output_tokens']} audio")
        if "image_output_tokens" in record:
            out_notes.append(
                f"{record['image_output_tokens']} image")
        audio_out_note = (
            f" ({', '.join(out_notes)})" if out_notes else ""
        )
        print(
            f"tokens: {record['input_tokens']} in{cached_note} / "
            f"{record['output_tokens']} out{audio_out_note}"
            f"{reasoning_note}"
        )
    if record.get("batch_api"):
        print(
            "batch API: async lane, "
            f"{record['batch_discount_percent']:g}% discount applied"
        )
    if record.get("service_tier"):
        print(
            f"service tier: {record['service_tier']} "
            f"({record['service_tier_multiplier']:g}x standard rate)"
        )
    if record.get("long_context"):
        print(
            "long context: input past "
            f"{record['long_context_threshold_tokens']} tokens, "
            "whole request re-rated at "
            f"{record['long_context_input_multiplier']:g}x input / "
            f"{record['long_context_output_multiplier']:g}x output"
        )
    if record.get("data_residency"):
        print(
            "data residency: inference pinned to one geography, "
            f"{record['data_residency_multiplier']:g}x token rate"
        )
    if record.get("web_searches"):
        print(
            f"web searches: {record['web_searches']} "
            f"(${record['web_search_cost_usd']:.4f} in search fees)"
        )
    if record.get("file_searches"):
        print(
            f"file searches: {record['file_searches']} "
            f"(${record['file_search_cost_usd']:.4f} in search fees)"
        )
    if record.get("code_execution_minutes"):
        print(
            "code execution: "
            f"{record['code_execution_minutes']:g} minutes "
            f"({record['code_execution_billed_minutes']:g} billed, "
            f"${record['code_execution_cost_usd']:.4f} in "
            "container fees)"
        )
    if record.get("vector_store_gb"):
        print(
            "vector storage: "
            f"{record['vector_store_gb']:g} GB for "
            f"{record['vector_store_days']:g} days "
            f"({record['vector_store_billed_gb']:g} billed GB, "
            f"${record['vector_storage_cost_usd']:.4f} in "
            "storage fees)"
        )
    if record.get("cache_storage_tokens"):
        print(
            "cache storage: "
            f"{record['cache_storage_tokens']} tokens for "
            f"{record['cache_storage_hours']:g} hours "
            f"(${record['cache_storage_cost_usd']:.4f} in "
            "cache rent)"
        )
    if record.get("search_context_size"):
        print(
            "search context: "
            f"{record['search_context_size']} "
            f"(${record['request_fee_cost_usd']:.4f} "
            "per-request fee)"
        )
    if record.get("rerank_searches"):
        print(
            f"rerank searches: {record['rerank_searches']} "
            f"(${record['rerank_cost_usd']:.4f} in rerank fees)"
        )
    if record.get("embedding_tokens"):
        print(
            f"embedding tokens: {record['embedding_tokens']} "
            f"(${record['embedding_cost_usd']:.4f} in embedding fees)"
        )
    if record.get("transcription_minutes"):
        print(
            f"transcription minutes: "
            f"{record['transcription_minutes']:g} "
            f"(${record['transcription_cost_usd']:.4f} in "
            "transcription fees)"
        )
    if record.get("tts_characters"):
        print(
            f"tts characters: {record['tts_characters']} "
            f"(${record['tts_cost_usd']:.4f} in speech fees)"
        )
    if record.get("video_seconds"):
        print(
            f"video seconds: {record['video_seconds']:g} "
            f"(${record['video_cost_usd']:.4f} in video fees)"
        )
    if record.get("generated_images"):
        print(
            f"generated images: {record['generated_images']} "
            f"(${record['image_generation_cost_usd']:.4f} in "
            "image generation fees)"
        )
    if record.get("ocr_pages"):
        print(
            f"ocr pages: {record['ocr_pages']} "
            f"(${record['ocr_cost_usd']:.4f} in OCR fees)"
        )
    if record.get("translation_characters"):
        print(
            f"translation characters: "
            f"{record['translation_characters']} "
            f"(${record['translation_cost_usd']:.4f} in "
            "translation fees)"
        )
    if record.get("music_minutes"):
        print(
            f"music minutes: {record['music_minutes']} "
            f"(${record['music_cost_usd']:.4f} in "
            "music generation fees)"
        )
    if record.get("dubbing_minutes"):
        print(
            f"dubbing minutes: {record['dubbing_minutes']} "
            f"(${record['dubbing_cost_usd']:.4f} in "
            "dubbing fees)"
        )
    if record.get("sound_effect_minutes"):
        print(
            "sound effect minutes: "
            f"{record['sound_effect_minutes']} "
            f"(${record['sound_effect_cost_usd']:.4f} in "
            "sound effect fees)"
        )
    if record.get("avatar_minutes"):
        print(
            "avatar minutes: "
            f"{record['avatar_minutes']} "
            f"(${record['avatar_cost_usd']:.4f} in "
            "avatar video fees)"
        )
    if record.get("browser_minutes"):
        print(
            "browser minutes: "
            f"{record['browser_minutes']} "
            f"({record['browser_billed_minutes']} billed, "
            f"${record['browser_cost_usd']:.4f} in "
            "browser session fees)"
        )
    if record.get("voice_call_minutes"):
        print(
            "voice call minutes: "
            f"{record['voice_call_minutes']} "
            f"({record['voice_call_billed_minutes']} billed, "
            f"${record['voice_call_cost_usd']:.4f} in "
            "voice call fees)"
        )
    if record.get("sms_segments"):
        print(
            "sms segments: "
            f"{record['sms_segments']} "
            f"(${record['sms_cost_usd']:.4f} in "
            "SMS fees)"
        )
    if record.get("email_sends"):
        print(
            "email sends: "
            f"{record['email_sends']} "
            f"(${record['email_cost_usd']:.4f} in "
            "email fees)"
        )
    if record.get("whatsapp_messages"):
        print(
            "whatsapp messages: "
            f"{record['whatsapp_messages']} "
            f"(${record['whatsapp_cost_usd']:.4f} in "
            "WhatsApp fees)"
        )
    if record.get("otp_verifications"):
        print(
            "otp verifications: "
            f"{record['otp_verifications']} "
            f"(${record['otp_cost_usd']:.4f} in "
            "OTP fees)"
        )
    if record.get("geocoding_requests"):
        print(
            "geocoding requests: "
            f"{record['geocoding_requests']} "
            f"(${record['geocoding_cost_usd']:.4f} in "
            "geocoding fees)"
        )
    if record.get("identity_checks"):
        print(
            "identity checks: "
            f"{record['identity_checks']} "
            f"(${record['identity_cost_usd']:.4f} in "
            "identity fees)"
        )
    if record.get("signature_envelopes"):
        print(
            "signature envelopes: "
            f"{record['signature_envelopes']} "
            f"(${record['signature_cost_usd']:.4f} in "
            "signature fees)"
        )
    if record.get("shipping_labels"):
        print(
            "shipping labels: "
            f"{record['shipping_labels']} "
            f"(${record['shipping_label_cost_usd']:.4f} in "
            "shipping label fees)"
        )
    if record.get("tax_transactions"):
        print(
            "tax transactions: "
            f"{record['tax_transactions']} "
            f"(${record['tax_cost_usd']:.4f} in "
            "tax fees)"
        )
    if record.get("address_validations"):
        print(
            "address validations: "
            f"{record['address_validations']} "
            f"(${record['address_validation_cost_usd']:.4f} in "
            "address validation fees)"
        )
    if record.get("email_verifications"):
        print(
            "email verifications: "
            f"{record['email_verifications']} "
            f"(${record['email_verification_cost_usd']:.4f} in "
            "email verification fees)"
        )
    if record.get("directions_requests"):
        print(
            "directions requests: "
            f"{record['directions_requests']} "
            f"(${record['directions_cost_usd']:.4f} in "
            "directions fees)"
        )
    if record.get("places_searches"):
        print(
            "places searches: "
            f"{record['places_searches']} "
            f"(${record['places_search_cost_usd']:.4f} in "
            "places search fees)"
        )
    if record.get("phone_lookups"):
        print(
            "phone lookups: "
            f"{record['phone_lookups']} "
            f"(${record['phone_lookup_cost_usd']:.4f} in "
            "phone lookup fees)"
        )
    if record.get("proxy_gb"):
        print(
            "proxy traffic: "
            f"{record['proxy_gb']} GB "
            f"(${record['proxy_cost_usd']:.4f} in "
            "proxy fees)"
        )
    if record.get("meeting_bot_minutes"):
        print(
            "meeting bot: "
            f"{record['meeting_bot_minutes']} minutes "
            f"(${record['meeting_bot_cost_usd']:.4f} in "
            "meeting bot fees)"
        )
    if record.get("screenshot_captures"):
        print(
            "screenshot captures: "
            f"{record['screenshot_captures']} "
            f"(${record['screenshot_cost_usd']:.4f} in "
            "screenshot fees)"
        )
    if record.get("pdf_documents"):
        print(
            "pdf documents: "
            f"{record['pdf_documents']} "
            f"(${record['pdf_cost_usd']:.4f} in "
            "pdf fees)"
        )
    if record.get("weather_calls"):
        print(
            "weather calls: "
            f"{record['weather_calls']} "
            f"(${record['weather_cost_usd']:.4f} in "
            "weather fees)"
        )
    if record.get("fx_calls"):
        print(
            "fx calls: "
            f"{record['fx_calls']} "
            f"(${record['fx_cost_usd']:.4f} in "
            "fx fees)"
        )
    if record.get("ip_lookups"):
        print(
            "ip lookups: "
            f"{record['ip_lookups']} "
            f"(${record['ip_lookup_cost_usd']:.4f} in "
            "ip lookup fees)"
        )
    if record.get("news_calls"):
        print(
            "news calls: "
            f"{record['news_calls']} "
            f"(${record['news_cost_usd']:.4f} in "
            "news fees)"
        )
    if record.get("captcha_solves"):
        print(
            "captcha solves: "
            f"{record['captcha_solves']} "
            f"(${record['captcha_cost_usd']:.4f} in "
            "captcha fees)"
        )
    if record.get("market_data_calls"):
        print(
            "market data calls: "
            f"{record['market_data_calls']} "
            f"(${record['market_data_cost_usd']:.4f} in "
            "market data fees)"
        )
    if record.get("egress_gb"):
        print(
            "egress traffic: "
            f"{record['egress_gb']} GB "
            f"(${record['egress_cost_usd']:.4f} in "
            "egress fees)"
        )
    if record.get("function_gb_seconds"):
        print(
            "function time: "
            f"{record['function_gb_seconds']} "
            "GB-seconds "
            f"(${record['function_cost_usd']:.4f} "
            "in function fees)"
        )
    if record.get("storage_gb_months"):
        print(
            "object storage: "
            f"{record['storage_gb_months']} "
            "GB-months "
            f"(${record['storage_cost_usd']:.4f} "
            "in storage fees)"
        )
    if record.get("api_gateway_requests"):
        print(
            "api gateway: "
            f"{record['api_gateway_requests']} "
            "requests "
            f"(${record['api_gateway_cost_usd']:.4f} "
            "in gateway fees)"
        )
    if record.get("queue_requests"):
        print(
            "message queue: "
            f"{record['queue_requests']} "
            "requests "
            f"(${record['queue_cost_usd']:.4f} "
            "in queue fees)"
        )
    if record.get("log_gb"):
        print(
            "log ingestion: "
            f"{record['log_gb']} GB "
            f"(${record['log_cost_usd']:.4f} "
            "in log fees)"
        )
    if record.get("db_write_units"):
        print(
            "database writes: "
            f"{record['db_write_units']} "
            "units "
            f"(${record['db_write_cost_usd']:.4f} "
            "in database write fees)"
        )
    if record.get("db_read_units"):
        print(
            "database reads: "
            f"{record['db_read_units']} "
            "units "
            f"(${record['db_read_cost_usd']:.4f} "
            "in database read fees)"
        )
    if record.get("dns_queries"):
        print(
            "dns queries: "
            f"{record['dns_queries']} "
            "queries "
            f"(${record['dns_cost_usd']:.4f} "
            "in dns fees)"
        )
    if record.get("event_bus_events"):
        print(
            "event bus events: "
            f"{record['event_bus_events']} "
            "events "
            f"(${record['event_bus_cost_usd']:.4f} "
            "in event bus fees)"
        )
    if record.get("push_notifications"):
        print(
            "push notifications: "
            f"{record['push_notifications']} "
            "notifications "
            f"(${record['push_notification_cost_usd']:.4f} "
            "in push fees)"
        )
    if record.get("waf_requests"):
        print(
            "waf requests: "
            f"{record['waf_requests']} "
            "requests "
            f"(${record['waf_cost_usd']:.4f} "
            "in waf fees)"
        )
    if record.get("workflow_transitions"):
        print(
            "workflow transitions: "
            f"{record['workflow_transitions']} "
            "transitions "
            f"(${record['workflow_cost_usd']:.4f} "
            "in workflow fees)"
        )
    if record.get("storage_write_requests"):
        print(
            "storage write requests: "
            f"{record['storage_write_requests']} "
            "requests "
            f"(${record['storage_write_cost_usd']:.4f} "
            "in storage write fees)"
        )
    if record.get("storage_read_requests"):
        print(
            "storage read requests: "
            f"{record['storage_read_requests']} "
            "requests "
            f"(${record['storage_read_cost_usd']:.4f} "
            "in storage read fees)"
        )
    if record.get("function_requests"):
        print(
            "function requests: "
            f"{record['function_requests']} "
            "requests "
            f"(${record['function_request_cost_usd']:.4f} "
            "in function request fees)"
        )
    if record.get("cdn_requests"):
        print(
            "cdn requests: "
            f"{record['cdn_requests']} "
            "requests "
            f"(${record['cdn_request_cost_usd']:.4f} "
            "in cdn request fees)"
        )
    if record.get("load_balancer_hours"):
        print(
            "load balancer hours: "
            f"{record['load_balancer_hours']} "
            "hours "
            f"(${record['load_balancer_cost_usd']:.4f} "
            "in load balancer fees)"
        )
    if record.get("nat_gateway_hours"):
        print(
            "NAT gateway hours: "
            f"{record['nat_gateway_hours']} "
            "hours "
            f"(${record['nat_gateway_cost_usd']:.4f} "
            "in NAT gateway fees)"
        )
    if record.get("public_ipv4_hours"):
        print(
            "public IPv4 hours: "
            f"{record['public_ipv4_hours']} "
            "hours "
            f"(${record['public_ipv4_cost_usd']:.4f} "
            "in public IPv4 fees)"
        )
    if record.get("vpn_connection_hours"):
        print(
            "VPN connection hours: "
            f"{record['vpn_connection_hours']} "
            "hours "
            f"(${record['vpn_connection_cost_usd']:.4f} "
            "in VPN connection fees)"
        )
    if record.get("vpc_endpoint_hours"):
        print(
            "VPC endpoint hours: "
            f"{record['vpc_endpoint_hours']} "
            "hours "
            f"(${record['vpc_endpoint_cost_usd']:.4f} "
            "in VPC endpoint fees)"
        )
    if record.get("transit_gateway_attachment_hours"):
        print(
            "transit gateway attachment hours: "
            f"{record['transit_gateway_attachment_hours']} "
            "hours "
            "($"
            f"{record['transit_gateway_attachment_cost_usd']:.4f} "
            "in transit gateway attachment fees)"
        )
    if record.get("eks_cluster_hours"):
        print(
            "EKS cluster hours: "
            f"{record['eks_cluster_hours']} "
            "hours "
            f"(${record['eks_cluster_cost_usd']:.4f} "
            "in EKS cluster fees)"
        )
    if record.get("secret_months"):
        print(
            "Stored secrets: "
            f"{record['secret_months']} "
            "secret-months "
            f"(${record['secret_cost_usd']:.4f} "
            "in stored secret fees)"
        )
    if record.get("kms_key_months"):
        print(
            "KMS keys: "
            f"{record['kms_key_months']} "
            "key-months "
            f"(${record['kms_key_cost_usd']:.4f} "
            "in KMS key fees)"
        )
    if record.get("hosted_zone_months"):
        print(
            "DNS hosted zones: "
            f"{record['hosted_zone_months']} "
            "zone-months "
            f"(${record['hosted_zone_cost_usd']:.4f} "
            "in hosted zone fees)"
        )
    if record.get("volume_gb_months"):
        print(
            "Block volumes: "
            f"{record['volume_gb_months']} "
            "GB-months "
            f"(${record['volume_cost_usd']:.4f} "
            "in block volume fees)"
        )
    if record.get("snapshot_gb_months"):
        print(
            "Disk snapshots: "
            f"{record['snapshot_gb_months']} "
            "GB-months "
            f"(${record['snapshot_cost_usd']:.4f} "
            "in disk snapshot fees)"
        )
    if record.get("file_storage_gb_months"):
        print(
            "Shared file storage: "
            f"{record['file_storage_gb_months']} "
            "GB-months "
            f"(${record['file_storage_cost_usd']:.4f} "
            "in shared file storage fees)"
        )
    if record.get("registry_storage_gb_months"):
        print(
            "Container registry storage: "
            f"{record['registry_storage_gb_months']} "
            "GB-months "
            f"(${record['registry_storage_cost_usd']:.4f} "
            "in container registry storage fees)"
        )
    if (args.tokens or "input_tokens" in record
            or record.get("web_searches")
            or record.get("file_searches")
            or record.get("code_execution_minutes")
            or record.get("vector_store_gb")
            or record.get("cache_storage_tokens")
            or record.get("search_context_size")
            or record.get("rerank_searches")
            or record.get("embedding_tokens")
            or record.get("transcription_minutes")
            or record.get("tts_characters")
            or record.get("video_seconds")
            or record.get("generated_images")
            or record.get("ocr_pages")
            or record.get("translation_characters")
            or record.get("music_minutes")
            or record.get("dubbing_minutes")
            or record.get("sound_effect_minutes")
            or record.get("avatar_minutes")
            or record.get("browser_minutes")
            or record.get("voice_call_minutes")
            or record.get("sms_segments")
            or record.get("email_sends")
            or record.get("whatsapp_messages")
            or record.get("otp_verifications")
            or record.get("geocoding_requests")
            or record.get("identity_checks")
            or record.get("signature_envelopes")
            or record.get("shipping_labels")
            or record.get("tax_transactions")
            or record.get("address_validations")
            or record.get("email_verifications")
            or record.get("directions_requests")
            or record.get("places_searches")
            or record.get("phone_lookups")
            or record.get("proxy_gb")
            or record.get("meeting_bot_minutes")
            or record.get("screenshot_captures")
            or record.get("pdf_documents")
            or record.get("weather_calls")
            or record.get("fx_calls")
            or record.get("ip_lookups")
            or record.get("news_calls")
            or record.get("captcha_solves")
            or record.get("market_data_calls")
            or record.get("egress_gb")
            or record.get("function_gb_seconds")
            or record.get("storage_gb_months")
            or record.get("api_gateway_requests")
            or record.get("queue_requests")
            or record.get("log_gb")
            or record.get("db_write_units")
            or record.get("db_read_units")
            or record.get("dns_queries")
            or record.get("event_bus_events")
            or record.get("push_notifications")
            or record.get("waf_requests")
            or record.get("workflow_transitions")
            or record.get("storage_write_requests")
            or record.get("storage_read_requests")
            or record.get("function_requests")
            or record.get("cdn_requests")
            or record.get("load_balancer_hours")
            or record.get("nat_gateway_hours")
            or record.get("public_ipv4_hours")
            or record.get("vpn_connection_hours")
            or record.get("vpc_endpoint_hours")
            or record.get(
                "transit_gateway_attachment_hours")
            or record.get("eks_cluster_hours")
            or record.get("secret_months")
            or record.get("kms_key_months")
            or record.get("hosted_zone_months")
            or record.get("volume_gb_months")
            or record.get("snapshot_gb_months")
            or record.get("file_storage_gb_months")
            or record.get("registry_storage_gb_months")):
        print(f"estimated cost: ${record['estimated_cost_usd']:.4f}")
        print(f"saved vs always-strong: ${record['saved_vs_strong_usd']:.4f}")
    if args.dry_run:
        print("dry run: decision not logged")
    else:
        print(f"logged to {args.log}")
    return 0


def cmd_route_batch(args):
    config = load_config(args.config)
    try:
        tasks = read_task_file(args.file)
    except FileNotFoundError as exc:
        # Missing file: a clean error on stderr and a non-zero exit,
        # not a traceback.
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not tasks:
        print(f"no tasks found in {args.file}")
        return 1
    try:
        result = route_batch(tasks, args.tokens, config, args.log,
                             dry_run=args.dry_run,
                             input_tokens=args.input_tokens,
                             output_tokens=args.output_tokens,
                             cached_input_tokens=args.cached_input_tokens,
                             batch_api=args.batch_api,
                             cache_write_input_tokens=(
                                 args.cache_write_input_tokens),
                             reasoning_tokens=args.reasoning_tokens,
                             service_tier=args.service_tier,
                             web_searches=args.web_searches,
                             data_residency=args.data_residency,
                             cache_write_ttl=args.cache_write_ttl,
                             audio_input_tokens=(
                                 args.audio_input_tokens),
                             audio_output_tokens=(
                                 args.audio_output_tokens),
                             file_searches=args.file_searches,
                             code_execution_minutes=(
                                 args.code_execution_minutes),
                             vector_store_gb=args.vector_store_gb,
                             vector_store_days=(
                                 args.vector_store_days),
                             image_input_tokens=(
                                 args.image_input_tokens),
                             image_output_tokens=(
                                 args.image_output_tokens),
                             cache_storage_tokens=(
                                 args.cache_storage_tokens),
                             cache_storage_hours=(
                                 args.cache_storage_hours),
                             search_context_size=(
                                 args.search_context_size),
                             rerank_searches=args.rerank_searches,
                             embedding_tokens=args.embedding_tokens,
                       transcription_minutes=args.transcription_minutes,
                       tts_characters=args.tts_characters,
                       video_seconds=args.video_seconds,
                       generated_images=args.generated_images,
                       ocr_pages=args.ocr_pages,
                       translation_characters=(
                           args.translation_characters),
                       music_minutes=args.music_minutes,
                       dubbing_minutes=args.dubbing_minutes,
                       sound_effect_minutes=(
                           args.sound_effect_minutes),
                       avatar_minutes=args.avatar_minutes,
                       browser_minutes=args.browser_minutes,
                       voice_call_minutes=args.voice_call_minutes,
                       sms_segments=args.sms_segments,
                       email_sends=args.email_sends,
                       whatsapp_messages=(
                           args.whatsapp_messages),
                       otp_verifications=(
                           args.otp_verifications),
                       geocoding_requests=(
                           args.geocoding_requests),
                       identity_checks=(
                           args.identity_checks),
                       signature_envelopes=(
                           args.signature_envelopes),
                       shipping_labels=(
                           args.shipping_labels),
                       tax_transactions=(
                           args.tax_transactions),
                       address_validations=(
                           args.address_validations),
                       email_verifications=(
                           args.email_verifications),
                       directions_requests=(
                           args.directions_requests),
                       places_searches=(
                           args.places_searches),
                       phone_lookups=(
                           args.phone_lookups),
                       proxy_gb=args.proxy_gb,
                       meeting_bot_minutes=args.meeting_bot_minutes,
                       screenshot_captures=(
                           args.screenshot_captures),
                       pdf_documents=(
                           args.pdf_documents),
                       weather_calls=(
                           args.weather_calls),
                       fx_calls=(
                           args.fx_calls),
                       ip_lookups=(
                           args.ip_lookups),
                       news_calls=(
                           args.news_calls),
                       captcha_solves=(
                           args.captcha_solves),
                       market_data_calls=(
                           args.market_data_calls),
                       egress_gb=(
                           args.egress_gb),
                       function_gb_seconds=(
                           args.function_gb_seconds),
                       storage_gb_months=(
                           args.storage_gb_months),
                       api_gateway_requests=(
                           args.api_gateway_requests),
                       queue_requests=(
                           args.queue_requests),
                       log_gb=(
                           args.log_gb),
                       db_write_units=(
                           args.db_write_units),
                       db_read_units=(
                           args.db_read_units),
                       dns_queries=(
                           args.dns_queries),
                       event_bus_events=(
                           args.event_bus_events),
                       push_notifications=(
                           args.push_notifications),
                       waf_requests=(
                           args.waf_requests),
                       workflow_transitions=(
                           args.workflow_transitions),
                       storage_write_requests=(
                           args.storage_write_requests),
                       storage_read_requests=(
                           args.storage_read_requests),
                       function_requests=(
                           args.function_requests),
                       cdn_requests=(
                           args.cdn_requests),
                       load_balancer_hours=(
                           args.load_balancer_hours),
                       nat_gateway_hours=(
                           args.nat_gateway_hours),
                       public_ipv4_hours=(
                           args.public_ipv4_hours),
                       vpn_connection_hours=(
                           args.vpn_connection_hours),
                       vpc_endpoint_hours=(
                           args.vpc_endpoint_hours),
                       transit_gateway_attachment_hours=(
                           args.transit_gateway_attachment_hours),
                       eks_cluster_hours=(
                           args.eks_cluster_hours),
                       secret_months=(
                           args.secret_months),
                       kms_key_months=(
                           args.kms_key_months),
                       hosted_zone_months=(
                           args.hosted_zone_months),
                       volume_gb_months=(
                           args.volume_gb_months),
                       snapshot_gb_months=(
                           args.snapshot_gb_months),
                       file_storage_gb_months=(
                           args.file_storage_gb_months),
                       registry_storage_gb_months=(
                           args.registry_storage_gb_months))
    except ValueError as exc:
        # --tokens mixed with a token split: refused up front, before
        # any task is routed.
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for record in result["routed"]:
        print(
            f"{record['task']} -> {record['model']} "
            f"({record['difficulty']})"
        )
    for task, error in result["failed"]:
        print(f"{task} -> error: {error}", file=sys.stderr)
    summary = summarise(result["routed"])
    print(f"routed: {summary['tasks']} tasks")
    for model, count in summary["by_model"].items():
        print(f"  {model}: {count}")
    print(f"estimated spent: ${summary['estimated_spent_usd']:.4f}")
    print(
        "estimated saved vs always-strong: "
        f"${summary['estimated_saved_vs_all_strong_usd']:.4f}"
    )
    if result["failed"]:
        print(f"failed: {len(result['failed'])} tasks")
    if args.dry_run:
        print("dry run: decisions not logged")
    elif result["routed"]:
        print(f"logged to {args.log}")
    # A refused task (budget or token cap) fails the batch even
    # though the other tasks were routed.
    return 1 if result["failed"] else 0


def cmd_stats(args):
    config = load_config(args.config)
    records = read_log(args.log)
    summary = summarise(records)
    if args.json:
        payload = dict(summary)
        budget = config.get("monthly_budget_usd")
        if budget:
            payload["monthly_budget_usd"] = budget
            payload["monthly_spent_usd"] = round(month_spent(records), 4)
        cap = config.get("max_tokens_per_request")
        if cap:
            payload["max_tokens_per_request"] = cap
        print(json.dumps(payload))
        return 0
    print(f"tasks routed: {summary['tasks']}")
    for model, count in summary["by_model"].items():
        print(f"  {model}: {count}")
    if summary["by_model_spend"]:
        # Per-model spend, so you can see which tier is eating the
        # budget instead of only how many tasks each tier ran.
        print("spend by model:")
        for model, spend in summary["by_model_spend"].items():
            tokens = summary["by_model_tokens"].get(model, 0)
            print(f"  {model}: ${spend:.4f} ({tokens} tokens)")
    print(f"estimated spent: ${summary['estimated_spent_usd']:.4f}")
    print(
        "estimated saved vs always using the strong model: "
        f"${summary['estimated_saved_vs_all_strong_usd']:.4f}"
    )
    budget = config.get("monthly_budget_usd")
    if budget:
        spent_month = month_spent(records)
        print(
            f"monthly budget: ${spent_month:.4f} of ${budget:.2f} "
            f"({100 * spent_month / budget:.0f}% used)"
        )
    cap = config.get("max_tokens_per_request")
    if cap:
        print(f"per-request token cap: {cap} tokens")
    if summary.get("audio_input_tokens") or summary.get(
            "audio_output_tokens"):
        print(
            f"audio tokens: {summary['audio_input_tokens']} in / "
            f"{summary['audio_output_tokens']} out"
        )
    if summary.get("image_input_tokens") or summary.get(
            "image_output_tokens"):
        print(
            f"image tokens: {summary['image_input_tokens']} in / "
            f"{summary['image_output_tokens']} out"
        )
    if summary.get("reasoning_tokens"):
        print(f"reasoning tokens: {summary['reasoning_tokens']}")
    if summary.get("long_context_tasks"):
        print(f"long-context tasks: {summary['long_context_tasks']}")
    if summary.get("output_escalated_tasks"):
        print(
            "output-escalated tasks: "
            f"{summary['output_escalated_tasks']}"
        )
    if summary.get("batch_api_tasks"):
        print(f"batch API tasks: {summary['batch_api_tasks']}")
    if summary.get("by_cache_write_ttl"):
        ttls = ", ".join(
            f"{ttl} {count}"
            for ttl, count in summary["by_cache_write_ttl"].items()
        )
        print(f"cache-write TTLs: {ttls}")
    if summary.get("data_residency_tasks"):
        print(
            "data residency tasks: "
            f"{summary['data_residency_tasks']}"
        )
    if summary.get("web_searches"):
        print(
            f"web searches: {summary['web_searches']} "
            f"(${summary['web_search_cost_usd']:.4f} in search fees)"
        )
    if summary.get("file_searches"):
        print(
            f"file searches: {summary['file_searches']} "
            f"(${summary['file_search_cost_usd']:.4f} in search fees)"
        )
    if summary.get("code_execution_minutes"):
        print(
            "code execution: "
            f"{summary['code_execution_minutes']:g} minutes "
            f"({summary['code_execution_billed_minutes']:g} billed, "
            f"${summary['code_execution_cost_usd']:.4f} in "
            "container fees)"
        )
    if summary.get("vector_store_billed_gb_days"):
        print(
            "vector storage: "
            f"{summary['vector_store_billed_gb_days']:g} billed "
            f"GB-days (${summary['vector_storage_cost_usd']:.4f} "
            "in storage fees)"
        )
    if summary.get("cache_storage_token_hours"):
        print(
            "cache storage: "
            f"{summary['cache_storage_token_hours']:g} token-hours "
            f"(${summary['cache_storage_cost_usd']:.4f} in "
            "cache rent)"
        )
    if summary.get("by_search_context_size"):
        sizes = ", ".join(
            f"{size} {count}"
            for size, count in
            summary["by_search_context_size"].items()
        )
        print(
            f"search context sizes: {sizes} "
            f"(${summary['request_fee_cost_usd']:.4f} in "
            "per-request fees)"
        )
    if summary.get("rerank_searches"):
        print(
            f"rerank searches: {summary['rerank_searches']} "
            f"(${summary['rerank_cost_usd']:.4f} in rerank fees)"
        )
    if summary.get("embedding_tokens"):
        print(
            f"embedding tokens: {summary['embedding_tokens']} "
            f"(${summary['embedding_cost_usd']:.4f} in embedding fees)"
        )
    if summary.get("transcription_minutes"):
        print(
            f"transcription minutes: "
            f"{summary['transcription_minutes']:g} "
            f"(${summary['transcription_cost_usd']:.4f} in "
            "transcription fees)"
        )
    if summary.get("tts_characters"):
        print(
            f"tts characters: {summary['tts_characters']} "
            f"(${summary['tts_cost_usd']:.4f} in speech fees)"
        )
    if summary.get("video_seconds"):
        print(
            f"video seconds: {summary['video_seconds']:g} "
            f"(${summary['video_cost_usd']:.4f} in video fees)"
        )
    if summary.get("generated_images"):
        print(
            f"generated images: {summary['generated_images']} "
            f"(${summary['image_generation_cost_usd']:.4f} in "
            "image generation fees)"
        )
    if summary.get("ocr_pages"):
        print(
            f"ocr pages: {summary['ocr_pages']} "
            f"(${summary['ocr_cost_usd']:.4f} in OCR fees)"
        )
    if summary.get("translation_characters"):
        print(
            f"translation characters: "
            f"{summary['translation_characters']} "
            f"(${summary['translation_cost_usd']:.4f} in "
            "translation fees)"
        )
    if summary.get("music_minutes"):
        print(
            f"music minutes: {summary['music_minutes']} "
            f"(${summary['music_cost_usd']:.4f} in "
            "music generation fees)"
        )
    if summary.get("dubbing_minutes"):
        print(
            f"dubbing minutes: {summary['dubbing_minutes']} "
            f"(${summary['dubbing_cost_usd']:.4f} in "
            "dubbing fees)"
        )
    if summary.get("sound_effect_minutes"):
        print(
            "sound effect minutes: "
            f"{summary['sound_effect_minutes']} "
            f"(${summary['sound_effect_cost_usd']:.4f} in "
            "sound effect fees)"
        )
    if summary.get("avatar_minutes"):
        print(
            "avatar minutes: "
            f"{summary['avatar_minutes']} "
            f"(${summary['avatar_cost_usd']:.4f} in "
            "avatar video fees)"
        )
    if summary.get("browser_minutes"):
        print(
            "browser minutes: "
            f"{summary['browser_minutes']} "
            f"({summary['browser_billed_minutes']} billed, "
            f"${summary['browser_cost_usd']:.4f} in "
            "browser session fees)"
        )
    if summary.get("voice_call_minutes"):
        print(
            "voice call minutes: "
            f"{summary['voice_call_minutes']} "
            f"({summary['voice_call_billed_minutes']} billed, "
            f"${summary['voice_call_cost_usd']:.4f} in "
            "voice call fees)"
        )
    if summary.get("sms_segments"):
        print(
            "sms segments: "
            f"{summary['sms_segments']} "
            f"(${summary['sms_cost_usd']:.4f} in "
            "SMS fees)"
        )
    if summary.get("email_sends"):
        print(
            "email sends: "
            f"{summary['email_sends']} "
            f"(${summary['email_cost_usd']:.4f} in "
            "email fees)"
        )
    if summary.get("whatsapp_messages"):
        print(
            "whatsapp messages: "
            f"{summary['whatsapp_messages']} "
            f"(${summary['whatsapp_cost_usd']:.4f} in "
            "WhatsApp fees)"
        )
    if summary.get("otp_verifications"):
        print(
            "otp verifications: "
            f"{summary['otp_verifications']} "
            f"(${summary['otp_cost_usd']:.4f} in "
            "OTP fees)"
        )
    if summary.get("geocoding_requests"):
        print(
            "geocoding requests: "
            f"{summary['geocoding_requests']} "
            f"(${summary['geocoding_cost_usd']:.4f} in "
            "geocoding fees)"
        )
    if summary.get("identity_checks"):
        print(
            "identity checks: "
            f"{summary['identity_checks']} "
            f"(${summary['identity_cost_usd']:.4f} in "
            "identity fees)"
        )
    if summary.get("signature_envelopes"):
        print(
            "signature envelopes: "
            f"{summary['signature_envelopes']} "
            f"(${summary['signature_cost_usd']:.4f} in "
            "signature fees)"
        )
    if summary.get("shipping_labels"):
        print(
            "shipping labels: "
            f"{summary['shipping_labels']} "
            f"(${summary['shipping_label_cost_usd']:.4f} in "
            "shipping label fees)"
        )
    if summary.get("tax_transactions"):
        print(
            "tax transactions: "
            f"{summary['tax_transactions']} "
            f"(${summary['tax_cost_usd']:.4f} in "
            "tax fees)"
        )
    if summary.get("address_validations"):
        print(
            "address validations: "
            f"{summary['address_validations']} "
            f"(${summary['address_validation_cost_usd']:.4f} in "
            "address validation fees)"
        )
    if summary.get("email_verifications"):
        print(
            "email verifications: "
            f"{summary['email_verifications']} "
            f"(${summary['email_verification_cost_usd']:.4f} in "
            "email verification fees)"
        )
    if summary.get("directions_requests"):
        print(
            "directions requests: "
            f"{summary['directions_requests']} "
            f"(${summary['directions_cost_usd']:.4f} in "
            "directions fees)"
        )
    if summary.get("places_searches"):
        print(
            "places searches: "
            f"{summary['places_searches']} "
            f"(${summary['places_search_cost_usd']:.4f} in "
            "places search fees)"
        )
    if summary.get("phone_lookups"):
        print(
            "phone lookups: "
            f"{summary['phone_lookups']} "
            f"(${summary['phone_lookup_cost_usd']:.4f} in "
            "phone lookup fees)"
        )
    if summary.get("proxy_gb"):
        print(
            "proxy traffic: "
            f"{summary['proxy_gb']} GB "
            f"(${summary['proxy_cost_usd']:.4f} in "
            "proxy fees)"
        )
    if summary.get("meeting_bot_minutes"):
        print(
            "meeting bot: "
            f"{summary['meeting_bot_minutes']} minutes "
            f"(${summary['meeting_bot_cost_usd']:.4f} in "
            "meeting bot fees)"
        )
    if summary.get("screenshot_captures"):
        print(
            "screenshot captures: "
            f"{summary['screenshot_captures']} "
            f"(${summary['screenshot_cost_usd']:.4f} in "
            "screenshot fees)"
        )
    if summary.get("pdf_documents"):
        print(
            "pdf documents: "
            f"{summary['pdf_documents']} "
            f"(${summary['pdf_cost_usd']:.4f} in "
            "pdf fees)"
        )
    if summary.get("weather_calls"):
        print(
            "weather calls: "
            f"{summary['weather_calls']} "
            f"(${summary['weather_cost_usd']:.4f} in "
            "weather fees)"
        )
    if summary.get("fx_calls"):
        print(
            "fx calls: "
            f"{summary['fx_calls']} "
            f"(${summary['fx_cost_usd']:.4f} in "
            "fx fees)"
        )
    if summary.get("ip_lookups"):
        print(
            "ip lookups: "
            f"{summary['ip_lookups']} "
            f"(${summary['ip_lookup_cost_usd']:.4f} in "
            "ip lookup fees)"
        )
    if summary.get("news_calls"):
        print(
            "news calls: "
            f"{summary['news_calls']} "
            f"(${summary['news_cost_usd']:.4f} in "
            "news fees)"
        )
    if summary.get("captcha_solves"):
        print(
            "captcha solves: "
            f"{summary['captcha_solves']} "
            f"(${summary['captcha_cost_usd']:.4f} in "
            "captcha fees)"
        )
    if summary.get("market_data_calls"):
        print(
            "market data calls: "
            f"{summary['market_data_calls']} "
            f"(${summary['market_data_cost_usd']:.4f} in "
            "market data fees)"
        )
    if summary.get("egress_gb"):
        print(
            "egress traffic: "
            f"{summary['egress_gb']} GB "
            f"(${summary['egress_cost_usd']:.4f} in "
            "egress fees)"
        )
    if summary.get("function_gb_seconds"):
        print(
            "function time: "
            f"{summary['function_gb_seconds']} "
            "GB-seconds "
            f"(${summary['function_cost_usd']:.4f} "
            "in function fees)"
        )
    if summary.get("storage_gb_months"):
        print(
            "object storage: "
            f"{summary['storage_gb_months']} "
            "GB-months "
            f"(${summary['storage_cost_usd']:.4f} "
            "in storage fees)"
        )
    if summary.get("api_gateway_requests"):
        print(
            "api gateway: "
            f"{summary['api_gateway_requests']} "
            "requests "
            f"(${summary['api_gateway_cost_usd']:.4f} "
            "in gateway fees)"
        )
    if summary.get("queue_requests"):
        print(
            "message queue: "
            f"{summary['queue_requests']} "
            "requests "
            f"(${summary['queue_cost_usd']:.4f} "
            "in queue fees)"
        )
    if summary.get("log_gb"):
        print(
            "log ingestion: "
            f"{summary['log_gb']} GB "
            f"(${summary['log_cost_usd']:.4f} "
            "in log fees)"
        )
    if summary.get("db_write_units"):
        print(
            "database writes: "
            f"{summary['db_write_units']} "
            "units "
            f"(${summary['db_write_cost_usd']:.4f} "
            "in database write fees)"
        )
    if summary.get("db_read_units"):
        print(
            "database reads: "
            f"{summary['db_read_units']} "
            "units "
            f"(${summary['db_read_cost_usd']:.4f} "
            "in database read fees)"
        )
    if summary.get("dns_queries"):
        print(
            "dns queries: "
            f"{summary['dns_queries']} "
            "queries "
            f"(${summary['dns_cost_usd']:.4f} "
            "in dns fees)"
        )
    if summary.get("event_bus_events"):
        print(
            "event bus events: "
            f"{summary['event_bus_events']} "
            "events "
            f"(${summary['event_bus_cost_usd']:.4f} "
            "in event bus fees)"
        )
    if summary.get("push_notifications"):
        print(
            "push notifications: "
            f"{summary['push_notifications']} "
            "notifications "
            f"(${summary['push_notification_cost_usd']:.4f} "
            "in push fees)"
        )
    if summary.get("waf_requests"):
        print(
            "waf requests: "
            f"{summary['waf_requests']} "
            "requests "
            f"(${summary['waf_cost_usd']:.4f} "
            "in waf fees)"
        )
    if summary.get("workflow_transitions"):
        print(
            "workflow transitions: "
            f"{summary['workflow_transitions']} "
            "transitions "
            f"(${summary['workflow_cost_usd']:.4f} "
            "in workflow fees)"
        )
    if summary.get("storage_write_requests"):
        print(
            "storage write requests: "
            f"{summary['storage_write_requests']} "
            "requests "
            f"(${summary['storage_write_cost_usd']:.4f} "
            "in storage write fees)"
        )
    if summary.get("storage_read_requests"):
        print(
            "storage read requests: "
            f"{summary['storage_read_requests']} "
            "requests "
            f"(${summary['storage_read_cost_usd']:.4f} "
            "in storage read fees)"
        )
    if summary.get("function_requests"):
        print(
            "function requests: "
            f"{summary['function_requests']} "
            "requests "
            f"(${summary['function_request_cost_usd']:.4f} "
            "in function request fees)"
        )
    if summary.get("cdn_requests"):
        print(
            "cdn requests: "
            f"{summary['cdn_requests']} "
            "requests "
            f"(${summary['cdn_request_cost_usd']:.4f} "
            "in cdn request fees)"
        )
    if summary.get("load_balancer_hours"):
        print(
            "load balancer hours: "
            f"{summary['load_balancer_hours']} "
            "hours "
            f"(${summary['load_balancer_cost_usd']:.4f} "
            "in load balancer fees)"
        )
    if summary.get("nat_gateway_hours"):
        print(
            "NAT gateway hours: "
            f"{summary['nat_gateway_hours']} "
            "hours "
            f"(${summary['nat_gateway_cost_usd']:.4f} "
            "in NAT gateway fees)"
        )
    if summary.get("public_ipv4_hours"):
        print(
            "public IPv4 hours: "
            f"{summary['public_ipv4_hours']} "
            "hours "
            f"(${summary['public_ipv4_cost_usd']:.4f} "
            "in public IPv4 fees)"
        )
    if summary.get("vpn_connection_hours"):
        print(
            "VPN connection hours: "
            f"{summary['vpn_connection_hours']} "
            "hours "
            f"(${summary['vpn_connection_cost_usd']:.4f} "
            "in VPN connection fees)"
        )
    if summary.get("vpc_endpoint_hours"):
        print(
            "VPC endpoint hours: "
            f"{summary['vpc_endpoint_hours']} "
            "hours "
            f"(${summary['vpc_endpoint_cost_usd']:.4f} "
            "in VPC endpoint fees)"
        )
    if summary.get("transit_gateway_attachment_hours"):
        print(
            "transit gateway attachment hours: "
            f"{summary['transit_gateway_attachment_hours']} "
            "hours "
            "($"
            f"{summary['transit_gateway_attachment_cost_usd']:.4f} "
            "in transit gateway attachment fees)"
        )
    if summary.get("eks_cluster_hours"):
        print(
            "EKS cluster hours: "
            f"{summary['eks_cluster_hours']} "
            "hours "
            f"(${summary['eks_cluster_cost_usd']:.4f} "
            "in EKS cluster fees)"
        )
    if summary.get("secret_months"):
        print(
            "Stored secrets: "
            f"{summary['secret_months']} "
            "secret-months "
            f"(${summary['secret_cost_usd']:.4f} "
            "in stored secret fees)"
        )
    if summary.get("kms_key_months"):
        print(
            "KMS keys: "
            f"{summary['kms_key_months']} "
            "key-months "
            f"(${summary['kms_key_cost_usd']:.4f} "
            "in KMS key fees)"
        )
    if summary.get("hosted_zone_months"):
        print(
            "DNS hosted zones: "
            f"{summary['hosted_zone_months']} "
            "zone-months "
            f"(${summary['hosted_zone_cost_usd']:.4f} "
            "in hosted zone fees)"
        )
    if summary.get("volume_gb_months"):
        print(
            "Block volumes: "
            f"{summary['volume_gb_months']} "
            "GB-months "
            f"(${summary['volume_cost_usd']:.4f} "
            "in block volume fees)"
        )
    if summary.get("snapshot_gb_months"):
        print(
            "Disk snapshots: "
            f"{summary['snapshot_gb_months']} "
            "GB-months "
            f"(${summary['snapshot_cost_usd']:.4f} "
            "in disk snapshot fees)"
        )
    if summary.get("file_storage_gb_months"):
        print(
            "Shared file storage: "
            f"{summary['file_storage_gb_months']} "
            "GB-months "
            f"(${summary['file_storage_cost_usd']:.4f} "
            "in shared file storage fees)"
        )
    if summary.get("registry_storage_gb_months"):
        print(
            "Container registry storage: "
            f"{summary['registry_storage_gb_months']} "
            "GB-months "
            f"(${summary['registry_storage_cost_usd']:.4f} "
            "in container registry storage fees)"
        )
    if summary.get("by_service_tier"):
        tiers = ", ".join(
            f"{tier} {count}"
            for tier, count in summary["by_service_tier"].items()
        )
        print(f"service tiers: {tiers}")
    if summary["by_week"]:
        print("weekly breakdown:")
        for week in sorted(summary["by_week"]):
            entry = summary["by_week"][week]
            print(
                f"  {week}: {entry['tasks']} tasks, "
                f"spent ${entry['estimated_spent_usd']:.4f}, "
                f"saved ${entry['estimated_saved_vs_all_strong_usd']:.4f}"
            )
            for model, count in entry["by_model"].items():
                print(f"    {model}: {count}")
    return 0


EXPORT_COLUMNS = [
    "timestamp",
    "task",
    "difficulty",
    "model",
    "tokens",
    "cost",
    "saved",
]


def export_csv(records, out):
    """Write the log records as CSV.

    Columns are timestamp, task, difficulty, model, tokens, cost and
    saved, where cost is the estimated cost and saved is the saving
    versus always using the strong model. The csv module quotes fields
    as needed, so a task containing commas round-trips intact.
    """
    writer = csv.DictWriter(out, fieldnames=EXPORT_COLUMNS)
    writer.writeheader()
    for r in records:
        writer.writerow(
            {
                "timestamp": r.get("timestamp", ""),
                "task": r.get("task", ""),
                "difficulty": r.get("difficulty", ""),
                "model": r.get("model", ""),
                "tokens": r.get("tokens", 0),
                "cost": r.get("estimated_cost_usd", 0.0),
                "saved": r.get("saved_vs_strong_usd", 0.0),
            }
        )


def cmd_export(args):
    records = read_log(args.log)
    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            export_csv(records, f)
        print(f"exported {len(records)} tasks to {args.out}")
    else:
        export_csv(records, sys.stdout)
    return 0


def cmd_models(args):
    config = load_config(args.config)
    for key, model in config["models"].items():
        window = model.get("context_window_tokens")
        window_note = f", {window} token context" if window else ""
        max_output = model.get("max_output_tokens")
        output_note = (
            f", {max_output} max output" if max_output else ""
        )
        cached_price = model.get("price_per_1m_cached_input_usd")
        cached_note = (
            f", ${cached_price}/1M cached input"
            if cached_price is not None else ""
        )
        write_price = model.get("price_per_1m_cache_write_input_usd")
        write_note = (
            f", ${write_price}/1M cache write"
            if write_price is not None else ""
        )
        write_1h_price = model.get(
            "price_per_1m_cache_write_1h_input_usd"
        )
        if write_1h_price is not None:
            write_note += f", ${write_1h_price}/1M cache write (1h)"
        audio_in_price = model.get("price_per_1m_audio_input_usd")
        audio_out_price = model.get(
            "price_per_1m_audio_output_usd"
        )
        audio_note = (
            f", ${audio_in_price}/1M audio input, "
            f"${audio_out_price}/1M audio output"
            if audio_in_price is not None
            and audio_out_price is not None else ""
        )
        image_in_price = model.get("price_per_1m_image_input_usd")
        image_out_price = model.get(
            "price_per_1m_image_output_usd"
        )
        image_note = (
            f", ${image_in_price}/1M image input, "
            f"${image_out_price}/1M image output"
            if image_in_price is not None
            and image_out_price is not None else ""
        )
        cache_storage_price = model.get(
            "price_per_1m_cache_storage_hour_usd"
        )
        cache_storage_note = (
            f", ${cache_storage_price}/1M cache storage/hour"
            if cache_storage_price is not None else ""
        )
        fees = model.get("request_fee_per_1k_usd")
        fee_note = (
            ", request fee $"
            + "/$".join(
                f"{fees.get(size, DEFAULT_REQUEST_FEE_PER_1K_USD[size]):g}"
                for size in SEARCH_CONTEXT_SIZES
            )
            + " per 1k requests (low/medium/high context)"
            if fees else ""
        )
        threshold = model.get("long_context_threshold_tokens")
        rates = long_context_rates(model, (threshold or 0) + 1)
        long_note = (
            f", long context over {threshold} input tokens at "
            f"{rates[0]:g}x input / {rates[1]:g}x output"
            if threshold else ""
        )
        print(
            f"{key}: {model['name']} "
            f"(${model['price_per_1m_input_usd']}/1M input"
            f"{cached_note}{write_note}, "
            f"${model['price_per_1m_output_usd']}/1M output"
            f"{audio_note}{image_note}{cache_storage_note}"
            f"{fee_note}"
            f"{window_note}{output_note}{long_note})"
        )
    print(f"default: {config.get('default_model', 'cheap')}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Route agent tasks to the right model and log the saving."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_route = sub.add_parser("route", help="Route one task to a model")
    p_route.add_argument("--task", required=True, help="The task in plain words")
    p_route.add_argument("--tokens", type=int, default=0,
                         help="Expected tokens (0 = unknown)")
    p_route.add_argument("--input-tokens", type=int, default=None,
                         help="Expected input tokens; use with "
                              "--output-tokens instead of --tokens")
    p_route.add_argument("--output-tokens", type=int, default=None,
                         help="Expected output tokens; use with "
                              "--input-tokens instead of --tokens")
    p_route.add_argument("--cached-input-tokens", type=int, default=None,
                         help="Of the input tokens, how many are served "
                              "from the prompt cache (needs "
                              "--input-tokens)")
    p_route.add_argument("--cache-write-input-tokens", type=int,
                         default=None,
                         help="Of the input tokens, how many this call "
                              "writes into the prompt cache (needs "
                              "--input-tokens)")
    p_route.add_argument("--cache-write-ttl", choices=["5m", "1h"],
                         default=None,
                         help="Cache-write lifetime for this call: "
                              "5m bills 1.25x input, 1h bills 2x "
                              "(needs --cache-write-input-tokens)")
    p_route.add_argument("--reasoning-tokens", type=int, default=None,
                         help="Hidden thinking tokens on top of the "
                              "visible --output-tokens, billed at "
                              "the output rate (needs "
                              "--output-tokens)")
    p_route.add_argument("--audio-input-tokens", type=int,
                         default=None,
                         help="Of the input tokens, how many are "
                              "audio, priced at the audio input "
                              "rate (needs --input-tokens)")
    p_route.add_argument("--audio-output-tokens", type=int,
                         default=None,
                         help="Of the visible output tokens, how "
                              "many are audio, priced at the "
                              "audio output rate (needs "
                              "--output-tokens)")
    p_route.add_argument("--image-input-tokens", type=int,
                         default=None,
                         help="Of the input tokens, how many are "
                              "image, priced at the image input "
                              "rate (needs --input-tokens)")
    p_route.add_argument("--image-output-tokens", type=int,
                         default=None,
                         help="Of the visible output tokens, how "
                              "many are image, priced at the "
                              "image output rate (needs "
                              "--output-tokens)")
    p_route.add_argument("--batch-api", action="store_true",
                         help="Price this task at the async batch-API "
                              "rate (batch_api_discount_percent off, "
                              "50%% by default)")
    p_route.add_argument("--service-tier",
                         choices=["flex", "standard", "priority",
                                  "fast", "default"],
                         default=None,
                         help="Price by service tier: flex about "
                              "half rate, priority (fast) about "
                              "double; see service_tier_multipliers")
    p_route.add_argument("--web-searches", type=int, default=None,
                         help="Hosted web searches this task will run, "
                              "priced per call on top of tokens "
                              "(web_search_price_per_1k_usd, $10 per "
                              "1,000 by default)")
    p_route.add_argument("--file-searches", type=int, default=None,
                         help="Hosted file searches over your own "
                              "documents this task will run, priced "
                              "per call on top of tokens "
                              "(file_search_price_per_1k_usd, $2.50 "
                              "per 1,000 by default)")
    p_route.add_argument("--code-execution-minutes", type=float,
                         default=None,
                         help="Minutes this task will run code in "
                              "the hosted container, priced per "
                              "hour with a 5-minute minimum "
                              "(code_execution_price_per_hour_usd, "
                              "$0.09 per hour by default)")
    p_route.add_argument("--vector-store-gb", type=float,
                         default=None,
                         help="Size in GB of the hosted vector "
                              "store behind file search, priced "
                              "per GB per day after the free "
                              "allowance "
                              "(vector_storage_price_per_gb_day_usd, "
                              "$0.10 per GB per day by default)")
    p_route.add_argument("--vector-store-days", type=float,
                         default=None,
                         help="Days of vector-storage rent to "
                              "attribute to this task (default 1; "
                              "needs --vector-store-gb)")
    p_route.add_argument("--cache-storage-tokens", type=int,
                         default=None,
                         help="Size in tokens of an explicit "
                              "prompt cache, priced per 1M "
                              "tokens per hour at the model's "
                              "price_per_1m_cache_storage_hour_usd")
    p_route.add_argument("--cache-storage-hours", type=float,
                         default=None,
                         help="Hours of cache-storage rent to "
                              "attribute to this task (default "
                              "1; needs --cache-storage-tokens)")
    p_route.add_argument("--search-context-size",
                         choices=["low", "medium", "high"],
                         default=None,
                         help="Web context size for a "
                              "search-grounded call, priced as "
                              "the flat per-request fee at the "
                              "model's request_fee_per_1k_usd "
                              "schedule ($5/$8/$12 per 1,000 "
                              "requests by default)")
    p_route.add_argument("--rerank-searches", type=int, default=None,
                         help="Queries this task will rerank "
                              "retrieved candidates for, priced "
                              "per search on top of tokens "
                              "(rerank_price_per_1k_usd, $2.00 "
                              "per 1,000 by default)")
    p_route.add_argument("--embedding-tokens", type=int, default=None,
                         help="Tokens this task will embed "
                              "(query or corpus), priced per "
                              "token on top of chat tokens "
                              "(embedding_price_per_1m_usd, "
                              "$0.02 per 1M by default)")
    p_route.add_argument("--transcription-minutes", type=float,
                         default=None,
                         help="Minutes of recorded audio this "
                              "task will transcribe, priced per "
                              "minute on top of chat tokens "
                              "(transcription_price_per_minute_usd, "
                              "$0.0045 per minute by default)")
    p_route.add_argument("--tts-characters", type=int, default=None,
                         help="Characters of text this task "
                              "will speak aloud, priced per "
                              "character on top of chat tokens "
                              "(tts_price_per_1m_characters_usd, "
                              "$15 per 1M by default)")
    p_route.add_argument("--video-seconds", type=float,
                         default=None,
                         help="Seconds of video this task "
                              "will generate, priced per "
                              "second on top of chat tokens "
                              "(video_price_per_second_usd, "
                              "$0.10 per second by default)")
    p_route.add_argument("--generated-images", type=int,
                         default=None,
                         help="Pictures this task will "
                              "generate, priced per image "
                              "on top of chat tokens "
                              "(image_generation_price_per_"
                              "image_usd, $0.04 per image "
                              "by default)")
    p_route.add_argument("--ocr-pages", type=int,
                         default=None,
                         help="Scanned pages this task will "
                              "read, priced per page "
                              "on top of chat tokens "
                              "(ocr_price_per_1k_pages_usd, "
                              "$4 per 1,000 pages "
                              "by default)")
    p_route.add_argument("--translation-characters", type=int,
                         default=None,
                         help="Source characters this task "
                              "will translate, priced per "
                              "character on top of chat "
                              "tokens (translation_price_"
                              "per_1m_characters_usd, $20 "
                              "per 1M by default)")
    p_route.add_argument("--music-minutes", type=float,
                         default=None,
                         help="Minutes of music this task "
                              "will generate, priced per "
                              "minute on top of chat "
                              "tokens (music_price_per_"
                              "minute_usd, $0.15 per "
                              "minute by default)")
    p_route.add_argument("--dubbing-minutes", type=float,
                         default=None,
                         help="Billed minutes of dubbing "
                              "(source minutes times "
                              "target languages), priced "
                              "per minute on top of chat "
                              "tokens (dubbing_price_per_"
                              "minute_usd, $0.50 per "
                              "minute by default)")
    p_route.add_argument("--sound-effect-minutes", type=float,
                         default=None,
                         help="Minutes of sound effects "
                              "this task will generate, "
                              "priced per minute on top "
                              "of chat tokens "
                              "(sound_effect_price_per_"
                              "minute_usd, $0.12 per "
                              "minute by default)")
    p_route.add_argument("--avatar-minutes", type=float,
                         default=None,
                         help="Minutes of avatar "
                              "presenter video this task "
                              "will generate, priced per "
                              "minute on top of chat "
                              "tokens (avatar_price_per_"
                              "minute_usd, $0.99 per "
                              "minute by default)")
    p_route.add_argument("--browser-minutes", type=float,
                         default=None,
                         help="Minutes this task will "
                              "hold a hosted browser "
                              "session, priced per hour "
                              "with a 1-minute minimum "
                              "on top of chat tokens "
                              "(browser_price_per_hour_"
                              "usd, $0.10 per hour by "
                              "default)")
    p_route.add_argument("--voice-call-minutes", type=float,
                         default=None,
                         help="Minutes this task will "
                              "spend on a live voice-"
                              "agent call, priced per "
                              "minute with a 10-second "
                              "minimum on top of chat "
                              "tokens (voice_call_price_"
                              "per_minute_usd, $0.07 per "
                              "minute by default)")
    p_route.add_argument("--sms-segments", type=int,
                         default=None,
                         help="SMS segments this task "
                              "will send, priced per "
                              "160-character segment on "
                              "top of chat tokens "
                              "(sms_price_per_segment_"
                              "usd, $0.0083 per segment "
                              "by default)")
    p_route.add_argument("--email-sends", type=int,
                         default=None,
                         help="Email recipients this "
                              "task will send to, "
                              "priced per 1,000 "
                              "recipients on top of "
                              "chat tokens "
                              "(email_price_per_1k_"
                              "usd, $0.10 per 1,000 "
                              "by default)")
    p_route.add_argument("--whatsapp-messages", type=int,
                         default=None,
                         help="WhatsApp messages this "
                              "task will send, priced "
                              "per delivered message "
                              "on top of chat tokens "
                              "(whatsapp_price_per_"
                              "message_usd, $0.0034 "
                              "per message by "
                              "default)")
    p_route.add_argument("--otp-verifications", type=int,
                         default=None,
                         help="Successful one-time code "
                              "verifications this task "
                              "will complete, priced "
                              "per successful "
                              "verification on top of "
                              "chat tokens and channel "
                              "fees (otp_price_per_"
                              "verification_usd, $0.05 "
                              "per verification by "
                              "default)")
    p_route.add_argument("--geocoding-requests", type=int,
                         default=None,
                         help="Geocoding requests this "
                              "task will make, priced "
                              "per 1,000 requests on "
                              "top of chat tokens "
                              "(geocoding_price_per_"
                              "1k_usd, $5.00 per 1,000 "
                              "by default)")
    p_route.add_argument("--identity-checks", type=int,
                         default=None,
                         help="Completed identity "
                              "checks this task will "
                              "run, priced per "
                              "completed check on top "
                              "of chat tokens "
                              "(identity_price_per_"
                              "check_usd, $1.50 per "
                              "check by default)")
    p_route.add_argument("--signature-envelopes", type=int,
                         default=None,
                         help="E-signature envelopes "
                              "this task will send, "
                              "priced per envelope "
                              "sent on top of chat "
                              "tokens "
                              "(signature_price_per_"
                              "envelope_usd, $1.25 per "
                              "envelope by default)")
    p_route.add_argument("--shipping-labels", type=int,
                         default=None,
                         help="Shipping labels this "
                              "task will buy, priced "
                              "per label on top of "
                              "chat tokens, postage "
                              "not included "
                              "(shipping_label_price_"
                              "per_label_usd, $0.08 "
                              "per label by default)")
    p_route.add_argument("--tax-transactions", type=int,
                         default=None,
                         help="Transactions this "
                              "task will tax, priced "
                              "per transaction on top "
                              "of chat tokens, the tax "
                              "itself not included "
                              "(tax_price_per_"
                              "transaction_usd, $0.50 "
                              "per transaction by "
                              "default)")
    p_route.add_argument("--address-validations", type=int,
                         default=None,
                         help="Addresses this task "
                              "will validate, priced "
                              "per 1,000 on top of "
                              "chat tokens "
                              "(address_validation_"
                              "price_per_1k_usd, $17 "
                              "per 1,000 by default)")
    p_route.add_argument("--email-verifications", type=int,
                         default=None,
                         help="Email addresses this "
                              "task will verify, "
                              "priced per 1,000 on "
                              "top of chat tokens "
                              "(email_verification_"
                              "price_per_1k_usd, $8 "
                              "per 1,000 by default)")
    p_route.add_argument("--directions-requests", type=int,
                         default=None,
                         help="Route requests this "
                              "task will make, "
                              "priced per 1,000 on "
                              "top of chat tokens "
                              "(directions_price_"
                              "per_1k_usd, $5 "
                              "per 1,000 by default)")
    p_route.add_argument("--places-searches", type=int,
                         default=None,
                         help="Places searches this "
                              "task will make, "
                              "priced per 1,000 on "
                              "top of chat tokens "
                              "(places_search_price_"
                              "per_1k_usd, $32 "
                              "per 1,000 by default)")
    p_route.add_argument("--phone-lookups", type=int,
                         default=None,
                         help="Paid phone number "
                              "lookups this task "
                              "will make, priced per "
                              "lookup on top of chat "
                              "tokens (phone_lookup_"
                              "price_per_lookup_usd, "
                              "$0.008 by default)")
    p_route.add_argument("--proxy-gb", type=float,
                         default=None,
                         help="Gigabytes of "
                              "residential proxy "
                              "traffic this task "
                              "will use, priced per "
                              "GB on top of chat "
                              "tokens (proxy_price_"
                              "per_gb_usd, $8 by "
                              "default)")
    p_route.add_argument("--meeting-bot-minutes", type=float,
                         default=None,
                         help="Minutes a meeting "
                              "recording bot will "
                              "record for this task, "
                              "priced per hour on "
                              "top of chat tokens "
                              "(meeting_bot_price_"
                              "per_hour_usd, $0.50 "
                              "by default)")
    p_route.add_argument("--screenshot-captures", type=int,
                         default=None,
                         help="Hosted screenshots "
                              "this task will "
                              "capture, priced per "
                              "1,000 on top of chat "
                              "tokens (screenshot_"
                              "price_per_1k_usd, "
                              "$8.50 per 1,000 by "
                              "default)")
    p_route.add_argument("--pdf-documents", type=int,
                         default=None,
                         help="Hosted PDF documents "
                              "this task will "
                              "render, priced per "
                              "1,000 on top of chat "
                              "tokens (pdf_"
                              "price_per_1k_usd, "
                              "$7.80 per 1,000 by "
                              "default)")
    p_route.add_argument("--weather-calls", type=int,
                         default=None,
                         help="Paid hosted weather "
                              "API calls this task "
                              "will make, priced per "
                              "1,000 on top of chat "
                              "tokens (weather_"
                              "price_per_1k_usd, "
                              "$1.50 per 1,000 by "
                              "default)")
    p_route.add_argument("--fx-calls", type=int,
                         default=None,
                         help="Paid hosted exchange-"
                              "rate API calls this "
                              "task will make, priced "
                              "per 1,000 on top of "
                              "chat tokens (fx_"
                              "price_per_1k_usd, "
                              "$1.20 per 1,000 by "
                              "default)")
    p_route.add_argument("--ip-lookups", type=int,
                         default=None,
                         help="Paid hosted IP "
                              "geolocation lookups "
                              "this task will make, "
                              "priced per 1,000 on "
                              "top of chat tokens "
                              "(ip_lookup_"
                              "price_per_1k_usd, "
                              "$0.30 per 1,000 by "
                              "default)")
    p_route.add_argument("--news-calls", type=int,
                         default=None,
                         help="Paid hosted news "
                              "API calls this task "
                              "will make, priced per "
                              "1,000 on top of chat "
                              "tokens (news_"
                              "price_per_1k_usd, "
                              "$2.50 per 1,000 by "
                              "default)")
    p_route.add_argument("--captcha-solves", type=int,
                         default=None,
                         help="Successful hosted "
                              "CAPTCHA solves this "
                              "task will need, priced "
                              "per 1,000 on top of "
                              "chat tokens (captcha_"
                              "price_per_1k_usd, "
                              "$0.80 per 1,000 by "
                              "default)")
    p_route.add_argument("--market-data-calls", type=int,
                         default=None,
                         help="Paid hosted market "
                              "data API calls this "
                              "task will make, priced "
                              "per 1,000 on top of "
                              "chat tokens (market_"
                              "data_price_per_1k_usd, "
                              "$0.50 per 1,000 by "
                              "default)")
    p_route.add_argument("--egress-gb", type=float,
                         default=None,
                         help="Paid gigabytes this "
                              "task will send out of "
                              "a cloud account to the "
                              "internet, priced per "
                              "GB on top of chat "
                              "tokens (egress_price_"
                              "per_gb_usd, $0.09 per "
                              "GB by default)")
    p_route.add_argument("--function-gb-seconds",
                         type=float, default=None,
                         help="Paid serverless "
                              "function GB-seconds "
                              "this task will use, "
                              "priced per 1M "
                              "GB-seconds on top of "
                              "chat tokens "
                              "(function_price_per_"
                              "1m_gb_seconds_usd, "
                              "$16.666667 per 1M by "
                              "default)")
    p_route.add_argument("--storage-gb-months",
                         type=float, default=None,
                         help="Paid object storage "
                              "GB-months this task "
                              "will keep, priced per "
                              "GB-month on top of "
                              "chat tokens "
                              "(storage_price_per_"
                              "gb_month_usd, $0.023 "
                              "per GB-month by "
                              "default)")
    p_route.add_argument("--api-gateway-requests",
                         type=int, default=None,
                         help="Paid API gateway "
                              "requests this task "
                              "will receive, priced "
                              "per 1M requests on "
                              "top of chat tokens "
                              "(api_gateway_price_"
                              "per_1m_requests_usd, "
                              "$3.50 per 1M by "
                              "default)")
    p_route.add_argument("--queue-requests",
                         type=int, default=None,
                         help="Paid message queue "
                              "requests this task "
                              "will make, priced "
                              "per 1M requests on "
                              "top of chat tokens "
                              "(queue_price_"
                              "per_1m_requests_usd, "
                              "$0.40 per 1M by "
                              "default)")
    p_route.add_argument("--log-gb",
                         type=float, default=None,
                         help="Paid gigabytes of "
                              "logs this task will "
                              "ingest, priced per "
                              "GB on top of chat "
                              "tokens "
                              "(log_ingestion_"
                              "price_per_gb_usd, "
                              "$0.50 per GB by "
                              "default)")
    p_route.add_argument("--db-write-units",
                         type=int, default=None,
                         help="Paid database "
                              "write request "
                              "units this task "
                              "will make, priced "
                              "per 1M units on "
                              "top of chat tokens "
                              "(db_write_price_"
                              "per_1m_units_usd, "
                              "$0.625 per 1M by "
                              "default)")
    p_route.add_argument("--db-read-units",
                         type=float, default=None,
                         help="Paid database "
                              "read request "
                              "units this task "
                              "will make, priced "
                              "per 1M units on "
                              "top of chat tokens "
                              "(db_read_price_"
                              "per_1m_units_usd, "
                              "$0.125 per 1M by "
                              "default)")
    p_route.add_argument("--dns-queries",
                         type=int, default=None,
                         help="Paid DNS "
                              "queries this task "
                              "will make, priced "
                              "per 1M queries on "
                              "top of chat tokens "
                              "(dns_price_"
                              "per_1m_queries_usd, "
                              "$0.40 per 1M by "
                              "default)")
    p_route.add_argument("--event-bus-events",
                         type=int, default=None,
                         help="Paid billed "
                              "events this task "
                              "will publish to a "
                              "hosted event bus, "
                              "priced per 1M "
                              "events on top of "
                              "chat tokens "
                              "(event_bus_price_"
                              "per_1m_events_usd, "
                              "$1.00 per 1M by "
                              "default)")
    p_route.add_argument("--push-notifications",
                         type=int, default=None,
                         help="Paid mobile "
                              "push notifications "
                              "this task will "
                              "send, priced per "
                              "1M notifications "
                              "on top of chat "
                              "tokens "
                              "(push_price_per_"
                              "1m_notifications_"
                              "usd, $0.50 per 1M "
                              "by default)")
    p_route.add_argument("--waf-requests",
                         type=int, default=None,
                         help="Web requests a "
                              "firewall will "
                              "inspect for this "
                              "task, priced per "
                              "1M requests on "
                              "top of chat "
                              "tokens "
                              "(waf_price_per_"
                              "1m_requests_usd, "
                              "$0.60 per 1M by "
                              "default)")
    p_route.add_argument("--workflow-transitions",
                         type=int, default=None,
                         help="Paid workflow "
                              "state transitions "
                              "for this task, "
                              "priced per 1M "
                              "transitions on "
                              "top of chat "
                              "tokens "
                              "(workflow_price_"
                              "per_1m_"
                              "transitions_usd, "
                              "$25.00 per 1M by "
                              "default)")
    p_route.add_argument("--storage-write-requests",
                         type=int, default=None,
                         help="Object storage "
                              "write requests "
                              "for this task, "
                              "priced per 1M "
                              "requests on top "
                              "of chat tokens "
                              "(storage_write_"
                              "price_per_1m_"
                              "requests_usd, "
                              "$5.00 per 1M by "
                              "default)")
    p_route.add_argument("--storage-read-requests",
                         type=int, default=None,
                         help="Object storage "
                              "read requests "
                              "for this task, "
                              "priced per 1M "
                              "requests on top "
                              "of chat tokens "
                              "(storage_read_"
                              "price_per_1m_"
                              "requests_usd, "
                              "$0.40 per 1M by "
                              "default)")
    p_route.add_argument("--function-requests",
                         type=int, default=None,
                         help="Serverless "
                              "function requests "
                              "for this task, "
                              "priced per 1M "
                              "requests on top "
                              "of chat tokens "
                              "(function_request_"
                              "price_per_1m_"
                              "requests_usd, "
                              "$0.20 per 1M by "
                              "default)")
    p_route.add_argument("--cdn-requests",
                         type=int, default=None,
                         help="CDN viewer "
                              "requests "
                              "for this task, "
                              "priced per 1M "
                              "requests on top "
                              "of chat tokens "
                              "(cdn_request_"
                              "price_per_1m_"
                              "requests_usd, "
                              "$1.00 per 1M by "
                              "default)")
    p_route.add_argument("--load-balancer-hours",
                         type=int, default=None,
                         help="Whole billed "
                              "load balancer "
                              "hours for this "
                              "task, priced per "
                              "hour on top of "
                              "chat tokens "
                              "(load_balancer_"
                              "price_per_hour_"
                              "usd, $0.0225 per "
                              "hour by default)")
    p_route.add_argument("--nat-gateway-hours",
                         type=int, default=None,
                         help="Whole billed "
                              "NAT gateway "
                              "hours for this "
                              "task, priced per "
                              "hour on top of "
                              "chat tokens "
                              "(nat_gateway_"
                              "price_per_hour_"
                              "usd, $0.045 per "
                              "hour by default)")
    p_route.add_argument("--public-ipv4-hours",
                         type=int, default=None,
                         help="Whole billed "
                              "public IPv4 "
                              "address-hours "
                              "for this task, "
                              "priced per hour "
                              "on top of chat "
                              "tokens "
                              "(public_ipv4_"
                              "price_per_hour_"
                              "usd, $0.005 per "
                              "hour by default)")
    p_route.add_argument("--vpn-connection-hours",
                         type=int, default=None,
                         help="Whole billed "
                              "VPN connection-"
                              "hours for this "
                              "task, priced per "
                              "hour on top of "
                              "chat tokens "
                              "(vpn_connection_"
                              "price_per_hour_"
                              "usd, $0.05 per "
                              "hour by default)")
    p_route.add_argument("--vpc-endpoint-hours",
                         type=int, default=None,
                         help="Whole billed "
                              "interface VPC "
                              "endpoint-AZ-hours "
                              "for this task, "
                              "priced per hour "
                              "on top of chat "
                              "tokens "
                              "(vpc_endpoint_"
                              "price_per_hour_"
                              "usd, $0.01 per "
                              "hour by default)")
    p_route.add_argument(
        "--transit-gateway-attachment-hours",
        type=int, default=None,
        help="Whole billed transit gateway "
             "attachment-hours for this task, "
             "priced per hour on top of chat "
             "tokens "
             "(transit_gateway_attachment_"
             "price_per_hour_usd, $0.05 per "
             "hour by default)")
    p_route.add_argument("--eks-cluster-hours",
                         type=int, default=None,
                         help="Whole billed managed "
                              "Kubernetes cluster-hours "
                              "for this task, priced per "
                              "hour on top of chat tokens "
                              "(eks_cluster_price_per_"
                              "hour_usd, $0.10 per hour "
                              "by default)")
    p_route.add_argument("--secret-months",
                         type=float, default=None,
                         help="Billed stored "
                              "secret-months for this "
                              "task, priced per month "
                              "on top of chat tokens "
                              "(secret_price_per_"
                              "month_usd, $0.40 per "
                              "month by default)")
    p_route.add_argument("--kms-key-months",
                         type=float, default=None,
                         help="Billed KMS "
                              "key-months for this "
                              "task, priced per month "
                              "on top of chat tokens "
                              "(kms_key_price_per_"
                              "month_usd, $1.00 per "
                              "month by default)")
    p_route.add_argument("--hosted-zone-months",
                         type=int, default=None,
                         help="Whole billed DNS "
                              "hosted zone-months for "
                              "this task, priced per "
                              "month on top of chat "
                              "tokens "
                              "(hosted_zone_price_per_"
                              "month_usd, $0.50 per "
                              "month by default)")
    p_route.add_argument("--volume-gb-months",
                         type=float, default=None,
                         help="Billed block volume "
                              "GB-months for this "
                              "task, priced per "
                              "GB-month on top of chat "
                              "tokens "
                              "(volume_price_per_gb_"
                              "month_usd, $0.08 per "
                              "GB-month by default)")
    p_route.add_argument("--snapshot-gb-months",
                         type=float, default=None,
                         help="Billed disk snapshot "
                              "GB-months for this "
                              "task, priced per "
                              "GB-month on top of chat "
                              "tokens "
                              "(snapshot_price_per_gb_"
                              "month_usd, $0.05 per "
                              "GB-month by default)")
    p_route.add_argument("--file-storage-gb-months",
                         type=float, default=None,
                         help="Billed shared file "
                              "storage GB-months for "
                              "this task, priced per "
                              "GB-month on top of chat "
                              "tokens "
                              "(file_storage_price_per_"
                              "gb_month_usd, $0.30 per "
                              "GB-month by default)")
    p_route.add_argument("--registry-storage-gb-months",
                         type=float, default=None,
                         help="Billed container "
                              "registry storage "
                              "GB-months for this "
                              "task, priced per "
                              "GB-month on top of chat "
                              "tokens "
                              "(registry_storage_price_"
                              "per_gb_month_usd, $0.10 "
                              "per GB-month by "
                              "default)")
    p_route.add_argument("--data-residency", action="store_true",
                         help="Price inference pinned to one "
                              "geography (regional processing / "
                              "US-only inference_geo) at "
                              "data_residency_multiplier, 1.1x "
                              "by default")
    p_route.add_argument("--override", choices=["cheap", "medium", "strong"],
                         default=None,
                         help="Force this model, ignoring the scored difficulty")
    p_route.add_argument("--dry-run", action="store_true",
                         help="Print the routing decision without logging it")
    p_route.add_argument("--json", action="store_true",
                         help="Print the decision as one JSON object")
    p_route.add_argument("--config", default=DEFAULT_CONFIG)
    p_route.add_argument("--log", default=DEFAULT_LOG)
    p_route.set_defaults(func=cmd_route)

    p_batch = sub.add_parser(
        "route-batch", help="Route a list of tasks from a file"
    )
    p_batch.add_argument(
        "--file", required=True,
        help="One task per line; blank lines and lines starting "
             "with '#' are skipped",
    )
    p_batch.add_argument("--tokens", type=int, default=0,
                         help="Expected tokens per task (0 = unknown)")
    p_batch.add_argument("--input-tokens", type=int, default=None,
                         help="Expected input tokens per task; use with "
                              "--output-tokens instead of --tokens")
    p_batch.add_argument("--output-tokens", type=int, default=None,
                         help="Expected output tokens per task; use with "
                              "--input-tokens instead of --tokens")
    p_batch.add_argument("--cached-input-tokens", type=int, default=None,
                         help="Of the input tokens per task, how many "
                              "are served from the prompt cache "
                              "(needs --input-tokens)")
    p_batch.add_argument("--cache-write-input-tokens", type=int,
                         default=None,
                         help="Of the input tokens per task, how many "
                              "each call writes into the prompt cache "
                              "(needs --input-tokens)")
    p_batch.add_argument("--cache-write-ttl", choices=["5m", "1h"],
                         default=None,
                         help="Cache-write lifetime per task: "
                              "5m bills 1.25x input, 1h bills 2x "
                              "(needs --cache-write-input-tokens)")
    p_batch.add_argument("--reasoning-tokens", type=int, default=None,
                         help="Hidden thinking tokens per task on "
                              "top of the visible --output-tokens, "
                              "billed at the output rate (needs "
                              "--output-tokens)")
    p_batch.add_argument("--audio-input-tokens", type=int,
                         default=None,
                         help="Of the input tokens per task, how "
                              "many are audio (needs "
                              "--input-tokens)")
    p_batch.add_argument("--audio-output-tokens", type=int,
                         default=None,
                         help="Of the visible output tokens per "
                              "task, how many are audio (needs "
                              "--output-tokens)")
    p_batch.add_argument("--image-input-tokens", type=int,
                         default=None,
                         help="Of the input tokens per task, how "
                              "many are image (needs "
                              "--input-tokens)")
    p_batch.add_argument("--image-output-tokens", type=int,
                         default=None,
                         help="Of the visible output tokens per "
                              "task, how many are image (needs "
                              "--output-tokens)")
    p_batch.add_argument("--batch-api", action="store_true",
                         help="Price every task at the async batch-API "
                              "rate (batch_api_discount_percent off, "
                              "50%% by default)")
    p_batch.add_argument("--service-tier",
                         choices=["flex", "standard", "priority",
                                  "fast", "default"],
                         default=None,
                         help="Price every task by service tier: "
                              "flex about half rate, priority "
                              "(fast) about double")
    p_batch.add_argument("--web-searches", type=int, default=None,
                         help="Hosted web searches per task, priced "
                              "per call on top of tokens ($10 per "
                              "1,000 by default)")
    p_batch.add_argument("--file-searches", type=int, default=None,
                         help="Hosted file searches per task, priced "
                              "per call on top of tokens ($2.50 per "
                              "1,000 by default)")
    p_batch.add_argument("--code-execution-minutes", type=float,
                         default=None,
                         help="Minutes per task running code in "
                              "the hosted container, priced per "
                              "hour with a 5-minute minimum "
                              "($0.09 per hour by default)")
    p_batch.add_argument("--vector-store-gb", type=float,
                         default=None,
                         help="Size in GB of the hosted vector "
                              "store behind file search, priced "
                              "per GB per day after the free "
                              "allowance ($0.10 per GB per day "
                              "by default)")
    p_batch.add_argument("--vector-store-days", type=float,
                         default=None,
                         help="Days of vector-storage rent per "
                              "task (default 1; needs "
                              "--vector-store-gb)")
    p_batch.add_argument("--cache-storage-tokens", type=int,
                         default=None,
                         help="Size in tokens of an explicit "
                              "prompt cache per task, priced "
                              "per 1M tokens per hour")
    p_batch.add_argument("--cache-storage-hours", type=float,
                         default=None,
                         help="Hours of cache-storage rent per "
                              "task (default 1; needs "
                              "--cache-storage-tokens)")
    p_batch.add_argument("--search-context-size",
                         choices=["low", "medium", "high"],
                         default=None,
                         help="Web context size per task for "
                              "search-grounded calls, priced as "
                              "the flat per-request fee "
                              "($5/$8/$12 per 1,000 requests "
                              "by default)")
    p_batch.add_argument("--rerank-searches", type=int, default=None,
                         help="Queries per task reranking "
                              "retrieved candidates, priced per "
                              "search on top of tokens ($2.00 "
                              "per 1,000 by default)")
    p_batch.add_argument("--embedding-tokens", type=int, default=None,
                         help="Tokens per task to embed "
                              "(query or corpus), priced per "
                              "token on top of chat tokens "
                              "($0.02 per 1M by default)")
    p_batch.add_argument("--transcription-minutes", type=float,
                         default=None,
                         help="Minutes of recorded audio per task "
                              "to transcribe, priced per minute "
                              "on top of chat tokens "
                              "($0.0045 per minute by default)")
    p_batch.add_argument("--tts-characters", type=int, default=None,
                         help="Characters of text per task to "
                              "speak aloud, priced per "
                              "character on top of chat tokens "
                              "($15 per 1M by default)")
    p_batch.add_argument("--video-seconds", type=float,
                         default=None,
                         help="Seconds of video per task to "
                              "generate, priced per second "
                              "on top of chat tokens "
                              "($0.10 per second by default)")
    p_batch.add_argument("--generated-images", type=int,
                         default=None,
                         help="Pictures per task to "
                              "generate, priced per image "
                              "on top of chat tokens "
                              "($0.04 per image by default)")
    p_batch.add_argument("--ocr-pages", type=int,
                         default=None,
                         help="Scanned pages per task to "
                              "read, priced per page "
                              "on top of chat tokens "
                              "($4 per 1,000 pages by default)")
    p_batch.add_argument("--translation-characters", type=int,
                         default=None,
                         help="Source characters per task "
                              "to translate, priced per "
                              "character on top of chat "
                              "tokens ($20 per 1M by "
                              "default)")
    p_batch.add_argument("--music-minutes", type=float,
                         default=None,
                         help="Minutes of music per task "
                              "to generate, priced per "
                              "minute on top of chat "
                              "tokens ($0.15 per minute "
                              "by default)")
    p_batch.add_argument("--dubbing-minutes", type=float,
                         default=None,
                         help="Billed minutes of dubbing "
                              "per task (source minutes "
                              "times target languages), "
                              "priced per minute on top "
                              "of chat tokens ($0.50 per "
                              "minute by default)")
    p_batch.add_argument("--sound-effect-minutes", type=float,
                         default=None,
                         help="Minutes of sound effects "
                              "per task to generate, "
                              "priced per minute on top "
                              "of chat tokens ($0.12 per "
                              "minute by default)")
    p_batch.add_argument("--avatar-minutes", type=float,
                         default=None,
                         help="Minutes of avatar "
                              "presenter video per task "
                              "to generate, priced per "
                              "minute on top of chat "
                              "tokens ($0.99 per minute "
                              "by default)")
    p_batch.add_argument("--browser-minutes", type=float,
                         default=None,
                         help="Minutes per task in a "
                              "hosted browser session, "
                              "priced per hour with a "
                              "1-minute minimum on top "
                              "of chat tokens ($0.10 "
                              "per hour by default)")
    p_batch.add_argument("--voice-call-minutes", type=float,
                         default=None,
                         help="Minutes per task on a "
                              "live voice-agent call, "
                              "priced per minute with a "
                              "10-second minimum on top "
                              "of chat tokens ($0.07 "
                              "per minute by default)")
    p_batch.add_argument("--sms-segments", type=int,
                         default=None,
                         help="SMS segments per task, "
                              "priced per 160-character "
                              "segment on top of chat "
                              "tokens ($0.0083 per "
                              "segment by default)")
    p_batch.add_argument("--email-sends", type=int,
                         default=None,
                         help="Email recipients per "
                              "task, priced per 1,000 "
                              "recipients on top of "
                              "chat tokens ($0.10 per "
                              "1,000 by default)")
    p_batch.add_argument("--whatsapp-messages", type=int,
                         default=None,
                         help="WhatsApp messages per "
                              "task, priced per "
                              "delivered message on "
                              "top of chat tokens "
                              "($0.0034 per message "
                              "by default)")
    p_batch.add_argument("--otp-verifications", type=int,
                         default=None,
                         help="Successful one-time code "
                              "verifications per task, "
                              "priced per successful "
                              "verification on top of "
                              "chat tokens and channel "
                              "fees ($0.05 per "
                              "verification by default)")
    p_batch.add_argument("--geocoding-requests", type=int,
                         default=None,
                         help="Geocoding requests per "
                              "task, priced per 1,000 "
                              "requests on top of chat "
                              "tokens ($5.00 per 1,000 "
                              "by default)")
    p_batch.add_argument("--identity-checks", type=int,
                         default=None,
                         help="Completed identity "
                              "checks per task, priced "
                              "per completed check on "
                              "top of chat tokens "
                              "($1.50 per check by "
                              "default)")
    p_batch.add_argument("--signature-envelopes", type=int,
                         default=None,
                         help="E-signature envelopes "
                              "per task, priced per "
                              "envelope sent on top of "
                              "chat tokens ($1.25 per "
                              "envelope by default)")
    p_batch.add_argument("--shipping-labels", type=int,
                         default=None,
                         help="Shipping labels per "
                              "task, priced per label "
                              "on top of chat tokens, "
                              "postage not included "
                              "($0.08 per label by "
                              "default)")
    p_batch.add_argument("--tax-transactions", type=int,
                         default=None,
                         help="Transactions to tax "
                              "per task, priced per "
                              "transaction on top of "
                              "chat tokens, the tax "
                              "itself not included "
                              "($0.50 per transaction "
                              "by default)")
    p_batch.add_argument("--address-validations", type=int,
                         default=None,
                         help="Addresses to validate "
                              "per task, priced per "
                              "1,000 on top of chat "
                              "tokens ($17 per 1,000 "
                              "by default)")
    p_batch.add_argument("--email-verifications", type=int,
                         default=None,
                         help="Email addresses to "
                              "verify per task, "
                              "priced per 1,000 on "
                              "top of chat tokens "
                              "($8 per 1,000 by "
                              "default)")
    p_batch.add_argument("--directions-requests", type=int,
                         default=None,
                         help="Route requests to "
                              "make per task, "
                              "priced per 1,000 on "
                              "top of chat tokens "
                              "($5 per 1,000 by "
                              "default)")
    p_batch.add_argument("--places-searches", type=int,
                         default=None,
                         help="Places searches to "
                              "make per task, "
                              "priced per 1,000 on "
                              "top of chat tokens "
                              "($32 per 1,000 by "
                              "default)")
    p_batch.add_argument("--phone-lookups", type=int,
                         default=None,
                         help="Paid phone number "
                              "lookups to make per "
                              "task, priced per "
                              "lookup on top of chat "
                              "tokens ($0.008 by "
                              "default)")
    p_batch.add_argument("--proxy-gb", type=float,
                         default=None,
                         help="Gigabytes of "
                              "residential proxy "
                              "traffic to use per "
                              "task, priced per GB "
                              "on top of chat "
                              "tokens ($8 by "
                              "default)")
    p_batch.add_argument("--meeting-bot-minutes", type=float,
                         default=None,
                         help="Minutes a meeting "
                              "recording bot will "
                              "record per task, "
                              "priced per hour on "
                              "top of chat tokens "
                              "($0.50 by default)")
    p_batch.add_argument("--screenshot-captures", type=int,
                         default=None,
                         help="Hosted screenshots "
                              "to capture per task, "
                              "priced per 1,000 on "
                              "top of chat tokens "
                              "($8.50 per 1,000 by "
                              "default)")
    p_batch.add_argument("--pdf-documents", type=int,
                         default=None,
                         help="Hosted PDF documents "
                              "to render per task, "
                              "priced per 1,000 on "
                              "top of chat tokens "
                              "($7.80 per 1,000 by "
                              "default)")
    p_batch.add_argument("--weather-calls", type=int,
                         default=None,
                         help="Paid hosted weather "
                              "API calls to make per "
                              "task, priced per 1,000 "
                              "on top of chat tokens "
                              "($1.50 per 1,000 by "
                              "default)")
    p_batch.add_argument("--fx-calls", type=int,
                         default=None,
                         help="Paid hosted exchange-"
                              "rate API calls to make "
                              "per task, priced per "
                              "1,000 on top of chat "
                              "tokens ($1.20 per "
                              "1,000 by default)")
    p_batch.add_argument("--ip-lookups", type=int,
                         default=None,
                         help="Paid hosted IP "
                              "geolocation lookups "
                              "to make per task, "
                              "priced per 1,000 on "
                              "top of chat tokens "
                              "($0.30 per 1,000 by "
                              "default)")
    p_batch.add_argument("--news-calls", type=int,
                         default=None,
                         help="Paid hosted news "
                              "API calls to make "
                              "per task, priced per "
                              "1,000 on top of chat "
                              "tokens ($2.50 per "
                              "1,000 by default)")
    p_batch.add_argument("--captcha-solves", type=int,
                         default=None,
                         help="Successful hosted "
                              "CAPTCHA solves to "
                              "make per task, priced "
                              "per 1,000 on top of "
                              "chat tokens ($0.80 per "
                              "1,000 by default)")
    p_batch.add_argument("--market-data-calls", type=int,
                         default=None,
                         help="Paid hosted market "
                              "data API calls to make "
                              "per task, priced per "
                              "1,000 on top of chat "
                              "tokens ($0.50 per 1,000 "
                              "by default)")
    p_batch.add_argument("--egress-gb", type=float,
                         default=None,
                         help="Paid gigabytes to "
                              "send out of a cloud "
                              "account to the "
                              "internet per task, "
                              "priced per GB on top "
                              "of chat tokens ($0.09 "
                              "per GB by default)")
    p_batch.add_argument("--function-gb-seconds",
                         type=float, default=None,
                         help="Paid serverless "
                              "function GB-seconds "
                              "per task, priced per "
                              "1M GB-seconds on top "
                              "of chat tokens "
                              "($16.666667 per 1M "
                              "by default)")
    p_batch.add_argument("--storage-gb-months",
                         type=float, default=None,
                         help="Paid object storage "
                              "GB-months per task, "
                              "priced per GB-month "
                              "on top of chat tokens "
                              "($0.023 per GB-month "
                              "by default)")
    p_batch.add_argument("--api-gateway-requests",
                         type=int, default=None,
                         help="Paid API gateway "
                              "requests per task, "
                              "priced per 1M "
                              "requests on top of "
                              "chat tokens "
                              "($3.50 per 1M by "
                              "default)")
    p_batch.add_argument("--queue-requests",
                         type=int, default=None,
                         help="Paid message queue "
                              "requests per task, "
                              "priced per 1M "
                              "requests on top of "
                              "chat tokens "
                              "($0.40 per 1M by "
                              "default)")
    p_batch.add_argument("--log-gb",
                         type=float, default=None,
                         help="Paid gigabytes of "
                              "logs per task, "
                              "priced per GB on "
                              "top of chat tokens "
                              "($0.50 per GB by "
                              "default)")
    p_batch.add_argument("--db-write-units",
                         type=int, default=None,
                         help="Paid database "
                              "write request "
                              "units per task, "
                              "priced per 1M "
                              "units on top of "
                              "chat tokens "
                              "($0.625 per 1M by "
                              "default)")
    p_batch.add_argument("--db-read-units",
                         type=float, default=None,
                         help="Paid database "
                              "read request "
                              "units per task, "
                              "priced per 1M "
                              "units on top of "
                              "chat tokens "
                              "($0.125 per 1M by "
                              "default)")
    p_batch.add_argument("--dns-queries",
                         type=int, default=None,
                         help="Paid DNS "
                              "queries per task, "
                              "priced per 1M "
                              "queries on top of "
                              "chat tokens "
                              "($0.40 per 1M by "
                              "default)")
    p_batch.add_argument("--event-bus-events",
                         type=int, default=None,
                         help="Paid billed "
                              "events per task, "
                              "priced per 1M "
                              "events on top of "
                              "chat tokens "
                              "($1.00 per 1M by "
                              "default)")
    p_batch.add_argument("--push-notifications",
                         type=int, default=None,
                         help="Paid mobile "
                              "push notifications "
                              "per task, priced "
                              "per 1M "
                              "notifications on "
                              "top of chat tokens "
                              "($0.50 per 1M by "
                              "default)")
    p_batch.add_argument("--waf-requests",
                         type=int, default=None,
                         help="Firewall-"
                              "inspected web "
                              "requests per "
                              "task, priced per "
                              "1M requests on "
                              "top of chat tokens "
                              "($0.60 per 1M by "
                              "default)")
    p_batch.add_argument("--workflow-transitions",
                         type=int, default=None,
                         help="Paid workflow "
                              "state transitions "
                              "per task, priced "
                              "per 1M transitions "
                              "on top of chat "
                              "tokens ($25.00 "
                              "per 1M by "
                              "default)")
    p_batch.add_argument("--storage-write-requests",
                         type=int, default=None,
                         help="Object storage "
                              "write requests "
                              "per task, priced "
                              "per 1M requests "
                              "on top of chat "
                              "tokens ($5.00 "
                              "per 1M by "
                              "default)")
    p_batch.add_argument("--storage-read-requests",
                         type=int, default=None,
                         help="Object storage "
                              "read requests "
                              "per task, priced "
                              "per 1M requests "
                              "on top of chat "
                              "tokens ($0.40 "
                              "per 1M by "
                              "default)")
    p_batch.add_argument("--function-requests",
                         type=int, default=None,
                         help="Serverless "
                              "function requests "
                              "per task, priced "
                              "per 1M requests "
                              "on top of chat "
                              "tokens ($0.20 "
                              "per 1M by "
                              "default)")
    p_batch.add_argument("--cdn-requests",
                         type=int, default=None,
                         help="CDN viewer "
                              "requests "
                              "per task, priced "
                              "per 1M requests "
                              "on top of chat "
                              "tokens ($1.00 "
                              "per 1M by "
                              "default)")
    p_batch.add_argument("--load-balancer-hours",
                         type=int, default=None,
                         help="Whole billed "
                              "load balancer "
                              "hours per task, "
                              "priced per hour "
                              "on top of chat "
                              "tokens ($0.0225 "
                              "per hour by "
                              "default)")
    p_batch.add_argument("--nat-gateway-hours",
                         type=int, default=None,
                         help="Whole billed "
                              "NAT gateway "
                              "hours per task, "
                              "priced per hour "
                              "on top of chat "
                              "tokens ($0.045 "
                              "per hour by "
                              "default)")
    p_batch.add_argument("--public-ipv4-hours",
                         type=int, default=None,
                         help="Whole billed "
                              "public IPv4 "
                              "address-hours "
                              "per task, priced "
                              "per hour on top "
                              "of chat tokens "
                              "($0.005 per hour "
                              "by default)")
    p_batch.add_argument("--vpn-connection-hours",
                         type=int, default=None,
                         help="Whole billed "
                              "VPN connection-"
                              "hours per task, "
                              "priced per hour "
                              "on top of chat "
                              "tokens ($0.05 "
                              "per hour by "
                              "default)")
    p_batch.add_argument("--vpc-endpoint-hours",
                         type=int, default=None,
                         help="Whole billed "
                              "interface VPC "
                              "endpoint-AZ-hours "
                              "per task, priced "
                              "per hour on top "
                              "of chat tokens "
                              "($0.01 per hour "
                              "by default)")
    p_batch.add_argument(
        "--transit-gateway-attachment-hours",
        type=int, default=None,
        help="Whole billed transit gateway "
             "attachment-hours per task, "
             "priced per hour on top of chat "
             "tokens ($0.05 per hour by "
             "default)")
    p_batch.add_argument("--eks-cluster-hours",
                         type=int, default=None,
                         help="Whole billed managed "
                              "Kubernetes cluster-hours "
                              "per task, priced per hour "
                              "on top of chat tokens "
                              "($0.10 per hour by "
                              "default)")
    p_batch.add_argument("--secret-months",
                         type=float, default=None,
                         help="Billed stored "
                              "secret-months per task, "
                              "priced per month on top "
                              "of chat tokens ($0.40 "
                              "per month by default)")
    p_batch.add_argument("--kms-key-months",
                         type=float, default=None,
                         help="Billed KMS "
                              "key-months per task, "
                              "priced per month on top "
                              "of chat tokens ($1.00 "
                              "per month by default)")
    p_batch.add_argument("--hosted-zone-months",
                         type=int, default=None,
                         help="Whole billed DNS "
                              "hosted zone-months per "
                              "task, priced per month "
                              "on top of chat tokens "
                              "($0.50 per month by "
                              "default)")
    p_batch.add_argument("--volume-gb-months",
                         type=float, default=None,
                         help="Billed block volume "
                              "GB-months per task, "
                              "priced per GB-month on "
                              "top of chat tokens "
                              "($0.08 per GB-month by "
                              "default)")
    p_batch.add_argument("--snapshot-gb-months",
                         type=float, default=None,
                         help="Billed disk snapshot "
                              "GB-months per task, "
                              "priced per GB-month on "
                              "top of chat tokens "
                              "($0.05 per GB-month by "
                              "default)")
    p_batch.add_argument("--file-storage-gb-months",
                         type=float, default=None,
                         help="Billed shared file "
                              "storage GB-months per "
                              "task, priced per "
                              "GB-month on top of chat "
                              "tokens "
                              "($0.30 per GB-month by "
                              "default)")
    p_batch.add_argument("--registry-storage-gb-months",
                         type=float, default=None,
                         help="Billed container "
                              "registry storage "
                              "GB-months per task, "
                              "priced per GB-month on "
                              "top of chat tokens "
                              "($0.10 per GB-month by "
                              "default)")
    p_batch.add_argument("--data-residency", action="store_true",
                         help="Price every task with inference "
                              "pinned to one geography at "
                              "data_residency_multiplier, 1.1x "
                              "by default")
    p_batch.add_argument("--dry-run", action="store_true",
                         help="Print the routing decisions without logging them")
    p_batch.add_argument("--config", default=DEFAULT_CONFIG)
    p_batch.add_argument("--log", default=DEFAULT_LOG)
    p_batch.set_defaults(func=cmd_route_batch)

    p_stats = sub.add_parser("stats", help="Show routing totals and savings")
    p_stats.add_argument("--json", action="store_true",
                         help="Print the summary as one JSON object")
    p_stats.add_argument("--config", default=DEFAULT_CONFIG)
    p_stats.add_argument("--log", default=DEFAULT_LOG)
    p_stats.set_defaults(func=cmd_stats)

    p_export = sub.add_parser(
        "export", help="Dump the routing log as CSV"
    )
    p_export.add_argument("--format", choices=["csv"], default="csv",
                          help="Output format (only csv for now)")
    p_export.add_argument("--log", default=DEFAULT_LOG)
    p_export.add_argument("--out", default=None,
                          help="Write to this file instead of stdout")
    p_export.set_defaults(func=cmd_export)

    p_models = sub.add_parser("models", help="List configured models and prices")
    p_models.add_argument("--config", default=DEFAULT_CONFIG)
    p_models.set_defaults(func=cmd_models)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
