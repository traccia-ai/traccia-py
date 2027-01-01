# Changelog

All notable changes to the Traccia Python SDK (`pip install traccia`) are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/). Dates are the PyPI publish date (UTC).

## [Unreleased]

### Added
- OpenAI `chat.completions.create` and Anthropic `messages.create` calls whose client points at the Traccia Gateway (`https://gateway.traccia.ai`, or a self-hosted gateway set with `init(gateway_url=...)` or `TRACCIA_GATEWAY_URL`) are left to the Gateway, which records and checks them. Before, the SDK also recorded its own span and ran its own policy check, so each call appeared twice and was checked twice. The SDK now sends such a call with `traceparent` / `tracestate` from the current span and the run's session, user and environment as `traccia_*` baggage, so the Gateway's span sits inside your trace. Inside a run (a current span), these calls still count towards the run's guardrail summary, with the request and reply details the SDK's own span would have carried, so its missing and detected categories (a provider content filter or refusal, for example) are the same as for a direct call. A finding from such a call is listed on the run's root span and points at the span the call was made in, since the call has no SDK span of its own. A call made outside any run has no summary of its own, as it has no SDK span. Only the Gateway's checks apply to these calls: SDK-only policies that read the call's prompt or retrieved context, such as Prompt Pin, no longer run on them. A policy block now comes back as the Gateway's HTTP error from the provider client, not `AgentBlockedError`. OpenAI Responses and Gemini Interactions calls are unchanged, since the Gateway does not proxy them

### Fixed
- OpenAI Responses spans record earlier assistant messages sent back as the SDK's own objects, as in `input += response.output`. Before, only dict input items were recorded, so those replies were missing from `llm.prompt` and `llm.openai.input`
- Anthropic Messages spans record the request as `llm.prompt`: the system prompt and the text of each message, one `role: text` line each, as OpenAI and Groq spans do. Before, Claude calls recorded no prompt, so a trace showed the reply without the question, and the run's guardrail summary did not count the call as handling user text. When the SDK sees no usage for a call, as for a failed call or `with_raw_response`, its input tokens and their cost are now estimated from the prompt, as for OpenAI. Streamed calls are unchanged
- Anthropic Messages spans record the reply text as `llm.completion`, joining the reply's text blocks and leaving out tool-use and thinking blocks, as OpenAI, Groq and Gemini spans already do. Before, Claude calls recorded usage and `llm.stop_reason` but no reply, so guardrail checks that read `llm.completion` and completion token estimates saw no output
- A UTF-8 byte order mark, as Windows PowerShell 5.1 writes it, is accepted in a TOML config file, in a `.env` read by the SDK, and in a `.env` read by the CLI with or without python-dotenv. Before, `init()` raised `ConfigError` for such a `traccia.toml`, and the variable on the first line of `.env` was ignored
- Every span carries `session.id` and `user.id`, read when the span starts, and `set_session_id()` / `set_user_id()` called after `init()` apply to the spans that start after the call. Before, both ids were only resource attributes fixed by `init()`, so the dashboard, which reads a trace's session from its spans, showed no session, and the setters changed nothing sent to Traccia (only the file exporter read them again). Ids passed as span attributes are kept
- `extract_parent_context()` / `extract_trace_context()` / `extract_traceparent()` find an incoming `traceparent` whatever case the header name has (`Traceparent`, `TRACEPARENT`). Before, only the all-lowercase spelling was read, so a server span started from headers such as Flask's `dict(request.headers)` began a new trace instead of continuing the caller's. `tracestate` was already read case-insensitively
- Gemini costs include thinking tokens, which Google bills at the output rate. Before, `llm.cost.usd`, the cost metric and the amount settled with Spend Cap counted only the visible output, so calls to thinking models came out several times too low (#46)
- `load_prompt()` and the dataset and scorer names given to `evaluate()` are encoded in the request URL, as in the Node SDK. Before, a name with `#`, `?` or `/` asked the server for another name: `load_prompt("C# review", version=3)` requested the prompt `C` and dropped the version
- Experiment ids (`--baseline-experiment`) and dataset ids used to fetch items are encoded in the request URL as well. Before, an id holding `#`, `?`, `%` or `/` asked the server for a different resource
- With `max_spans_per_second` set, a span over the limit is dropped at once when the next token is more than `max_block_ms` away. Before, the thread that ended the span slept in 1 ms steps for the whole `max_block_ms` (100 ms by default) and then dropped the span anyway. A span whose token is due within `max_block_ms` now sleeps once until then instead of waking every millisecond
- OpenAI Responses calls that pass `input` as messages with `input_text` parts record the prompt text in `llm.prompt` and `llm.openai.input`, and so do earlier assistant replies sent back as `output_text` parts. Before, only parts of type `text` were read, which the Responses API does not use, so the prompt was missing from the span
- `redact_pii` masks US phone numbers written as `(415) 555-2671`, `415 555 2671` or `+14155552671`. Before, only `415-555-2671`, `415.555.2671` and `4155552671` were masked.
- Guardrail detection reports Claude responses that Anthropic's safety classifiers stopped (`stop_reason: "refusal"`). Before, it looked only for `content_filter` and `content_filtered`, which the Messages API does not send, so these blocks were missing from the findings and the summary.
- OpenAI and Groq chat spans record messages passed as SDK objects, such as `resp.choices[0].message` appended to the history in a tool-calling loop. Before, `llm.prompt` and the recorded messages left those turns out, and an OpenAI call whose dict messages had no content (or that had none) raised `AttributeError` before the request was sent
- OpenAI chat calls given `messages` as a generator send those messages. Before, tracing read the generator first and the request went out with an empty list
- `@observe(as_type="llm", skip_args=["messages"])` (or `["prompt"]`) no longer records the skipped argument as `llm.prompt`. Before, only the attribute named after the argument was left out
- Calls without provider usage or a known tokenizer count each Chinese character and Japanese kana when tokens are estimated. Before, the text was split at spaces, so a whole Chinese or Japanese paragraph counted as a few tokens and `llm.cost.usd` came out close to zero.
- Estimated token counts treat text that spells a tokenizer special token, such as `<|endoftext|>`, as ordinary text. Before, tiktoken raised on it and the estimate fell back to counting words, so the tokens and cost of a prompt or completion that mentions one came out too low

## [0.1.38] - 2026-12-23

### Added
- `init(check_outbound_http=True)` (or `TRACCIA_CHECK_OUTBOUND_HTTP=1`) checks every outbound HTTP request sent inside `@govern` against your policies before it is sent, so an Environment Boundary policy can stop an agent outside production from calling a production URL. Each redirect hop is checked (`requests`, and `httpx` sync and async). A deny raises `AgentBlockedError` and a held approval `ApprovalPending` before anything is sent. The SDK's own requests to Traccia (policy checks, settle, OTLP export, prompt and eval runtime) are not checked; your code's requests are, even to the Traccia host. An approval binds to the request's method, URL and body; a body sent as a stream cannot be verified, so its approval is never reused (send the body as `bytes` or `str` to retry an approved call). `patch_status()` (`traccia.governance.outbound_http_status`) shows which clients are checked. Off by default

### Changed
- After a policy check, the SDK sends the check's `reservation_id` back when it settles the call, so Traccia adjusts the reservation that check made
- Bundled prices are built from LiteLLM commit `2374210` (5,713 models)

### Fixed
- `AsyncOpenAI().chat.completions.create()` and `OpenAI().responses.create()` are traced. Before, only the sync chat and async Responses clients got a span, so calls on the other two recorded no tokens or cost (#116).
- With no API key, `init()` no longer sends spans or metrics to Traccia. Before, it posted them to `https://api.traccia.ai` with no `Authorization` header, so prompt and completion text left the machine, the export failed after several retries, and the run printed export errors. Now traces stay local (console or file exporter, if enabled) and one warning says how to set `TRACCIA_API_KEY`. A custom endpoint, such as a local collector or Jaeger, still gets spans without a key
- The process no longer prints `shutdown can only be called once` at exit when metrics are enabled
- The policy check sends an `input_tokens` estimate when `input=` is a list, the usual OpenAI Responses API form, counting messages, tool calls and tool results. Before, it sent none, so Spend Cap checked the call without its prompt size.
- `load_prompt` without an API key no longer reads the prompt cache or fetches: the `fallback` applies, or `PromptFetchError` is raised. Before, a key that appeared between the lookup and the fetch let that workspace's prompt be cached under the no-key entry and later served to no-key calls
- The `gen_ai.client.operation.cost` metric recorded by the LangChain and CrewAI integrations uses the active price table, so it includes `pricing_override` like span costs do. Before, a model priced only by an override had no cost metric, and an overridden model was recorded at the old price
- LangChain spans and metrics now use token counts from `AIMessage.usage_metadata` and streamed message chunks when result-wide usage is missing. This keeps provider-reported counts and costs accurate, including zero-token responses (#117).
- The `gen_ai.client.operation.cost` metric recorded by the LangChain and CrewAI integrations uses the active price table, so it includes `pricing_override` like span costs do. Before, a model priced only by an override had no cost metric, and an overridden model was recorded at the old price
- An `init()` without `prompt_api_base` (and no `TRACCIA_PROMPT_API_BASE`) clears the prompt-runtime override set by an earlier `init()` that did not start tracing, so `load_prompt()` derives the host from the new endpoint instead of sending the new API key to the old prompt host. `configure_prompts(prompt_api_base=None)` now clears the override too; leaving `prompt_api_base` out keeps it
- `requests` calls no longer change the `headers` dict you pass in. Before, the SDK added its `traceparent` header to your dict, so a dict reused across calls carried an old trace's header
- `traccia config init` writes the config file again. Before, it stopped with a `KeyError`
- The eval CLI's failure summary names the results file when it is given as `--output=PATH`, and ignores an `--output` after `--`
- `suppress_missing` accepts `GuardrailCategory` members as well as their names. Before, a member was ignored and the warning still showed

## [0.1.37] - 2026-12-18

### Added
- Idempotent tools: `@govern(as_type="tool", idempotent=True)` gives each call a stable key built from the agent, the tool name and its arguments (narrow it with `key_fields`, `key_types` and `key_extra`; share it across agents with `idempotency_scope="workspace"`). With an Idempotency Required policy in Block, a repeat of a finished call raises `IdempotencyRepeat` (`already_done` is True), a repeat while the first call is still running waits up to `in_flight_wait_s` and is then denied as in flight, and a repeat after a failure that may have happened is held until someone clears it in Traccia. The idempotency options are taken by `@govern(as_type="tool", ...)` only; `@observe` raises `TypeError` for them
- `traccia.idempotency_key()` returns the running call's key. Pass it downstream (for example as a payment provider's `Idempotency-Key`) so a duplicate is dropped there too. An approval webhook carries the same key as `idempotency_key`
- Raise `traccia.DefiniteFailure` from a tool, or list errors in `release_on`, when a call surely did not happen, so a retry runs at once. `release_unconfirmed=True` lets any retry run with the same key
- Inside a `@govern` run, a tool listed on the dashboard's Idempotency Required policy is idempotent with the dashboard's settings (key fields, scope, key types, retry after an unclear failure), even if its code does not mark it. Dashboard settings override the code's; code-only options (`key_extra`, `release_on`, `unconfirmed_on`, `in_flight_wait_s`) are kept. A call missing a dashboard key field is unkeyable (logged once per tool)
- The agent status request sends `X-Traccia-Caps: idempotency_tools`
- A tool marked idempotent in code says so in its check (`in_code`) and span (`tool.idempotent_in_code`), so a policy with no tool list keeps judging it
- The `contains` and `exact_match` scorers take `normalize_unicode` in their config (default `False`). When it is set, the output and the expected text have curly quotes and primes mapped to ASCII quotes and are then NFKC-normalized before they are compared (mapping first keeps a double prime `″` a `"`, where NFKC alone would make it two single primes). Models often write `don’t` with a curly apostrophe or `4 pm` with a narrow no-break space; without the option, an expected `don't` or `4 pm` is not found and a correct answer fails. `case_sensitive` still applies after it

### Changed
- A `@govern(as_type="tool")` tool called inside a `@govern` run joins that run (agent, fail mode, dashboard settings) instead of checking the agent status again, unless it sets its own `agent_id`, `policy_fail_mode` or `fail_open`
- `check_agent_status()` called by your code no longer changes the current run's dashboard settings
- Bundled prices are built from LiteLLM commit `e0e5fac` (5,647 models)

### Fixed
- Spans enriched for governance now get `governance.integrity_hash`. Before, formatting the string trace and span IDs raised an error and the hash was silently left out
- A `max_spans_per_second` below 1 no longer drops every span.
- `load_prompt()` no longer returns a prompt cached from another backend or workspace (TRC-290). The prompt cache is keyed by the prompt-runtime base URL and a fingerprint of the API key, never the key itself, so changing `prompt_api_base`, the traces endpoint, the API key, or the `TRACCIA_*` environment variables fetches from the new backend instead of serving the previous one's template, and a failed fetch never falls back to another backend's last good copy. A background refresh of a stale prompt fetches from the backend it was cached for. `stop_tracing()` clears the prompt cache and forgets the `prompt_api_base` override, so a later `init()` without one derives the base from its own endpoint
- OpenAI Agents SDK spans start and end at the times the Agents SDK recorded (`started_at`, `ended_at`) instead of when Traccia's callback ran, and agent and generation duration metrics use those times too (TRC-294). When the Agents SDK leaves out one of the two times, the span lasts as long as the time between its start and end callbacks, so a recorded start is never paired with a callback time. A span never starts before its parent or ends before it starts, and the run's root span ends no earlier than its last span. Each span records `agents.trace_id`, `agents.span_id` and `agents.parent_id`, and the root span records `agents.group_id` when set. `Tracer.start_span()` takes `start_time_ns` and `Span.end()` takes `end_time_ns` for spans that record work timed elsewhere

## [0.1.36] - 2026-11-28

### Fixed
- An exception is exported as one `exception` span event per occurrence. Before, an exception that escaped `@observe()` (sync or async), an instrumented call (requests, OpenAI, Anthropic, Gemini, Groq, LangChain, CrewAI), an explicit `trace(...)`, or `SpanScope.end(error)` after the caller had already recorded it was exported twice, and `TracciaSpanAdapter.record_exception` always exported two events. A span's exit no longer records an exception that was already recorded on it; explicit `record_exception` calls always record, so the same exception recorded in two attempts is still two events. Spans already exported keep their duplicate events
- A span used as a context manager (sync or async) now records an exception whose truth value is `False` (a custom `__bool__` or `__len__`). Before, it escaped the span with no `exception` event.

## [0.1.35] - 2026-11-21

### Added
- Groq chat completions are traced, sync and async, including `stream=True`. A streamed call's span stays open until the stream is read to the end, closed, or garbage collected. Read to the end, it records the full completion, token usage, and cost
- A streamed call settles for the agent that made it, even if the stream is read under another `run_identity` or after it exits. Cancellation (`asyncio.CancelledError`) and `KeyboardInterrupt` end the span with an error; the governance reservation is released if nothing was received yet, otherwise an estimate of what was received is charged
- A stream that fails or is cancelled keeps the text received so far on its span. A stream dropped without being finished is finalized (span ended, request aborted, settled) on a background thread, never inside garbage collection, which can run while the thread holds a lock that finalizing needs, such as the HTTP connection pool's
- A Groq stream dropped without being finished or closed has its request aborted, so Groq stops generating it, and is charged its reservation unless Groq reported usage. A stream stopped with `break` and then closed still settles an estimate of what was streamed
- A Groq call settled from an estimate (no usage reported) is priced locally like reported usage, so a pricing override applies to it
- A Groq call with output but no reported usage (a stream stopped, closed, or failed partway, or a response without usage) records the estimated token counts it is charged on its span, with `llm.usage.source` set to `estimated`, so the span's cost matches the charge. Reasoning and tool call arguments count as output. A stream dropped unfinished or still open at shutdown is charged its reservation, but its span records the same estimate of what it produced
- `stop_tracing()` and interpreter exit end and settle Groq calls still in flight (open streams, requests not yet returned): charged their reported usage, or their reservation when it is unknown, within the `stop_tracing(flush_timeout=...)` limit (10 seconds by default). Their spans end with `llm.interrupted` set to `shutdown`. A call the Spend Cap reserved budget for is also stopped (its stream's request aborted), which bounds what Groq bills against the reservation; a call with nothing reserved is left running for whoever reads it, and is stopped if its stream is dropped later. The same applies to a stream returned afterwards by a request that was still in flight. This work runs on its own thread, so `stop_tracing()` called from a signal handler that interrupted an HTTP request does not deadlock. An async stream is stopped on its event loop, also when `stop_tracing()` runs on another thread. A call still in its policy check is settled once the check returns: `stop_tracing()` waits for it within the limit, and a check that returns later settles the reservation it made then
- A Groq call settles with the API key, endpoint, and agent of its policy check, so a settle that runs after `stop_tracing()` (a stream read later, or a settle still in the background) is not skipped
- Calls made through `with_raw_response` are traced, also with `stream=True`: the stream returned by `.parse()` records the completion and token usage. A call made through `with_streaming_response`, whose body you read yourself, ends its span when the call returns and is charged its reservation
- `BatchSpanProcessor` takes `shutdown_timeout_millis` (default 30000), and `shutdown(timeout=...)` (seconds) overrides it for one call. `shutdown()` waits that long for exports and for the exporter's own `shutdown()`, which runs on the worker after the final export, and returns by then even if one of them blocks. If an export is still running, the exporter is not closed under it: the worker exports the rest of the queue, then closes it. If the time runs out between exports, the rest of the queue is dropped (and logged) and the exporter is closed. An exporter `shutdown()` still running at the deadline finishes in the background. `shutdown()` called from inside an export (an exporter stopping tracing) closes the exporter once that export returns, and a `shutdown()` that finds shutdown already under way waits for it too, up to the same deadline. So does the exit hook, even after such a `stop_tracing()`
- Enrichment processors can implement `on_ended(span)`, called by `Span.end()` after the span is ended. A processor that wraps `BatchSpanProcessor` and forwards only `on_end()` still works: its spans are queued by the next flush
- `traccia pricing status` shows the LiteLLM commit the prices were built from, and cost spans record it as `llm.pricing.source_ref`

### Changed
- **Breaking:** `init()` no longer starts a root trace by default (`auto_start_trace` now defaults to `False`). Each top-level call (an `@observe` or `@govern` function, or a span, with no active parent) starts its own trace, as in OpenTelemetry, Langfuse, LangSmith and Braintrust. Before, spans started where `init()` ran (in practice every request of a service) joined one trace that ended only at exit. Per-trace summaries and totals (duration, cost, guardrail summary) are now per call. To keep one trace per run, wrap the work in `with traccia.trace("name"):`, or opt back in with `init(auto_start_trace=True)`, `auto_start_trace = true` in `traccia.toml`, or `TRACCIA_AUTO_START_TRACE=true`
- `TRACCIA_AUTO_START_TRACE` and `TRACCIA_AUTO_TRACE_NAME` apply without a config file too, including from `.env` on the first `init()`; before, they were read only when a `traccia.toml` was found, and `.env` was loaded after they were read
- The OpenAI Agents SDK integration opens one Traccia root span per Agents trace (named after the workflow) and parents each agent, tool, generation and handoff span to its Agents parent, so a run is one trace. Before, it relied on the auto-started root and its spans were otherwise separate traces
- The LangChain callback opens a `chain.langchain.run` span for each top-level chain invocation and puts its LLM calls inside it, so an invocation is one trace. The span is current while the chain runs, also in async chains, so `@observe` functions and instrumented provider calls inside it join that trace. LangChain ends an async chain in another task, where the span cannot be made non-current again; Traccia then skips it, as a parent, in `traccia.get_current_span()` (and so in policy-check correlation and outgoing trace headers), so the next invocation in the same coroutine is a new trace (or joins your enclosing span), however many times it runs. Nested runnables get no span of their own
- `stop_tracing()` leaves an exporter passed to `start_tracing(exporter=...)` open; shutting it down is up to the caller. `stop_tracing()` exports what is queued as part of shutting the batch processor down, bounded by `flush_timeout` when it is given (otherwise by the processor's shutdown timeout)
- `traccia pricing refresh` downloads Traccia's reviewed pricing snapshot (the file the SDK ships, from traccia-py `main`) when the Traccia platform is unavailable, or always with `--source upstream`, instead of LiteLLM's raw price list. A download that fails the sanity check (too few models, key models unpriced, a price that is not a finite number of 0 or more) is not saved, and a platform response with an invalid price falls back to that snapshot. Models LiteLLM no longer lists keep their last known price, as in the bundled snapshot
- Bundled prices are built from LiteLLM commit `6245f94` (5,320 models). They are now refreshed and reviewed in each release instead of being downloaded while the release is built

### Fixed
- OpenAI Responses spans record the response text as `llm.completion` and a `llm.finish_reason` (TRC-282). The text was read from the wrong part of `output` (parts of type `text` instead of the `output_text` parts inside `message` items), so a real response recorded no completion. `llm.completion` now matches the SDK's `response.output_text`, or the refusal text when the model only refused. `llm.finish_reason` uses the Chat Completions values: `stop`, `tool_calls` when the response ends with a function or custom tool call, `length` when `max_output_tokens` cut it off, and `content_filter`, which now reaches the provider content-filter guardrail finding as it does for Chat. Failed, cancelled and in-progress responses get no finish reason; `llm.response.status` still records them
- `init(auto_start_trace=False)` and `init(auto_trace_name=...)` take effect when a `traccia.toml` is present; before, the config file's default (`True` / `"root"`) won over the argument. Not passed, they are still taken from the config file
- The root span that `init()` starts is ended and exported at interpreter exit, `stop_tracing()`, `end_auto_trace()` and `trace()`. Before, it was never ended, so spans pointed to a parent that never arrived and the dashboard showed several roots in one trace. At exit, LLM calls still in flight are settled first, so they end inside it, and this also holds after `stop_tracing()` and a second `init()`
- Ending the auto-started root from another thread or asyncio task, or while one of its children is the active span, no longer logs a context error or drops that child. The ended root is never used as a parent again; spans started where it is still current begin a new trace
- Spans exported through the console or file exporter (`BatchSpanProcessor`) are no longer lost when the queue is flushed while they are still ending. At shutdown, the final export also waits, up to the shutdown timeout, for spans whose `end()` had reached the batch processor when shutdown started. A span that reaches it later, even one whose `end()` was still in an earlier processor, is not exported
- `stop_tracing()` shuts down the exporters the SDK created, after their last export, and never exports from two threads at once
- `stop_tracing()` no longer raises `TypeError` with `max_spans_per_second` set, and `force_flush()` reaches the batch processor behind the rate limiter
- `BatchSpanProcessor` keeps exporting on schedule after an export raises a `BaseException` such as `asyncio.CancelledError`; before, its worker thread stopped
- `BatchSpanProcessor` works in a process forked after `start_tracing()`: the child exports its own spans on schedule, on `force_flush()` and at shutdown. Starting, ending and exporting spans in the child does not hang when the fork lands while another thread holds a lock they take (the batch processor's, the rate limiter's, the file exporter's, the guardrail detector's, the tracer provider's, or the policy evidence store's). Spans queued before the fork are exported by the parent only
- A policy `clamp_max_tokens` now sets the token cap the provider API takes: `max_output_tokens` for OpenAI Responses and in Gemini's `generation_config`, `max_completion_tokens` or `max_tokens` (whichever the request used) for OpenAI Chat, `max_tokens` for Anthropic. It used to always add `max_tokens`, which Responses and Gemini reject and which left an existing cap untouched. The policy check also sees that cap. Chat requests without a cap get `max_completion_tokens`, since OpenAI reasoning models reject `max_tokens`. A parameter passed as OpenAI's `NOT_GIVEN` or `omit` (as `chat.completions.stream()` does) counts as not set. A Gemini call made with `request=` is checked with that request's model and cap, and a reshape is applied to a copy of the request; if the request cannot be reshaped (an agent interaction, or an unknown request type), the call is blocked

## [0.1.34] - 2026-11-03

### Changed
- **Policy checks block by default when Traccia gives no answer** (TRC-342). A `@govern` status check or policy check that times out, fails to connect, gets a 5xx or gets an invalid answer now follows your policy fail mode from Traccia (**Settings → Policy Enforcement**, organization or workspace), and blocks when none is set. Before, it allowed the call unless `fail_open=False`. To keep calls running during an outage, choose Allow in that setting, or pass `init(policy_fail_mode="open")`
- The setting arrives with the agent-status answer at the start of each run and with each policy check, with no extra requests. It is kept for 10 minutes after the last answer that carried it. A newer setting wins over an older, slower answer; an answer without the fields keeps the current setting
- A 401/403 from Traccia raises `AgentBlockedError` (`invalid_api_key` / `permission_denied`) whatever the fail mode, and refuses checks already on their way
- A missing API key, endpoint or agent ID under `@govern` or `check_policy()` raises `GovernanceConfigError` (a subclass of `AgentBlockedError`) instead of allowing the call
- A decision without a valid `effect` and boolean `would_have` counts as no answer
- The agent-status cache is keyed by API key, endpoint and agent, so two keys or endpoints with the same agent ID never share a status
- An agent-status answer without a known status (`allowed`, `soft_block`, `hard_block`) counts as no answer. Before, a missing or unknown status was treated as allowed
- After a 401/403 for a key, its cached agent statuses (for every agent) are not reused: the next run asks Traccia again
- Calling `init()` again forgets the remembered fail mode and applies that call's override, but keeps any 401/403 rejection, so a check sent before the rejection stays refused. Tracing is not re-initialized
- No more prefix matching: a model name that matches no pricing key after the steps above (for example a fine-tuned `gpt-4o-mini-ft-…`) gets no cost instead of the price of a model whose name it starts with

### Deprecated
- `@govern(fail_open=...)`. `True` means `policy_fail_mode="open"` and `False` means `"closed"`, for that run. Omit it to follow your Traccia setting. Passing both with different values raises `ValueError`

### Added
- `init(policy_fail_mode="open" | "closed")` and `@govern(policy_fail_mode=...)`: a local override used only when Traccia gives no answer. It never overrides a rejected key, a block, a deny or a configuration error. `policy_fail_mode` in `[governance]` of `traccia.toml` works too
- `traccia.pricing_matcher.match_model()` picks the pricing key for a model name. Names match on their base name, without the provider path (`groq/openai/gpt-oss-120b`, `models/gemini-2.5-flash`), a Bedrock region (`us.`), or a date or `-latest` suffix. When several providers list the model, the span's `llm.vendor` price wins (its key for the exact dated version first: `azure/o1-mini-2024-09-12` over `azure/o1-mini`), then the shortest key. The platform uses an identical copy, so local and platform costs agree
- Spans record `llm.pricing.match_kind` (`exact` or `base`) and `llm.pricing.provider` next to `llm.pricing.model_key`
- `compute_cost()`, `compute_cost_detail()`, and `match_pricing_model_key()` take an optional `vendor`
- `PriceMatch.ambiguous` is true when the vendor did not settle which of several providers' keys was used
- `enforce_llm_call()` takes an optional `vendor` and sends it with the policy check, so Spend Cap uses that provider's price. The OpenAI, Anthropic and Gemini integrations pass it

### Fixed
- Synchronous OpenAI chat traces record the completion text and native finish reasons again, including provider content-filter detection
- The API key and endpoint passed to `init()` are now used by policy checks, `@govern` status checks, prompts and evals, not only by tracing. Before, policy checks were skipped with `missing_credentials` and `load_prompt` raised `PromptFetchError` unless the key was also in the environment or a config file. Arguments passed to a single call still take priority
- With an API key but no endpoint, policy checks now go to the default endpoint that traces use, instead of being skipped
- Model ids with an organisation prefix (`openai/gpt-oss-120b`, `qwen/qwen3-32b` on Groq) get a cost. They previously matched no pricing key
- A model listed by several providers is priced at the calling provider's rate. `gpt-oss-120b` on a Groq span took `azure_ai/gpt-oss-120b` and now takes `groq/openai/gpt-oss-120b`
- Gemini calls (`llm.vendor` `google_gemini`) are priced at the Gemini API rate instead of Vertex AI's. A vendor matches its pricing provider family (`bedrock` also covers `bedrock_converse`), with aliases where the names differ (`google_gemini` is `gemini`)
- A dated model name uses its own dated price when the pricing table has one
- `sample_rate` now controls which traces are exported (TRC-276). Before, it had no effect and every trace was exported. Children follow their parent's decision, including a remote W3C parent, and unsampled spans are never exported
- Freshness Guard evidence (recent reads and retrievals sent with policy checks) belongs to one run: one top-level `@govern` call, with nested calls joining it (TRC-289). Two runs under the same parent trace, or two agents or keys, no longer share it, so a write cannot look fresh because of another run's read
- The `traccia` CLI no longer crashes on Windows consoles that are not UTF-8

## [0.1.33] - 2026-10-21

### Added
- `traccia eval SCRIPT --output PATH --dataset NAME` runs a task script, saves an experiment, and writes `summary.json`. Exit 0 with no pass-rate bar is Execution Only (`quality_gate` false). `--min-pass-rate` or `--max-drop` makes a Quality Gate. `--max-drop 0.05` is five percentage points. `--max-task-cost-increase`, `--max-judge-cost-increase`, and `--max-latency-increase` are relative: `0.2` is 20 percent. Evidence failures exit 3 before a low score is considered. Exit 2 is a bad command or baseline, 4 is a failed save, 5 is a summary file that could not be written.
- `local:` scorers have no definition hash, so `--max-drop` ends in `scorer_definition_unhashed` instead of a green quality gate. A renamed platform scorer still matches its baseline by scorer id. A scorer selected by id is grouped under the name on its result.
- Each Jev question is its own gate, named `{scorer}:{question}`.
- `traccia eval` sends provider API keys from the environment (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` or `GOOGLE_API_KEY`, `GROQ_API_KEY`, `TYPESAFE_API_KEY`, or `TRACCIA_PROVIDER_KEYS`) and does not write them into the summary. A task file that uses a dataclass with postponed annotations loads.
- Task cost includes OpenTelemetry attribute mappings and priced provider child spans on the SDK tracer provider.
- `create_experiment` retries a 5xx. The client-generated experiment id makes the retry safe.
- `evaluate()` keeps scorer `status`. An execution error stays `status: error` with no score, including remote platform scorers. Task cost is separate from judge cost.

### Changed
- Development status on PyPI is Production/Stable.
- Passing `prompt` without `prompt_version` or `prompt_label` still attaches the production label and writes a deprecation warning. The next SDK release removes that default. `traccia eval` does not use that default: pass `--prompt` with `--prompt-version` or `--prompt-label`.

### Fixed
- With `redact_pii=True`, span events, exceptions, arrays, and nested values are redacted before export. A nested value inherits its parent key, so `{"result": {"answer": ...}}` is redacted in the default mode. `redact_all_strings` is honored, and error status text is scrubbed.
- Span logging runs after redaction, so `enable_span_logging=True` does not print the original values.

## [0.1.32] - 2026-10-08

### Added
- `ApprovalPending` is raised when Refund Guard or Purchase Guard holds a tool for a person. It is not `AgentBlockedError`. Catch it, do not run the tool, and do not retry the check. `pending_tool_result()` is a normal tool result for frameworks that retry raised errors
- Local cost estimates price `llm.usage.cache_read_tokens` and `llm.usage.cache_write_tokens` at the model's cache read and cache write rates from the pricing snapshot. `llm.usage.prompt_tokens` is treated as uncached input
- `llm.pricing.cache_fallback` is set to `true` when a model has no cache rate and those tokens were priced at the input rate
- `compute_cost_detail()` in `traccia.processors.cost_engine` returns the cost and whether a cache fallback was used

### Fixed
- Model names without a provider prefix match provider-prefixed catalog keys (`grok-4.7` matches `xai/grok-4.7`) before prefix matching, so a shorter key such as `grok-4` no longer wins
- Spans with only cache tokens and no prompt or completion tokens now get a cost

## [0.1.31] - 2026-09-26

### Added
- `evaluate()` can grade with a saved Jev Decision scorer. Pass the key as `provider_keys={"typesafe": ...}`
- Per-question scores (`questions`) and the `unsure` flag from Jev Decision are kept on each experiment cell, so the run shows one result per question like a platform dataset run

## [0.1.30] - 2026-09-25

### Added
- Matched policy checks stamp `traccia.policy.activation` (`observe`, `warn`, or `block`) on the span
- `@govern` tool checks send the last read timestamp (`as_of` or `updated_at`) remembered from an earlier tool result, for Freshness Guard
- `@govern` tool checks send `context.customer_id` when tool arguments include `customer.id`, for Unique Customer Cap
- `@govern` LLM checks send retrieval evidence only from real `traccia.retrieval.*` span attributes (presence, and chunk count when that attribute was recorded). A missing retrieval span is not reported as zero chunks
- Prompt name, label, and version id stamped at `LoadedPrompt.compile` are attached to the following LLM policy check, including when the provider call opens its own child span

### Fixed
- `@observe` no longer treats `http.url` as a tool, so an HTTP span stays a normal span and does not run a tool policy check
- `requests` instrumentation skips tiktoken encoding downloads, so they no longer appear as HTTP spans

## [0.1.29] - 2026-09-07

### Added
- Per-call policy check under `@govern` (`governance/pep.py`): `POST /api/v1/policy/check` on instrumented LLM and tool spans (Spend Cap, Model Boundary, Loop Cap). Optional `check_policy()` for custom tools.
- `@govern` inherits `agent_id` from `init` / `TRACCIA_AGENT_ID`; pass `agent_id=` only to override
- `AgentBlockedError.decision_id`, `remaining_budget_usd`, and `reasons` on deny
- README example: instrumented OpenAI + tool observe under `@govern`
- Redaction allowlist for `traccia.policy.*` span attributes (same pattern as `traccia.prompt.*`)
- HTTP client skip for `@govern()` status/block calls, policy check/settle, and prompt-runtime fetches, matching the Node SDK

## [0.1.28] - 2026-08-18

### Added
- Gemini auto-instrumentation (`instrumentation/gemini.py`) for sync and async `client.interactions.create` in `google-genai`. Supports both SDK layouts (`Interactions` before 2.x, `GeminiNextGenInteractions` from 2.x)
- Gemini spans record `llm.vendor`, `llm.model`, `llm.interaction_id`, and `llm.response.status`, plus cost and duration metrics
- Token usage read directly from provider `total_tokens`, `total_cached_tokens`, and `total_tool_use_tokens` instead of being synthesized from input plus output
- Soft-skips when `google-genai` is not installed

### Fixed
- `start_tracing()` reads `api_key` and `endpoint` from a nested `[tracing]` section of the env config, not only from flat keys

## [0.1.27] - 2026-08-13

### Added
- `evaluate()` for offline experiments (platform dataset, local+persist, local-only)
- Eval-runtime client; local built-in scorers (`exact_match`, `contains`, `json_valid`); platform judge/code via server score
- Eval span attrs (`traccia.experiment.*`, `traccia.eval.source`, `traccia.dataset.*`) with redaction allowlist
- `result.summary()`, `result.url`, progress `N/M`, per-item error isolation, default persist and max_concurrency=10

### Fixed
- `start_tracing()` / `init()` now apply `TRACCIA_API_KEY` / `TRACCIA_ENDPOINT` from env (flat config); nested env load previously dropped Authorization on OTLP export
- `evaluate()` auto-inits tracing when needed and only attaches `trace_id` when export is configured (avoids phantom Open Trace links)
- Builtin scores now include `type` + `scorer_name`; panel label is `Task` (or `prompt=` name); cells record `latency_ms` and LLM/`judge` cost when present

## [0.1.26] - 2026-08-09

### Fixed
- `LoadedPrompt.compile` now stamps `traccia.prompt.id` on the active span (with name, version, version_id, label, is_fallback). Prompt Metrics joins prefer this id over name-only matching.
- OpenAI Agents SDK spans get the right `span.type` when it is missing: `agent.span.type` of `generation` is an LLM span, and `function` or `agent.tool.name` is a tool span

## [0.1.25] - 2026-07-16

### Added
- `load_prompt` / `prefetch_prompts` with TTL cache (~60s), stale-while-revalidate, and explicit fallback
- `{{var}}` compile helpers (`LoadedPrompt.compile`) with shared golden fixtures
- Auto span attributes `traccia.prompt.*` on compile (name, version, version_id, label, is_fallback)
- `init(prompt_cache_ttl_s=...)` / `TRACCIA_PROMPT_CACHE_TTL_S` for cache TTL
- `init(prompt_api_base=...)` / `TRACCIA_PROMPT_API_BASE` when prompt-runtime host differs from the traces host (advanced deployments only)
- Redaction allowlist so `traccia.prompt.*` identity keys are not wiped by `"prompt"` substring matching

### Fixed
- `init(auto_start_trace=True)` now attaches the auto-started root span to OTel context so child spans share one trace

## [0.1.24] - 2026-07-13

### Added
- Opt-in `compliance.frameworks: ["hipaa"]` stamps `hipaa.*` span attributes and turns redaction on by default unless explicitly disabled
- Best-effort MRN, NPI, and date-of-birth redaction heuristics (regex only, not medical NER)
- Console warnings when HIPAA mode is enabled. Ingestion is never blocked. Traccia does not sign a BAA

## [0.1.23] - 2026-07-10

### Added
- `@govern` decorator: observability plus runtime policy enforcement. Checks the platform agent-status API (`{base}/api/v1/agents/{agent_id}/status`, derived from the tracing endpoint) before each run
- `AgentBlockedError` exported from `traccia` and `traccia.governance`, raised on a hard block
- `fail_open`, `TRACCIA_AGENT_ID`, and optional `[governance]` overrides (`status_check_endpoint`, `post_block_endpoint`, `status_cache_ttl_seconds`)
- Policy status checks reuse connections, coalesce cache lookups, and send block telemetry without blocking the caller

## [0.1.22] - 2026-06-19

### Added
- `span_scope()`, `SpanScope`, `run_with_span()`, and `run_with_span_async()` for explicit span lifecycle control, so a span can stay open across async callbacks and streaming (Node SDK parity)
- `traccia.pricing_normalizer` with `normalize()` and `diff_models()`, shared by the snapshot build and the platform pricing refresh

### Changed
- `CostAnnotatingProcessor` skips spans whose `span.type` is set to anything other than `llm` (case-insensitive). Spans without `span.type` are unaffected

### Fixed
- Redaction processor moved to the `processors/` package that existing imports expect

## [0.1.21] - 2026-06-04

### Added
- Default `GovernanceEnrichmentProcessor` adds governance event metadata and integrity hashes on export
- `traccia.governance.disclosure()` records EU AI Act Art. 50 transparency evidence on the active span
- `init(compliance={...})` / `TRACCIA_COMPLIANCE_FRAMEWORKS` stamps the EU AI Act risk tier on spans when `eu_ai_act` is listed
- `init(redact_pii=True)` / `TRACCIA_REDACT_PII` registers `RedactionSpanProcessor` (email, US phone, and SSN-like patterns on sensitive attributes)
- `redact_string()` and `apply_redaction_to_span()` for manual redaction

## [0.1.20] - 2026-04-22

### Added
- Four-level pricing resolution: bundled snapshot, local cache, `TRACCIA_PRICING_OVERRIDE_JSON`, then `init(pricing_override=...)`
- Bundled `data/pricing_snapshot.json` (2,500+ models from LiteLLM, normalized to per-1K-token rates), regenerated on every release build
- `traccia pricing status`, `traccia pricing refresh` (Traccia pricing API first with ETag caching, LiteLLM fallback, `--source upstream` to force it), and `traccia pricing clear`. Cache path overridable with `TRACCIA_PRICING_CACHE_PATH`
- Per-span provenance: `llm.pricing.generated_at`, `llm.pricing.age_days`, `llm.pricing.snapshot_version`, and `llm.pricing.model_key`
- One-time staleness log per process: INFO after 7 days, WARNING after 30 days
- Process-wide `CostResolver` so span costs and the `gen_ai.client.operation.cost` metric use the same table

### Changed
- `load_pricing_with_source()` returns `(table, source, generated_at)` instead of a 2-tuple
- `AGENT_DASHBOARD_PRICING_JSON` is deprecated in favor of `TRACCIA_PRICING_OVERRIDE_JSON` (still accepted, with a one-time warning). `DEFAULT_PRICING` remains as an alias

### Fixed
- Model prefix matching prefers the longest key, so `gpt-4o` no longer resolves to `gpt-4` pricing
- `.env` is loaded from the process working directory, not the SDK package directory
- `pricing_override` passed to `init()` now applies to metrics, not only span attributes

## [0.1.19] - 2026-04-12

### Fixed
- The `guardrails` package is included in the published wheel. In 0.1.18 it was missing from the package list

## [0.1.18] - 2026-03-29

### Added
- Guardrail detection: `GuardrailDetectorProcessor`, registered automatically by `init()`, writes findings on spans with no code changes
- Three detection tiers: explicit (`guardrail_span()` or `@observe(as_type="guardrail")`), provider-native (finish and stop reasons, safety ratings), and heuristic (denial keywords in tool errors, low confidence)
- Missing-guardrail evaluation from observed capabilities, with a `guardrail.summary` on the root span
- `@observe(as_type="guardrail")` sets `guardrail.triggered` from a `bool` return value
- `traccia.guardrail.suppress_missing` (or `suppress_missing=` on `guardrail_span`) for batch and internal agents
- `init(guardrail_heuristics=False)` / `TRACCIA_GUARDRAIL_HEURISTICS` to turn off heuristic detection
- Public `traccia.guardrails` API: `GuardrailCategory`, `GuardrailFinding`, `GuardrailSummary`, `MissingGuardrail`, `SourceType`, `Confidence`, `EnforcementMode`, and `validate_guardrail_attributes()`

### Fixed
- `openai_agents`, `crewai`, and `guardrail_heuristics` passed flat to `init()` are no longer dropped during config loading

### Known Issues
- The `guardrails` package was missing from the wheel. Fixed in 0.1.19

## [0.1.17] - 2026-03-19

### Changed
- Histogram metrics (`gen_ai.client.token.usage`, `gen_ai.client.operation.duration`, `gen_ai.client.operation.cost`) export with DELTA temporality instead of cumulative, which stops cost and token totals from inflating downstream. Tracing is unaffected

## [0.1.16] - 2026-03-08

### Fixed
- `AgentEnrichmentProcessor` writes `agent.id`, `agent.name`, `env`, `llm.cost.usd`, and `span.type` with `span.set_attribute()`, so LLM child spans under an orchestrator are exported with the right agent instead of `unknown-agent-name`

## [0.1.15] - 2026-03-05

### Added
- `init(service_role="orchestrator")` for services that host several logical agents, so the host `service.name` is not registered as an agent. Propagated to trace and metrics resources

### Fixed
- OpenAI, Anthropic, LangChain, OpenAI Agents SDK, and CrewAI metrics stamp the per-run agent id, name, and environment from `run_identity` on every data point
- CrewAI agent-level and LLM-level metrics carry run identity, and an overly broad guard no longer skips identity stamping

## [0.1.14] - 2026-02-26

### Added
- `runtime_config.run_identity(...)` context manager for run-scoped agent identity (id, name, env, tenant, project), so several agents can run concurrently in one process without re-init
- `force_flush(flush_timeout=...)` flushes spans and metrics without shutting down the tracer provider

### Changed
- `AgentEnrichmentProcessor` falls back to run-scoped identity after span attributes

## [0.1.13] - 2026-02-22

### Fixed
- Metrics are flushed and shut down on `stop_tracing()` and at exit
- Shutdown is idempotent, and the exit handler no longer runs a second shutdown after an explicit `stop_tracing()`

## [0.1.12] - 2026-02-20

### Added
- `agent_id`, `agent_name`, and `env` in `init()` or via `TRACCIA_AGENT_ID`, `TRACCIA_AGENT_NAME`, and `TRACCIA_ENV`, sent on trace and metrics resources
- `get_agent_identity()` and the `traccia.identity.AgentIdentity` model
- Per-span `agent.id` and `agent.name` through `@observe(attributes=...)` for multi-agent processes. Without an agent id, the platform falls back to `service.name`

## [0.1.11] - 2026-02-19

### Removed
- **Breaking:** the legacy `HttpExporter`. OTLP over HTTP (`OTLPExporter`) is the only network exporter

### Changed
- With `use_otlp=False`, the console or file exporter must be enabled. Validated in the config model and in `start_tracing()`

## [0.1.10] - 2026-02-14

### Changed
- Traces and metrics go to the Traccia platform (`api.traccia.ai`, `/v2/traces` and `/v2/metrics`) by default when no endpoint is set
- `traccia config init` writes the platform endpoint by default, and `traccia check` falls back to it when none is configured

## [0.1.9] - 2026-02-09

### Added
- Metrics: token usage, cost (USD), and operation duration under `gen_ai.client.*`, through a central metrics recorder
- Metrics from OpenAI, Anthropic, and `requests` instrumentation, the LangChain callback handler, CrewAI, and the OpenAI Agents SDK processor
- Metrics options in config and in `traccia config init`

## [0.1.8] - 2026-02-06

### Added
- CrewAI instrumentation: spans for `Crew.kickoff` and `kickoff_async`, `Task.execute_sync` and `execute_async`, `Agent.execute_task`, and `crewai.llm.LLM.call`, nested under the current context

## [0.1.7] - 2026-02-02

### Fixed
- `requests` instrumentation skips `/v2/traces` and `/api/v2/traces` ingestion calls, not only `/v1`, so exporting does not trace itself
- Default tenant and project ids are `default-tenant` and `default-project`

## [0.1.6] - 2026-02-02

### Added
- OpenAI Responses API instrumentation (`llm.openai.responses` spans with model, input, output, tokens, cost, and status)
- OpenAI Agents SDK integration (`TracciaAgentsTracingProcessor`) mapping agent, generation, function, handoff, guardrail, and response spans
- Auto-enabled by `init()` when `agents` is installed. Opt out with `init(openai_agents=False)`, `TRACCIA_OPENAI_AGENTS=false`, or `openai_agents = false` under `[instrumentation]`

## [0.1.5] - 2026-02-01

### Added
- LangChain integration: `TracciaCallbackHandler` (alias `CallbackHandler`) traces LLM and chat model runs with model, prompt, usage, and cost
- `pip install traccia[langchain]` extra

## [0.1.4] - 2026-01-28

### Added
- `tags` on the `@observe` decorator

## [0.1.3] - 2026-01-26

### Fixed
- Packaging: all subpackages are listed explicitly so they ship in the wheel

## [0.1.2] - 2026-01-26

### Fixed
- Packaging: include all subpackages (`exporter`, `instrumentation`, `processors`, and others). Republished as 0.1.2 because 0.1.1 was deleted from PyPI

## [0.1.1] - 2026-01-26 [REMOVED]

Deleted from PyPI. Use 0.1.2 or later.

## [0.1.0] - 2026-01-26

### Added
- First public release on PyPI
- `init()` with `traccia.toml` discovery, and `start_tracing()` for full control
- `@observe` decorator for sync and async functions
- Auto-instrumentation for OpenAI, Anthropic, and `requests`
- Token counting and local cost estimation on LLM spans
- OTLP, console, and file exporters
- Sampling, rate limiting, and Pydantic-validated configuration
- CLI: `traccia config init`, `traccia doctor`, and `traccia check`
