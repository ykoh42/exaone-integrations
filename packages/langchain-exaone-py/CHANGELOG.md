# Changelog

## 0.3.0 (2026-12-08)

- Use `k-exaone` as the hosted default and report its 1,048,576-token context budget. Existing explicit `k-exaone_v2.5` configurations remain supported.

## 0.2.2 (2026-11-30)

- Use the public LangChain agent middleware imports for optional tool-call recovery.

## 0.2.1 (2026-11-24)

- Prefer the Retry-After-Ms header when calculating retries, falling back to Retry-After.
- Preserve reported usage in errors when a tool-call correction fails.

## 0.2.0 (2026-11-20)

- **Breaking change.** Remove the `buffer_response` option. Instantiate `ToolCallRecoveryMiddleware()` without arguments.
- Keep text and reasoning flowing while opt-in recovery checks tool arguments. Resume the original stream with the corrected arguments and original tool-call ID.
- Keep conversation history and prior tool results available to the correction request. Report usage from both streaming requests.
- Reject server errors received in the event stream before releasing the tool call.

## 0.1.4 (2026-11-20)

- Add optional `ToolCallRecoveryMiddleware` for malformed tool arguments in LangChain agents.
- Forward explicit tool strictness using LangChain's tool converter.
- Verify newer LangChain Core and Python versions while retaining Python 3.10 support.

## 0.1.3 (2026-11-16)

- Preserve reported cache token details in LangChain usage, including aggregated usage.
- Retain usage sent alongside stream choices and avoid duplicating response-level stream metadata.
- Forward LangChain user image URLs and base64 data to compatible self-hosted endpoints.
- Keep refusal metadata and v1 refusal blocks separate from answer text during streaming and ordinary responses.
- Respect removal of reasoning blocks from LangChain v1 message history.
- Preserve `reasoning` from compatible server responses and accept HTTP endpoints supplied by the user.
- Keep hosted model facts and request limits scoped to the hosted endpoint; forward custom server settings.
- Preserve SPDX license metadata with the minimum supported build backend.

- Respect call-level stop sequences over `model_kwargs` defaults.
- Restrict source and wheel distributions to intended package files and public examples.
- Reject non-text assistant content, reasoning, and refusal fields instead of discarding them.
- Stop reading streams at the completion marker in synchronous and asynchronous calls.
- Limit default model profile fields to those supported by the installed LangChain version.
- Reject response tool-call types that cannot be represented as function tools.
- Exclude local `.env`, `.envrc`, `.direnv`, `.netrc`, `.npmrc`, and `.pypirc` files from built distributions while retaining example templates.
- Support LangChain JSON Schema and JSON object structured-output methods and explicit tool strictness.

## 0.1.2 (2026-11-14)

- Support `langchain-core` 1.3.3 and newer in the 1.x line.
- Respect edited and removed LangChain tool calls in conversation history while retaining matching provider metadata.
- Preserve LangChain message names when sending system, user, assistant, and generic chat messages.
- Preserve reasoning and tool calls in LangChain v1 content-block conversation history, including streamed results.
- Normalize boolean `bind_tools()` choices according to LangChain's OpenAI-compatible convention.
- Aggregate request usage in LangChain `generate()` results and reject malformed candidates instead of dropping them.
- Redact raw and URL-encoded API keys from API and transport error diagnostics.
- Avoid retaining malformed response payloads in parser exceptions.
- Reject malformed tool-call shapes instead of silently dropping them.
- Preserve top-level API result codes when a nested error omits its code.
- Add temperature and medium reasoning support to the default model profile.
- Add package-specific registry links and parameter descriptions to the model schema.
