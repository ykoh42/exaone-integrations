# Changelog

## 0.4.0 (2026-12-20)

- Add the optional `ToolCallRecoveryPlugin` to enable tool-call recovery on a Strands Harness agent and its built-in subagents. Retry policies are unchanged.

## 0.3.0 (2026-12-08)

- Use `k-exaone` as the hosted default and report its 1,048,576-token context budget. Existing explicit `k-exaone_v2.5` configurations remain supported.

## 0.2.4 (2026-11-30)

- Import the model base class from the public Strands SDK namespace.

## 0.2.3 (2026-11-25)

- Allow development with Strands Harness 0.5 and newer 0.x releases.

## 0.2.2 (2026-11-25)

- Allow Strands SDK 1.x releases from 1.63.0 onward.

## 0.2.1 (2026-11-24)

- Prefer the Retry-After-Ms header when calculating retries, falling back to Retry-After.

## 0.2.0 (2026-11-20)

- **Breaking change.** Remove the `buffer_response` argument. Register `recover_tool_calls` directly.
- Keep text and reasoning flowing while opt-in recovery checks tool arguments. Resume the original stream with the corrected arguments and original tool-call ID.
- Keep conversation history and prior tool results available to the correction request. Report usage from both streaming requests.

## 0.1.4 (2026-11-20)

- Add opt-in model-stage middleware to recover malformed tool arguments.
- Keep native JSON diagnostics for malformed arguments across supported Python versions.

## 0.1.3 (2026-11-16)

- Expose reported cache read and write counts in Strands usage metadata.
- Forward Strands user image bytes and text in order to compatible self-hosted endpoints.
- Limit tool-argument syntax completion to the hosted 2.5 endpoint.
- Preserve `reasoning` responses from compatible self-hosted servers as Strands reasoning.
- Handle the `stop` finish reason used by vLLM for named tool calls.
- Accept HTTP endpoints supplied by the user.
- Keep hosted model facts and request limits scoped to the hosted endpoint; forward custom server settings.
- Preserve SPDX license metadata with the minimum supported build backend.

- Restrict source and wheel distributions to intended package files and public examples.
- Exclude local `.env`, `.envrc`, `.direnv`, `.netrc`, `.npmrc`, and `.pypirc` files from built distributions while retaining example templates.
- Avoid applying the K-EXAONE context window to unknown model IDs.
- Reset retry state after a model call with no exception, matching the Strands hook contract.

## 0.1.2 (2026-11-14)

- Support Strands SDK 1.63 through 1.65 and test with Harness 0.4.
- Honor Strands' `is_retryable()` extension point while preventing retries after stream output is exposed.
- Document the SDK retry-delay event limitation of the custom retry strategy.
- Redact literal and URL-encoded API credentials from error details, response headers, and metadata callbacks.
- Prevent connection-error retries after a stream event has been exposed.
- Close an HTTP response when cancellation wins before it reaches the caller.
