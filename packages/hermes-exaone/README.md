# EXAONE provider for Hermes Agent

A community-maintained model provider for using the EXAONE API Platform with Hermes Agent.

Install with `hermes plugins install exaone-provider --enable` and enter your API key when prompted. If you skipped the prompt or need to change the key, run `hermes plugins config exaone-provider`. Run `hermes model` and select **EXAONE API Platform** → `k-exaone`. The provider uses `https://api.exaone.ai/v1` by default. `EXAONE_BASE_URL` can override the endpoint.

The K-EXAONE profile preserves reasoning across turns and passes Hermes reasoning levels to the API. The API supports `low`, `high`, and `max`; it always reasons, so selecting off does not disable reasoning. Sampling defaults are supplied by the API unless changed in Hermes.

Requests, including conversation content, tool schemas, and the API key, go to the configured EXAONE endpoint. This project is not affiliated with LG AI Research.

See the [EXAONE API documentation](https://docs.exaone.ai/en/docs/k-exaone-2.5) for model behavior and platform terms.

See the [Hermes Agent guide in the EXAONE Cookbook](https://ykoh42.github.io/exaone-integrations/en/agents/hermes/) for setup options.
