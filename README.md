# EXAONE Integrations

Community-maintained providers for the EXAONE Chat Completions API. They preserve EXAONE reasoning history and expose model capabilities and token usage through Strands, LangChain, and Hermes.

Set up K-EXAONE with OpenCode, Hermes Agent, LangChain, or Strands in the community EXAONE Cookbook: [English guides](https://ykoh42.github.io/exaone-integrations/en/) · [한국어 가이드](https://ykoh42.github.io/exaone-integrations/).

## Get started

Get an API key from the [EXAONE API Platform](https://docs.exaone.ai/en/docs/overview) and [set `EXAONE_API_KEY`](guides/getting-started.md#set-your-api-key). Pick a package for your framework:

| Framework | Python | TypeScript |
| --- | --- | --- |
| Strands Harness | [Python quick start](packages/strands-exaone-py/#quick-start) | [TypeScript quick start](packages/strands-exaone-ts/#quick-start) |
| LangChain Deep Agents | [Python quick start](packages/langchain-exaone-py/#quick-start) | [TypeScript quick start](packages/langchain-exaone-ts/#quick-start) |
| Hermes Agent | [Installation](packages/hermes-exaone/) | — |

The providers default to hosted K-EXAONE. See [model and server compatibility](COMPATIBILITY.md) for self-hosted endpoints, the [roadmap](ROADMAP.md) for planned work, and [contributing](CONTRIBUTING.md) for development.

## Examples

| Framework | Python | TypeScript |
| --- | --- | --- |
| Strands Harness | [Example](packages/strands-exaone-py/examples/harness/) | [Example](packages/strands-exaone-ts/examples/harness/) |
| Deep Agents | [Example](packages/langchain-exaone-py/examples/deepagents/) | [Example](packages/langchain-exaone-ts/examples/deepagents/) |
| Strands SDK | [Example](packages/strands-exaone-py/examples/sdk/) | [Example](packages/strands-exaone-ts/examples/sdk/) |
| Strands CLI | [Example](packages/strands-exaone-py/examples/strands-cli/) | [Example](packages/strands-exaone-ts/examples/strands-cli/) |
| LangChain | [Example](packages/langchain-exaone-py/examples/langchain/) | [Example](packages/langchain-exaone-ts/examples/langchain/) |
| LangGraph | [Example](packages/langchain-exaone-py/examples/langgraph/) | [Example](packages/langchain-exaone-ts/examples/langgraph/) |

## License

This project is licensed under the [MIT License](LICENSE).
