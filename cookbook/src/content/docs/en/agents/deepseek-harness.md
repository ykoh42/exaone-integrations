---
title: DeepSeek Harness
description: Connect EXAONE to DeepSeek Harness.
---

Connect EXAONE to DeepSeek Harness and run a task from your terminal.

## <span id="준비하기" aria-hidden="true"></span>Prerequisites

You need [Node.js 24.9 or later](https://nodejs.org/en/download) and an [EXAONE API key](../../getting-started/). On Windows, use a WSL terminal.

DeepSeek Harness is a developer preview and configuration can change between releases. This example uses `0.2.2-rc.5`.

## <span id="exaone-연결하기" aria-hidden="true"></span>Connect EXAONE

Create an `exaone.dsh.yml` file in your project with the following configuration.

```yaml
- id: agent-default-model
  config:
    provider: exaone
    model: k-exaone_v2.5
- id: session-title-llm
  disabled: true
- id: llm-pi-ai
  config:
    providers:
      exaone:
        apiKeyEnv: EXAONE_API_KEY
        api: openai-completions
        baseURL: https://api.exaone.ai/v1
        reasoning: max
        compat:
          supportsStore: false
          supportsDeveloperRole: false
          maxTokensField: max_tokens
          thinkingFormat: chat-template
          chatTemplateKwargs:
            preserve_thinking: true
        models:
          - id: k-exaone_v2.5
            contextWindow: 524288
            reasoningEfforts:
              max: max
```

The recipe disables a separate model call for the session title, which can overlap with the main request.

## <span id="실행하기" aria-hidden="true"></span>Run the harness

In the terminal where you set the API key, change to the project directory and run the following. npm may ask for confirmation before installing the package the first time.

```bash
npx @deepseek-ai/dsh@0.2.2-rc.5 --profile headless --patch ./exaone.dsh.yml "Explain the main files in this project"
```

The command exits after the task. The agent can access files and run commands, so check your working directory and request.

[Official DeepSeek Harness guide](https://github.com/deepseek-ai/deepseek-harness) · [Headless profile](https://github.com/deepseek-ai/deepseek-harness/tree/master/packages/bundle/headless)
