---
title: DeepSeek Harness
description: DeepSeek Harness에 EXAONE을 연결합니다.
---

DeepSeek Harness를 EXAONE에 연결해 터미널에서 한 가지 작업을 요청해 보세요.

## <span id="prerequisites" aria-hidden="true"></span>준비하기

[Node.js 24.9 이상](https://nodejs.org/en/download)과 [EXAONE API 키](../../getting-started/)가 필요합니다. Windows에서는 WSL 터미널에서 실행하세요.

DeepSeek Harness는 개발자 프리뷰로, 버전 간 설정이 바뀔 수 있습니다. 아래 예제는 `0.2.2-rc.5` 기준입니다.

## <span id="connect-exaone" aria-hidden="true"></span>EXAONE 연결하기

작업할 프로젝트에 `exaone.dsh.yml` 파일을 만들고 다음 설정을 저장하세요.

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

이 설정은 본 요청과 겹칠 수 있는 세션 제목 생성용 모델 호출을 끕니다.

## <span id="run-the-harness" aria-hidden="true"></span>실행하기

API 키를 설정한 터미널에서 해당 프로젝트 폴더로 이동해 실행하세요. 처음 실행할 때 npm이 패키지 설치를 확인할 수 있습니다.

```bash
npx @deepseek-ai/dsh@0.2.2-rc.5 --profile headless --patch ./exaone.dsh.yml "프로젝트의 주요 파일을 설명해 줘"
```

한 번의 작업이 끝나면 종료됩니다. 에이전트는 파일과 명령에 접근할 수 있으므로 실행 위치와 요청 내용을 확인하세요.

[DeepSeek Harness 공식 안내](https://github.com/deepseek-ai/deepseek-harness) · [Headless 프로필 안내](https://github.com/deepseek-ai/deepseek-harness/tree/master/packages/bundle/headless)
