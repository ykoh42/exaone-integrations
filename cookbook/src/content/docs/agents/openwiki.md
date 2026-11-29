---
title: OpenWiki
description: Pi와 EXAONE으로 코드베이스 위키를 만듭니다.
---

OpenWiki는 코드베이스를 조사하고 연결된 문서를 만듭니다. 단독 CLI도 있지만, 이 가이드에서는 EXAONE의 권장 설정을 사용할 수 있는 Pi 연동을 안내합니다.

## <span id="prerequisites" aria-hidden="true"></span>준비하기

Node.js 22.22 이상을 준비하고 [Pi에 EXAONE을 연결](../pi/)하세요. 위키를 만들 Git 저장소에서 OpenWiki를 설치합니다.

```bash
pi install --local npm:openwiki
```

`--local`은 현재 프로젝트에만 설치합니다. 이 경로에서는 OpenWiki를 별도로 전역 설치하거나 모델 제공자를 다시 설정할 필요가 없습니다.

## <span id="create-the-wiki" aria-hidden="true"></span>위키 만들기

설치 후 Pi를 다시 시작하고, 프로젝트를 신뢰할지 묻는 경우 확인하세요. 프로젝트별로 설치한 OpenWiki를 불러오려면 해당 프로젝트를 신뢰해야 합니다.

```bash
pi --model exaone/k-exaone_v2.5 --thinking max
```

Pi에서 다음과 같이 요청합니다.

```text
현재 소스와 테스트를 바탕으로 이 저장소의 OpenWiki를 초기화해 줘.
```

OpenWiki가 저장소를 조사하고 `openwiki/`에 문서를 만듭니다. 이 과정에서 모델을 여러 번 호출할 수 있습니다. 코드는 모델에 전달될 수 있으므로 공유해도 되는 저장소에서 실행하고, 생성된 문서와 출처를 검토하세요.

`429` 등으로 중단되면 같은 저장소에서 Pi를 다시 실행하고 진행 중인 OpenWiki 작업을 이어 달라고 요청하세요.

[OpenWiki 공식 빠른 시작](https://github.com/langchain-ai/openwiki#quick-start)
