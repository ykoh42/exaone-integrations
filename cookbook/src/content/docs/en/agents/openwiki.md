---
title: OpenWiki
description: Create a codebase wiki with Pi and EXAONE.
---

OpenWiki explores a codebase and creates linked documentation. It also has a standalone CLI; this guide uses Pi to apply the recommended EXAONE settings.

## <span id="준비하기" aria-hidden="true"></span>Prerequisites

Install Node.js 22.22 or later and [connect EXAONE to Pi](../pi/). Install OpenWiki from the Git repository you want to document.

```bash
pi install --local npm:openwiki
```

`--local` installs it for the current project. With this integration, you do not need a separate global OpenWiki installation or another model provider configuration.

## <span id="위키-만들기" aria-hidden="true"></span>Create the wiki

Restart Pi after installation and confirm the project trust prompt if shown. Pi must trust the project to load its locally installed OpenWiki package.

```bash
pi --model exaone/k-exaone_v2.5 --thinking max
```

Ask Pi:

```text
Initialize this repository's OpenWiki from the current source and tests.
```

OpenWiki explores the repository and creates documentation in `openwiki/`. This can involve multiple model calls. Code may be sent to the model, so use a repository you can share and review the generated pages and their sources.

If the run is interrupted, for example by a `429` response, restart Pi in the same repository and ask it to resume the OpenWiki run.

[OpenWiki official quick start](https://github.com/langchain-ai/openwiki#quick-start)
