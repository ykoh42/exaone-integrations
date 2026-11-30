import { createModels, createProvider, envApiKeyAuth, type Model } from '@earendil-works/pi-ai'
import { openAICompletionsApi } from '@earendil-works/pi-ai/api/openai-completions.lazy'

export const model = {
  id: 'k-exaone_v2.5',
  name: 'K-EXAONE 2.5',
  provider: 'exaone',
  api: 'openai-completions',
  baseUrl: 'https://api.exaone.ai/v1',
  input: ['text'],
  reasoning: true,
  thinkingLevelMap: { max: 'max' },
  samplingParams: { chat_template_kwargs: { preserve_thinking: true } },
  compat: {
    supportsStore: false,
    supportsReasoningEffort: true,
    thinkingFormat: 'openai',
    maxTokensField: 'max_tokens',
  },
  contextWindow: 524_288,
  maxTokens: 16_384,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
} satisfies Model<'openai-completions'>

export const models = createModels()
models.setProvider(createProvider({
  id: model.provider,
  name: 'EXAONE',
  baseUrl: model.baseUrl,
  auth: { apiKey: envApiKeyAuth('EXAONE API key', ['EXAONE_API_KEY']) },
  models: [model],
  api: openAICompletionsApi(),
}))
