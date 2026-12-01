import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import nova from 'starlight-theme-nova';
import { navigation } from './src/navigation.mjs';

const [owner, repository] = process.env.GITHUB_ACTIONS === 'true'
  ? (process.env.GITHUB_REPOSITORY ?? '').split('/')
  : [];

export default defineConfig({
  ...(owner && repository ? {
    site: `https://${owner}.github.io`,
    base: repository.toLowerCase() === `${owner.toLowerCase()}.github.io` ? '/' : `/${repository}`,
  } : {}),
  integrations: [
    starlight({
      title: 'EXAONE Cookbook',
      defaultLocale: 'root',
      locales: { root: { label: '한국어', lang: 'ko' }, en: { label: 'English', lang: 'en' } },
      plugins: [nova({ nav: navigation })],
      components: {
        Header: './src/components/Header.astro',
        Search: './src/components/Search.astro',
        ThemeSelect: './src/components/ThemeSelect.astro',
      },
      customCss: ['./src/styles/custom.css'],
      sidebar: [
        { slug: 'getting-started' },
        {
          label: '예제',
          translations: { en: 'Examples' },
          items: [
            { label: '범용 에이전트', translations: { en: 'General-purpose agents' }, items: [
              { slug: 'agents/hermes' },
              { slug: 'agents/openclaw' },
            ] },
            { label: '코딩 에이전트', translations: { en: 'Coding agents' }, items: [
              { slug: 'agents/opencode' },
              { slug: 'agents/pi' },
              { slug: 'agents/prime-agent' },
              { slug: 'agents/deepseek-harness' },
              { slug: 'agents/deep-agents' },
              { slug: 'agents/goose' },
              { slug: 'agents/kilo' },
            ] },
            { label: '활용 사례', translations: { en: 'Use cases' }, items: [
              { slug: 'agents/openwiki' },
            ] },
            { label: '에이전트 개발', translations: { en: 'Agent development' }, items: [
              { slug: 'agents/strands-harness' },
              {
                slug: 'frameworks/strands',
                label: 'Strands Harness SDK · 직접 구성',
                translations: { en: 'Strands Harness SDK · Build your own' },
              },
              {
                slug: 'frameworks/strands-harness',
                label: 'Strands Harness · 기본 구성',
                translations: { en: 'Strands Harness · Ready to use' },
              },
              { slug: 'frameworks/langchain' },
              { slug: 'frameworks/deep-agents' },
              { slug: 'frameworks/langgraph' },
              { slug: 'frameworks/openai-agents-sdk' },
              { slug: 'frameworks/pi-agent-core' },
              { slug: 'frameworks/pi-durable' },
              { slug: 'frameworks/google-adk' },
              { slug: 'frameworks/spring-ai' },
              { slug: 'frameworks/vercel-ai-sdk' },
              { slug: 'frameworks/pydantic-ai' },
            ] },
          ],
        },
      ],
    }),
  ],
});
