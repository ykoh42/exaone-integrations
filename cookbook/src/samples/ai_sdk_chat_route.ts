import { createOpenAICompatible } from "@ai-sdk/openai-compatible";
import { createAgentUIStreamResponse, stepCountIs, tool, ToolLoopAgent } from "ai";
import { z } from "zod";

const exaone = createOpenAICompatible({
  name: "exaone",
  baseURL: "https://api.exaone.ai/v1",
  apiKey: process.env.EXAONE_API_KEY,
});

const orders = new Map([
  ["A-123", { status: "Preparing for shipment", delivery: "Standard delivery" }],
]);

const agent = new ToolLoopAgent({
  model: exaone.chatModel("k-exaone_v2.5"),
  instructions: "Use the order lookup tool for order details. Answer in the user's language.",
  temperature: 1,
  topP: 0.95,
  providerOptions: {
    exaone: {
      reasoningEffort: "max",
      chat_template_kwargs: { preserve_thinking: true },
    },
  },
  stopWhen: stepCountIs(4),
  tools: {
    lookupOrder: tool({
      description: "Look up the status and delivery method of an order.",
      inputSchema: z.object({ orderId: z.string() }),
      execute: async ({ orderId }) => orders.get(orderId) ?? { status: "Order not found" },
    }),
  },
});

export async function POST(request: Request) {
  const { messages } = await request.json();

  return createAgentUIStreamResponse({
    agent,
    uiMessages: messages,
    abortSignal: request.signal,
    sendReasoning: true,
  });
}
