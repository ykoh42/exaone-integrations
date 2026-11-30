import { Agent, type AgentTool } from '@earendil-works/pi-agent-core'
import { obj, str } from '@earendil-works/pi-schema'
import { model, models } from './exaone.mts'

const parameters = obj({ orderId: str() })
const lookupOrder: AgentTool<typeof parameters> = {
  name: 'lookup_order',
  label: 'Look up order',
  description: 'Look up the shipping status of an order by its ID.',
  parameters,
  async execute(_toolCallId, { orderId }) {
    const text = orderId === 'A-123' ? 'Preparing for shipment' : 'Order not found'
    return { content: [{ type: 'text', text }], details: {} }
  },
}

const agent = new Agent({
  initialState: {
    model,
    thinkingLevel: 'max',
    tools: [lookupOrder],
  },
  streamFn: models.streamSimple.bind(models),
})

await agent.prompt('Use lookup_order to check the status of order A-123.')
const reply = agent.state.messages.at(-1)
if (reply?.role !== 'assistant' || reply.stopReason === 'error') {
  throw new Error(reply?.role === 'assistant' ? reply.errorMessage : 'No assistant reply')
}
console.log(reply.content.filter(block => block.type === 'text').map(block => block.text).join(''))
