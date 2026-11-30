import { BACKGROUND_CONTEXT } from '@earendil-works/chord/context'
import { AssistantEntry, createRegistry, defineExtension, defineTool, Harness } from '@earendil-works/pi-durable'
import { openNodeSqliteStorage } from '@earendil-works/pi-durable/storage/sqlite/node'
import { obj, str } from '@earendil-works/pi-schema'
import { model, models } from './exaone.mts'

const lookupOrder = defineTool({
  name: 'lookup_order',
  description: 'Look up the shipping status of an order by its ID.',
  parameters: obj({ orderId: str() }),
  async execute({ orderId }) {
    const text = orderId === 'A-123' ? 'Preparing for shipment' : 'Order not found'
    return { output: [{ type: 'text', text }] }
  },
})

const registry = createRegistry()
registry.install(defineExtension({ name: 'orders', tools: [lookupOrder] }))

const context = BACKGROUND_CONTEXT
const storage = await openNodeSqliteStorage('./order-agent.sqlite')
const harness = await Harness.open(storage, { models, registry }, context)
try {
  const conversation = await harness.root(context, {
    agent: { model: { provider: model.provider, modelId: model.id }, thinkingLevel: 'max' },
  })
  const content = process.argv[2] ?? 'Use lookup_order to check the status of order A-123.'
  const submission = await conversation.submit({ type: 'input', content }, context)
  const result = await submission.wait(context)

  if (result.status !== 'done' || result.type !== 'input') {
    throw new Error('The agent did not finish the request')
  }

  const entry = await conversation.commit(tx => tx.entry(AssistantEntry, result.answer), context)
  const reply = entry?.model?.[0]
  if (reply?.role === 'assistant') {
    console.log(reply.content.filter(block => block.type === 'text').map(block => block.text).join(''))
  }
} finally {
  await harness.close(context)
}
