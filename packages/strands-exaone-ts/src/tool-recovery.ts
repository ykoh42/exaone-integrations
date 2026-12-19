import { InvokeModelStage } from '@strands-agents/sdk'
import type { LocalAgent, MiddlewareHandlerOf, Plugin } from '@strands-agents/sdk'
import { ExaoneModel } from './model.js'

/** Enable correction within the model stream for this invocation. */
export function toolCallRecovery(): MiddlewareHandlerOf<typeof InvokeModelStage> {
  return async function* (context, next) {
    const model = context.model
    if (!(model instanceof ExaoneModel) || Object.getPrototypeOf(model) !== ExaoneModel.prototype) return yield* next(context)
    return yield* next({ ...context, model: model.recoveryModel() })
  }
}

/** Enable tool-call recovery on each agent initialized with this plugin. */
export class ToolCallRecoveryPlugin implements Plugin {
  readonly name = 'exaone-tool-call-recovery'

  initAgent(agent: LocalAgent): void {
    agent.addMiddleware(InvokeModelStage, toolCallRecovery())
  }
}
