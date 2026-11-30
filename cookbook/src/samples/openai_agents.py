import asyncio
import os

from agents import (
    Agent,
    ModelSettings,
    OpenAIChatCompletionsModel,
    Runner,
    function_tool,
    set_tracing_disabled,
)
from openai import AsyncOpenAI

MODEL = "k-exaone_v2.5"


@function_tool
def lookup_ticket(ticket_id: str) -> str:
    """Look up the status and next update for a support ticket."""
    if ticket_id == "T-104":
        return "In progress. The next update is scheduled for Friday."
    return "Ticket not found."


async def main() -> None:
    set_tracing_disabled(True)

    async with AsyncOpenAI(
        base_url="https://api.exaone.ai/v1",
        api_key=os.environ["EXAONE_API_KEY"],
    ) as client:
        agent = Agent(
            name="Support agent",
            instructions="Use the lookup tool for ticket details.",
            model=OpenAIChatCompletionsModel(
                MODEL,
                client,
                should_replay_reasoning_content=lambda context: (
                    context.model == context.reasoning.origin_model == MODEL
                ),
            ),
            model_settings=ModelSettings(
                temperature=1.0,
                top_p=0.95,
                extra_body={
                    "reasoning_effort": "max",
                    "chat_template_kwargs": {"preserve_thinking": True},
                },
            ),
            tools=[lookup_ticket],
        )

        first = await Runner.run(agent, "What is the status of support ticket T-104?")
        print(first.final_output)

        history = first.to_input_list()
        history.append({"role": "user", "content": "When is the next update?"})
        follow_up = await Runner.run(agent, history)
        print(follow_up.final_output)


if __name__ == "__main__":
    asyncio.run(main())
