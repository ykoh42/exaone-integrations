import os

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
from pydantic_ai.settings import ModelSettings

model = OpenAIChatModel(
    "k-exaone_v2.5",
    provider=OpenAICompatibleProvider(
        "exaone",
        base_url="https://api.exaone.ai/v1",
        api_key=os.environ["EXAONE_API_KEY"],
    ),
    profile=OpenAIModelProfile(
        openai_chat_thinking_field="reasoning_content",
        openai_chat_send_back_thinking_parts="field",
    ),
)

agent = Agent(
    model,
    instructions="Use the order lookup tool for order details. Answer in the user's language.",
    model_settings=ModelSettings(
        temperature=1.0,
        top_p=0.95,
        extra_body={
            "reasoning_effort": "max",
            "chat_template_kwargs": {"preserve_thinking": True},
        },
    ),
)


@agent.tool_plain
def lookup_order(order_id: str) -> dict[str, str]:
    """Look up the status and delivery method of an order."""
    if order_id == "A-123":
        return {"status": "Preparing for shipment", "delivery": "Standard delivery"}
    return {"status": "Order not found"}


if __name__ == "__main__":
    first = agent.run_sync("What is the status of order A-123?")
    print(first.output)

    follow_up = agent.run_sync(
        "What is its delivery method?",
        message_history=first.all_messages(),
    )
    print(follow_up.output)
