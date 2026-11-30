import asyncio
import os

from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types


def lookup_order(order_id: str) -> str:
    """Look up the shipping status of an order by its ID."""
    return {"A-123": "Preparing for shipment"}.get(order_id, "Order not found")


async def main() -> None:
    agent = Agent(
        name="order_agent",
        model=LiteLlm(
            model="openai/k-exaone_v2.5",
            api_base="https://api.exaone.ai/v1",
            api_key=os.environ["EXAONE_API_KEY"],
            extra_body={"chat_template_kwargs": {"preserve_thinking": True}},
        ),
        generate_content_config=types.GenerateContentConfig(temperature=1.0, top_p=0.95),
        tools=[lookup_order],
    )
    runner = InMemoryRunner(agent=agent)
    session = await runner.session_service.create_session(app_name=runner.app_name, user_id="demo")
    question = types.Content(role="user", parts=[types.Part(text="Look up the status of order A-123 using lookup_order.")])
    async for event in runner.run_async(user_id="demo", session_id=session.id, new_message=question):
        if event.is_final_response() and event.content:
            print("".join(part.text or "" for part in event.content.parts or [] if not part.thought))


if __name__ == "__main__":
    asyncio.run(main())
