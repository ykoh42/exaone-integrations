from deepagents import create_deep_agent
from langchain_exaone import ChatEXAONE


def lookup_order(order_id: str) -> str:
    """Look up the status of an order by its ID."""
    return {"A-123": "Preparing for shipment"}.get(order_id, "Order not found")


agent = create_deep_agent(
    model=ChatEXAONE(reasoning_effort="max"),
    tools=[lookup_order],
)
result = agent.invoke({
    "messages": [{"role": "user", "content": "Use lookup_order to check the status of order A-123."}],
})
print(result["messages"][-1].text)
