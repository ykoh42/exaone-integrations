from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_exaone import ChatEXAONE


@tool
def lookup_order(order_id: str) -> str:
    """Look up the status of an order by its ID."""
    return {"A-123": "Preparing for shipment"}.get(order_id, "Order not found")


agent = create_agent(model=ChatEXAONE(), tools=[lookup_order])
result = agent.invoke({"messages": [{"role": "user", "content": "Look up the status of order A-123."}]})
print(result["messages"][-1].text)
