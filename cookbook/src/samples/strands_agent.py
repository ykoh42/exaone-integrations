from strands import Agent, tool
from strands_exaone import ExaoneModel, ExaoneRetryStrategy


@tool
def lookup_order(order_id: str) -> str:
    """Look up the status of an order by its ID."""
    return {"A-123": "Preparing for shipment"}.get(order_id, "Order not found")


agent = Agent(
    model=ExaoneModel(),
    tools=[lookup_order],
    retry_strategy=ExaoneRetryStrategy(),
    callback_handler=None,
)
print(agent("Look up the status of order A-123."))
