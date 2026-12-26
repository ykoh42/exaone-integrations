from strands import tool
from strands_exaone import ExaoneModel, ExaoneRetryStrategy
from strands_harness import create_harness


@tool
def lookup_order(order_id: str) -> str:
    """Look up the status of an order by its ID."""
    return {"A-123": "Preparing for shipment"}.get(order_id, "Order not found")


agent = create_harness(
    background_tasks=False,
    model=ExaoneModel(reasoning_effort="max"),
    tools=[lookup_order],
    retry_strategy=ExaoneRetryStrategy(),
    builtin_tools=[],
    session=False,
    memory=False,
    skills=False,
    caching=False,
    callback_handler=None,
)
print(agent("Use lookup_order to check the status of order A-123."))
