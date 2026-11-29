from strands_exaone import ExaoneModel, ExaoneRetryStrategy
from strands_harness import create_harness

agent = create_harness(
    model=ExaoneModel(),
    retry_strategy=ExaoneRetryStrategy(),
    builtin_tools={"read": {"media": False}},
)
agent("Inspect the main text files in this project and briefly explain its structure.")
