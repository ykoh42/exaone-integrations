from strands_exaone import ExaoneModel, ExaoneRetryStrategy
from strands_harness import create_harness

agent = create_harness(
    background_tasks=False,
    model=ExaoneModel(),
    retry_strategy=ExaoneRetryStrategy(),
    builtin_tools={"read": {"media": False}},
)
agent("이 프로젝트의 주요 텍스트 파일을 살펴보고 구조를 간단히 설명해 줘.")
