from deepagents import create_deep_agent
from langchain_exaone import ChatEXAONE

agent = create_deep_agent(model=ChatEXAONE())
result = agent.invoke({"messages": [{"role": "user", "content": "Python 가상 환경을 사용하는 이유를 세 가지로 설명해 줘."}]})
print(result["messages"][-1].text)
