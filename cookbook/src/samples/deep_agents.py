from deepagents import create_deep_agent
from langchain_exaone import ChatEXAONE

agent = create_deep_agent(model=ChatEXAONE())
result = agent.invoke({"messages": [{"role": "user", "content": "Explain three reasons to use a Python virtual environment."}]})
print(result["messages"][-1].text)
