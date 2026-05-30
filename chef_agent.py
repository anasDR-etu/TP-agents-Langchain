from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from typing import Dict, Any
from dotenv import load_dotenv
from tavily import TavilyClient
from langchain.tools import tool

load_dotenv()
tavily_client = TavilyClient()

@tool
def web_search(query: str) -> Dict[str, Any]:
    """Recherche web pour trouver des recettes ou techniques culinaires."""
    return tavily_client.search(query)

model = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


system_prompt = """
Tu es un chef cuisinier personnel.
Tu proposes des plats simples selon les ingrédients disponibles.
Réponds toujours en français.
"""

agent = create_agent(
    model=model,
    tools=[web_search],
    system_prompt=system_prompt,
    checkpointer=InMemorySaver()
)
config = {"configurable": {"thread_id": "1"}}

response = agent.invoke(
    {
        "messages": [
            HumanMessage(content="Bonjour, propose-moi un plat avec des œufs.")
        ]
    },
    config
)

print(response["messages"][-1].content)

response = agent.invoke(
    {
        "messages": [
            HumanMessage(content="Je suis végétarien et je n'aime pas trop le piment.")
        ]
    },
    config
)

print(response["messages"][-1].content)

response = agent.invoke(
    {
        "messages": [
            HumanMessage(content="J'ai tomates, œufs, fromage et riz. Propose-moi un plat.")
        ]
    },
    config
)

print(response["messages"][-1].content)