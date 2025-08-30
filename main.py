import asyncio
from dotenv import load_dotenv
from src.supervisor.graph import build_graph_with_langgraph_studio
from langchain_core.messages import HumanMessage


async def main():
    load_dotenv(dotenv_path=".env", override=True)
    graph = build_graph_with_langgraph_studio()
    messages = [
        HumanMessage(
            content="帮我查询北京的天气"
        )
    ]
    await graph.ainvoke({"messages": messages})


if __name__ == "__main__":
    asyncio.run(main())
