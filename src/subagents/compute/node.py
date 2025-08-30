from typing import Literal, cast

from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.prebuilt import ToolNode
from langgraph.types import Command

from src.state import State
from src.subagents.compute.prompts import SUBAGENT_PROMPT
from src.tools.tools import get_weather, query_note
from langchain_openai import ChatOpenAI


async def subagent_call_model(state: State) -> Command[Literal["sub_tools", "__end__"]]:
    last_ai_message = cast(AIMessage, state["messages"][-1])

    task_name = last_ai_message.tool_calls[0]["args"].get("content", "")
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SUBAGENT_PROMPT),
            ("placeholder", "{placeholder}"),
        ]
    )

    model = ChatOpenAI(model="deepseek-chat", base_url="https://api.deepseek.com",
                       api_key="sk-ab5f46c13ce245d086003acd15688ce1")
    bind_model = model.bind_tools([get_weather, query_note])

    chain = prompt | bind_model
    task_messages = state["task_messages"] if "task_messages" in state else []

    now_task_message_index = (
        state["now_task_message_index"] if "now_task_message_index" in state else 0
    )

    messages = task_messages[now_task_message_index:]

    notes = state["note"] if "note" in state else {}

    response = await chain.ainvoke(
        {
            "placeholder": messages,
            "task_name": task_name,
            "history_files": "\n".join([f"- {note_name}" for note_name in notes.keys()])
            or "暂无历史记录文件",
            "user_requirement": state["messages"][0].content,
        }
    )
    print(response.content)

    if (
        isinstance(response, AIMessage)
        and hasattr(response, "tool_calls")
        and len(response.tool_calls) > 0
    ):
        return Command(
            goto="sub_tools",
            update={"task_messages": [response]},
        )

    return Command(
        goto="__end__",
        update={
            "task_messages": [response],
        },
    )


sub_tools = ToolNode(
    [get_weather, query_note], messages_key="task_messages"
)
