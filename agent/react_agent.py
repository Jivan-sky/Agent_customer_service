"""
ReAct Agent 装配入口：连接各层组件，对外暴露统一的执行接口
"""
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from infra_ai.llm.factory import get_chat_model
from utils.prompt_loader import load_system_prompts
from agent.tools.agent_tools import (
    rag_summarize, get_weather, get_user_location, get_user_id,
    get_current_month, fetch_external_data, fill_context_for_report,
)
from framework.middleware import monitor_tool, log_before_model, report_prompt_switch
from framework.tracer import TraceContext


class ReactAgent:
    """ReAct Agent：装配 LLM、工具、中间件、记忆，暴露流式执行"""

    def __init__(self):
        self.checkpointer = InMemorySaver()
        self.agent = create_agent(
            model=get_chat_model(),
            system_prompt=load_system_prompts(),
            tools=[
                rag_summarize, get_weather, get_user_location, get_user_id,
                get_current_month, fetch_external_data, fill_context_for_report,
            ],
            middleware=[monitor_tool, log_before_model, report_prompt_switch],
            checkpointer=self.checkpointer,
        )

    def execute_stream(self, query: str, thread_id: str = "default"):
        """流式执行，每次调用生成新 trace_id 串联链路日志"""
        TraceContext.start()
        TraceContext.info(f"[Agent] 收到请求 thread={thread_id} | query={query[:50]}...")

        input_dict = {
            "messages": [
                {"role": "user", "content": query},
            ]
        }

        for chunk in self.agent.stream(
            input_dict,
            stream_mode="values",
            context={"report": False},
            config={"configurable": {"thread_id": thread_id}},
        ):
            latest_message = chunk["messages"][-1]
            if latest_message.content:
                yield latest_message.content.strip() + "\n"

        TraceContext.info("[Agent] 响应完成")
