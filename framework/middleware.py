"""
框架层中间件：工具监控、模型日志、动态提示词切换
"""
from typing import Callable
from utils.prompt_loader import load_system_prompts, load_report_prompts
from langchain.agents import AgentState
from langchain.agents.middleware import wrap_tool_call, before_model, dynamic_prompt, ModelRequest
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command
from framework.tracer import TraceContext
from utils.logger_handler import logger


@wrap_tool_call
def monitor_tool(
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    """工具执行的监控：记录调用、参数、结果、异常"""
    tool_name = request.tool_call['name']
    TraceContext.info(f"[工具调用] {tool_name} 开始")
    TraceContext.debug(f"[工具调用] {tool_name} 参数: {request.tool_call['args']}")

    try:
        result = handler(request)
        TraceContext.info(f"[工具调用] {tool_name} 完成")

        if tool_name == "fill_context_for_report":
            request.runtime.context["report"] = True

        return result
    except Exception as e:
        TraceContext.error(f"[工具调用] {tool_name} 失败: {str(e)}")
        raise


@before_model
def log_before_model(
        state: AgentState,
        runtime: Runtime,
):
    """模型调用前日志"""
    msg_count = len(state['messages']) if state.get('messages') else 0
    TraceContext.info(f"[模型调用] 即将调用 LLM，当前 {msg_count} 条消息")

    if state.get('messages'):
        last_msg = state['messages'][-1]
        last_type = type(last_msg).__name__
        last_content = last_msg.content.strip()[:50] if last_msg.content else "(空)"
        TraceContext.debug(f"[模型调用] 最后消息类型: {last_type} | {last_content}")

    return None


@dynamic_prompt
def report_prompt_switch(request: ModelRequest):
    """动态切换提示词：报告场景 vs 常规场景"""
    is_report = request.runtime.context.get("report", False)
    if is_report:
        return load_report_prompts()
    return load_system_prompts()
