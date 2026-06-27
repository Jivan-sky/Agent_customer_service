"""
意图识别路由：前置 LLM 轻分类，按意图分流不同处理链路
"""
from enum import Enum

from infra_ai.llm.factory import get_chat_model
from framework.tracer import TraceContext


class Intent(str, Enum):
    RAG_QA = "rag_qa"           # 知识问答 → RAG 链路
    REPORT = "report"           # 报告生成 → 报告链路
    CHITCHAT = "chitchat"       # 闲聊 → 直接回复，不触发 RAG
    TROUBLESHOOT = "troubleshoot"  # 故障排查 → RAG + 工具链路


CLASSIFY_PROMPT = """你是一个意图分类器。根据用户输入，输出以下类别之一（仅输出类别名，无其他内容）：

- rag_qa: 产品问答、选购咨询、参数查询、使用方法等
- report: 生成/查询个人使用报告
- chitchat: 问候、闲聊、与产品无关的话题
- troubleshoot: 设备故障、异常排查、错误修复

用户输入: {query}

意图:"""


def classify_intent(query: str) -> Intent:
    """
    轻量意图分类，不走完整 Agent 调用链
    分类失败时默认返回 RAG_QA
    """
    llm = get_chat_model()
    try:
        result = llm.invoke(CLASSIFY_PROMPT.format(query=query)).content.strip().lower()
        TraceContext.debug(f"[意图识别] query='{query[:30]}...' → raw_result='{result}'")

        for intent in Intent:
            if intent.value in result:
                return intent

    except Exception as e:
        TraceContext.warning(f"[意图识别] LLM 分类失败: {e}，降级为 rag_qa")

    return Intent.RAG_QA
