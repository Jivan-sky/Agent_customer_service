"""
统一异常体系
"""
from framework.result import ServiceResult


class AgentException(Exception):
    """Agent 通用异常基类"""
    code: str = "AGENT_ERROR"

    def __init__(self, msg: str, code: str = None):
        super().__init__(msg)
        if code:
            self.code = code

    def to_result(self, trace_id: str = "") -> ServiceResult:
        return ServiceResult.fail(self.code, str(self), trace_id)


class RAGRetrievalError(AgentException):
    """RAG 检索异常"""
    code = "RAG_RETRIEVAL_ERROR"


class LLMCallError(AgentException):
    """LLM 调用异常"""
    code = "LLM_CALL_ERROR"


class IntentUnknown(AgentException):
    """意图无法识别"""
    code = "INTENT_UNKNOWN"


class ExternalDataError(AgentException):
    """外部数据获取异常"""
    code = "EXTERNAL_DATA_ERROR"
