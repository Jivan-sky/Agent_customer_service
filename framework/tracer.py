"""
链路追踪：为每次 Agent 调用生成 trace_id，串联所有日志
"""
import uuid
from utils.logger_handler import logger


class TraceContext:
    _trace_id: str = "-"

    @classmethod
    def start(cls, trace_id: str = None) -> str:
        """开启新链路，返回 trace_id"""
        cls._trace_id = trace_id or str(uuid.uuid4())[:8]
        return cls._trace_id

    @classmethod
    def get(cls) -> str:
        return cls._trace_id

    @classmethod
    def log(cls, msg: str, level: str = "info"):
        """带 trace_id 的日志输出"""
        tid = cls._trace_id or "-"
        getattr(logger, level)(f"[trace={tid}] {msg}")

    @classmethod
    def info(cls, msg: str):
        cls.log(msg, "info")

    @classmethod
    def debug(cls, msg: str):
        cls.log(msg, "debug")

    @classmethod
    def warning(cls, msg: str):
        cls.log(msg, "warning")

    @classmethod
    def error(cls, msg: str):
        cls.log(msg, "error")
