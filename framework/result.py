"""
统一返回封装
所有服务层返回 ServiceResult，调用方无需关心内部异常细节
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ServiceResult:
    success: bool
    data: Optional[str] = None
    error_code: Optional[str] = None
    error_msg: Optional[str] = None
    trace_id: Optional[str] = None

    @staticmethod
    def ok(data: str, trace_id: str = "") -> "ServiceResult":
        return ServiceResult(success=True, data=data, trace_id=trace_id)

    @staticmethod
    def fail(code: str, msg: str, trace_id: str = "") -> "ServiceResult":
        return ServiceResult(success=False, error_code=code, error_msg=msg, trace_id=trace_id)
