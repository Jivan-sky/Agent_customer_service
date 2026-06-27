"""
模型工厂（兼容层）
向后兼容，实际逻辑已迁移至 infra_ai 层
"""
from infra_ai.llm.factory import get_chat_model
from infra_ai.embedding.embedder import get_embed_model

__all__ = ["get_chat_model", "get_embed_model"]
