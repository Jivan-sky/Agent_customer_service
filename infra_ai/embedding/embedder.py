"""
Embedding 嵌入模型工厂（单例）
"""
from langchain_community.embeddings import DashScopeEmbeddings
from utils.config_handler import rag_conf

_embed_model = None


def get_embed_model():
    """懒加载嵌入模型单例"""
    global _embed_model
    if _embed_model is None:
        _embed_model = DashScopeEmbeddings(model=rag_conf["embedding_model_name"])
    return _embed_model
