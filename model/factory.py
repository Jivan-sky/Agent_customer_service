from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings

from utils.config_handler import rag_conf

_chat_model = None
_embed_model = None


def get_chat_model():
    """懒加载对话模型单例"""
    global _chat_model
    if _chat_model is None:
        _chat_model = ChatTongyi(model=rag_conf["chat_model_name"])
    return _chat_model


def get_embed_model():
    """懒加载嵌入模型单例"""
    global _embed_model
    if _embed_model is None:
        _embed_model = DashScopeEmbeddings(model=rag_conf["embedding_model_name"])
    return _embed_model
