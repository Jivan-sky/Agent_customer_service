"""
LLM 对话模型工厂（单例）
"""
from langchain_community.chat_models.tongyi import ChatTongyi
from utils.config_handler import rag_conf

_chat_model = None


def get_chat_model():
    """懒加载对话模型单例"""
    global _chat_model
    if _chat_model is None:
        _chat_model = ChatTongyi(model=rag_conf["chat_model_name"])
    return _chat_model
