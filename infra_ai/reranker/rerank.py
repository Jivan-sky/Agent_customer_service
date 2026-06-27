"""
重排序服务：对 RAG 检索结果做精排，提升召回精度
使用 DashScope TextReRank API（gte-rerank 模型）
"""
from dashscope import TextReRank
from utils.logger_handler import logger


def rerank(query: str, documents: list[str], top_n: int = 2) -> list[str]:
    """
    对检索结果重排序，返回 top_n 最相关文档
    :param query: 用户查询
    :param documents: 初检文档内容列表
    :param top_n: 保留文档数
    :return: 重排序后的文档列表
    """
    if not documents:
        return []
    if len(documents) <= top_n:
        return documents

    try:
        result = TextReRank.call(
            model="gte-rerank",
            query=query,
            documents=documents,
            top_n=top_n,
        )
        if result.status_code == 200:
            ranked = [documents[r["index"]] for r in result.output["results"]]
            logger.debug(f"[rerank] 重排序完成 {len(documents)}→{len(ranked)}")
            return ranked
    except Exception as e:
        logger.warning(f"[rerank] 重排序失败，降级为原始顺序: {e}")

    # 降级：保留原顺序 top_n
    return documents[:top_n]
