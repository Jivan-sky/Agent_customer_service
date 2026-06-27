"""
RAG 检索+总结服务
"""
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from bootstrap.knowledge.vector_store import VectorStoreService
from infra_ai.reranker.rerank import rerank
from infra_ai.llm.factory import get_chat_model
from utils.prompt_loader import load_rag_prompt
from framework.tracer import TraceContext


class RagSummarizeService:
    def __init__(self):
        self.vector_store = VectorStoreService()
        self.retriever = self.vector_store.get_retrieve()
        self.prompt_text = load_rag_prompt()
        self.prompt_template = PromptTemplate.from_template(self.prompt_text)
        self.model = get_chat_model()
        self.chain = self.prompt_template | self.model | StrOutputParser()

    def retriever_docs(self, query: str) -> list[Document]:
        return self.retriever.invoke(query)

    def rag_summarize(self, query: str) -> str:
        """检索 → 重排序 → 总结"""
        context_docs = self.retriever_docs(query)

        if not context_docs:
            return "抱歉，未在知识库中找到与您问题相关的资料。请尝试换个问法，或联系人工客服获取帮助。"

        # 重排序：合并 page_content 做精排
        doc_contents = [doc.page_content for doc in context_docs]
        reranked_contents = rerank(query, doc_contents, top_n=min(3, len(doc_contents)))

        parts = []
        for i, content in enumerate(reranked_contents, 1):
            parts.append(f"【参考资料{i}】: {content}\n")
        context = "".join(parts)

        TraceContext.debug(f"[RAG] 检索{len(context_docs)}条→重排保留{len(reranked_contents)}条")
        return self.chain.invoke({"input": query, "context": context})

    def rag_summarize_cached(self, query: str) -> str:
        """带 LRU 缓存的 RAG 总结"""
        return _cached_rag_summarize(query, self)


@lru_cache(maxsize=128)
def _cached_rag_summarize(query: str, service: RagSummarizeService) -> str:
    return service.rag_summarize(query)
