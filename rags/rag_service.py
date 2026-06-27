"""
总结服务类：用户提问，搜索参考资料，将提问和参考资料提交给模型，让模型总结回复
"""

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from rags.vector_store import VectorStoreService
from utils.prompt_loader import load_rag_prompt
from model.factory import get_chat_model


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
        context_docs = self.retriever_docs(query)

        if not context_docs:
            return "抱歉，未在知识库中找到与您问题相关的资料。请尝试换个问法，或联系人工客服获取帮助。"

        parts = []
        for i, doc in enumerate(context_docs, 1):
            parts.append(f"【参考资料{i}】:参考资料:{doc.page_content} | 参考原数据：{doc.metadata}\n")
        context = "".join(parts)

        return self.chain.invoke({"input": query, "context": context})


if __name__ == '__main__':
    rag = RagSummarizeService()
    print(rag.rag_summarize("小户型适合哪些扫地机器人"))
