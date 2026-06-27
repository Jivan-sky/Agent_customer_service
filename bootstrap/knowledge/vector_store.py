"""
向量存储服务（知识库层）
"""
from langchain_chroma import Chroma
import os
from langchain_core.documents import Document

from utils.config_handler import chroma_conf
from infra_ai.embedding.embedder import get_embed_model
from langchain_text_splitters import RecursiveCharacterTextSplitter
from utils.path_tool import get_abs_path
from utils.file_handler import pdf_loader, txt_loader, listdir_with_allowed_type, get_file_md5_hex
from framework.tracer import TraceContext
from utils.logger_handler import logger


class VectorStoreService:
    """向量存储服务：文档加载、分片、入库、检索"""

    def __init__(self):
        self.vector_store = Chroma(
            collection_name=chroma_conf["collection_name"],
            embedding_function=get_embed_model(),
            persist_directory=get_abs_path(chroma_conf["persist_directory"]),
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_conf["chunk_size"],
            chunk_overlap=chroma_conf["chunk_overlap"],
            separators=chroma_conf["separators"],
            length_function=len
        )

    def get_retrieve(self):
        return self.vector_store.as_retriever(search_kwargs={"k": chroma_conf["k"]})

    def clean_stale_md5(self):
        """清理已删除文件的过期 MD5 记录"""
        md5_file = get_abs_path(chroma_conf["md5_hex_store"])
        if not os.path.exists(md5_file):
            return

        data_dir = get_abs_path(chroma_conf["data_path"])
        existing_files = set()
        for f in os.listdir(data_dir):
            fp = os.path.join(data_dir, f)
            if os.path.isfile(fp):
                existing_files.add(fp)

        valid_md5 = set()
        with open(md5_file, 'r', encoding="utf-8") as f:
            for line in f:
                md5_hex = line.strip()
                if not md5_hex:
                    continue
                valid_md5.add(md5_hex)

        cleaned = set()
        for path in existing_files:
            md5 = get_file_md5_hex(path)
            if md5 and md5 in valid_md5:
                cleaned.add(md5)

        with open(md5_file, 'w', encoding="utf-8") as f:
            for md5_hex in sorted(cleaned):
                f.write(md5_hex + "\n")

        removed = len(valid_md5) - len(cleaned)
        if removed > 0:
            logger.info(f"[清理MD5]清除了{removed}条已删除文件的过期记录")

    def load_document(self):
        """从数据文件夹加载文档到向量库（MD5 去重）"""
        md5_file = get_abs_path(chroma_conf["md5_hex_store"])

        processed_md5_set = set()
        if os.path.exists(md5_file):
            with open(md5_file, 'r', encoding="utf-8") as f:
                for line in f:
                    processed_md5_set.add(line.strip())

        allowed_files_path: list[str] = listdir_with_allowed_type(
            get_abs_path(chroma_conf["data_path"]),
            tuple(chroma_conf["allow_knowledge_file_type"]),
        )

        all_split_docs: list[Document] = []
        new_md5_set = set()

        for path in allowed_files_path:
            md5_hex = get_file_md5_hex(path)

            if md5_hex is None:
                TraceContext.warning(f"[加载知识库]无法获取文件{path}的MD5值，跳过")
                continue

            if md5_hex in processed_md5_set:
                TraceContext.debug(f"[加载知识库]{path}内容已存在知识库内，跳过")
                continue

            try:
                documents: list[Document] = get_file_documents(path)

                if not documents:
                    TraceContext.warning(f"[加载知识库]{path}内没有有效文本内容，跳过")
                    continue

                split_document: list[Document] = self.splitter.split_documents(documents)

                if not split_document:
                    TraceContext.warning(f"[加载知识库]{path}分片后没有有效文本内容，跳过")
                    continue

                all_split_docs.extend(split_document)
                new_md5_set.add(md5_hex)
                TraceContext.info(f"[加载知识库]{path}内容处理完毕")

            except Exception as e:
                logger.error(f"[加载知识库]{path}内容处理失败，原因是:{str(e)}", exc_info=True)

        if all_split_docs:
            self.vector_store.add_documents(all_split_docs)
            TraceContext.info(f"[加载知识库]批量写入{len(all_split_docs)}个文档分片到向量库")

        if new_md5_set:
            with open(md5_file, 'a', encoding="utf-8") as f:
                for md5_hex in new_md5_set:
                    f.write(md5_hex + "\n")


def get_file_documents(read_path: str) -> list[Document]:
    if read_path.endswith(".txt"):
        return txt_loader(read_path)
    if read_path.endswith(".pdf"):
        return pdf_loader(read_path)
    return []
