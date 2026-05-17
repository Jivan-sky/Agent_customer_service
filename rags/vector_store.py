"""
向量存储服务
"""

# 导包
from langchain_chroma import Chroma
import os
from langchain_core.documents import Document

from utils.config_handler import chroma_conf
from model.factory import embed_model
from langchain_text_splitters import RecursiveCharacterTextSplitter
from utils.path_tool import get_abs_path
from utils.file_handler import pdf_loader, txt_loader,listdir_with_allowed_type,get_file_md5_hex
from utils.logger_handler import logger


class VectorStoreService:
    # 初始化向量存储服务
    def __init__(self):
        # 检索器对象
        self.vector_store = Chroma(
            collection_name=chroma_conf["collection_name"],   # 表名
            embedding_function=embed_model,    # 嵌入模型
            persist_directory=chroma_conf["persist_directory"],  # 存储路径
        )
        # 递归文本分割器，用于将大文本分割成小块
        self.spliter  = RecursiveCharacterTextSplitter(
            chunk_size=chroma_conf["chunk_size"],
            chunk_overlap=chroma_conf["chunk_overlap"],
            separators=chroma_conf["separators"],
            length_function=len
        )


    # 获取检索器对象
    def get_retrieve(self):
        return self.vector_store.as_retriever(search_kwargs={"k" : chroma_conf["k"]})


    # 文件加载器实例对象
    def load_document(self):
        """
        从数据文件夹内队读取数据文件，转为向量存入向量库
        要计算文件的MD5做去重
        :return:
        """
        # 内嵌套方法检测md5文件是否存在
        def check_md5_hex(md5_for_check:str):
            if not os.path.exists(get_abs_path(chroma_conf["md5_hex_store"])):
                # 创建md5文件
                open(get_abs_path(chroma_conf["md5_hex_store"]), 'w', encoding="utf-8").close()
                return False    # md5 没处理过

            with open(get_abs_path(chroma_conf["md5_hex_store"]), 'r', encoding="utf-8") as f:
                for line in f.readlines():
                    line = line.strip()
                    if line == md5_for_check:
                        return True # md5 已处理过

                return False    # md5 没处理过


        # 内嵌套方法保存md5文件
        def save_md5_hex(md5_for_check: str):
            with open(get_abs_path(chroma_conf["md5_hex_store"]), 'a', encoding="utf-8") as f:
                f.write(md5_for_check + "\n")


        def get_file_documents(read_path: str):
            if read_path.endswith("txt"):
                return txt_loader(read_path)

            if read_path.endswith("pdf"):
                return pdf_loader(read_path)

            return []   # 不是txt或者pdf格式的文件，返回空列表，表示没读到到数据

        # 获取所有允许的文件路径
        allowed_files_path : list[str]= listdir_with_allowed_type(
            get_abs_path(chroma_conf["data_path"]),
            tuple(chroma_conf["allow_knowledge_file_type"]),
        )

        for path in allowed_files_path:
            # 获取文件的md5
            md5_hex = get_file_md5_hex(path)

            if md5_hex is None:
                logger.warning(f"[加载知识库]无法获取文件{path}的MD5值，跳过")
                continue

            if check_md5_hex(md5_hex):
                logger.info(f"[加载知识库]{path}内容以及存在知识库内，跳过")
                continue

            try:    # 避免程序异常，程序继续执行
                documents: list[Document] = get_file_documents(path)

                if not documents:
                    logger.warning(f"[加载知识库]{path}内没有有效文本内容，跳过")
                    continue

                split_document: list[Document] = self.spliter.split_documents(documents)

                if not split_document:
                    logger.warning(f"[加载知识库]{path}分片后没有有效文本内容，跳过")
                    continue

                # 将内容存入向量库
                self.vector_store.add_documents(split_document)

                # 记录这个已经处理好的md5，避免下次重复加载
                save_md5_hex(md5_hex)

                logger.info(f"[加载知识库]{path}内容处理完毕")

            except Exception as e:
                # exc_info=True 会记录详细的报错堆栈，如果为False，仅记录报错 信息本身
                logger.error(f"[加载知识库]{path}内容处理失败，原因是:{str(e)}",exc_info=True)

if __name__ == '__main__':
    # 创建向量存储服务实例
    vs = VectorStoreService()

    # 加载知识库
    vs.load_document()

    # 拿到检索器
    retriever = vs.get_retrieve()

    # 利用检索器关键字检索内容
    res = retriever.invoke("迷路")
    for r in res:
        print(r.page_content)
        print("-.-"*10)
