import uuid
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from agent.react_agent import ReactAgent
from utils.config_handler import rag_conf, chroma_conf

# ---------- 页面配置 ----------
st.set_page_config(
    page_title="智扫通智能客服",
    page_icon="🤖",
    layout="centered",
)

# ---------- 侧边栏 ----------
with st.sidebar:
    st.markdown("## ⚙️ 系统信息")
    st.caption(f"**对话模型**: {rag_conf.get('chat_model_name', '-')}")
    st.caption(f"**嵌入模型**: {rag_conf.get('embedding_model_name', '-')}")
    st.caption(f"**检索条数**: k={chroma_conf.get('k', '-')}")
    st.caption(f"**分片大小**: {chroma_conf.get('chunk_size', '-')}")
    st.divider()

    if st.button("🔄 清空对话", use_container_width=True):
        st.session_state["message"] = []
        st.session_state["thread_id"] = str(uuid.uuid4())
        st.rerun()

    st.divider()
    st.caption("💡 提示：清空对话将重置会话上下文")

# ---------- 主界面 ----------
st.title("🤖 智扫通智能客服")
st.caption("基于 RAG 知识库的扫地机器人专业问答")
st.divider()

# ---------- 会话初始化 ----------
if "agent" not in st.session_state:
    st.session_state["agent"] = ReactAgent()

if "message" not in st.session_state:
    st.session_state["message"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = str(uuid.uuid4())

# ---------- 消息渲染 ----------
for message in st.session_state["message"]:
    st.chat_message(message["role"]).write(message["content"])

# ---------- 用户输入 ----------
prompt = st.chat_input(placeholder="请输入您的问题...")

if prompt:
    st.chat_message("user").write(prompt)
    st.session_state["message"].append({"role": "user", "content": prompt})

    response_messages = []
    assistant_placeholder = st.chat_message("assistant")

    with st.spinner("智能客服思考中..."):
        try:
            res_stream = st.session_state["agent"].execute_stream(
                prompt,
                thread_id=st.session_state["thread_id"],
            )

            def capture(generator, cache_list):
                for chunk in generator:
                    cache_list.append(chunk)
                    yield chunk

            assistant_placeholder.write_stream(capture(res_stream, response_messages))
            full_response = "".join(response_messages)

            if full_response.strip():
                st.session_state["message"].append(
                    {"role": "assistant", "content": full_response}
                )
            else:
                st.warning("Agent 未返回有效回复，请重试。")

        except Exception as e:
            st.error(f"服务异常，请检查 API 配置或稍后重试。错误详情：{str(e)}")
            # 保留已输出的部分内容，避免用户看到的结果丢失
            if response_messages:
                partial = "".join(response_messages)
                st.session_state["message"].append(
                    {"role": "assistant", "content": f"{partial}\n\n⚠️ 回复中断：{str(e)}"}
                )

    st.rerun()
