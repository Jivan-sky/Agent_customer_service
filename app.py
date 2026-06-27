import streamlit as st
from agent.react_agent import ReactAgent

# 标题
st.title("智扫通智能客服")
st.divider()

if "agent" not in st.session_state:
    st.session_state["agent"] = ReactAgent()

if "message" not in st.session_state:
    st.session_state["message"] = []

for message in st.session_state["message"]:
    st.chat_message(message["role"]).write(message["content"])

# 用户输入提示词
prompt = st.chat_input()

if prompt:
    st.chat_message("user").write(prompt)
    st.session_state["message"].append({"role": "user", "content": prompt})

    response_messages = []
    with st.spinner("智能客服思考中..."):
        try:
            res_stream = st.session_state["agent"].execute_stream(prompt)

            def capture(generator, cache_list):
                for chunk in generator:
                    cache_list.append(chunk)
                    yield chunk

            st.chat_message("assistant").write_stream(capture(res_stream, response_messages))
            full_response = "".join(response_messages)
            st.session_state["message"].append({"role": "assistant", "content": full_response})
        except Exception as e:
            st.error(f"服务异常，请检查 API 配置或稍后重试。错误详情：{str(e)}")
    st.rerun()
