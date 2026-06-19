# 智扫通智能客服 — LangChain ReAct RAG Agent

基于 LangChain 1.0 + LangGraph 构建的扫地机器人智能客服系统，采用 ReAct（Reasoning + Acting）Agent 架构，集成 RAG 知识库检索与多工具调用能力。

## 功能特性

- **ReAct 智能体**：思考→行动→观察→再思考的自主推理链路
- **RAG 检索增强生成**：基于 Chroma 向量库的专业知识问答
- **多工具编排**：天气查询、用户定位、外部数据检索、报告生成等
- **动态提示词切换**：中间件自动识别报告生成场景，切换专用提示词
- **流式对话**：Streamlit Web 界面，对话内容实时流式输出
- **MD5 文档去重**：知识库文件自动去重，避免重复入库

## 技术架构

```
用户 → Streamlit UI → ReAct Agent → 模型 (Tongyi)
                         ↕
                    ┌────┴────┐
                    │ 中间件层  │
                    │ 工具监控  │
                    │ 日志记录  │
                    │ 提示词切换 │
                    └────┬────┘
                         ↕
              ┌──────────┴──────────┐
              │    工具层 (Tools)    │
              ├─────────────────────┤
              │ RAG 检索  │ 天气查询 │
              │ 用户定位  │ 月份获取 │
              │ 外部数据  │ 报告触发 │
              └──────────┴──────────┘
                         ↕
              ┌──────────┴──────────┐
              │    RAG 服务层        │
              ├─────────────────────┤
              │ Chroma 向量存储      │
              │ 文档加载 & 分割      │
              │ 嵌入模型             │
              └─────────────────────┘
```

## 技术栈

| 组件 | 技术 |
|------|------|
| 框架 | LangChain 1.0 + LangGraph |
| 模型服务 | 阿里云百炼 (DashScope) |
| 对话模型 | Qwen3-Max |
| 嵌入模型 | Text Embedding V4 |
| 向量数据库 | Chroma |
| 前端 | Streamlit |
| 文档处理 | PyPDF, RecursiveCharacterTextSplitter |

## 快速开始

### 环境要求

- Python 3.10+
- 阿里云百炼 API Key

### 安装

```bash
pip install langchain langchain-community langchain-chroma langchain-text-splitters streamlit pyyaml pypdf dashscope
```

### 配置

1. 设置阿里云百炼 API Key 环境变量：

```bash
# Linux / macOS
export DASHSCOPE_API_KEY="your-api-key"

# Windows PowerShell
$env:DASHSCOPE_API_KEY = "your-api-key"
```

2. 修改模型配置（可选）：编辑 `config/rag.yml`

```yaml
chat_model_name: qwen3-max          # 对话模型
embedding_model_name: text-embedding-v4  # 嵌入模型
```

3. 修改向量检索参数（可选）：编辑 `config/chroma.yml`

```yaml
k: 3                # 检索返回文档数
chunk_size: 200     # 文本分片大小
chunk_overlap: 20   # 分片重叠大小
```

### 启动应用

```bash
streamlit run app.py
```

### 知识库入库

首次运行或新增文档后，需要将文档加载到向量库：

```python
from rags.vector_store import VectorStoreService

vs = VectorStoreService()
vs.load_document()
```

或将 `data/` 目录下的 `.txt` / `.pdf` 文件替换/新增后，系统会自动通过 MD5 去重完成增量入库。

## 项目结构

```
Agent_Project/
├── agent/                    # Agent 层
│   ├── react_agent.py        # ReAct 智能体定义
│   └── tools/
│       ├── agent_tools.py    # 工具函数集
│       └── middleware.py     # 中间件（监控、日志、提示词切换）
├── config/                   # 配置文件
│   ├── rag.yml               # 模型配置
│   ├── chroma.yml            # 向量库配置
│   ├── prompts.yml           # 提示词路径配置
│   └── agent.yml             # Agent 配置
├── data/                     # 知识库文档
│   └── external/             # 外部模拟数据
├── model/                    # 模型工厂
│   └── factory.py            # 模型实例化
├── prompts/                  # 提示词模板
│   ├── main_prompt.txt       # 主系统提示词
│   ├── rag_summarize.txt     # RAG 总结提示词
│   └── report_prompt.txt     # 报告生成提示词
├── rags/                     # RAG 服务层
│   ├── rag_service.py        # 检索+总结服务
│   └── vector_store.py       # 向量存储服务
├── utils/                    # 工具模块
│   ├── config_handler.py     # 配置加载
│   ├── file_handler.py       # 文件处理
│   ├── logger_handler.py     # 日志管理
│   ├── path_tool.py          # 路径工具
│   └── prompt_loader.py      # 提示词加载
├── app.py                    # 应用入口
└── README.md
```

## 工具说明

| 工具名称 | 功能 | 入参 |
|---------|------|------|
| `rag_summarize` | 向量库知识检索 | query: str |
| `get_weather` | 获取城市天气 | city: str |
| `get_user_location` | 获取用户所在城市 | 无 |
| `get_user_id` | 获取用户ID | 无 |
| `get_current_month` | 获取当前月份 | 无 |
| `fetch_external_data` | 获取外部系统记录 | user_id, month |
| `fill_context_for_report` | 触发报告模式提示词切换 | 无 |

## 中间件

- **monitor_tool**：工具调用前后日志记录与异常捕获；拦截 `fill_context_for_report` 设置运行时上下文
- **log_before_model**：模型调用前输出消息摘要日志
- **report_prompt_switch**：根据运行时上下文动态切换系统提示词（常规 → 报告生成）

## License

MIT
