# Engineering RAG — 工程领域 Agentic RAG 智能问答系统

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python)](https://www.python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-7C3AED?logo=langchain)](https://langchain.com)
[![Milvus](https://img.shields.io/badge/Milvus-2.5-00A1EA?logo=milvus)](https://milvus.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-Async%20SSE-009688?logo=fastapi)](https://fastapi.tiangolo.com)

面向工程文档（土木、建筑、结构规范等）的生产级 RAG 系统。核心是一个**自定义的 LangGraph StateGraph**，由单一主 LLM 驱动，自主决策是否检索、评估结果质量、失败时重写查询，最终生成有依据的回答。

<p align="center">
  <video src="video/output.mp4" controls width="100%" alt="系统演示"></video>
</p>

## 特性

- 🧠 **Agentic RAG 自纠正** — 5 节点 StateGraph：LLM 通过 tool calling 决定是否检索、评分检索结果相关性、重写查询（最多重试 2 次）、生成回答。无需独立的小模型做路由/评分
- 🔍 **混合检索** — 稠密向量（BGE-M3）+ 稀疏（BM25）+ 交叉编码器重排（BGE-Reranker）
- 💬 **多轮对话** — MemorySaver 保存历史，追问自动改写为独立检索查询
- ⚡ **流式响应** — FastAPI SSE + LCEL 流式输出，Redis 语义缓存（余弦相似度阈值 0.95）
- 📊 **RAGAS 评估** — 消融实验框架，对比 baseline / rerank / hybrid / full 四种配置

## 架构

```
用户问题 → [输入护栏] → decide_retrieval (LLM + tool calling)
                            │
                    调用了工具 ──── 无工具调用
                         │             │
                     retrieve    直接回答 (闲聊/问候)
                         │
                    grade_documents (LLM 评分)
                        │
                  ┌─────┴─────┐
                 相关       不相关 (≤2 次)
                  │             │
              generate    rewrite_query → retrieve (循环)
                  │
                 END
```

流程：

1. **decide_retrieval** — LLM 绑定了 `retrieve` 工具，看问题决定要不要检索
2. **retrieve** — 混合检索（稠密 + BM25 + 重排），产出 context
3. **grade_documents** — LLM 判断检索结果够不够回答，YES 或 NO
4. **rewrite_query** — 不够好时基于历史改写搜索词，重试检索
5. **generate** — 严格基于 context 生成回答

> 最多重试 2 次，之后强制生成，防止死循环。

## 技术栈

| 类别       | 技术                                              |
| ---------- | ------------------------------------------------- |
| 向量库     | Milvus 2.5 / FAISS (fallback)                     |
| 嵌入模型   | BAAI/bge-m3 (1024维, FP16)                        |
| 重排模型   | BAAI/bge-reranker-v2-m3                           |
| Agent 框架 | LangGraph StateGraph + tool calling + MemorySaver |
| LLM        | deepseek-chat (OpenAI 兼容接口)                   |
| 语义缓存   | Redis Stack (向量相似度匹配)                      |
| 文档预处理 | MarkItDown → 混合切分 (保留结构)                 |
| 评估       | RAGAS (四项指标)                                  |
| API        | FastAPI (Async SSE 流式)                          |
| 前端       | Vanilla JS + TailwindCSS                          |
| 部署       | Docker Compose (etcd + MinIO + Milvus + Redis)    |

## 检索管线

```
Query ──→ Milvus 稠密检索 (BGE-M3) ──┐
       │                                ├─→ EnsembleRetriever(0.5/0.5) ──→ BGE-Reranker top-5
       └── BM25 稀疏检索 ───────────────┘
```

BM25 索引持久化到磁盘，下次启动直接加载，跳过重建。

## 多轮对话示例

```
问：混凝土结构有哪些分类？
答：按受力特点可分为...（检索回答）

问：那按施工分类呢？
答：按施工方法可分为现浇混凝土结构、装配式混凝土结构...（LLM 自动识别为追问，改写查询重新检索）
```

## 快速开始

### 前置条件

- Docker Desktop + Python 3.9+
- API Key（硅基流动 / OpenAI 兼容接口）

### 启动

```bash
# 1. 启动基础设施
docker compose up -d

# 2. 配置 .env
# OPENAI_API_KEY=sk-your-key
# OPENAI_API_BASE=https://api.siliconflow.cn/v1
# MODEL_NAME=deepseek-chat

# 3. 运行
python main.py                     # CLI 交互模式
python app.py                      # Web UI (浏览器打开 http://localhost:8000)
python main.py --eval              # RAGAS 快速验证

# 4. 压力测试（需先启动 app.py，建议跳过限流）
pip install httpx
DISABLE_RATE_LIMIT=1 python app.py          # 另开终端，跳过限流
python scripts/load_test.py                             # 中等压力 (并发20, 共60请求)
python scripts/load_test.py --concurrency 30 --total 100  # 高压力
```

## 项目结构

```
src/
├── agent.py                # Agentic RAG 核心 (5 节点 StateGraph)
├── vector_store.py         # 向量库管理 (Milvus/FAISS + BGE-M3)
├── retriever.py            # 检索器 (稠密 + BM25 + 重排)
├── document_processor.py   # 文档加载与切分
├── data_preprocessor.py    # PDF/Word → Markdown 预处理
├── guardrails.py           # 输入/输出安全过滤
└── evaluator.py            # RAGAS 评估封装

eval/                       # 消融实验框架
scripts/
└── load_test.py            # 简易压力测试 (httpx + asyncio)
static/index.html           # Web UI
```

## 评估

四种配置消融对比：

| 配置           | 检索        | 重排 | Agent                 | 缓存  |
| -------------- | ----------- | ---- | --------------------- | ----- |
| baseline       | 稠密 k=5    | —   | —                    | —    |
| rerank         | 稠密 k=10   | ✓   | —                    | —    |
| hybrid         | 稠密 + BM25 | ✓   | —                    | —    |
| **full** | 稠密 + BM25 | ✓   | **Agentic RAG** | Redis |

```bash
python eval/run.py --config full --limit 10
```

## License

MIT
