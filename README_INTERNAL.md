# Engineering RAG: 面向工程领域的检索增强生成系统

面向土木工程、建筑规范等长文本、强结构专业技术文档的生产级 RAG 系统。从文档预处理、向量化索引、混合检索、Agent 推理到自动化评估的全链路实现。

## 目录

- [架构设计](#架构设计)
- [关键设计决策与取舍](#关键设计决策与取舍)
- [提示词设计](#提示词设计)
- [流水线变体](#流水线变体)
- [评估框架](#评估框架)
- [项目结构](#项目结构)
- [快速开始](#快速开始)
- [配置参考](#配置参考)
- [日志体系](#日志体系)
- [技术栈](#技术栈)

---

## 架构设计

```
PDF/Word -> ETL(MarkItDown) -> Markdown -> 混合分块 -> BGE-M3 Embedding -> Milvus(向量库)

                                                                               ┌──────────────────────────┐
                                                                               │   decide_retrieval (LLM   │
                                                                               │    + bind_tools)          │
                                                                               └──────┬─────────┬─────────┘
                                                                                  tool_call   无 tool_call
                                                                                      │           │
                                                                                      ▼           ▼
                                                                               ┌──────────┐ ┌──────────────┐
                                                                               │ retrieve │ │  END (直接回答)│
                                                                               └────┬─────┘ └──────────────┘
                                                                                    ▼
                                                                               ┌──────────────────┐
                                                                               │ grade_documents  │ ← LLM YES/NO
                                                                               └──┬───────┬───────┘
                                                                               相关    不相关(retry≤2)
                                                                                  │         │
                                                                                  ▼         ▼
                                                                               ┌──────┐ ┌──────────────┐
                                                                               │generate│ │rewrite_query │ ──→ retrieve (循环)
                                                                               └──┬───┘ └──────────────┘
                                                                                  │
                                                                                  ▼
                                                                                 END

                                              MemorySaver (thread_id=session_id) ── 多轮对话持久化
```

### 分层职责


| 层级     | 技术选型                        | 职责                                                     | 关键指标              |
| -------- | ------------------------------- | -------------------------------------------------------- | --------------------- |
| 网关层   | FastAPI (Async) + SSE           | 流式响应、请求日志、CORS                                 | TTFT < 1s             |
| Agent 层 | LangGraph StateGraph + MemorySaver | Agentic RAG 循环：工具调用决策 → 检索 → 评分 → 重写 → 生成，Redis 语义缓存拦截 | 首 Token 延迟, 自纠正次数 |
| 检索层   | Milvus + BM25 + BGE-Reranker    | 稠密检索 + 稀疏匹配 + 交叉编码器重排序                   | Recall@5, Precision@5 |
| 嵌入层   | BGE-M3 (HuggingFace/ModelScope) | 文本向量化 (FP16 半精度 CUDA)                            | 嵌入维度 1024         |
| 缓存层   | Redis Stack (RediSearch)        | 语义向量缓存，余弦相似度阈值匹配                         | 命中率 ~80%           |
| 文档层   | MarkItDown ETL + 混合切分       | 异构文档标准化、结构感知分块                             | 块重叠 128 tokens     |
| 评估层   | RAGAS                           | Context Precision/Recall, Faithfulness, Answer Relevancy | 四项指标独立评分      |

---

## 关键设计决策与取舍

### 1. Milvus vs FAISS: 向量数据库选型

**背景**: 早期版本使用 FAISS 本地文件索引，每个部署实例需要独立构建和加载索引。

**为什么最终选择 Milvus**:


| 维度       | FAISS (本地文件)                  | Milvus (分布式)          |
| ---------- | --------------------------------- | ------------------------ |
| 索引存储   | 文件系统 (`index.faiss`)          | 分布式 (MinIO + etcd)    |
| 并发支持   | 单进程，多进程需手动复制索引      | 原生支持高并发查询       |
| 增量更新   | 支持 (add_documents + save_local) | 原生支持，自动持久化     |
| 元数据过滤 | 有限 (需遍历 docstore)            | 原生标量字段过滤下推     |
| 部署迁移   | 需复制索引文件                    | 独立服务，客户端连接即可 |
| 适用场景   | 开发/单机原型                     | 生产/多实例部署          |

**取舍**: Milvus 引入额外的运维成本 (etcd + MinIO + Milvus 三个容器)，但换来了分布式查询能力和元数据过滤下推。对于单机开发场景仍保留 FAISS fallback 支持，启动时自动检测 Milvus 可达性，不可用时无缝切换。

### 2. 文档预处理: MarkDown 优先策略

**问题**: 工程领域 PDF 包含大量表格、页眉页脚、多栏布局，直接对 PDF 切分会导致严重的语义断裂。

**方案**: 引入微软 MarkItDown 工具，先将所有异构文档统一转为结构化 Markdown，再执行切分。

```
原始 PDF -> MarkItDown 解析 -> 结构化 Markdown -> MarkdownHeaderTextSplitter (按标题层级)
                                                         |
                                                    RecursiveCharacterTextSplitter (长度控制)
                                                         |
                                                     混合切块 (保留层级元数据)
```

MarkdownHeaderTextSplitter 先行按文档标题层级 (h1/h2/h3) 切分，保留章节结构完整性；RecursiveCharacterTextSplitter 再将过长的块按分隔符递归截断，设置 128 token 重叠保持上下文连贯。

### 3. 混合检索架构设计

**动机**: 工程领域存在大量专业术语和编号 (规范编号、材料牌号、章节编号)，纯稠密检索对低频术语的召回效果差。

**方案**: 双路召回 + 融合 + 重排序

- **稠密通路** (Milvus): BGE-M3 向量化，捕获语义相似性
- **稀疏通路** (BM25): 词袋匹配，精确捕获术语命中
- **融合策略**: EnsembleRetriever 加权合并 (稠密:稀疏 = 0.5:0.5)
- **重排序**: BAAI/bge-reranker-v2-m3 交叉编码器对 Top-K 结果逐对打分，消除融合阶段引入的噪声

**取舍**: 混合检索增加了推理延迟 (BM25 构建 + 双路检索 + 重排)，但显著提升了对低频专业术语的召回率。在评估框架中可通过消融实验量化这一取舍。

### 4. LLM 推理参数


| 参数              | 值   | 说明                               |
| ----------------- | ---- | ---------------------------------- |
| temperature       | 0.1  | 低温度，保留一定灵活性但约束随机性 |
| top_p             | 0.9  | 较宽采样，平衡事实性与表达多样性   |
| stream_usage      | true | 流式模式下统计 Token 用量          |
| frequency_penalty | 0.2  | 轻微防重复                         |
| presence_penalty  | 0.0  | 禁用话题偏移惩罚                   |
| max_tokens        | 1024 | 最大输出长度                       |

### 5. Redis 语义缓存

**设计**: 使用 Redis Stack (内置 RediSearch 模块) 存储历史问答的向量表示。新查询向量与缓存历史向量计算余弦相似度，超过 0.95 阈值则直接返回缓存答案。

**取舍**: 缓存拦截高频相似问题 (预计 ~80%)，显著降低 LLM Token 消耗和响应延迟。代价是需要维护额外的 Redis 服务和向量相似度计算的额外开销。相似度阈值需根据场景调优 — 过高则命中率低，过低则可能返回不相关缓存答案。

**踩坑笔记**: 见 [docs/project_tips.md](docs/project_tips.md) 坑 7 — Redis-py 7.x 兼容性问题。

### 6. 模型选择

**Embedding**: BAAI/bge-m3

- 支持稠密 + 稀疏 + 多向量三种检索范式
- 多语言 (中文 + 英文术语混排)
- 最大输入长度 8192 tokens
- FP16 半精度推理，显存占用降低约 50%

**Reranker**: BAAI/bge-reranker-v2-m3

- 交叉编码器架构，精度优于双编码器
- FP16 加速，单次推理约 10-50ms (GPU)

**LLM (问答)**: deepseek-chat (硅基流动 / OpenAI 兼容接口)

**LLM (评估裁判)**: deepseek-chat

### 7. BM25 索引磁盘持久化

**问题**: BM25 稀疏索引每次启动需重新构建，文档量大时耗时较长。

**方案**: BM25 检索器序列化为 pickle 文件缓存到 `cache/bm25_retriever.pkl`，同时存储文档数做校验。下次启动时若文档数未变则直接从磁盘加载，跳过重建。文档更新时自动重建并更新缓存。

### 8. 模型下载策略: ModelScope 优先

国内网络环境访问 HuggingFace 不稳定，采用 ModelScope 镜像下载模型，自动缓存到 `model/` 目录。支持增量下载和断点续传，避免重复下载。

### 9. FAISS 懒加载

当使用 Milvus 作为向量库时，FAISS 不再在顶层导入，改为仅在 Milvus 连接失败回退到 FAISS 时才懒加载，减少不必要的导入开销。

---

## 提示词设计

Agent 采用单一主 LLM + 5 节点 StateGraph 编排，所有决策均由主模型通过 tool calling 完成：

### 1. decide_retrieval 节点（入口节点）

主 LLM（`self.llm.bind_tools([retrieve_tool])`）通过工具调用判断：

- **调用了 retrieve 工具** → 提取 search_query，走检索路径
- **没调用工具** → 直接回答（问候、闲聊等）

自动提取对话历史（MemorySaver），追问场景正确识别并改写为独立查询传给检索工具。

Prompt：

```python
DECIDE_RETRIEVE_TOOL_PROMPT = """你是一个资深的工程领域AI助手...
【工作方式】
1. 用户问候或闲聊时，直接友好回答，不要调用工具。
2. 用户提出工程专业问题时，调用 retrieve 工具检索知识库获取参考资料。
3. 【重要】如果用户的问题是追问（如"那按施工分类呢"），
   需结合对话历史将其改写为独立的搜索查询传给 retrieve 工具。

对话历史：
{history_str}

用户问题：{question}"""
```

### 2. retrieve 节点

执行向量检索（稠密 + BM25 稀疏 + BGE-Reranker 重排），结果写入 context。

### 3. grade_documents 节点

LLM 纯文本判断检索结果是否相关（YES/NO）：
- **相关** → 走 generate 节点
- **不相关**（retry_count < 2）→ 走 rewrite_query 节点
- **不相关**（retry_count ≥ 2）→ 强制走 generate，防死循环

Prompt：

```python
EVAL_PROMPT = (
    '判断以下搜索结果是否足以回答用户问题。只返回 YES 或 NO。\n\n'
    '用户问题：{question}\n\n'
    '搜索结果：\n{docs}\n\n'
    '这些内容足够回答用户问题吗（YES / NO）：'
)
```

### 4. rewrite_query 节点

基于对话历史和当前搜索结果，LLM 改写搜索词以获得更好的检索结果，然后循环回 retrieve 节点。

Prompt：

```python
REWRITE_PROMPT = (
    '基于对话历史和当前的搜索结果，改写搜索查询以获得更好的检索结果。'
    '只返回改写后的查询文本，不要解释。\n\n'
    '对话历史：\n{history}\n\n'
    '当前问题：{question}\n\n'
    '当前搜索结果摘要：\n{context_summary}\n\n'
    '改写后的搜索查询：'
)
```

### 5. generate 节点

基于 context + question，LLM 生成最终回答。严格约束基于资料回答，不编造信息。

Prompt：

```python
GENERATE_PROMPT = """你是一个资深的工程领域AI助手...
请严格基于【参考资料】回答用户的问题，要求专业、严谨、条理清晰。
如果参考资料中没有足够信息，请明确回答"抱歉，根据现有资料，我无法回答这个问题"。
不要编造参考资料中不存在的信息。

【参考资料】:
{context}

【用户问题】:
{question}

请给出你的回答："""
```

### 设计要点

- **单一主 LLM**: 不再使用独立的小模型做路由/重写/评分，所有决策由主 LLM 通过 tool calling + 结构化输出完成，消除小模型误判
- **自纠正循环**: grade → rewrite → retrieve 自动重试，最大 2 次，显著提升检索质量
- **追问感知**: MemorySaver 自动管理对话历史，decide_retrieval 节点的 prompt 中包含历史，LLM 自动将追问改写为独立查询
- **无路由分类器**: 不再有 classify_node / direct_node / reject_node，所有路由逻辑由 LLM 工具调用自然决定

---

## 安全机制

系统内置多层安全防护，覆盖输入、路由、输出、API 四个层面。

### 防护层级

```
输入 → [输入护栏] → [Agentic RAG] → [输出护栏] → 响应
        ①                              ③
                                    [API 频率限制] ④
                                    [API 认证]    ⑤
```

### ① 输入护栏

对所有用户输入进行检查，拦截不合规内容：

- **空输入/超长检查**: 空问题直接拒绝，超过 500 字截断
- **敏感词过滤**: 内置违规关键词表（涉政、暴力违法、色情等），命中直接拒绝
- **提示注入检测**: 正则匹配中英文注入模式（如"忽略以上指令"、"you are now a"等），防止 prompt 攻击

| 层级 | 机制 | 位置 |
|------|------|------|
| Agent 层 | `check_input()` | [src/guardrails.py](src/guardrails.py) |

### ② 路由分类护栏（已移除）

> 旧版本使用独立的小模型做 3 路由分类（rag/direct/reject），
> 当前版本已整合到主 LLM 的 tool calling 决策中，不再有独立的路由分类器。

### ③ 输出护栏

对 LLM 生成的内容做后处理检查：

- **敏感词检测**: 输出中若包含违规内容，替换为安全提示
- **空内容检查**: 空回答替换为异常提示

> 注意：异步 SSE 流式模式下输出护栏不生效（边生成边推送），同步 CLI 模式完整生效。

### ④ API 频率限制

FastAPI 接口按 IP 限制请求频率：

| 接口 | 限制 | 超出返回 |
|------|------|---------|
| `/api/ask/stream` | 30 次/分钟/IP | 429 Too Many Requests |
| `/api/health` | 60 次/分钟/IP | 429 Too Many Requests |
| `/static/*`、`/` | 不限流 | — |

### ⑤ API 认证

可选 Bearer Token 认证（通过环境变量 `API_AUTH_TOKEN` 开启）：

| 状态 | 行为 |
|------|------|
| 未设置 `API_AUTH_TOKEN` | 认证跳过（本地开发模式） |
| 已设置 `API_AUTH_TOKEN` | 所有 `/api/` 请求需带 `Authorization: Bearer <token>`，否则返回 403 |

### 安全配置示例

```bash
# .env 中开启 API 认证
API_AUTH_TOKEN=your-secret-token
```

### 更多参考

- 护栏实现: [src/guardrails.py](src/guardrails.py)
- Agent 集成: [src/agent.py](src/agent.py) `_guardrail()` / `_output_guardrail()`
- API 层集成: [app.py](src/../app.py) `limiter` / `verify_auth`

---


| 变体     | 检索策略             | 重排序             | Agent     | 缓存  | 说明         |
| -------- | -------------------- | ------------------ | --------- | ----- | ------------ |
| baseline | 稠密 (k=5)           | 无                 | 无        | 无    | 性能下界     |
| rerank   | 稠密 (k=10)          | bge-reranker-v2-m3 | 无        | 无    | 重排序贡献   |
| hybrid   | 稠密 + BM25 加权融合 | bge-reranker-v2-m3 | 无        | 无    | 混合检索贡献 |
| full     | 稠密 + BM25 + 重排   | bge-reranker-v2-m3 | 5节点 StateGraph | Redis | 全量生产线   |

> full 配置使用 Agentic RAG 模式（decide → retrieve → grade → rewrite → generate），
> 其他配置为消融实验的简化基线，不包含 Agent 层迭代。

评估框架支持上述所有变体的消融对比，详见 [eval/README.md](eval/README.md)。

---

## 评估框架

基于 RAGAS 的自动化消融实验框架，支持多配置横向对比。

```bash
# 单配置评估（默认使用 Milvus）
python eval/run.py --config baseline -s eval/data/dataset.jsonl --sample 200 --output results.json

# 全配置消融对比
python eval/run.py --config all -s eval/data/dataset.jsonl --sample 100 --output results/comparison.json

# 强制使用 FAISS
python eval/run.py --config full -s eval/data/dataset.jsonl --sample 50 --no-milvus

# 使用 Milvus 后端
python eval/run.py --config hybrid -s eval/data/dataset.jsonl --sample 200
```

详细文档见 [eval/README.md](eval/README.md)。

---

## 日志体系

系统内置多层次日志，覆盖运维监控和性能分析。

### 日志文件清单


| 文件                     | 格式  | 内容                                   |
| ------------------------ | ----- | -------------------------------------- |
| `logs/startup.json`      | JSONL | 每次启动的耗时、内存、GPU、文档数      |
| `logs/access.json`       | JSONL | 每次问答的 query、TTFT、tokens、计费   |
| `logs/rag_product_access.log` | TEXT  | 应用级日志 + HTTP 请求日志 (Redis 命中、路由分类、检索异常等) |

### 启动日志 (`logs/startup.json`)

每次启动记录一条 JSON，包含：

```json
{
  "event": "startup",
  "total_sec": 45.2,
  "steps": {
    "step1_embedding": 10.5,
    "step2_etl": 3.2,
    "step3_vector_index": 15.1,
    "step4_retriever": 5.3,
    "step5_llm": 1.2
  },
  "memory_mb": {
    "before": {"rss_mb": 120},
    "after_model": {"rss_mb": 800, "gpu_mb": 512},
    "after_index": {"rss_mb": 850, "gpu_mb": 1024},
    "final": {"rss_mb": 900, "gpu_mb": 1280}
  },
  "model": "Qwen/Qwen3-30B-A3B-Instruct-2507",
  "doc_count": 150
}
```

### 访问日志 (`logs/access.json`)

每次问答记录一条 JSON，包含：

```json
{
  "session_id": "a1b2c3d4",
  "query": "混凝土养护时间是多少？",
  "route": "rag",
  "cache_hit": false,
  "ttft_sec": 2.34,
  "total_time_sec": 8.41,
  "retrieval_time_sec": 1.52,
  "input_tokens": 1651,
  "output_tokens": 349,
  "tokens_per_sec": 41.5,
  "cost_yuan": 0.01686,
  "model": "Qwen/Qwen3-30B-A3B-Instruct-2507"
}
```

### Token 计费

通过环境变量配置模型单价：

```
LLM_INPUT_PRICE=0.005     # 元/1K tokens (输入)
LLM_OUTPUT_PRICE=0.015    # 元/1K tokens (输出)
```

默认值对应 Qwen3-30B-A3B 在硅基流动的定价。

---

## 项目结构

```
g:/lmq/rag/
├── main.py                  # 系统入口: CLI 交互 / RAGAS 冒烟测试
├── app.py                   # FastAPI 微服务 (SSE 流式, ASGI 日志)
├── run.bat                  # Windows 一键启动 (自动打开浏览器)
├── setup.bat                # Windows 环境初始化
├── docker-compose.yml       # Milvus + Redis Stack 容器编排
├── .env                     # API Key / 模型配置 (不提交)
│
├── src/
│   ├── data_preprocessor.py    # ETL: MarkItDown PDF/Word → Markdown
│   ├── document_processor.py   # 文档加载 + 混合切分
│   ├── vector_store.py         # VectorStoreManager: FAISS/Milvus + BGE-M3
│   ├── retriever.py            # RetrieverManager: 稠密+稀疏+重排
│   ├── agent.py                # EngineeringAgent: Agentic RAG (5节点 StateGraph, tool calling, MemorySaver, 语义缓存, 计费)
│   └── evaluator.py            # RagasEvaluator 封装
│
├── eval/                     # 评估框架
│   ├── run.py                # CLI 入口 (--config baseline|rerank|hybrid|full|all)
│   ├── data_loader.py        # 多格式数据加载
│   ├── pipeline_baseline.py  # BaselineRAG
│   ├── pipeline_variants.py  # RerankRAG / HybridRAG / FullRAG
│   └── README.md             # 评估框架文档
│
├── static/
│   └── index.html            # Web UI 单页应用 (TailwindCSS + SSE)
│
├── logs/                     # 运行时日志 (JSONL + TEXT)
│   ├── startup.json
│   ├── access.json
│   └── rag_product_access.log
│
├── cache/                    # 运行时缓存 (BM25 检索器 pickle, 不提交)
├── faiss_index/              # FAISS 索引 (运行时生成, 不提交)
├── dataset/                  # ETL 产出的 Markdown 文件
├── data/                     # 原始 PDF/TXT 源文件
└── model/                    # 本地模型缓存 (HuggingFace/ModelScope)
```

---

## 快速开始

### 前置条件

- Docker Desktop (Windows) / Docker Engine (Linux)
- Python 3.9+
- NVIDIA GPU + CUDA 12.1 (可选，CPU 亦可运行)

### 第一步：启动基础设施 (Milvus + Redis)

Milvus 由三个组件组成：**etcd** (元数据)、**MinIO** (持久化)、**Milvus** (检索引擎)。Redis Stack 用于语义缓存。

**启动所有服务：**

```bash
docker compose up -d
```

**确认服务状态：**

```bash
docker compose ps

# 预期输出：
# NAME         IMAGE                              STATUS         PORTS
# rag-etcd     quay.io/coreos/etcd:v3.5.18        Up 2 minutes   2379-2380/tcp
# rag-milvus   milvusdb/milvus:v2.5.4             Up 2 minutes   0.0.0.0:19530->19530/tcp
# rag-minio    minio/minio:RELEASE.2025-02-28     Up 2 minutes   0.0.0.0:9000-9001->9000-9001/tcp
# rag-redis    redis/redis-stack-server:latest     Up 2 minutes   0.0.0.0:6379->6379/tcp
```

**Redis 部署要点：**

> **必须使用 `redis/redis-stack-server` 镜像**，普通 `redis:7-alpine` 不包含 RediSearch 模块，无法支持向量搜索。更换镜像后需要先 down 再 up 以重建容器，否则旧容器仍在运行：
>
> ```bash
> docker compose down redis
> docker compose up -d redis
> ```

**测试连接：**

```bash
# Milvus 连接测试
python -c "from pymilvus import connections; connections.connect(host='localhost', port='19530'); print('OK')"

# Redis 连接测试
python -c "import redis; r=redis.Redis(host='localhost', port=6379); print(r.ping())"
```

**停止服务：**

```bash
docker compose down
```

**清除数据（重建索引时需要）：**

```bash
docker compose down -v
```

### 第二步：安装 Python 依赖

```bash
# 一键安装 (使用 uv, 推荐)
setup.bat

# 或手动安装
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 第三步：配置 .env

```bash
# 创建 .env 文件, 填入 API Key
OPENAI_API_KEY=sk-your-api-key
OPENAI_API_BASE=https://api.siliconflow.cn/v1
MODEL_NAME=deepseek-chat

# Token 计费 (可选, 默认 deepseek-chat 定价)
LLM_INPUT_PRICE=0.005
LLM_OUTPUT_PRICE=0.015
```

### 第四步：启动系统

```bash
# 方式一: 一键启动 (Web UI)
run.bat

# 方式二: CLI 交互模式
python main.py

# 方式三: RAGAS 冒烟测试
python main.py --eval
```

### 第五步：访问 Web UI

打开浏览器访问 `http://127.0.0.1:8000`

`run.bat` 会自动检测端口就绪后打开浏览器。Web UI 特性：

- GPT 风格对话界面 (蓝白色主题)
- 流式 SSE 输出 (打字机效果)
- Markdown 渲染
- 会话历史管理
- 侧边栏/移动端适配

---

## 配置参考

### 环境变量


| 变量                  | 默认值                             | 说明                           |
| --------------------- | ---------------------------------- | ------------------------------ |
| `OPENAI_API_KEY`      | —                                 | 问答 LLM 的 API Key (硅基流动) |
| `OPENAI_API_BASE`     | —                                 | 问答 LLM 的 API 地址           |
| `MODEL_NAME`          | `deepseek-chat`                    | 问答模型名                     |
| `RAGAS_EVAL_API_KEY`  | —                                 | 评估模型的独立 API Key         |
| `RAGAS_MODEL_NAME`    | `deepseek-chat`                    | 评估裁判模型名                 |
| `RAGAS_EVAL_API_BASE` | —                                 | 评估模型 API 地址              |
| `LLM_INPUT_PRICE`     | `0.005`                            | 输入价格 (元/1K tokens)        |
| `LLM_OUTPUT_PRICE`    | `0.015`                            | 输出价格 (元/1K tokens)        |
| `REDIS_URL`           | `redis://localhost:6379`           | Redis 连接地址                 |
| `HF_ENDPOINT`         | `https://hf-mirror.com`            | HuggingFace 镜像地址           |

### LLM 推理参数

在 [main.py](main.py#L300-L309) 中硬编码：


| 参数              | 值   | 说明                               |
| ----------------- | ---- | ---------------------------------- |
| temperature       | 0.1  | 低温度，保留一定灵活性但约束随机性 |
| top_p             | 0.9  | 较宽采样，平衡事实性与表达多样性   |
| stream_usage      | true | 流式模式下统计 Token 用量          |
| frequency_penalty | 0.2  | 轻微防重复                         |
| presence_penalty  | 0.0  | 禁用话题偏移惩罚                   |
| max_tokens        | 1024 | 最大输出长度                       |

### 检索参数


| 参数               | 位置                             | 值      | 说明           |
| ------------------ | -------------------------------- | ------- | -------------- |
| 稠密检索 k         | [retriever.py](src/retriever.py) | 5       | 初筛候选数     |
| BM25 稀疏检索 k    | [retriever.py](src/retriever.py) | 5       | BM25 召回数    |
| 混合检索权重       | [retriever.py](src/retriever.py) | 0.5/0.5 | 稠密:稀疏权重  |
| 重排 top_n         | [retriever.py](src/retriever.py) | 5       | 最终精排输出数 |
| 语义缓存相似度阈值 | [agent.py](src/agent.py)         | 0.95    | 欧氏距离阈值   |

---

## 技术栈


| 类别       | 技术                                            |
| ---------- | ----------------------------------------------- |
| 向量库     | Milvus 2.5 (分布式) / FAISS (单机 fallback)     |
| 嵌入模型   | BAAI/bge-m3 (1024维, FP16, 8192 tokens)         |
| 重排模型   | BAAI/bge-reranker-v2-m3 (CrossEncoder, FP16)    |
| Agent 框架 | LangGraph StateGraph + tool calling + MemorySaver + CompressiveRetriever |
| LLM (问答) | deepseek-chat (OpenAI 兼容接口)                                    |
| LLM (评估) | deepseek-chat (OpenAI 兼容接口)
| 语义缓存   | Redis Stack (RediSearch 向量搜索)               |
| 文档预处理 | MarkItDown + MarkdownHeaderTextSplitter         |
| 评估框架   | RAGAS (ContextPrecision/Recall, Faithfulness)   |
| 部署       | Docker Compose (Milvus + etcd + MinIO + Redis)  |
| API        | FastAPI (Async SSE Streaming)                   |
| 前端       | TailwindCSS CDN + Vanilla JS                    |
| 模型下载   | ModelScope (国内镜像) + HuggingFace (回退)      |
