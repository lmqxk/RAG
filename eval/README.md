# RAG 评估框架

面向检索增强生成系统的流水线评估框架，支持消融实验设计，量化分析检索、重排序、智能体等各模块对最终生成质量的影响。

## 向量存储后端

默认使用 **Milvus 分布式向量库**，同时保留 FAISS 文件索引作为开发环境 fallback。

| 后端 | 适用场景 | 切换方式 |
|------|---------|---------|
| Milvus (默认) | 生产/多实例部署 | `--no-milvus` 切换至 FAISS |
| FAISS | 开发/单机原型 | 默认即 Milvus |

Milvus 基于 Docker Compose 一键部署（含 etcd + MinIO + Milvus）：

```bash
docker compose up -d
```

## 流水线配置

| 配置 | 检索策略 | 重排序 | Agent | 缓存 | 说明 |
|------|---------|--------|-------|------|------|
| baseline | 稠密检索 (k=5) | 无 | 无 | 无 | 性能下限参考 |
| rerank | 稠密检索 (k=10) + 重排 top-5 | bge-reranker-v2-m3 | 无 | 无 | 重排序模块贡献度 |
| hybrid | 稠密 + BM25 混合融合 | bge-reranker-v2-m3 | 无 | 无 | 混合检索贡献度 |
| full | 稠密 + BM25 + 重排 | bge-reranker-v2-m3 | LangGraph Agent | Redis 语义缓存 | 全量生产线 |

### BaselineRAG
纯稠密检索 (similarity 搜索模式, k=5) + 直接 LLM 生成。最简 prompt 模板，无指令包装。作为所有优化方案的下界参考。

### RerankRAG
稠密检索 (k=10, 扩展候选池) + bge-reranker-v2-m3 交叉编码器重排序 (FP16 半精度加速)。重排后截取 top-5。独立衡量重排序阶段性收益。

### HybridRAG
集成检索方案，融合多路召回信号：
- **稠密通路**: Milvus 向量相似度 (语义匹配)
- **稀疏通路**: BM25 关键词检索 (词汇匹配)
- **融合策略**: EnsembleRetriever 加权融合
- **重排序**: 交叉编码器对融合结果重新打分

### FullRAG
全链路生产线，集成所有组件：
- **LangGraph StateGraph Agent**: 意图路由、多轮对话状态管理、MemorySaver 检查点
- **Function Call 工具**: RAG 检索封装为可调用工具，由 LLM function calling 触发
- **Redis 语义缓存**: 向量相似度缓存命中检测，高频问题毫秒级响应
- **会话隔离**: 评估模式下每条查询使用独立 session ID，防止状态污染

## 评估指标

基于 RAGAS 框架，四项标准指标：

| 指标 | 范围 | 说明 |
|------|------|------|
| Context Precision | [0, 1] | 检索结果与问题相关文档的比例 |
| Context Recall | [0, 1] | 应召回的相关文档中被成功检索的比例 |
| Faithfulness | [0, 1] | 生成答案与上下文的事实一致性 |
| Answer Relevancy | [0, 1] | 生成答案对问题的针对性和完整度 |

每种配置独立打分，输出逐问题 metric 值和跨配置聚合均值。

## 使用方式

```bash
# 单配置评估 (默认 Milvus)
python eval/run.py --config baseline -s ./eval/data/dataset.jsonl --sample 200 --output results.json

# 使用 FAISS
python eval/run.py --config full -s ./eval/data/dataset.jsonl --sample 200 --no-milvus

# 全配置消融对比
python eval/run.py --config all -s ./eval/data/dataset.jsonl --sample 100 --output results/comparison.json

# 列出配置
python eval/run.py --list
```

### 参数

| 参数 | 说明 |
|------|------|
| `--config` | 流水线配置: baseline, rerank, hybrid, full, all (默认: baseline) |
| `--source, -s` | 数据集: dnd5e, nq_open, 或 .jsonl / .csv 文件路径 |
| `--limit` | 最大采样数 (取前 N 条) |
| `--sample` | 随机抽样 N 条 (与 --limit 互斥) |
| `--output` | 评估结果保存路径 |
| `--no-milvus` | 使用 FAISS 替代 Milvus |
| `--list` | 列出可用配置 |

### 数据源

| 格式 | 来源 | 必需字段 |
|------|------|---------|
| JSONL | 本地文件 | question, ground_truth |
| CSV | 本地文件 | question, ground_truth (或 expected_answer) |
| dnd5e-srd-qa | HuggingFace | 自动下载缓存 |
| nq_open | HuggingFace | 自动下载缓存 |

## 模块结构

```
eval/
├── run.py                  # CLI 入口，配置分发，边跑边存
├── data_loader.py          # 多格式加载 (JSONL, CSV, HF Datasets)
├── pipeline_baseline.py    # BaselineRAG: 纯稠密 + 直接 LLM
├── pipeline_variants.py    # RerankRAG, HybridRAG, FullRAG
└── README.md
```

## 数据流

```
数据集 (JSONL/CSV/HF)
  -> load_dataset()
  -> (可选) --sample 随机抽样
  -> build_base(): VectorStoreManager + BGE-M3 Embedding
       ├── Milvus (默认): 连接 Milvus，检查 collection 是否存在，否则构建
       └── FAISS (--no-milvus): 检查 local index.faiss，否则构建
  -> build_pipeline(): 实例化配置对应的流水线
  -> run_eval_on_config():
       ├── 逐问题处理:
       │     pipeline.ask(question) -> (answer, contexts)
       │     -> 追加 ragas_input
       │     -> 实时写入 _intermediate.jsonl (崩溃恢复)
       └── RagasEvaluator.run_evaluation()
             -> RAGAS 评分 (question, contexts, answer, ground_truth)
             -> 返回包含指标列的 DataFrame
  -> 输出对比报告 / 保存结果
```

## 输出格式

JSON 数组，每条记录包含：
- `question`: 输入问题
- `contexts`: 检索上下文片段列表
- `answer`: LLM 生成回答
- `ground_truth`: 标准参考答案
- 逐问题指标: context_precision, context_recall, faithfulness, answer_relevancy

多配置运行时额外生成 `_comparison.json` 聚合对比文件。

## 崩溃恢复

支持基于中间 JSONL 文件的断点续跑。中断后使用相同 `--output` 路径重新启动，自动跳过已完成的 question，避免重复计算。

## 依赖

- Python 3.9+
- langchain, langchain-openai
- langgraph (FullRAG Agent)
- faiss-cpu / pymilvus
- sentence-transformers, rank_bm25
- ragas, datasets
- redis (语义缓存, FullRAG)
