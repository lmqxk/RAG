import os
import sys
import time
import json
import uuid
import logging
import warnings

# =====================================================================
# [补丁 0] 设置 Python 输出编码为 UTF-8
# =====================================================================
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
os.environ["PYTHONIOENCODING"] = "utf-8"

# =====================================================================
# [补丁 1] 解决国内无法访问 HuggingFace 导致模型下载失败的网络报错
# =====================================================================
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# =====================================================================
# [补丁 2] 绕过 PyTorch < 2.6 的安全漏洞检查 (CVE-2025-32434)
# =====================================================================
os.environ["TOKENIZERS_PARALLELISM"] = "true"

warnings.filterwarnings("ignore", category=FutureWarning, module="torch.serialization")
# =====================================================================
import os
import argparse
import time
import json
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from src.document_processor import DocumentProcessor
from src.vector_store import VectorStoreManager
from src.retriever import RetrieverManager
from src.agent import EngineeringAgent
from src.evaluator import RagasEvaluator
from src.data_preprocessor import DataPreprocessor

# 加载环境变量 (需要配置 DEEPSEEK_API_KEY 或者 OPENAI_API_KEY)
load_dotenv()


def get_memory_mb() -> dict:
    """获取当前进程内存占用 (MB) 及 GPU 显存"""
    mem = {"rss_mb": 0, "vms_mb": 0, "gpu_mb": 0, "gpu_max_mb": 0}
    try:
        import psutil
        proc = psutil.Process()
        info = proc.memory_info()
        mem["rss_mb"] = round(info.rss / 1024 / 1024, 1)
        mem["vms_mb"] = round(info.vms / 1024 / 1024, 1) if hasattr(info, 'vms') else 0
    except ImportError:
        try:
            import ctypes
            from ctypes import wintypes
            PROCESS_MEMORY_COUNTERS = type('PROCESS_MEMORY_COUNTERS', (ctypes.Structure,), [
                ('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t),
            ])
            kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            h_process = kernel32.GetCurrentProcess()
            kernel32.GetProcessMemoryInfo(h_process, ctypes.byref(counters), counters.cb)
            mem["rss_mb"] = round(counters.WorkingSetSize / 1024 / 1024, 1)
        except Exception:
            pass
    # GPU 显存
    try:
        import torch
        if torch.cuda.is_available():
            try:
                mem["gpu_mb"] = round(torch.cuda.memory_allocated() / 1024 / 1024, 1)
                mem["gpu_max_mb"] = round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1)
            except Exception:
                pass
    except ImportError:
        pass
    return mem


def _ensure_milvus_running(host: str = "localhost", port: str = "19530") -> bool:
    """检测 Milvus 是否可达，若不可达则尝试 docker-compose 启动。返回是否最终可用。"""
    import socket
    def _check():
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(2)
        try:
            s.connect((host, int(port)))
            return True
        except Exception:
            return False
        finally:
            s.close()

    if _check():
        print(f"   -> Milvus 已在 {host}:{port} 运行")
        return True

    print(f"   -> Milvus 未运行，尝试启动 Docker 容器...")

    compose_file = os.path.join(os.path.dirname(__file__), "docker-compose.yml")
    if not os.path.exists(compose_file):
        print("   [WARN] 未找到 docker-compose.yml")
        return False

    import subprocess
    import time

    # 检查 Docker daemon 是否在运行
    try:
        subprocess.run(["docker", "info"], capture_output=True, timeout=5, check=True)
    except Exception:
        print("   [WARN] Docker Desktop 未运行，请手动启动 Docker 后再试")
        print("     或直接启动 Milvus: docker compose -f docker-compose.yml up -d etcd minio milvus")
        return False

    try:
        # 优先使用 docker compose (新版)，回退 docker-compose (旧版)
        compose_cmd = ["docker", "compose"]
        try:
            subprocess.run(compose_cmd + ["version"], capture_output=True, check=True)
        except Exception:
            compose_cmd = ["docker-compose"]

        subprocess.run(
            compose_cmd + ["-f", compose_file, "up", "-d", "etcd", "minio", "milvus", "redis"],
            capture_output=True, timeout=120, check=True,
        )
        print("   -> Docker 容器启动中，等待 Milvus 就绪...")
    except subprocess.CalledProcessError as e:
        err_msg = e.stderr.decode()[:300] if e.stderr else str(e)
        print(f"   [WARN] Docker Compose 启动失败: {err_msg}")
        return False
    except subprocess.TimeoutExpired:
        print("   [WARN] Docker 启动超时 (120s)")
        return False
    except FileNotFoundError:
        print("   [WARN] 未找到 docker-compose 命令")
        return False

    # 轮询等待 Milvus 就绪（最多 60 秒）
    import time
    for i in range(30):
        time.sleep(2)
        if _check():
            print(f"   -> Milvus 已就绪 (等待 {(i+1)*2}s)")
            return True
    print("   [WARN] Milvus 启动超时 (60s)")
    return False


def build_system():
    startup_times = {}
    mem_before = get_memory_mb()
    t_start = time.perf_counter()

    print("\n" + "=" * 60)
    print("  [BUILD] 工程智答 --- 系统启动中...")
    print("=" * 60 + "\n")

    processor = DocumentProcessor(data_dir="./dataset")
    chunks = []

    # 1. 向量化与增量索引
    t_step = time.perf_counter()
    print("[步骤 1/5] 正在加载 BGE-M3 嵌入模型与 Milvus 向量库...")
    vsm = VectorStoreManager(
        model_name="BAAI/bge-m3",
        store_dir="./faiss_index",
        use_fp16=True,
        use_onnx=False,
        use_milvus=True,
        milvus_host="localhost",
        milvus_port="19530",
        milvus_collection="engineering_docs",
    )
    startup_times["step1_embedding"] = round(time.perf_counter() - t_step, 2)
    mem_after_model = get_memory_mb()

    # 2. 文档检测
    t_step = time.perf_counter()
    print("\n[步骤 2/5] 检测新增或变动的文档...")
    changed_files = vsm.filter_new_or_modified_files("./data")
    new_chunks = []

    if changed_files:
        print(f"   -> 发现 {len(changed_files)} 个文档，执行 ETL...")
        preprocessor = DataPreprocessor(raw_dir="data", output_dir="dataset")
        preprocessor.process_all()

        from langchain_community.document_loaders import TextLoader
        changed_docs = []
        for file_path in changed_files:
            try:
                rel_path = os.path.relpath(file_path, "./data")
                md_path = os.path.join("./dataset", os.path.splitext(rel_path)[0] + ".md")
                if os.path.exists(md_path):
                    changed_docs.extend(TextLoader(md_path).load())
                else:
                    print(f"   [WARN] 未找到 Markdown: {md_path}")
            except Exception as e:
                print(f"无法加载 {file_path}: {e}")
        new_chunks = processor.hierarchical_split(changed_docs)
        print(f"   -> 新增 {len(new_chunks)} 个切块。")
    else:
        print("   -> 文档无变化，跳过 ETL。")

    startup_times["step2_etl"] = round(time.perf_counter() - t_step, 2)

    if vsm.use_milvus:
        # Milvus 模式：尝试自动启动 docker 服务
        if not _ensure_milvus_running(vsm.milvus_host, vsm.milvus_port):
            print("   -> 切换至 FAISS 回退模式")
            vsm.use_milvus = False

    t_step = time.perf_counter()
    if vsm.use_milvus:
        print("\n   -> 连接 Milvus...")
        vsm.load_index()
        if vsm.vector_store is not None:
            print("   -> Milvus 索引加载成功！")
        else:
            print("   -> 从文档构建 Milvus 向量索引...")
            docs = processor.load_documents()
            chunks = processor.hierarchical_split(docs)
            if not chunks:
                raise RuntimeError(
                    "\n[系统错误] 无法初始化知识库！\n"
                    "原因: 未检测到任何可用的文档数据。\n"
                    "解决办法: 请在 './data' 文件夹中放入至少一个文本或 PDF 文档后重试。"
                )
            vsm.build_index(chunks)
    else:
        if os.path.exists(os.path.join(vsm.store_dir, "index.faiss")):
            print(f"   -> 加载 FAISS 索引 ({vsm.store_dir})...")
            vsm.load_index()
            if new_chunks:
                vsm.add_documents(new_chunks)
        else:
            print("   -> FAISS 索引不存在，从文档构建...")
            docs = processor.load_documents()
            chunks = processor.hierarchical_split(docs)
            vsm.build_index(chunks)

    startup_times["step3_vector_index"] = round(time.perf_counter() - t_step, 2)
    mem_after_index = get_memory_mb()

    # 3. 混合检索
    t_step = time.perf_counter()
    print("\n[步骤 3/5] 组装混合检索 (Milvus + BM25 + BGE-Reranker)...")
    retriever_manager = RetrieverManager(
        vector_store=vsm.vector_store,
        reranker_model_name="BAAI/bge-reranker-v2-m3"
    )
    print("   -> 构建 BM25 稀疏索引...")
    bm25_docs = chunks if chunks else []
    if not bm25_docs and vsm.vector_store is not None:
        if hasattr(vsm.vector_store, 'docstore'):
            bm25_docs = list(vsm.vector_store.docstore._dict.values())
        else:
            try:
                from pymilvus import Collection, connections
                connections.connect(host=vsm.milvus_host, port=vsm.milvus_port)
                collection = Collection(vsm.milvus_collection)
                collection.load()
                results = collection.query(expr="", output_fields=["text"], limit=10000)
                bm25_docs = [Document(page_content=r["text"]) for r in results]
            except Exception as e:
                print(f"   -> 从 Milvus 提取文档失败: {e}")
    if new_chunks:
        bm25_docs.extend(new_chunks)
    if not bm25_docs:
        raise RuntimeError("无法获取文本切块来构建 BM25 索引。")
    retriever_manager.update_hybrid_retriever(bm25_docs)
    compression_retriever = retriever_manager.get_compression_retriever()
    startup_times["step4_retriever"] = round(time.perf_counter() - t_step, 2)
    mem_after_retriever = get_memory_mb()

    # 4. LLM
    t_step = time.perf_counter()
    print("\n[步骤 4/5] 初始化大模型与 Agent...")
    api_key = os.getenv("OPENAI_API_KEY", "your-api-key-here")
    base_url = os.getenv("OPENAI_API_BASE", "your-base_url")
    model_name = os.getenv("MODEL_NAME", "deepseek-chat")
    print(f"   -> 模型: {model_name}  |  API: {base_url}")
    llm = ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=base_url,
        temperature=0.1,
        top_p=0.9,
        stream_usage=True,
        frequency_penalty=0.2,        # 轻微防重复
        presence_penalty=0.0,         # 禁用话题偏移惩罚
        max_tokens=1024,              # 适中长度
    )
    agent = EngineeringAgent(llm=llm, retriever=compression_retriever, embeddings=vsm.embeddings)
    startup_times["step5_llm"] = round(time.perf_counter() - t_step, 2)

    # 5. 启动汇总
    t_total = round(time.perf_counter() - t_start, 2)
    mem_after = get_memory_mb()
    mem_used = round(mem_after.get("rss_mb", 0) - mem_before.get("rss_mb", 0), 1)
    startup_times["total"] = t_total

    summary = {
        "event": "startup",
        "total_sec": t_total,
        "steps": startup_times,
        "memory_mb": {
            "before": mem_before,
            "after_model": mem_after_model,
            "after_index": mem_after_index,
            "after_retriever": mem_after_retriever,
            "final": mem_after,
            "used": mem_used,
        },
        "model": model_name,
        "doc_count": len(bm25_docs),
        "milvus_host": f"{vsm.milvus_host}:{vsm.milvus_port}",
    }
    gpu_info = ""
    if mem_after.get("gpu_mb", 0):
        gpu_info = f" | GPU {mem_after['gpu_mb']}MB / 峰值 {mem_after['gpu_max_mb']}MB"
    print("\n" + "=" * 60)
    done_msg = "  [DONE] 工程智答 启动完成!"
    print(done_msg)
    print(f"  [TIME] 总耗时: {t_total}s")
    print(f"  [MEM] 内存: {mem_used}MB (RSS){gpu_info}")
    print(f"  [DOCS] 文档切块: {len(bm25_docs)} 个")
    print("=" * 60 + "\n")

    # 写入 JSON 日志
    os.makedirs("logs", exist_ok=True)
    with open("logs/startup.json", "a", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")

    # ---- LangGraph 预热：触发 Pregel 图编译，避免首请求 40s TTFT ----
    print("  [WARMUP] 预编译 LangGraph 执行计划...")
    warmup_start = time.time()
    try:
        # 直接触发 graph 编译（不走路由/检索/LLM，仅触发 Pregel 编译）
        from langchain_core.messages import HumanMessage
        warmup_state = {
            "question": "__warmup__",
            "messages": [HumanMessage(content="__warmup__")],
            "context": "",
            "generation": "",
            "search_query": "",
            "retry_count": 0,
        }
        agent.graph.invoke(warmup_state, {"configurable": {"thread_id": "__warmup__"}})
        warmup_sec = round(time.time() - warmup_start, 2)
        print(f"  [WARMUP] 完成! 耗时 {warmup_sec}s")
    except Exception as e:
        print(f"  [WARMUP] 跳过 ({e})")

    return agent, retriever_manager, vsm

def run_interactive_mode(agent):
    """日常使用的 RAG 交互问答模式"""
    session_id = str(uuid.uuid4())[:8]  # 整个会话用同一个 session_id，保证多轮记忆和查询重写生效
    print("\n" + "="*50)
    print("[RAG] 欢迎使用工程领域 RAG 智能问答系统！")
    print(f"   -> 会话 ID: {session_id}")
    print("   -> 请输入你的工程问题（输入 'quit' 或 'exit' 退出）。")
    print("="*50 + "\n")

    while True:
        try:
            user_input = input("\n[User] > ").strip()
            if user_input.lower() in ['quit', 'exit']:
                print("再见！")
                break
            if not user_input:
                continue

            print("\n[Agent] 思考中...\n" + "-"*40)
            # 调用 Agent 进行思考、检索与回答（传入固定 session_id，保证多轮记忆）
            answer = agent.ask(user_input, session_id=session_id)
            print("-" * 40)
            print(f"最终结论: {answer}\n")
        except KeyboardInterrupt:
            print("\n检测到中断，退出系统。")
            break
        except Exception as e:
            print(f"\n[ERROR] 运行中发生错误: {e}")

def run_evaluation_mode(vsm):
    """RAGAS 系统量化评估 - 快速冒烟测试模式"""
    print("\n" + "="*50)
    print("[EVAL] === RAGAS 冒烟测试 ===")
    print("="*50 + "\n")
    print("[INFO] 如需完整的端到端评估 (检索+生成+评分)，请使用:")
    print("   python eval/eval.py")
    print()

    eval_api_key = os.getenv("RAGAS_EVAL_API_KEY")
    if not eval_api_key:
        print("[WARN] 未检测到 RAGAS_EVAL_API_KEY，无法启动评估模型！请检查 .env 配置。")
        return

    eval_model_name = os.getenv("RAGAS_MODEL_NAME", "deepseek-ai/DeepSeek-V3")
    eval_base_url = os.getenv("OPENAI_API_BASE", "your-base_url")

    print(f"-> 正在初始化裁判模型: {eval_model_name}")
    eval_llm = ChatOpenAI(
        model=eval_model_name,
        api_key=eval_api_key,
        base_url=eval_base_url,
        temperature=0.0,  # 评判时保持确定性
        top_p=0.9,
        frequency_penalty=0.2,        # 轻微防重复
        presence_penalty=0.0,         # 禁用话题偏移惩罚
        max_tokens=1024,              # 适中长度
    )

    # 将评委大模型（eval_llm）和本地嵌入模型（vsm.embeddings）传入评估器
    evaluator = RagasEvaluator(llm=eval_llm, embeddings=vsm.embeddings)

    # 内置样例：快速冒烟测试
    sample_eval_data = [
        {
            "question": "普通混凝土养护时间是多少？",
            "contexts": ["《建筑工程规范》第1条：普通硅酸盐水泥混凝土的养护时间不得少于7天。"],
            "answer": "根据规范，普通硅酸盐水泥混凝土的养护时间不得少于7天。",
            "ground_truth": "不得少于7天"
        }
    ]

    print("-> 开始冒烟测试...\n")
    df = evaluator.run_evaluation(sample_eval_data)
    evaluator.print_report(df)
    print("[DONE] 冒烟测试完成。")

def main():
    parser = argparse.ArgumentParser(description="工程领域 RAG 智能问答系统")
    parser.add_argument("--eval", action="store_true", help="RAGAS 冒烟测试模式 (完整评估请使用 eval/eval.py)")
    args = parser.parse_args()

    # 配置日志：写入 logs/rag_product_access.log + stdout
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("logs/rag_product_access.log", encoding='utf-8'),
        ]
    )

    agent, retriever, vsm = build_system()

    if args.eval:
        run_evaluation_mode(vsm)
    else:
        run_interactive_mode(agent)

if __name__ == "__main__":
    main()
 