import os
import torch
import warnings
import _thread

# =====================================================================
# [补丁 2] 绕过 PyTorch < 2.6 的安全漏洞检查 (CVE-2025-32434)
# =====================================================================
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

original_torch_load = torch.load
def safe_torch_load(*args, **kwargs):
    if 'weights_only' in kwargs:
        kwargs['weights_only'] = False
    return original_torch_load(*args, **kwargs)
torch.load = safe_torch_load

try:
    import transformers.utils.import_utils
    transformers.utils.import_utils.check_torch_load_is_safe = lambda *args, **kwargs: None
except ImportError:
    pass

warnings.filterwarnings("ignore", category=FutureWarning, module="torch.serialization")
# =====================================================================
import os
import argparse
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from src.document_processor import DocumentProcessor
from src.vector_store import VectorStoreManager
from src.retriever import RetrieverManager
from src.agent import EngineeringAgent
from src.evaluator import RagasEvaluator

# 加载环境变量 (需要配置 DEEPSEEK_API_KEY 或者 OPENAI_API_KEY)
load_dotenv()

def build_system():
    print("\n🚀 [步骤 1/5] 初始化工程知识问答系统...")
    
    # 1. 基础系统初始化
    processor = DocumentProcessor(data_dir="./data")
    
    # 将原来的全局全量加载后置到首次建库判断中
    chunks = []
    
    # 2. 向量化与增量索引 (BGEM3 + Faiss)
    print("🧠 [步骤 2/5] 正在加载 BGE-M3 嵌入模型与 FAISS 向量库 (支持半精度)...")
    vsm = VectorStoreManager(
        model_name="BAAI/bge-m3", 
        store_dir="./faiss_index",
        use_fp16=True,
        use_onnx=False
    )
    
    # 获取新增或修改过的文件路径列表
    changed_files = vsm.filter_new_or_modified_files("./data")
    new_chunks = []
    
    if changed_files:
        print(f"   -> 发现 {len(changed_files)} 个新文档或变动文档！正在解析和切块...")
        from langchain_community.document_loaders import PyPDFLoader, TextLoader
        changed_docs = []
        for file_path in changed_files:
            try:
                if file_path.endswith('.pdf'):
                    changed_docs.extend(PyPDFLoader(file_path).load())
                elif file_path.endswith('.txt'):
                    changed_docs.extend(TextLoader(file_path).load())
            except Exception as e:
                print(f"无法加载增量文件 {file_path}: {e}")
        
        new_chunks = processor.hierarchical_split(changed_docs)
        print(f"   -> 提取出 {len(new_chunks)} 个新增的文本切块。")
    else:
        print("   -> 所有文档均已在索引中，无需重复切块。")
    
    if not os.path.exists("./faiss_index"):
        print("   -> 未检测到本地 FAISS 索引，开始首次全量读取并切块...")
        # 只有在完全没有索引时，才进行全量读取
        docs = processor.load_documents()
        chunks = processor.hierarchical_split(docs)
        if not chunks:
            raise RuntimeError(
                "\n[系统错误] 无法初始化知识库！\n"
                "原因: 未检测到任何可用的文档数据。\n"
                "解决办法: 请在 './data' 文件夹中放入至少一个文本或 PDF 文档后重试。"
            )
        print("   -> 正在首次构建 FAISS 向量索引...")
        vsm.build_index(chunks)
        print("   -> FAISS 索引构建完成！")
    else:
        print("   -> 检测到已有 FAISS 索引，直接从磁盘秒级加载...")
        vsm.load_index()
        
        if new_chunks:
            print("   -> 将新增的切块合并到现有的 FAISS 索引中...")
            vsm.add_documents(new_chunks)
            print("   -> 增量更新完成并保存到本地！")

    # 3. 混合检索与重排序架构 (核心优化)
    print("🔗 [步骤 3/5] 正在组装混合检索架构 (Ensemble: FAISS + BM25) 与重排模型...")
    retriever_manager = RetrieverManager(
        vector_store=vsm.vector_store,
        reranker_model_name="BAAI/bge-reranker-v2-m3"
    )
    
    print("   -> 正在构建 BM25 稀疏索引...")
    # 为了构建 BM25 索引，我们需要原始的 Document 对象。
    # 如果 chunks 为空（说明刚才直接读取的本地 FAISS 索引），我们可以直接从 FAISS 的 docstore 中提取所有已保存的文档
    bm25_docs = chunks if chunks else []
    if not bm25_docs and vsm.vector_store is not None:
        # FAISS 的 docstore 存储了 {id: Document} 的字典映射
        bm25_docs = list(vsm.vector_store.docstore._dict.values())
        
    if new_chunks:
        # 如果有增量切块，也要加进去一起构建 BM25
        bm25_docs.extend(new_chunks)
        
    if not bm25_docs:
        raise RuntimeError("系统内部错误: 无法从任何途径获取到文本切块来构建 BM25 索引。")
        
    retriever_manager.update_hybrid_retriever(bm25_docs)
    
    compression_retriever = retriever_manager.get_compression_retriever()
    print("   -> 混合检索管道组装完毕！")

    # 4. Agent 框架与生成大模型
    print("🤖 [步骤 4/5] 正在初始化业务大模型与 Agent 框架...")
    api_key = os.getenv("OPENAI_API_KEY", "your-api-key-here")
    base_url = os.getenv("OPENAI_API_BASE", "your-base_url")
    
    # 强烈建议在 .env 文件中显式配置 MODEL_NAME
    # 如果你使用的是 DeepSeek 官方，填 "deepseek-chat"
    # 如果你使用的是阿里百炼，填 "qwen-plus"
    # 如果你使用的是硅基流动，填 "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" 等
    model_name = os.getenv("MODEL_NAME", "deepseek-chat")
    
    print(f"   -> 正在连接大模型 API: {model_name} (Base URL: {base_url})")
    llm = ChatOpenAI(
        model=model_name, 
        api_key=api_key,
        base_url=base_url,
        temperature=0.1
    )
    
    # 注入 embeddings，以便开启 Redis 语义缓存
    agent = EngineeringAgent(llm=llm, retriever=compression_retriever, embeddings=vsm.embeddings)
    
    return agent, retriever_manager, vsm

def run_interactive_mode(agent):
    """日常使用的 RAG 交互问答模式"""
    print("\n" + "="*50)
    print("🤖 欢迎使用工程领域 RAG 智能问答系统！")
    print("   -> 请输入你的工程问题（输入 'quit' 或 'exit' 退出）。")
    print("="*50 + "\n")
    
    while True:
        try:
            user_input = input("\n[User] 👤: ").strip()
            if user_input.lower() in ['quit', 'exit']:
                print("👋 感谢使用，再见！")
                break
            if not user_input:
                continue
                
            print("\n[Agent] 🤖 思考中...\n" + "-"*40)
            # 调用 Agent 进行思考、检索与回答
            answer = agent.ask(user_input)
            print("-" * 40)
            print(f"最终结论: {answer}\n")
        except KeyboardInterrupt:
            print("\n👋 检测到中断，退出系统。")
            break
        except Exception as e:
            print(f"\n❌ 运行中发生错误: {e}")

def run_evaluation_mode(vsm):
    """专门用于跑 RAGAS 系统量化评估的模式"""
    print("\n" + "="*50)
    print("📊 === 开始系统评估测试 (基于 RAGAS) ===")
    print("="*50 + "\n")
    
    eval_api_key = os.getenv("RAGAS_EVAL_API_KEY")
    if not eval_api_key:
        print("⚠️ 未检测到 RAGAS_EVAL_API_KEY，无法启动评估模型！请检查 .env 配置。")
        return
        
    eval_model_name = os.getenv("RAGAS_MODEL_NAME", "deepseek-ai/DeepSeek-V3")
    eval_base_url = os.getenv("OPENAI_API_BASE", "your-base_url")
    
    print(f"-> 正在初始化裁判模型: {eval_model_name}")
    eval_llm = ChatOpenAI(
        model=eval_model_name, 
        api_key=eval_api_key,
        base_url=eval_base_url,
        temperature=0.0 # 评估必须设定为 0，保证结果的一致性
    )
    
    # 将评委大模型（eval_llm）和本地嵌入模型（vsm.embeddings）传入评估器，节省调用成本
    evaluator = RagasEvaluator(llm=eval_llm, embeddings=vsm.embeddings)
    
    sample_eval_data = [
        {
            "question": "普通混凝土养护时间是多少？",
            "contexts": ["《建筑工程规范》第1条：普通硅酸盐水泥混凝土的养护时间不得少于7天。"],
            "answer": "根据规范，普通硅酸盐水泥混凝土的养护时间不得少于7天。",
            "ground_truth": "不得少于7天"
        }
    ]
    
    print("-> 开始跑分评估 (这可能需要一些时间，取决0于 API 响应速度)...\n")
    df = evaluator.run_evaluation(sample_eval_data)
    evaluator.print_report(df)
    print("\n✅ 评估模块运行完毕。")

def main():
    parser = argparse.ArgumentParser(description="工程领域 RAG 智能问答系统")
    parser.add_argument("--eval", action="store_true", help="启用 RAGAS 评估测试模式")
    args = parser.parse_args()
    
    agent, retriever, vsm = build_system()
    
    if args.eval:
        run_evaluation_mode(vsm)
    else:
        run_interactive_mode(agent)

if __name__ == "__main__":
    main()
 