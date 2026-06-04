"""
RAG 系统端到端量化评估脚本
============================================================
流程: 加载数据集 → 构建 RAG 系统 → 逐条检索+生成 → RAGAS 评分 → 输出报告

用法:
    python eval/eval.py                                 # 使用默认数据集进行全量评估
    python eval/eval.py --limit 5                        # 快速测试，仅评估前 5 条
    python eval/eval.py --dataset path/to/qa.csv         # 使用自定义评估数据集
    python eval/eval.py --output path/to/results.json    # 指定结果输出路径

数据集 CSV 格式要求:
    question, expected_answer   (或 ground_truth)
"""

import argparse
import os
import sys

# ── 确保项目根目录在 sys.path 中，并切换工作目录 ──
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from main import build_system
from src.evaluator import RagasEvaluator

load_dotenv()

# 默认路径
DEFAULT_DATASET = os.path.join(os.path.dirname(__file__), "hf_doc_qa_eval.csv")
DEFAULT_OUTPUT = os.path.join(os.path.dirname(__file__), "results.json")


# ═══════════════════════════════════════════════════════════
#  1. 数据集加载
# ═══════════════════════════════════════════════════════════

def load_qa_dataset(path: str) -> list[dict]:
    """加载评估数据集，统一映射为 {question, ground_truth} 格式"""
    if not os.path.exists(path):
        print(f"❌ 评估数据集不存在: {path}")
        return []

    df = pd.read_csv(path)

    # 兼容 expected_answer / ground_truth 两种列名
    if "expected_answer" in df.columns:
        df = df[["question", "expected_answer"]].dropna()
        df = df.rename(columns={"expected_answer": "ground_truth"})
    elif "ground_truth" in df.columns:
        df = df[["question", "ground_truth"]].dropna()
    else:
        print(f"❌ 数据集必须包含 'question' + 'expected_answer'(或 'ground_truth') 列")
        print(f"   当前列: {list(df.columns)}")
        return []

    records = df.to_dict("records")
    print(f"📊 加载了 {len(records)} 条评估数据: {path}")
    return records


# ═══════════════════════════════════════════════════════════
#  2. 检索与生成
# ═══════════════════════════════════════════════════════════

def retrieve_contexts(retriever, question: str) -> list[str]:
    """执行混合检索，返回文档片段内容列表"""
    docs = retriever.invoke(question)
    return [doc.page_content for doc in docs]


# ═══════════════════════════════════════════════════════════
#  3. 主流程
# ═══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="RAG 系统 RAGAS 端到端评估")
    parser.add_argument("--dataset", default=DEFAULT_DATASET,
                        help=f"评估数据集 CSV 路径 (默认: {DEFAULT_DATASET})")
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                        help=f"评估结果 JSON 输出路径 (默认: {DEFAULT_OUTPUT})")
    parser.add_argument("--limit", type=int, default=None,
                        help="限制评估条数 (用于快速测试)")
    args = parser.parse_args()

    # ── 1. 加载数据集 ──
    eval_data = load_qa_dataset(args.dataset)
    if not eval_data:
        sys.exit(1)

    if args.limit:
        eval_data = eval_data[:args.limit]
        print(f"   (限制前 {args.limit} 条)")

    # ── 2. 构建完整 RAG 系统 (复用 main.py build_system) ──
    print("\n🔧 [步骤 1/3] 构建 RAG 系统...")
    agent, retriever_manager, vsm = build_system()

    # ── 3. 初始化评估 LLM (裁判模型) ──
    eval_api_key = os.getenv("RAGAS_EVAL_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not eval_api_key:
        print("❌ 未配置 RAGAS_EVAL_API_KEY 或 OPENAI_API_KEY")
        sys.exit(1)

    eval_model = os.getenv("RAGAS_MODEL_NAME", "deepseek-ai/DeepSeek-V3")
    eval_base = os.getenv("OPENAI_API_BASE", "")
    eval_llm = ChatOpenAI(
        model=eval_model,
        api_key=eval_api_key,
        base_url=eval_base,
        temperature=0.0,   # 评估 0 温度，保证一致性
    )
    print(f"🔍 评估裁判模型: {eval_model}")

    # ── 4. 逐条评估: 检索 → 生成 ──
    compression_retriever = retriever_manager.get_compression_retriever()
    ragas_input = []

    for i, item in enumerate(eval_data):
        q = item["question"]
        gt = item["ground_truth"]
        print(f"\n[{i+1}/{len(eval_data)}] 📝 评估: {q[:80]}")

        # 检索文档片段 (用于 RAGAS context 相关指标)
        contexts = retrieve_contexts(compression_retriever, q)
        print(f"   -> 检索到 {len(contexts)} 个文档片段")

        # Agent 生成回答 (复用完整 LangGraph 管线)
        answer = agent.ask(q, session_id=f"eval_{i}")
        print(f"   -> 回答 ({len(answer)} 字符)")

        ragas_input.append({
            "question": q,
            "contexts": contexts,
            "answer": answer,
            "ground_truth": gt,
        })

    # ── 5. RAGAS 评分 ──
    print(f"\n{'='*50}")
    print("📊 [步骤 2/3] 运行 RAGAS 评估...")
    evaluator = RagasEvaluator(llm=eval_llm, embeddings=vsm.embeddings)
    df = evaluator.run_evaluation(ragas_input)
    evaluator.print_report(df)

    # ── 6. 保存结果 ──
    print("💾 [步骤 3/3] 保存结果...")
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df.to_json(args.output, orient="records", force_ascii=False, indent=2)
    print(f"   -> 详细结果已保存至: {args.output}")

    # ── 7. 逐条明细 ──
    metrics_cols = [c for c in df.columns
                    if c not in ("question", "contexts", "answer", "ground_truth")]
    print("\n=== 逐条评估明细 ===")
    for i, row in df.iterrows():
        print(f"[{i+1}] {ragas_input[i]['question'][:60]}")
        for m in metrics_cols:
            print(f"    {m}: {row[m]:.4f}")
        print()


if __name__ == "__main__":
    main()
