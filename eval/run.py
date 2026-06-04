"""
RAG 
============================================================
 RAG 

:
    #  ( dnd5e-srd-qa )
    python eval/run.py --config baseline -s dnd5e --limit 10
    python eval/run.py --config full -s dnd5e

    #  JSONL / CSV 
    python eval/run.py --config baseline -s eval/data/mydata.jsonl --limit 10

    #  200 
    python eval/run.py --config baseline -s eval/data/mydata.jsonl --sample 200

    #  Milvus  FAISS
    python eval/run.py --config hybrid --milvus --limit 5

    # 
    python eval/run.py --config all -s dnd5e --limit 5

    # 
    python eval/run.py --list

:
    baseline  —  +  LLM ()
    rerank    — + BGE Reranker 
    hybrid    — + BM25  +  + 
    full      — + LangGraph Agent +  ()

    #python eval/run.py --config baseline -s "eval/data/datasets-7HIwi05evoQh-sharegpt-2026-05-16.jsonl" --sample 200 --output eval/results/baseline_200.json
    
    """
import argparse
import json
import os
import random
import sys
import time
from typing import Optional

#   
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from src.vector_store import VectorStoreManager
from src.evaluator import RagasEvaluator
from eval.data_loader import load_dataset, get_docs_dir

load_dotenv()

#
CONFIGS = {
    "baseline": "eval.pipeline_baseline:BaselineRAG",
    "rerank":   "eval.pipeline_variants:RerankRAG",
    "hybrid":   "eval.pipeline_variants:HybridRAG",
    "full":     "eval.pipeline_variants:FullRAG",
}

#    eval/data/
SAMPLE_CACHE = "eval/data/eval_dataset.jsonl"


def list_configs():
    """"""
    info = {
        "baseline": " (k=5) +  LLM · /BM25/Agent",
        "rerank":   " (k=10) + BGE Reranker  top-5",
        "hybrid":   "+ (BM25) +  + Reranker ",
        "full":     " +  + LangGraph Agent +  ()",
    }
    print(":\n")
    for name, desc in info.items():
        print(f"  {name:<12} {desc}")
    print()


def build_base(use_milvus: bool = True, milvus_host: str = "localhost",
               milvus_port: str = "19530", milvus_collection: str = "engineering_docs",
               docs_dir: Optional[str] = None):
    """:  + Embeddings

    :
        docs_dir:  None  ETL  dataset/ 
                   MD/TXT 
    """
    #  ETL   
    if docs_dir:
        print(f"[] : {docs_dir}")
    else:
        print("[]  ETL ...")
        from src.data_preprocessor import DataPreprocessor
        preprocessor = DataPreprocessor(raw_dir="data", output_dir="dataset")
        preprocessor.process_all()
        docs_dir = "./dataset"

    print("[] ...")
    vsm = VectorStoreManager(
        use_fp16=True,
        use_onnx=False,
        use_milvus=use_milvus,
        milvus_host=milvus_host,
        milvus_port=milvus_port,
        milvus_collection=milvus_collection,
    )

    #   
    index_exists = False
    if use_milvus:
        vsm.load_index()
        index_exists = vsm.vector_store is not None
    else:
        index_file = os.path.join(vsm.store_dir, "index.faiss")
        if os.path.exists(index_file):
            vsm.load_index()
            index_exists = True

    if not index_exists:
        print(f"   ->  {docs_dir} ...")
        from src.document_processor import DocumentProcessor
        processor = DocumentProcessor(data_dir=docs_dir)
        docs = processor.load_documents()
        chunks = processor.hierarchical_split(docs)
        vsm.build_index(chunks)
        print(f"   -> ")

    return vsm


def init_llm(temperature: float = 0.0):
    """ LLM"""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("  OPENAI_API_KEY")
        sys.exit(1)

    #  OPENAI_API_BASE openai  proxies 
    env_base = os.getenv("OPENAI_API_BASE")
    if env_base == "":
        del os.environ["OPENAI_API_BASE"]
        env_base = None

    kwargs = {
        "model": os.getenv("MODEL_NAME", "deepseek-chat"),
        "api_key": api_key,
        "temperature": temperature,
    }
    if env_base:
        kwargs["base_url"] = env_base
    return ChatOpenAI(**kwargs)


def init_eval_llm():
    """ LLM (temperature  0)"""
    api_key = os.getenv("RAGAS_EVAL_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("  RAGAS_EVAL_API_KEY  OPENAI_API_KEY")
        sys.exit(1)

    # RAGAS  API base ( API base )
    env_base = os.getenv("RAGAS_EVAL_API_BASE") or os.getenv("OPENAI_API_BASE")
    if env_base == "":
        del os.environ["OPENAI_API_BASE"]
        env_base = None

    kwargs = {
        "model": os.getenv("RAGAS_MODEL_NAME", "deepseek-ai/DeepSeek-V3"),
        "api_key": api_key,
        "temperature": 0.0,
        # 如果模型支持 n=3 (如 Qwen)，RAGAS 会用 n=3 生成参考数据提高评分覆盖
    }
    if env_base:
        kwargs["base_url"] = env_base
    return ChatOpenAI(**kwargs)


def lazy_import(module_path: str):
    """ pipeline """
    mod_path, cls_name = module_path.split(":")
    import importlib
    mod = importlib.import_module(mod_path)
    return getattr(mod, cls_name)


def build_pipeline(config_name: str, vsm, llm):
    """ RAG pipeline """
    cls = lazy_import(CONFIGS[config_name])

    if config_name == "baseline":
        return cls(vector_store=vsm.vector_store, llm=llm, k=5)
    elif config_name == "rerank":
        return cls(vector_store=vsm.vector_store, llm=llm)
    elif config_name == "hybrid":
        return cls(vsm=vsm, llm=llm)
    elif config_name == "full":
        return cls(vsm=vsm, llm=llm)
    raise ValueError(f": {config_name}")


def run_eval_on_config(config_name: str, pipeline, eval_data: list[dict],
                       eval_llm, vsm, output_path: Optional[str] = None) -> pd.DataFrame:
    """ pipeline """
    total_start = time.time()
    name = config_name.upper()
    print(f"\n{'='*60}")
    print(f"[] : {name}")
    print(f"{'='*60}")

    #   
    intermediate = None
    done_questions = set()
    if output_path:
        intermediate = output_path.replace(".json", "_intermediate.jsonl")
        # 
        if os.path.exists(intermediate):
            with open(intermediate, "r", encoding="utf-8") as f:
                for line in f:
                    record = json.loads(line.strip())
                    done_questions.add(record["question"])
            print(f"    ({len(done_questions)} )")

    ragas_input = []
    for i, item in enumerate(eval_data):
        q = item["question"]
        gt = item["ground_truth"]

        # 
        if q in done_questions:
            ragas_input.append({
                "question": q,
                "contexts": item.get("contexts", []),
                "answer": item.get("answer", ""),
                "ground_truth": gt,
            })
            continue

        print(f" [{i+1}/{len(eval_data)}] {q[:60]}...", end=" ", flush=True)

        t0 = time.time()
        answer, contexts = pipeline.ask(q)
        elapsed = time.time() - t0

        print(f" ({elapsed:.1f}s, ctx={len(contexts)}, ans={len(answer)}c)")

        record = {
            "question": q,
            "contexts": contexts,
            "answer": answer,
            "ground_truth": gt,
        }
        ragas_input.append(record)

        # 
        if intermediate:
            os.makedirs(os.path.dirname(intermediate) or ".", exist_ok=True)
            with open(intermediate, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # RAGAS 
    print(f"\n  ⏳  RAGAS ...")
    evaluator = RagasEvaluator(llm=eval_llm, embeddings=vsm.embeddings)
    df = evaluator.run_evaluation(ragas_input)

    total_time = time.time() - total_start
    df.attrs["config"] = config_name
    df.attrs["total_time_sec"] = round(total_time, 1)

    return df


def print_comparison(results: dict[str, pd.DataFrame]):
    """"""
    print("\n" + "="*70)
    print("[] RAG ")
    print("="*70)

    rows = []
    for config_name, df in results.items():
        metrics_cols = [c for c in df.columns
                        if c not in ("question", "contexts", "answer", "ground_truth")]
        row = {"": config_name, "(s)": df.attrs.get("total_time_sec", "-")}
        for m in metrics_cols:
            row[f"avg_{m}"] = df[m].mean()
        rows.append(row)

    cmp_df = pd.DataFrame(rows).set_index("")
    print(cmp_df.to_string(float_format=lambda x: f"{x:.4f}" if isinstance(x, float) else str(x)))
    print("="*70)


def main():
    parser = argparse.ArgumentParser(description="RAG ")
    parser.add_argument("--config", default="baseline",
                        help=": baseline / rerank / hybrid / full / all (: baseline)")
    parser.add_argument("--source", "-s", default="dnd5e",
                        help=': "dnd5e" / "nq_open" / CSV  (: dnd5e)')
    parser.add_argument("--limit", type=int, default=None,
                        help=" N ")
    parser.add_argument("--sample", type=int, default=None,
                        help=" N  --limit ")
    parser.add_argument("--seed", type=int, default=None,
                        help=" ( random.seed)")
    parser.add_argument("--output", default=None,
                        help="")
    parser.add_argument("--list", action="store_true",
                        help="")
    parser.add_argument("--no-milvus", action="store_true",
                        help=" FAISS  Milvus ( Milvus)")
    parser.add_argument("--milvus-host", default="localhost",
                        help="Milvus  (: localhost)")
    parser.add_argument("--milvus-port", default="19530",
                        help="Milvus  (: 19530)")
    parser.add_argument("--milvus-collection", default="engineering_docs",
                        help="Milvus  (: engineering_docs)")
    args = parser.parse_args()

    #
    if args.list:
        list_configs()
        return

    #
    if args.sample and os.path.exists(SAMPLE_CACHE):
        #  --sample  ,
        print(f"[缓存]    eval_dataset.jsonl，   ")
        #   --sample  ，
        pass

    #
    eval_data = load_dataset(args.source, max_samples=None)
    if not eval_data:
        sys.exit(1)

    #   --sample :    +
    if args.sample:
        if args.seed is not None:
            random.seed(args.seed)
            print(f"[   ]   random.seed({args.seed})")
        if args.sample > len(eval_data):
            print(f" --sample {args.sample}  ({len(eval_data)})")
        else:
            eval_data = random.sample(eval_data, args.sample)
            print(f"[]  {len(eval_data)} ")
        #
        os.makedirs(os.path.dirname(SAMPLE_CACHE) or ".", exist_ok=True)
        with open(SAMPLE_CACHE, "w", encoding="utf-8") as f:
            for item in eval_data:
                f.write(json.dumps(
                    {"question": item["question"], "ground_truth": item["ground_truth"]},
                    ensure_ascii=False,
                ) + "\n")
        print(f"[缓存]   {SAMPLE_CACHE}")
    elif os.path.exists(SAMPLE_CACHE):
        #  --sample   eval_dataset.jsonl
        with open(SAMPLE_CACHE, "r", encoding="utf-8") as f:
            eval_data = [json.loads(line) for line in f if line.strip()]
        print(f"[缓存]  {SAMPLE_CACHE} ({len(eval_data)} )")
    #   --limit （  ）
    if args.limit:
        eval_data = eval_data[:args.limit]

    #   
    docs_dir = get_docs_dir(args.source)
    vsm = build_base(
        use_milvus=not args.no_milvus,
        milvus_host=args.milvus_host,
        milvus_port=args.milvus_port,
        milvus_collection=args.milvus_collection,
        docs_dir=docs_dir,
    )

    #   LLM  LLM 
    llm = init_llm()
    eval_llm = init_eval_llm()

    #   
    configs = list(CONFIGS.keys()) if args.config == "all" else [args.config]
    for c in configs:
        if c not in CONFIGS:
            print(f" : {c}: {list(CONFIGS.keys())}")
            sys.exit(1)

    #   
    results = {}
    for config_name in configs:
        pipeline = build_pipeline(config_name, vsm, llm)
        df = run_eval_on_config(config_name, pipeline, eval_data, eval_llm, vsm,
                                output_path=args.output)
        results[config_name] = df

        # 
        if args.output and len(configs) == 1:
            os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
            df.to_json(args.output, orient="records", force_ascii=False, indent=2)
            print(f"\n[] : {args.output}")

    #   
    if len(results) > 1:
        print_comparison(results)

        # 
        if args.output:
            combined = os.path.splitext(args.output)[0] + "_comparison.json"
            with open(combined, "w", encoding="utf-8") as f:
                json.dump({
                    name: {
                        "metrics": {c: float(df[c].mean()) for c in df.columns
                                    if c not in ("question", "contexts", "answer", "ground_truth")},
                        "total_time_sec": df.attrs.get("total_time_sec", 0),
                    }
                    for name, df in results.items()
                }, f, ensure_ascii=False, indent=2)
            print(f"[] : {combined}")


if __name__ == "__main__":
    main()
