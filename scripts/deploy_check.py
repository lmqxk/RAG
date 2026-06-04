"""
Production deployment check script.
Check all components: Python, dependencies, .env, models, GPU, disk, FAISS,
Milvus, Redis, LLM API, and eval dataset.

Usage:
    python scripts/deploy_check.py
    python scripts/deploy_check.py --quick
    python scripts/deploy_check.py --install           # check + auto install missing
    python scripts/deploy_check.py --milvus-host 192.168.1.100
"""
import argparse
import os
import sys
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

PASS = "[OK]"
WARN = "[!!]"
FAIL = "[XX]"
SKIP = "[--]"


def log(tag, msg, detail=""):
    tag_map = {"pass": PASS, "warn": WARN, "fail": FAIL, "skip": SKIP}
    print(f"  {tag_map.get(tag, SKIP)}  {msg}")
    if detail:
        for line in detail.strip().splitlines():
            print(f"       {line}")


def header(title):
    print(f"")
    print(f"  {title}")
    print(f"  {'-'*40}")


def check_python():
    header("Python Environment")
    v = sys.version_info
    log("pass", f"Python {v.major}.{v.minor}.{v.micro} ({sys.executable})")
    if v.major == 3 and v.minor < 9:
        log("warn", "Python < 3.9 -- type annotations may not fully work")
    if v.major == 3 and v.minor >= 12:
        log("warn", "Python >= 3.12 -- some ML libs may not be compatible")


def check_deps():
    header("Core Dependencies")
    # (pip_package_name, import_check_name)  -- 防止 pip 名和 import 名不一致
    required = [
        ("langchain", "langchain"),
        ("langchain-community", "langchain_community"),
        ("langchain-openai", "langchain_openai"),
        ("langchain-core", "langchain_core"),
        ("langchain-huggingface", "langchain_huggingface"),
        ("faiss-cpu", "faiss-cpu"),
        ("pymilvus", "pymilvus"),
        ("sentence-transformers", "sentence_transformers"),
        ("rank-bm25", "rank_bm25"),
        ("ragas", "ragas"),
        ("datasets", "datasets"),
        ("pandas", "pandas"),
        ("python-dotenv", "python-dotenv"),
        ("modelscope", "modelscope"),
        ("langgraph", "langgraph"),
        ("markitdown", "markitdown"),
    ]
    missing = []
    for pip_name, check_name in required:
        try:
            import importlib.metadata as _ilm
            ver = _ilm.version(check_name)
            log("pass", f"{check_name:30s} {ver}")
        except Exception:
            log("fail", f"{check_name:30s} not installed")
            missing.append(pip_name)
    return missing


def check_env():
    header(".env Configuration")
    dotenv_path = PROJECT_ROOT / ".env"
    if not dotenv_path.exists():
        log("fail", ".env file not found -- create one from .env.example")
        return

    from dotenv import load_dotenv
    load_dotenv()

    checks = [
        ("OPENAI_API_KEY", "LLM API Key", True),
        ("OPENAI_API_BASE", "LLM Base URL", False),
        ("MODEL_NAME", "QA Model Name", False),
        ("RAGAS_EVAL_API_KEY", "RAGAS Eval API Key", False),
        ("RAGAS_MODEL_NAME", "RAGAS Eval Model", False),
    ]
    for key, desc, required in checks:
        val = os.getenv(key, "")
        if val:
            masked = val[:8] + "..." if "KEY" in key else val
            log("pass", f"{desc:30s} {masked}")
        elif required:
            log("fail", f"{desc:30s} not set")
        else:
            log("warn", f"{desc:30s} not set (using default)")


def check_model_local(model_type, model_name, cache_dir="./model"):
    model_path = Path(cache_dir) / model_name.replace("/", "/")
    if model_path.exists():
        log("pass", f"{model_type:30s} cached at {model_path}")
        return True
    found = list(Path(cache_dir).rglob(f"{model_name.split('/')[-1]}*"))
    if found:
        log("pass", f"{model_type:30s} cached at {found[0].parent.name}")
        return True
    log("warn", f"{model_type:30s} not cached (will download on first use)")
    return False


def check_models():
    header("Model Cache")
    check_model_local("Embedding (BGE-M3)", "BAAI/bge-m3")
    check_model_local("Reranker (BGE)", "BAAI/bge-reranker-v2-m3")


def check_gpu():
    header("GPU / CUDA")
    import subprocess
    # 子进程检测 torch，避免 import torch 卡死主进程
    code = (
        "import sys;"
        "try:"
        "  import torch;"
        "  print(torch.cuda.is_available(), torch.cuda.device_count(),"
        "        torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none',"
        "        torch.cuda.get_device_properties(0).total_mem if torch.cuda.is_available() else 0);"
        "except Exception as e:"
        "  print(f'error:{e}', file=sys.stderr);"
        "  sys.exit(1)"
    )
    try:
        r = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, timeout=30,
        )
        if r.returncode == 0 and r.stdout.strip():
            parts = r.stdout.strip().split()
            available = parts[0] == "True"
            if available:
                count = parts[1]
                name = " ".join(parts[2:-1])
                mem = int(parts[-1]) / 1024**3
                log("pass", f"CUDA available -- GPU: {name} ({count} card(s), {mem:.1f} GB)")
            else:
                log("warn", "CUDA not available -- will use CPU (slower)")
        else:
            log("warn", "CUDA check failed (torch may not be installed)")
    except subprocess.TimeoutExpired:
        log("warn", "torch import timed out -- will use CPU (slower)")
    except Exception as e:
        log("skip", f"torch not installed or broken: {e}")


def check_disk():
    header("Disk Directories")
    dirs = [
        ("data/", "Raw docs", False),
        ("dataset/", "ETL output", False),
        ("faiss_index/", "FAISS index", False),
        ("model/", "Model cache", False),
        ("eval/dnd5e-srd-qa/", "Eval dataset", False),
    ]
    for d, desc, required in dirs:
        p = PROJECT_ROOT / d
        if p.exists():
            count = len(list(p.rglob("*"))) if p.is_dir() else 1
            log("pass", f"{desc:30s} {d} ({count} files)")
        elif required:
            log("fail", f"{desc:30s} {d} not found")
        else:
            log("warn", f"{desc:30s} {d} not found (auto-created at runtime)")


def check_faiss():
    header("FAISS Index")
    index_file = PROJECT_ROOT / "faiss_index" / "index.faiss"
    if index_file.exists():
        size = index_file.stat().st_size / 1024 / 1024
        log("pass", f"Index file exists ({size:.1f} MB)")
    else:
        log("warn", "No FAISS index found (will be built during eval)")


def check_milvus(host="localhost", port="19530"):
    header("Milvus Connection")
    try:
        from pymilvus import connections, utility
        connections.connect(host=host, port=port)
        if utility.has_collection("engineering_docs"):
            log("pass", f"Milvus connected ({host}:{port}) -- collection 'engineering_docs' exists")
        else:
            log("warn", f"Milvus connected ({host}:{port}) -- collection will be auto-created")
        connections.disconnect("default")
    except ImportError:
        log("skip", "pymilvus not installed")
    except Exception as e:
        log("fail", f"Milvus connection failed: {e}")
        log("warn", "Will fall back to FAISS")


def check_redis():
    header("Redis Connection")
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
    import subprocess
    code = """\
import sys
try:
    import redis
    client = redis.from_url("REDIS_URL_PLACEHOLDER")
    client.ping()
    info = client.info("server")
    print(info.get("redis_version", "?"))
    client.close()
except Exception as e:
    print("error:" + str(e), file=sys.stderr)
    sys.exit(1)
""".replace("REDIS_URL_PLACEHOLDER", redis_url)
    try:
        r = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, timeout=15,
        )
        if r.returncode == 0 and r.stdout.strip():
            log("pass", f"Redis connected ({redis_url}) v{r.stdout.strip()}")
        else:
            err = r.stderr.strip() or "unknown error"
            log("warn", f"Redis connection failed: {err} (semantic cache will be disabled)")
    except subprocess.TimeoutExpired:
        log("warn", f"Redis connection timed out (semantic cache will be disabled)")
    except Exception as e:
        log("skip", f"redis check error: {e}")


def check_llm_api():
    header("LLM API Connectivity")
    from dotenv import load_dotenv
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY", "")
    base_url = os.getenv("OPENAI_API_BASE", "")
    model = os.getenv("MODEL_NAME", "deepseek-chat")

    if not api_key:
        log("skip", "API Key not set, skipping connectivity check")
        return

    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key, base_url=base_url or None)
        models = client.models.list()
        model_ids = [m.id for m in models][:5]
        log("pass", f"API reachable at {base_url or 'https://api.openai.com'}")
        if model in model_ids:
            log("pass", f"Model '{model}' available")
        else:
            log("warn", f"Model '{model}' not in published list (may still work)")
    except Exception as e:
        log("fail", f"API connection failed: {e}")


def check_eval_dataset():
    header("Eval Dataset")
    cache_file = PROJECT_ROOT / "eval" / "dnd5e-srd-qa" / "easy.json"
    if cache_file.exists():
        import json
        with open(cache_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        log("pass", f"dnd5e-srd-qa cached ({len(data)} records)")
    else:
        log("warn", "dnd5e-srd-qa not cached (will download on first eval run)")


def install_missing(missing_pips):
    """Install from requirements.txt plus local markitdown."""
    header("Install Dependencies")
    import subprocess

    # 1) Install from requirements.txt
    req_file = PROJECT_ROOT / "requirements.txt"
    if not req_file.exists():
        log("fail", "requirements.txt not found")
        return

    log("warn", "Step 1/2: pip install -r requirements.txt ...")
    r1 = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(req_file)],
        timeout=300,
    )
    if r1.returncode == 0:
        log("pass", "requirements.txt installed")
    else:
        log("warn", "requirements.txt had some issues (see above)")

    # 2) Install local markitdown
    local_md = PROJECT_ROOT / "markitdown"
    if local_md.exists() and (local_md / "setup.py").exists():
        log("warn", "Step 2/2: pip install ./markitdown (local) ...")
        r2 = subprocess.run(
            [sys.executable, "-m", "pip", "install", str(local_md)],
            timeout=120,
        )
        if r2.returncode == 0:
            log("pass", "markitdown (local) installed")
        else:
            log("fail", "markitdown (local) install failed")
    else:
        log("skip", "markitdown/ not found, skipping local install")


def main():
    parser = argparse.ArgumentParser(description="Production deployment check")
    parser.add_argument("--quick", action="store_true",
                        help="Skip model cache, model download check, and LLM API check")
    parser.add_argument("--install", action="store_true",
                        help="Auto-install missing core dependencies via pip")
    parser.add_argument("--milvus-host", default="localhost")
    parser.add_argument("--milvus-port", default="19530")
    args = parser.parse_args()

    print()
    print(f"  {'='*50}")
    print(f"  RAG System -- Deployment Check")
    print(f"  Project: {PROJECT_ROOT}")
    print(f"  {'='*50}")

    check_python()
    missing = check_deps()

    if args.install and missing:
        install_missing(missing)
        # re-check after install
        print()
        log("warn", "Re-checking dependencies after install...")
        missing = check_deps()

    check_env()
    if not args.quick:
        check_models()
    check_gpu()
    check_disk()
    check_faiss()
    check_milvus(host=args.milvus_host, port=args.milvus_port)
    check_redis()
    check_eval_dataset()

    if not args.quick:
        check_llm_api()

    print()
    print(f"  {'='*50}")
    print(f"  Done")
    print(f"  {'='*50}")
    print()


if __name__ == "__main__":
    main()
