"""

- dnd5e-srd-qa: D&D 5e SRD RAG  ( md )
- nq_open: Hugging Face 
- CSV:  QA 
"""
import json
import os
from typing import Optional

import pandas as pd

# eval/ 
_CACHE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_dnd5e_qa(split: str = "easy", max_samples: Optional[int] = None) -> list[dict]:
    """
     datapizza-ai-lab/dnd5e-srd-qa 
     JSON  eval/dnd5e-srd-qa/{split}.json

    :
      - question:    
      - ground_truth: ( answer)
      - contexts:     ( passages[].content)
      - id:           id
    """
    import json

    cache_dir = os.path.join(_CACHE_DIR, "dnd5e-srd-qa")
    cache_file = os.path.join(cache_dir, f"{split}.json")

    #   JSON  
    if os.path.exists(cache_file):
        print(f" : {cache_file}")
        with open(cache_file, "r", encoding="utf-8") as f:
            records = json.load(f)
        print(f"  {len(records)}  dnd5e-srd-qa ")
        return records[:max_samples] if max_samples else records

    #   HuggingFace  
    from datasets import load_dataset

    print(f"  dnd5e-srd-qa ({split} config)...")
    ds_dict = load_dataset("datapizza-ai-lab/dnd5e-srd-qa", split, cache_dir=cache_dir)

    #  split "test"
    split_name = list(ds_dict.keys())[0]
    ds = ds_dict[split_name]
    print(f"   split: {split_name},  {len(ds)} ")

    records = []
    for item in ds:
        passages = item.get("passages", [])
        records.append({
            "id": item.get("id", ""),
            "question": item.get("question", ""),
            "ground_truth": item.get("answer", ""),
            "contexts": [p["content"] for p in passages if "content" in p],
        })

    #   JSON  
    os.makedirs(cache_dir, exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f" : {cache_file} ({len(records)} )")

    if max_samples:
        records = records[:max_samples]
    return records


def load_nq_open(split: str = "test", max_samples: Optional[int] = None) -> list[dict]:
    """
     google-research-datasets/nq_open 
     question  answerlist[str] ground_truth
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("  datasets : pip install datasets")
        raise

    print(f"  nq_open ({split} split)...")
    ds = load_dataset("google-research-datasets/nq_open", split=split)

    records = []
    for item in ds:
        records.append({
            "question": item["question"],
            "ground_truth": item["answer"][0] if item.get("answer") else "",
        })

    if max_samples:
        records = records[:max_samples]

    print(f"  {len(records)}  nq_open ")
    return records


def load_jsonl(path: str) -> list[dict]:
    """
     JSONL 
     JSON  question + ground_truth 
    """
    if not os.path.exists(path):
        print(f" : {path}")
        return []

    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if "question" not in item or "ground_truth" not in item:
                print(f"  question/ground_truth ")
                continue
            records.append(item)

    print(f"[]  {len(records)}  JSONL : {path}")
    return records


def load_csv(path: str) -> list[dict]:
    """
     CSV 
     expected_answer / ground_truth 
    """
    if not os.path.exists(path):
        print(f" : {path}")
        return []

    df = pd.read_csv(path)

    if "expected_answer" in df.columns:
        pass  # 
    elif "ground_truth" not in df.columns:
        print(f" CSV  question + expected_answer( ground_truth) ")
        print(f"   : {list(df.columns)}")
        return []

    # 
    if "expected_answer" in df.columns:
        df = df.rename(columns={"expected_answer": "ground_truth"})

    #  question  ground_truth 
    df = df[["question", "ground_truth"] + [c for c in df.columns if c not in ("question", "ground_truth")]].dropna(subset=["question", "ground_truth"])

    records = df.to_dict("records")
    print(f"  {len(records)} : {path}")
    return records


def get_docs_dir(source: str) -> Optional[str]:
    """
    
    - "dnd5e" → eval/dnd5e-srd-qa/dnd_srd_docs/
    -      → None data/ 
    """
    if source in ("dnd5e", "dnd5e-srd-qa"):
        return os.path.join(_CACHE_DIR, "dnd5e-srd-qa", "dnd_srd_docs")
    return None


def load_dataset(source: str, **kwargs) -> list[dict]:
    """
    :  source 

    :
    - "dnd5e" | "dnd5e-srd-qa" → load_dnd5e_qa(**kwargs)
    - "nq_open"                → load_nq_open(**kwargs)
    -                   → load_csv(source)
    """
    if source in ("dnd5e", "dnd5e-srd-qa"):
        return load_dnd5e_qa(**kwargs)
    if source == "nq_open":
        return load_nq_open(**kwargs)
    if source.endswith(".jsonl"):
        return load_jsonl(source)
    return load_csv(source)
