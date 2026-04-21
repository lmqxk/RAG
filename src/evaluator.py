import os
from datasets import Dataset
import pandas as pd
from ragas import evaluate
from ragas.metrics import (
    AnswerRelevancy,
    Faithfulness,
    ContextPrecision,
    ContextRecall
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

class RagasEvaluator:
    """使用 RAGAS 框架对基于纯RAG的工程系统进行可量化评估"""
    def __init__(self, metrics=None, llm=None, embeddings=None):
        if metrics is None:
            # 默认评估指标：上下文精确度、召回率、忠实度(不产生幻觉)、答案相关性
            # 实例化 Ragas 指标类
            self.metrics = [
                ContextPrecision(),
                ContextRecall(),
                Faithfulness(),
                AnswerRelevancy()
            ]
        else:
            self.metrics = metrics
            
        self.llm = llm
        self.embeddings = embeddings

    def run_evaluation(self, eval_data: list) -> pd.DataFrame:
        """
        运行评估并返回数据框。
        eval_data 应该是一个列表，每个元素包含:
        - question: str, 用户查询
        - contexts: list[str], 检索器返回的相关文档列表
        - answer: str, 模型生成的回答
        - ground_truth: str, 标准答案(人工标注或验证的真值)
        """
        # 将数据转换为 datasets.Dataset 格式
        data_dict = {
            "question": [item["question"] for item in eval_data],
            "contexts": [item["contexts"] for item in eval_data],
            "answer": [item["answer"] for item in eval_data],
            "ground_truth": [item["ground_truth"] for item in eval_data]
        }
        
        dataset = Dataset.from_dict(data_dict)
        
        print("Starting RAGAS evaluation (using provided LLM and Embeddings)...")
        # 传入自定义的 llm (裁判员) 和 embeddings (计算相似度)
        result = evaluate(
            dataset=dataset, 
            metrics=self.metrics,
            llm=self.llm,
            embeddings=self.embeddings
        )
        
        df = result.to_pandas()
        return df

    def print_report(self, df: pd.DataFrame):
        """打印评估报告"""
        print("\n=== RAGAS 评估报告 ===")
        # 打印平均分
        metrics_cols = [col for col in df.columns if col not in ['question', 'contexts', 'answer', 'ground_truth']]
        for metric in metrics_cols:
            print(f"平均 {metric}: {df[metric].mean():.4f}")
            
        print("\n详细数据：")
        print(df[metrics_cols].head())
        print("=======================\n")

if __name__ == "__main__":
    # 示例数据格式
    sample_data = [
        {
            "question": "混凝土浇筑后需要养护多少天？",
            "contexts": ["根据《建筑工程施工质量验收统一标准》，普通硅酸盐水泥拌制的混凝土，养护时间不得少于7天。"],
            "answer": "根据相关标准，普通混凝土养护时间至少为7天。",
            "ground_truth": "不少于7天。"
        }
    ]
    # evaluator = RagasEvaluator()
    # df = evaluator.run_evaluation(sample_data)
    # evaluator.print_report(df)
