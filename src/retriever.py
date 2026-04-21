import torch
from typing import List
from langchain_core.documents import Document
# LangChain1.0更新，使用 classic 模块的检索器
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker

class RetrieverManager:
    def __init__(self, vector_store, llm=None, reranker_model_name: str = "BAAI/bge-reranker-v2-m3"):
        self.vector_store = vector_store
        self.llm = llm
        
        # 强制使用 GPU 如果可用
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # 优化：给重排模型加上半精度 (FP16)，并设置更小的 Top-K 输出
        # BGE-Reranker 非常吃算力，如果 GPU 不行就会卡在这里几秒钟
        model_kwargs = {'device': device}
            
        print(f"🔧 [硬件检测] 正在使用 {device.upper()} 加载 BGE-Reranker 模型...")
        
        # 初始化重排模型 (CrossEncoder)
        print(f"Loading Reranker Model: {reranker_model_name}...")
        self.reranker_model = HuggingFaceCrossEncoder(
            model_name=reranker_model_name,
            model_kwargs=model_kwargs
        )
        
        # 在模型加载后，如果是 GPU 环境，强制转为半精度 (FP16) 节省显存和提速
        if device == "cuda":
            try:
                self.reranker_model.client.model.half()
                print("⚡ BGE-Reranker 已转换为 FP16 半精度运行！")
            except Exception as e:
                print(f"转换 FP16 失败: {e}")
        
        # 1. 稠密向量检索器 (Dense Retriever) - 负责语义相似度
        # 优化：密集检索初筛降到 5
        self.dense_retriever = self.vector_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"score_threshold": 0.4, "k": 5} # 召回前5个
        )
        
        # 稀疏检索器 (Sparse Retriever) 将在建立索引后被创建
        self.sparse_retriever = None
        self.ensemble_retriever = None

    def update_hybrid_retriever(self, documents: List[Document]):
        """
        当你添加新文档后，调用此方法来更新 BM25 稀疏索引，并重建混合检索器
        """
        print("Building BM25 Sparse Index for Hybrid Retrieval...")
        # 2. 稀疏向量检索器 (Sparse Retriever) - 负责精准关键词匹配
        # 优化：限制初筛数量，避免重排阶段爆炸
        self.sparse_retriever = BM25Retriever.from_documents(documents)
        self.sparse_retriever.k = 5 # 召回前5个
        
        # 3. 混合检索融合 (Ensemble)
        # 将稠密与稀疏召回结果用 RRF (Reciprocal Rank Fusion) 算法合并
        # weights 可以调节：稠密占 0.5，稀疏占 0.5
        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[self.dense_retriever, self.sparse_retriever],
            weights=[0.5, 0.5]
        )
        print("Hybrid Retriever (Dense + Sparse) is ready.")

    def get_compression_retriever(self):
        """获取包含 混合检索 + 重排 (Rerank) + (可选)LLM信息提取 的顶级检索管道"""
        if not self.ensemble_retriever:
            raise ValueError("Hybrid retriever not built! Call update_hybrid_retriever(documents) first.")
        
        # 4. 重排序压缩器 (Reranker)
        # 从双路召回的 20 个候选文档中，挑选并重排最符合 query 意图的前 5 个
        reranker_compressor = CrossEncoderReranker(
            model=self.reranker_model, 
            top_n=5
        )
        
        # 组装管道：输入 Query -> 双路召回 -> 交叉注意力重排打分 -> 返回 Top N
        compression_retriever = ContextualCompressionRetriever(
            base_compressor=reranker_compressor,
            base_retriever=self.ensemble_retriever
        )
        
        # 可选：如果你还想用 LLM 进一步把段落里的废话剔除（速度慢但极度精准）
        # if self.llm:
        #     llm_compressor = LLMChainExtractor.from_llm(self.llm)
        #     # 可以把 llm_compressor 加到管道末端
            
        return compression_retriever
