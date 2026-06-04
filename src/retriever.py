import os
import torch
import pickle
from typing import List, Optional
from langchain_core.documents import Document
# LangChain1.0更新，使用 classic 模块的检索器
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker

BM25_CACHE_DIR = "./cache"
BM25_CACHE_FILE = os.path.join(BM25_CACHE_DIR, "bm25_retriever.pkl")

class RetrieverManager:
    def __init__(self, vector_store, llm=None, reranker_model_name: str = "BAAI/bge-reranker-v2-m3", bm25_cache_file: str = BM25_CACHE_FILE):
        self.vector_store = vector_store
        self.llm = llm
        self.bm25_cache_file = bm25_cache_file
        
        # 强制使用 GPU 如果可用
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # sentence_transformers.CrossEncoder 不支持 torch_dtype 参数，
        # 只能在 GPU 上加载 FP32 后转 .half()，然后清理缓存释放 FP32 副本
        model_kwargs = {'device': device}

        print(f"[HARDWARE] Using {device.upper()} for BGE-Reranker model...")

        # 初始化重排模型 (CrossEncoder)
        print(f"Loading Reranker Model: {reranker_model_name}...")
        self.reranker_model = HuggingFaceCrossEncoder(
            model_name=reranker_model_name,
            model_kwargs=model_kwargs
        )

        # 在 GPU 环境转为半精度 (FP16) 节省显存，并清理 FP32 缓存
        if device == "cuda":
            try:
                self.reranker_model.client.model.half()
                torch.cuda.empty_cache()
                print("BGE-Reranker running in FP16!")
            except Exception as e:
                print(f"FP16 conversion failed: {e}")
        
        # 1. 稠密向量检索器 (Dense Retriever) - 负责语义相似度
        # Milvus   similarity_score_threshold   similarity
        use_milvus = "milvus" in type(self.vector_store).__module__.lower()
        if use_milvus:
            self.dense_retriever = self.vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 5}
            )
        else:
            self.dense_retriever = self.vector_store.as_retriever(
                search_type="similarity_score_threshold",
                search_kwargs={"score_threshold": 0.4, "k": 5}
            )
        
        # 稀疏检索器 (Sparse Retriever) 将在建立索引后被创建
        self.sparse_retriever = None
        self.ensemble_retriever = None

    def update_hybrid_retriever(self, documents: List[Document]):
        """
        更新 BM25 稀疏索引并重建混合检索器。
        自动缓存到磁盘，下次启动优先加载缓存。
        """
        # 尝试从磁盘加载缓存的 BM25 检索器
        doc_count = len(documents)
        if self._load_bm25_cache(doc_count):
            return

        print(f"Building BM25 Sparse Index ({doc_count} documents)...")
        self.sparse_retriever = BM25Retriever.from_documents(documents)
        self.sparse_retriever.k = 5

        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[self.dense_retriever, self.sparse_retriever],
            weights=[0.5, 0.5]
        )

        self._save_bm25_cache(doc_count)
        print("Hybrid Retriever (Dense + Sparse) is ready.")

    def _save_bm25_cache(self, doc_count: int):
        """将 BM25 检索器序列化到磁盘"""
        try:
            os.makedirs(os.path.dirname(self.bm25_cache_file), exist_ok=True)
            with open(self.bm25_cache_file, "wb") as f:
                pickle.dump((self.sparse_retriever, doc_count), f)
        except Exception as e:
            print(f"   [WARN] BM25 cache save failed: {e}")

    def _load_bm25_cache(self, expected_count: int) -> bool:
        """从磁盘加载缓存的 BM25 检索器，文档数一致时返回 True"""
        if not os.path.exists(self.bm25_cache_file):
            return False
        try:
            with open(self.bm25_cache_file, "rb") as f:
                cached_retriever, cached_count = pickle.load(f)
            if cached_count != expected_count:
                print(f"   [CACHE] BM25 文档数变化 ({cached_count}→{expected_count})，重新构建")
                return False
            self.sparse_retriever = cached_retriever
            self.ensemble_retriever = EnsembleRetriever(
                retrievers=[self.dense_retriever, self.sparse_retriever],
                weights=[0.5, 0.5]
            )
            print(f"   [CACHE] BM25 索引已从磁盘加载 ({expected_count} 文档)")
            return True
        except Exception as e:
            print(f"   [WARN] BM25 cache load failed ({e})，重新构建")
            return False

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
