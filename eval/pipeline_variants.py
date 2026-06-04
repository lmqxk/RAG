"""
RAG Pipeline 
========================
 Baseline  A/B 

            |         |    | Agent | 
  
  baseline      |  (k=5)    |        |     | —
  rerank        |  (k=10)+ | BGE      |     | CrossEncoderReranker
  hybrid        | ++   | BGE      |     | BM25+EnsembleRetriever
  full          | ++   | BGE      |     | EngineeringAgent
"""
from typing import List, Tuple

from langchain_core.documents import Document
from langchain_core.language_models import BaseLLM
from langchain_community.vectorstores import FAISS
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

from src.retriever import RetrieverManager
from src.agent import EngineeringAgent
from src.vector_store import VectorStoreManager

def _get_all_documents(vsm: VectorStoreManager):
    """  FAISS  docstore  Milvus  """
    if hasattr(vsm.vector_store, 'docstore'):
        return list(vsm.vector_store.docstore._dict.values())
    else:
        # Milvus:   collection
        try:
            from pymilvus import connections, Collection
            connections.connect(host=vsm.milvus_host, port=vsm.milvus_port)
            col = Collection(vsm.milvus_collection)
            col.load()
            results = col.query(expr="", output_fields=["text", "source", "doc_category", "filename"], limit=10000)
            docs = []
            for r in results:
                meta = {k: r.get(k) for k in ("source", "doc_category", "filename") if r.get(k)}
                docs.append(Document(page_content=r["text"], metadata=meta))
            return docs
        except Exception as e:
            print(f"[WARN] Milvus  BM25 ,   : {e}")
            return []

_RERANK_PROMPT = """


{context}

{question}

"""


# ====================================================================
#  Variant 1: Dense + Reranker
# ====================================================================

class RerankRAG:
    """ + BGE Reranker  ( k=10,  top-5)"""

    def __init__(self, vector_store: FAISS, llm: BaseLLM,
                 reranker_model: str = "BAAI/bge-reranker-v2-m3",
                 k: int = 10, top_n: int = 5):
        self.llm = llm

        # 
        self.base_retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )

        # 
        self.reranker = HuggingFaceCrossEncoder(model_name=reranker_model)

        #  (CrossEncoderReranker  langchain_classic )
        self.top_n = top_n

    def _rerank(self, question: str, docs: list) -> list:
        """ query """
        pairs = [(question, doc.page_content) for doc in docs]
        scores = self.reranker.score(pairs)
        scored = list(zip(scores, docs))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored[:self.top_n]]

    def ask(self, question: str) -> Tuple[str, List[str]]:
        docs = self.base_retriever.invoke(question)
        docs = self._rerank(question, docs)
        contexts = [doc.page_content for doc in docs]

        prompt = _RERANK_PROMPT.format(context="\n\n".join(contexts), question=question)
        response = self.llm.invoke(prompt)
        return response.content, contexts


# ====================================================================
#  Variant 2: Hybrid (Dense + Sparse + Reranker)
# ====================================================================

class HybridRAG:
    """+ + Reranker RetrieverManager"""

    def __init__(self, vsm: VectorStoreManager, llm: BaseLLM):
        self.llm = llm

        #  RetrieverManager  ( BM25 + )
        self.retriever_mgr = RetrieverManager(
            vector_store=vsm.vector_store,
            reranker_model_name="BAAI/bge-reranker-v2-m3",
        )

        #  BM25   FAISS/Milvus
        bm25_docs = _get_all_documents(vsm)
        self.retriever_mgr.update_hybrid_retriever(bm25_docs)

        self.compress_retriever = self.retriever_mgr.get_compression_retriever()

    def ask(self, question: str) -> Tuple[str, List[str]]:
        docs = self.compress_retriever.invoke(question)
        contexts = [doc.page_content for doc in docs]

        prompt = _RERANK_PROMPT.format(context="\n\n".join(contexts), question=question)
        response = self.llm.invoke(prompt)
        return response.content, contexts


# ====================================================================
#  Variant 3: Full System (Hybrid + LangGraph Agent + Cache)
# ====================================================================

class FullRAG:
    """ RAG:  +  + LangGraph Agent + """

    def __init__(self, vsm: VectorStoreManager, llm: BaseLLM):
        #  RetrieverManager ( + )
        retriever_mgr = RetrieverManager(
            vector_store=vsm.vector_store,
            reranker_model_name="BAAI/bge-reranker-v2-m3",
        )
        bm25_docs = _get_all_documents(vsm)
        retriever_mgr.update_hybrid_retriever(bm25_docs)
        compression_retriever = retriever_mgr.get_compression_retriever()

        self.agent = EngineeringAgent(
            llm=llm,
            retriever=compression_retriever,
            embeddings=vsm.embeddings,
        )
        self.compression_retriever = compression_retriever
        self._call_count = 0  #  session_id

    def ask(self, question: str) -> Tuple[str, List[str]]:
        """
         question  session_id
         LangGraph 
        """
        self._call_count += 1
        session_id = f"eval_full_{self._call_count}"

        #  retriever  contexts  RAGAS 
        docs = self.compression_retriever.invoke(question)
        contexts = [doc.page_content for doc in docs]

        answer = self.agent.ask(question, session_id=session_id)
        return answer, contexts
