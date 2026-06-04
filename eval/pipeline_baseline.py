"""
Baseline RAG Pipeline
========================
 +  LLM 
-  BM25 
-  CrossEncoder 
-  LangGraph Agent
- 


"""
from typing import List, Tuple

from langchain_community.vectorstores import FAISS
from langchain_core.language_models import BaseLLM

#  prompt:  system prompt 
SIMPLE_PROMPT = """


{context}

{question}

"""


class BaselineRAG:
    """ RAG """

    def __init__(self, vector_store: FAISS, llm: BaseLLM, k: int = 5, prompt: str = SIMPLE_PROMPT):
        self.vector_store = vector_store
        self.llm = llm
        self.k = k
        self.prompt = prompt

        # 
        self.retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )

    def ask(self, question: str) -> Tuple[str, List[str]]:
        """ →  (answer, contexts)"""
        docs = self.retriever.invoke(question)
        contexts = [doc.page_content for doc in docs]

        prompt = self.prompt.format(
            context="\n\n".join(contexts),
            question=question,
        )

        response = self.llm.invoke(prompt)
        return response.content, contexts
