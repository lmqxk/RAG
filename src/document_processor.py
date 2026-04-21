import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

class DocumentProcessor:
    def __init__(self, data_dir: str = "../data"):
        self.data_dir = data_dir
        # 抛弃父子分层策略，直接采用中等粒度切块
        # Chunk 设为 600 字符，保留 100 字符的重叠以防止工程关键信息在断句处丢失
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=100,
            separators=["\n\n", "\n", "。", "！", "？", "，", " ", ""]
        )

    def load_documents(self) -> List[Document]:
        """加载数据目录下的所有支持的文档"""
        documents = []
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
            print(f"Created data directory at {self.data_dir}. Please add documents.")
            return []
            
        # Load PDFs
        pdf_loader = DirectoryLoader(self.data_dir, glob="**/*.pdf", loader_cls=PyPDFLoader)
        documents.extend(pdf_loader.load())
        
        # Load TXTs
        txt_loader = DirectoryLoader(self.data_dir, glob="**/*.txt", loader_cls=TextLoader)
        documents.extend(txt_loader.load())
        
        print(f"Loaded {len(documents)} documents.")
        return documents

    def hierarchical_split(self, documents: List[Document]) -> List[Document]:
        """
        为了保持与旧 API 的兼容性，方法名保留，但实际执行的是中等粒度的单层切分。
        """
        if not documents:
            return []
        
        print("Splitting documents into medium chunks (Size: 600, Overlap: 100)...")
        chunks = self.text_splitter.split_documents(documents)
        
        # 也可以给块加上 metadata 比如是否是规范条文等
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i
            
        return chunks

if __name__ == "__main__":
    processor = DocumentProcessor(data_dir="g:/lmq/rag/data")
    docs = processor.load_documents()
    chunks = processor.hierarchical_split(docs)
