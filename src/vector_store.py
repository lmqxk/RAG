import os
import json
import hashlib
import torch
from typing import List, Dict, Any
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
try:
    from modelscope import snapshot_download
except ImportError:
    print("Please install modelscope: pip install modelscope")

class VectorStoreManager:
    def __init__(self, model_name: str = "BAAI/bge-m3", store_dir: str = "./faiss_index", local_model_dir: str = "./model", use_fp16: bool = False, use_onnx: bool = False):
        self.model_name = model_name
        self.store_dir = store_dir
        self.local_model_dir = local_model_dir
        self.use_fp16 = use_fp16
        self.use_onnx = use_onnx
        
        # 从魔搭社区下载/加载本地模型
        self._ensure_local_model()
        
        # 强制使用 GPU 如果可用
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🔧 [硬件检测] 正在使用 {device.upper()} 加载 BGE-M3 Embedding 模型...")
        
        # 初始化 BGEM3 Embedding，直接指向本地路径
        # BGE-M3 支持多语言和长文本，非常适合工程领域的复杂表达
        model_kwargs = {'device': device}
        if device == "cuda":
            print("   -> (GPU 模式) 正在分配显存...")
        
        if self.use_onnx:
            # 尝试使用 optimum 库加载 ONNX 模型
            try:
                # 检查是否安装了 optimum
                import optimum
                # 对于 ONNX 模型，我们通常需要自定义或者使用特定的提供者
                # 注意：这需要安装 optimum[onnxruntime]
                model_kwargs["backend"] = "onnx"
                print("Enabled ONNX runtime for faster CPU/GPU inference.")
                # 注意：标准 HuggingFaceEmbeddings 如果检测到后端为 onnx 会尝试使用 optimum
            except ImportError:
                print("Optimum library not found. Falling back to standard PyTorch model.")
                print("To use ONNX, please run: pip install optimum[onnxruntime]")
                self.use_onnx = False

        # 如果需要进一步降低内存/显存占用，可在此处加载半精度
        if self.use_fp16 and not self.use_onnx:
            import torch
            model_kwargs['model_kwargs'] = {"torch_dtype": torch.float16}
            print("Enabled FP16 half-precision for embedding model to save memory.")
            
        model_kwargs['trust_remote_code'] = True
        # 因为用户只有 .bin 文件，明确禁用 safetensors 格式检查
        model_kwargs['local_files_only'] = True
        model_kwargs['model_kwargs'] = model_kwargs.get('model_kwargs', {})
        model_kwargs['model_kwargs']['use_safetensors'] = False

        self.embeddings = HuggingFaceEmbeddings(
    model_name=self.model_path,
    model_kwargs=model_kwargs,
    encode_kwargs={'normalize_embeddings': True}
)
        self.vector_store = None
        # 记录已索引文档哈希的缓存文件
        self.hash_file = os.path.join(self.store_dir, "doc_hashes.json")
        self.indexed_hashes = self._load_hashes()

    def _load_hashes(self) -> Dict[str, str]:
        """加载已建立索引的文档哈希记录"""
        if os.path.exists(self.hash_file):
            with open(self.hash_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _save_hashes(self):
        """保存最新的文档哈希记录"""
        os.makedirs(self.store_dir, exist_ok=True)
        with open(self.hash_file, "w", encoding="utf-8") as f:
            json.dump(self.indexed_hashes, f, ensure_ascii=False, indent=2)

    def _calculate_file_hash(self, file_path: str) -> str:
        """计算文件的 MD5 哈希值，用于检测文件内容是否变动"""
        hasher = hashlib.md5()
        with open(file_path, "rb") as f:
            buf = f.read()
            hasher.update(buf)
        return hasher.hexdigest()

    def filter_new_or_modified_files(self, data_dir: str) -> List[str]:
        """扫描目录，返回新增或修改过的文件绝对路径列表"""
        changed_files = []
        if not os.path.exists(data_dir):
            return changed_files
            
        for root, _, files in os.walk(data_dir):
            for file in files:
                if file.endswith((".pdf", ".txt")):
                    file_path = os.path.join(root, file)
                    file_hash = self._calculate_file_hash(file_path)
                    
                    # 检查是否是新文件或内容发生了变动
                    if file_path not in self.indexed_hashes or self.indexed_hashes[file_path] != file_hash:
                        changed_files.append(file_path)
                        # 更新哈希字典（稍后保存）
                        self.indexed_hashes[file_path] = file_hash
                        
        return changed_files

    def _ensure_local_model(self):
        """使用 ModelScope 下载模型到本地，如果已存在则直接返回本地路径"""
        print(f"Checking local embedding model: {self.model_name}...")
        try:
            # 基础过滤规则，无论哪种格式都不需要这些
            ignore_patterns = ["*.msgpack", "*.h5", "*.tflite", "*.ot", "*.trt"]
            
            # 智能联动：如果不需要 ONNX，就过滤掉所有 ONNX 文件
            if not self.use_onnx:
                ignore_patterns.extend(["*.onnx", "*.onnx_data", "*.onnx_*", "onnx/*"])
                print("Downloading PyTorch model, ignoring ONNX files to speed up.")
            else:
                # 如果需要 ONNX，反而应该过滤掉巨大的 PyTorch bin/safetensors 权重
                ignore_patterns.extend(["*.bin", "*.safetensors", "*.pt"])
                print("Downloading ONNX model, ignoring PyTorch weight files to speed up.")
            
            # cache_dir 指定了下载的根目录，返回的 model_path 是模型具体的绝对路径
            self.model_path = snapshot_download(
                self.model_name, 
                cache_dir=self.local_model_dir,
                ignore_file_pattern=ignore_patterns
            )
            print(f"Model is ready at local path: {self.model_path}")
        except Exception as e:
            print(f"Failed to download model via ModelScope: {e}")
            # 如果下载失败，尝试回退使用 HuggingFace 原始名称
            self.model_path = self.model_name

    def build_index(self, documents: List[Document]):
        """基于给定的文档块构建并保存 Faiss 索引"""
        if not documents:
            print("No documents to index.")
            return
            
        print(f"Building FAISS index with {len(documents)} chunks...")
        self.vector_store = FAISS.from_documents(documents, self.embeddings)
        
        # 确保目录存在
        if not os.path.exists(self.store_dir):
            os.makedirs(self.store_dir)
            
        self.vector_store.save_local(self.store_dir)
        self._save_hashes()
        print(f"FAISS index built and saved to {self.store_dir}")

    def load_index(self):
        """加载已有的 Faiss 索引，支持增量检索"""
        if os.path.exists(self.store_dir) and os.path.exists(os.path.join(self.store_dir, "index.faiss")):
            print(f"Loading FAISS index from {self.store_dir}...")
            self.vector_store = FAISS.load_local(
                self.store_dir, 
                self.embeddings, 
                allow_dangerous_deserialization=True # 允许加载本地信任的索引
            )
            print("FAISS index loaded successfully.")
        else:
            print("FAISS index not found. Please build the index first.")
            self.vector_store = None

    def add_documents(self, documents: List[Document]):
        """增量索引：添加新文档到现有索引"""
        if not documents:
            return
            
        if self.vector_store is None:
            self.build_index(documents)
        else:
            print(f"Adding {len(documents)} NEW chunks to existing FAISS index...")
            self.vector_store.add_documents(documents)
            self.vector_store.save_local(self.store_dir)
            self._save_hashes()
            print("Documents added and index updated.")

    def get_retriever(self, search_kwargs={"k": 5}):
        """获取基础检索器"""
        if self.vector_store is None:
            raise ValueError("Vector store is not initialized. Call load_index() or build_index() first.")
        return self.vector_store.as_retriever(search_kwargs=search_kwargs)

if __name__ == "__main__":
    # 简单测试
    vsm = VectorStoreManager(store_dir="g:/lmq/rag/faiss_index")
    # vsm.load_index()
