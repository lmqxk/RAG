import os
import json
import time
import uuid
import logging
from typing import List, Tuple, Optional
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.language_models.llms import BaseLLM
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores.redis import Redis

# 配置结构化日志 (JSON格式，便于日志收集系统解析)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileFileHandler("rag_product_access.log", encoding='utf-8') if hasattr(logging, 'FileFileHandler') else logging.FileHandler("rag_product_access.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("EngineeringRAG")

class RedisSemanticCache:
    """
    工业级 Redis 语义缓存 (依赖 Redis Stack 或包含 RediSearch 的 Redis)
    """
    def __init__(self, embeddings: Embeddings, redis_url: str = "redis://localhost:6379", index_name: str = "rag_semantic_cache"):
        self.embeddings = embeddings
        self.redis_url = redis_url
        self.index_name = index_name
        self.is_connected = False
        self.similarity_threshold = 0.95 # 相似度阈值，大于此值才认为语义相同
        
        try:
            # 尝试连接 Redis 并初始化/获取向量索引
            import redis
            client = redis.from_url(redis_url)
            client.ping() # 测试连接
            self.is_connected = True
            logger.info(f"✅ Redis 语义缓存连接成功! (URL: {redis_url})")
        except Exception as e:
            logger.warning(f"⚠️ Redis 连接失败，语义缓存将自动降级为【关闭】状态。原因: {str(e)}")

    def get(self, query: str) -> Optional[str]:
        if not self.is_connected:
            return None
            
        try:
            # 使用 RedisVectorStore 进行相似度查询
            # 注意: LangChain Redis 的 score 默认是距离 (distance)，越小越相似
            # 有些配置下返回的是余弦相似度，这里我们做保守处理，假设用到 RedisVectorStore 
            store = Redis.from_existing_index(
                embedding=self.embeddings,
                redis_url=self.redis_url,
                index_name=self.index_name
            )
            # 查找最相似的 1 条记录
            results = store.similarity_search_with_score(query, k=1)
            
            if results:
                doc, score = results[0]
                # 这里假设底层使用的是欧氏距离(L2)或余弦距离，距离越小越好。
                # 如果你需要严格的余弦相似度 > 0.95，对应的距离阈值大约是 < 0.05
                # 这里我们假设阈值为距离小于 0.05
                if score < (1.0 - self.similarity_threshold): 
                    logger.info(f"命中 Redis 缓存! Query: '{query}', Score: {score}")
                    return doc.metadata.get("answer", None)
                    
        except Exception as e:
            logger.error(f"Redis 读取缓存异常: {str(e)}")
            
        return None

    def set(self, query: str, response: str):
        if not self.is_connected:
            return
            
        try:
            # 将 Query 作为文本，Answer 放在 metadata 里存入 Redis 向量库
            Redis.from_texts(
                texts=[query],
                metadatas=[{"answer": response}],
                embedding=self.embeddings,
                redis_url=self.redis_url,
                index_name=self.index_name
            )
            logger.debug(f"已将新回答写入 Redis 缓存: '{query}'")
        except Exception as e:
            logger.error(f"Redis 写入缓存异常: {str(e)}")


class EngineeringAgent:
    """
    工业级 RAG Agent (支持流式首Token、结构化日志、真实的 Redis 语义缓存)
    """
    def __init__(self, llm: BaseLLM, retriever, embeddings: Embeddings = None):
        self.llm = llm
        self.retriever = retriever
        
        # 注入真实的 Redis 语义缓存 (如果没传 embeddings，或者连不上，会自动降级)
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
        if embeddings:
            self.cache = RedisSemanticCache(embeddings=embeddings, redis_url=redis_url)
        else:
            self.cache = None
            logger.warning("未提供 Embeddings，语义缓存未开启。")
        
        # 极简且强力的 Prompt
        self.prompt = PromptTemplate.from_template(
            """你是一个资深的工程领域AI助手。请基于以下检索到的【参考资料】来回答用户的问题。
要求：
1. 你的回答必须完全基于参考资料，不要编造（幻觉）。
2. 如果参考资料中没有相关信息，请明确回答“根据现有资料无法回答”。
3. 回答要专业、严谨、条理清晰。

【参考资料】:
{context}

【用户问题】:
{question}

请直接给出你的专业回答："""
        )

    def ask(self, question: str) -> str:
        """执行 RAG 问答 (工业级全链路)"""
        session_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        
        # 日志基座数据
        log_data = {
            "session_id": session_id,
            "query": question,
            "cache_hit": False,
            "ttft_sec": 0.0,
            "total_time_sec": 0.0,
            "retrieval_time_sec": 0.0,
            "answer_len": 0
        }
        
        print(f"\n[{session_id}] 🤖 接收到问题: {question}")
        
        # =========================================
        # 1. 语义缓存拦截 (Cache Layer)
        # =========================================
        if self.cache:
            cached_answer = self.cache.get(question)
            if cached_answer:
                log_data["cache_hit"] = True
                log_data["total_time_sec"] = round(time.time() - start_time, 3)
                log_data["answer_len"] = len(cached_answer)
                logger.info(f"RAG_ACCESS_LOG: {json.dumps(log_data, ensure_ascii=False)}")
                
                print(f"[{session_id}] ⚡ 命中语义缓存，极速返回：")
                print(cached_answer)
                return cached_answer

        # =========================================
        # 2. 混合检索层 (Retrieval Layer)
        # =========================================
        print(f"[{session_id}] 🔍 未命中缓存，正在从混合索引中检索...")
        retrieval_start = time.time()
        docs = self.retriever.invoke(question)
        log_data["retrieval_time_sec"] = round(time.time() - retrieval_start, 3)
        print(f"[{session_id}] 🎯 检索完成，找到 {len(docs)} 个高相关段落，耗时 {log_data['retrieval_time_sec']}s")

        # =========================================
        # 3. 大模型生成层 (LLM Streaming & TTFT)
        # =========================================
        context = "\n\n".join([f"片段 {i+1}:\n{doc.page_content}" for i, doc in enumerate(docs)])
        
        print(f"[{session_id}] 🧠 模型思考中 (支持 DeepSeek-R1 推理)...\n")
        response_chain = self.prompt | self.llm | StrOutputParser()
        
        # 使用 stream 进行流式输出并捕获首 Token
        first_token_received = False
        full_answer = ""
        
        for chunk in response_chain.stream({"context": context, "question": question}):
            # 捕获首 Token 时间 (TTFT)
            if not first_token_received and chunk.strip():
                log_data["ttft_sec"] = round(time.time() - start_time, 3)
                first_token_received = True
            
            # 流式打印到终端
            print(chunk, end="", flush=True)
            full_answer += chunk
            
        print("\n") # 换行收尾

        # =========================================
        # 4. 后处理与日志入库 (Post-processing)
        # =========================================
        if self.cache:
            self.cache.set(question, full_answer) # 写入缓存
        
        log_data["total_time_sec"] = round(time.time() - start_time, 3)
        log_data["answer_len"] = len(full_answer)
        
    async def ask_async(self, question: str):
        """执行 RAG 问答 (全异步架构版，专为 FastAPI 这种高并发 Web 框架设计)"""
        session_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        
        log_data = {
            "session_id": session_id,
            "query": question,
            "cache_hit": False,
            "ttft_sec": 0.0,
            "total_time_sec": 0.0,
            "retrieval_time_sec": 0.0,
            "answer_len": 0
        }
        
        logger.info(f"[{session_id}] 🤖 接收到异步请求: {question}")
        
        # 1. 异步查询缓存 (如果缓存客户端支持异步最佳，这里用同步包一层作为演示)
        if self.cache:
            # 理想情况应调用 self.cache.aget(question)
            cached_answer = self.cache.get(question)
            if cached_answer:
                log_data["cache_hit"] = True
                log_data["total_time_sec"] = round(time.time() - start_time, 3)
                logger.info(f"RAG_ACCESS_LOG: {json.dumps(log_data, ensure_ascii=False)}")
                # 异步生成器，模拟流式吐出缓存
                yield cached_answer
                return

        # 2. 异步并发检索 (不阻塞主线程)
        retrieval_start = time.time()
        docs = await self.retriever.ainvoke(question)
        log_data["retrieval_time_sec"] = round(time.time() - retrieval_start, 3)
        
        # 3. 异步流式生成大模型答案
        context = "\n\n".join([f"片段 {i+1}:\n{doc.page_content}" for i, doc in enumerate(docs)])
        response_chain = self.prompt | self.llm | StrOutputParser()
        
        first_token_received = False
        full_answer = ""
        
        # 使用 astream 异步流式获取 Token，释放 CPU 给其他并发请求
        async for chunk in response_chain.astream({"context": context, "question": question}):
            if not first_token_received and chunk.strip():
                log_data["ttft_sec"] = round(time.time() - start_time, 3)
                first_token_received = True
            
            full_answer += chunk
            yield chunk # 将每一块 token 推给前端 (SSE)
            
        # 4. 异步后处理
        if self.cache:
            self.cache.set(question, full_answer)
            
        log_data["total_time_sec"] = round(time.time() - start_time, 3)
        log_data["answer_len"] = len(full_answer)
        logger.info(f"RAG_ACCESS_LOG: {json.dumps(log_data, ensure_ascii=False)}")

if __name__ == "__main__":
    print("Agent framework initialized.")
