import os
import json
import time
import uuid
import asyncio
import logging
from typing import List, Tuple, Optional, AsyncGenerator, TypedDict, Annotated, Sequence
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.language_models.llms import BaseLLM
from langchain_core.embeddings import Embeddings
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.tools import tool
from langchain_community.vectorstores.redis import Redis
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from src.guardrails import check_input, check_output

logger = logging.getLogger("EngineeringRAG")

# ---------- 非 RAG 路由的回复 ----------
REJECT_MESSAGE = "抱歉，作为工程领域AI助手，我无法回答这个问题。请提出工程领域（如土木、建筑、结构、材料、规范等）的相关问题。"

# ---------- Token 计数与计费工具 ----------
try:
    import tiktoken
    _ENCODING = tiktoken.get_encoding("cl100k_base")
    def count_tokens(text: str) -> int:
        return len(_ENCODING.encode(text))
except ImportError:
    def count_tokens(text: str) -> int:
        """tiktoken 不可用时用字符/4 估算"""
        return len(text) // 4

# 默认计费标准 (元/1K tokens)，可通过环境变量覆盖
INPUT_PRICE_PER_1K = float(os.getenv("LLM_INPUT_PRICE", "0.005"))
OUTPUT_PRICE_PER_1K = float(os.getenv("LLM_OUTPUT_PRICE", "0.015"))

def estimate_cost(input_tokens: int, output_tokens: int) -> dict:
    cost_in = round(input_tokens / 1000 * INPUT_PRICE_PER_1K, 6)
    cost_out = round(output_tokens / 1000 * OUTPUT_PRICE_PER_1K, 6)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "input_cost_yuan": cost_in,
        "output_cost_yuan": cost_out,
        "total_cost_yuan": round(cost_in + cost_out, 6),
        "input_price_per_1k": INPUT_PRICE_PER_1K,
        "output_price_per_1k": OUTPUT_PRICE_PER_1K,
    }


class RedisSemanticCache:
    """工业级 Redis 语义缓存 (连接复用，避免每次查询重建对象)"""
    def __init__(self, embeddings: Embeddings, redis_url: str = "redis://localhost:6379", index_name: str = "rag_semantic_cache"):
        self.embeddings = embeddings
        self.redis_url = redis_url
        self.index_name = index_name
        self.is_connected = False
        self.similarity_threshold = 0.95
        self._store = None

        try:
            import redis
            client = redis.from_url(redis_url)
            client.ping()
            self.is_connected = True
            try:
                self._store = Redis.from_existing_index(
                    embedding=self.embeddings,
                    redis_url=self.redis_url,
                    index_name=self.index_name
                )
            except (TypeError, ValueError):
                self._store = Redis.from_existing_index(
                    embedding=self.embeddings,
                    redis_url=self.redis_url,
                    index_name=self.index_name,
                    schema={"content_key": "content"}
                )
            logger.info(f"Redis semantic cache connected! (URL: {redis_url})")
        except Exception as e:
            err_msg = str(e)
            if "does not exist" in err_msg:
                try:
                    Redis.from_texts(
                        texts=["__bootstrap__"],
                        metadatas=[{"answer": ""}],
                        embedding=self.embeddings,
                        redis_url=self.redis_url,
                        index_name=self.index_name,
                    )
                    self._store = Redis.from_existing_index(
                        embedding=self.embeddings,
                        redis_url=self.redis_url,
                        index_name=self.index_name,
                        schema={"content_key": "content"},
                    )
                    self.is_connected = True
                    logger.info(f"Redis semantic cache auto-created! (URL: {redis_url})")
                except Exception as e2:
                    logger.warning(f"Redis semantic cache init failed, disabled. Reason: {e2}")
            else:
                logger.warning(f"Redis connection failed, cache disabled. Reason: {err_msg}")

    def get(self, query: str) -> Optional[str]:
        if not self.is_connected or self._store is None:
            return None
        try:
            results = self._store.similarity_search_with_score(query, k=1)
            if results:
                doc, score = results[0]
                if score < (1.0 - self.similarity_threshold):
                    answer = doc.metadata.get("answer", None)
                    if answer:
                        logger.info(f"Redis cache hit! Query: '{query}', Score: {score}")
                        return answer
        except Exception as e:
            logger.warning(f"Redis cache unavailable (graceful degradation): {str(e)}")
        return None

    def set(self, query: str, response: str):
        if not self.is_connected:
            return
        try:
            Redis.from_texts(
                texts=[query],
                metadatas=[{"answer": response}],
                embedding=self.embeddings,
                redis_url=self.redis_url,
                index_name=self.index_name
            )
        except Exception as e:
            logger.warning(f"Redis cache write error: {str(e)}")


# ================================================================
#  Agentic RAG — Graph State
# ================================================================

class GraphState(TypedDict):
    """Agentic RAG 图状态"""
    messages: Annotated[Sequence[BaseMessage], add_messages]
    question: str
    context: str
    generation: str
    search_query: str
    retry_count: int


# ================================================================
#  EngineeringAgent — Agentic RAG 主类
# ================================================================

class EngineeringAgent:
    """
    基于 LangGraph StateGraph 的 Agentic RAG 智能体

    架构：
                      START
                        │
                        ▼
                decide_retrieval  ← LLM (bind_tools) 通过 tool calling 决定
                  │           │
            调用了工具      没调用工具(直接回答)
                  │           │
                  ▼           ▼
              retrieve     [→ END]
                  │
                  ▼
            grade_documents  ← LLM 纯文本 YES/NO 判断
                  │
           ┌──────┴──────┐
           │             │
         相关          不相关 (retry ≤ 2)
           │             │
           ▼             ▼
       generate     rewrite_query
           │             │
           ▼             └──→ retrieve (循环)
          END

    特性：
      - MemorySaver (thread_id=session_id) → 多轮对话
      - Redis 语义缓存 → 命中时跳过检索+生成
      - 输入/输出护栏 → guardrails.py
      - Token 计费 + 结构化 JSON 日志
    """

    # ---- Prompt 模板 ----

    DECIDE_RETRIEVE_TOOL_PROMPT = """你是一个资深的工程领域AI助手，擅长回答土木、建筑、结构、材料、规范等专业问题。

【工作方式】
1. 用户问候或闲聊时，直接友好回答，不要调用工具。
2. 用户提出工程专业问题时，调用 retrieve 工具检索知识库获取参考资料。
3. 【重要】如果当前问题看起来像追问（简短、不完整、指代不明），必须结合对话历史将其补全为完整的、独立的搜索查询，再调用 retrieve 工具。
4. 【重要】所有工程专业问题都必须调用 retrieve 工具检索，不能仅凭自己的知识回答。

{history_str}
用户问题：{question}"""

    REWRITE_PROMPT = (
        '基于对话历史和当前的搜索结果，改写搜索查询以获得更好的检索结果。'
        '只返回改写后的查询文本，不要解释。\n\n'
        '对话历史：\n{history}\n\n'
        '当前问题：{question}\n\n'
        '当前搜索结果摘要：\n{context_summary}\n\n'
        '改写后的搜索查询：'
    )

    EVAL_PROMPT = (
        '判断以下搜索结果是否足以回答用户问题。只返回 YES 或 NO。\n\n'
        '用户问题：{question}\n\n'
        '搜索结果：\n{docs}\n\n'
        '这些内容足够回答用户问题吗（YES / NO）：'
    )

    GENERATE_PROMPT = PromptTemplate.from_template(
        """你是一个资深的工程领域AI助手，擅长回答土木、建筑、结构、材料、规范等专业问题。

请严格基于【参考资料】回答用户的问题，要求专业、严谨、条理清晰。
如果参考资料中没有足够信息，请明确回答"抱歉，根据现有资料，我无法回答这个问题"。
不要编造参考资料中不存在的信息。

【参考资料】:
{context}

【用户问题】:
{question}

请给出你的回答：""")

    def __init__(self, llm: BaseLLM, retriever, embeddings: Embeddings = None):
        self.llm = llm
        self.retriever = retriever

        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
        if embeddings:
            self.cache = RedisSemanticCache(embeddings=embeddings, redis_url=redis_url)
        else:
            self.cache = None
            logger.warning("Embeddings not provided, semantic cache disabled.")

        # 模型名（用于计费日志）
        self.model_name = getattr(llm, 'model', getattr(llm, 'model_name', 'unknown'))

        # LangGraph
        self.memory = MemorySaver()
        self.graph = self._build_graph()

    # ================================================================
    #  工具：retrieve — 供 LLM tool calling 调用的检索工具
    # ================================================================

    def _create_retrieve_tool(self):
        """创建 LangChain Tool，供 decide_retrieval 节点 LLM tool calling 调用"""
        retriever = self.retriever

        @tool
        def retrieve(query: str) -> str:
            """检索知识库，获取与 query 相关的工程文档片段"""
            docs = retriever.invoke(query)
            if not docs:
                return "未找到相关文档"
            return "\n\n".join(
                [f"片段 {i+1}:\n{d.page_content}" for i, d in enumerate(docs)]
            )

        return retrieve

    # ================================================================
    #  节点：decide_retrieval — LLM 决定检索还是直接回答
    # ================================================================

    def _decide_retrieval(self, state: GraphState) -> dict:
        """
        用 tool-calling LLM 判断需要检索还是直接回答。
        - LLM 调用了 retrieve 工具 → 提取 search_query，走检索路径
        - LLM 没调用工具 → 先用 LLM 独立改写搜索词，再走检索路径
        - 有对话历史时（追问），强制走检索，不允许直接回答
        """
        try:
            history_str = self._format_history_from_state(state)
            has_history = bool(history_str)

            prompt = self.DECIDE_RETRIEVE_TOOL_PROMPT.format(
                history_str=history_str,
                question=state["question"],
            )

            retrieve_tool = self._create_retrieve_tool()
            llm_with_tools = self.llm.bind_tools([retrieve_tool])
            response = llm_with_tools.invoke(prompt)

            if response.tool_calls:
                tool_call = response.tool_calls[0]
                search_query = tool_call["args"].get("query", state["question"])
                print(f"  [Decide] tool_call → retrieve(query='{search_query}')")
                logger.info(f"[Decide] tool_call → retrieve query='{search_query}'")
                return {"search_query": search_query, "generation": ""}

            # LLM 选择了直接回答
            if has_history:
                # 有对话历史时，追问不允许直接回答，强制用 LLM 改写后检索
                rewrite_prompt = (
                    '基于对话历史，将用户的追问改写为独立的搜索查询。'
                    '只返回改写后的查询文本，不要解释。\n\n'
                    f'{history_str}'
                    f'当前问题：{state["question"]}\n\n'
                    '改写后的搜索查询：'
                )
                rewritten = self.llm.invoke(rewrite_prompt).content.strip()
                print(f"  [Decide] 追问强制改写 → '{rewritten}'")
                logger.info(f"[Decide] 追问强制改写 → '{rewritten}'")
                return {"search_query": rewritten, "generation": ""}

            # 没有对话历史时的直接回答（问候/闲聊）
            direct_answer = response.content.strip()
            print(f"  [Decide] direct → 直接回答")
            logger.info(f"[Decide] direct → 直接回答")
            return {"generation": direct_answer, "context": ""}

        except Exception as e:
            logger.warning(f"[Decide] failed ({e}), default to retrieve")
            return {"search_query": state["question"]}

    # ================================================================
    #  节点：retrieve — 向量检索
    # ================================================================

    def _retrieve(self, state: GraphState) -> dict:
        """执行向量检索，写入 context"""
        query = state.get("search_query") or state["question"]
        print(f"  [Retrieve] 检索: {query}")
        docs = self.retriever.invoke(query)
        if not docs:
            logger.info(f"[Retrieve] 无检索结果")
            context = ""
        else:
            context = "\n\n".join([f"片段 {i+1}:\n{doc.page_content}" for i, doc in enumerate(docs)])
        return {"context": context}

    # ================================================================
    #  节点：grade_documents — 快速文本 YES/NO 判断
    # ================================================================

    def _grade_documents(self, state: GraphState) -> dict:
        """用 LLM 纯文本 Prompt 快速判断检索结果是否相关"""
        # 使用改写后的搜索查询（而非原始问题）来判断相关性，避免追问场景的误判
        query_for_grade = state.get("search_query") or state["question"]
        context = state.get("context", "")

        if not context:
            return {"retry_count": state.get("retry_count", 0) + 1}

        try:
            docs_summary = "\n".join(context.split("片段")[1:4])
            docs_summary = docs_summary[:600]

            prompt = self.EVAL_PROMPT.format(question=query_for_grade, docs=docs_summary)
            response = self.llm.invoke(prompt)
            result = response.content.strip().upper()
            is_relevant = result.startswith("YES")

            logger.info(f"[Grade] {'相关' if is_relevant else '不相关'}")
            print(f"  [Grade] {'YES' if is_relevant else 'NO'}")

            if is_relevant:
                return {}
            return {"retry_count": state.get("retry_count", 0) + 1}
        except Exception as e:
            logger.warning(f"[Grade] failed ({e}), assume relevant")
            return {}

    # ================================================================
    #  节点：rewrite_query — 重写搜索词
    # ================================================================

    def _rewrite_query(self, state: GraphState) -> dict:
        """基于当前结果重写搜索词"""
        history_str = self._format_history_from_state(state)
        context = state.get("context", "")
        context_summary = context[:300] if context else "无检索结果"

        try:
            prompt = self.REWRITE_PROMPT.format(
                history=history_str,
                question=state["question"],
                context_summary=context_summary,
            )
            response = self.llm.invoke(prompt)
            new_query = response.content.strip()
            logger.info(f"[Rewrite] {state['search_query']} → {new_query}")
            print(f"  [Rewrite] {state['search_query']} → {new_query}")
            return {"search_query": new_query}
        except Exception as e:
            logger.warning(f"[Rewrite] failed ({e}), use original")
            return {"search_query": state["search_query"]}

    # ================================================================
    #  节点：generate — LLM 生成最终回答
    # ================================================================

    def _generate(self, state: GraphState) -> dict:
        """基于 context 生成回答"""
        question = state["question"]
        context = state.get("context", "")

        response = self.llm.invoke(self.GENERATE_PROMPT.format(context=context, question=question))
        answer = response.content
        return {"generation": answer}

    # ================================================================
    #  条件边
    # ================================================================

    def _route_after_decide(self, state: GraphState) -> str:
        """decide_retrieval 后的路由"""
        if state.get("generation"):
            # 直接回答，无需检索
            return "generate"
        return "retrieve"

    def _route_after_grade(self, state: GraphState) -> str:
        """grade_documents 后的路由"""
        retry_count = state.get("retry_count", 0)
        if retry_count >= 2:
            logger.info(f"[Route] grade → generate (retry={retry_count}，已达上限)")
            return "generate"
        if not state.get("context"):
            logger.info("[Route] grade → rewrite (无检索结果)")
            return "rewrite_query"
        # 检查是否有更新后的 context（检索成功即视为相关）
        return "generate"

    # ================================================================
    #  构建 LangGraph
    # ================================================================

    def _build_graph(self) -> StateGraph:
        workflow = StateGraph(GraphState)

        workflow.add_node("decide_retrieval", self._decide_retrieval)
        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("grade_documents", self._grade_documents)
        workflow.add_node("rewrite_query", self._rewrite_query)
        workflow.add_node("generate", self._generate)

        workflow.set_entry_point("decide_retrieval")

        workflow.add_conditional_edges(
            "decide_retrieval",
            self._route_after_decide,
            {"retrieve": "retrieve", "generate": "generate"},
        )

        workflow.add_edge("retrieve", "grade_documents")

        workflow.add_conditional_edges(
            "grade_documents",
            self._route_after_grade,
            {"generate": "generate", "rewrite_query": "rewrite_query"},
        )

        workflow.add_edge("rewrite_query", "retrieve")  # 循环回检索
        workflow.add_edge("generate", END)

        return workflow.compile(checkpointer=self.memory)

    # ================================================================
    #  工具方法
    # ================================================================

    @staticmethod
    def _format_history_from_state(state: GraphState) -> str:
        """从 state 的 messages 中提取对话历史"""
        messages = state.get("messages", [])
        recent = [m for m in messages if isinstance(m, (HumanMessage, AIMessage))][-6:]
        if len(recent) <= 1:
            return ""
        lines = []
        for m in recent[:-1]:  # 排除当前问题
            prefix = "用户" if isinstance(m, HumanMessage) else "AI"
            content = m.content[:200] if m.content else ""
            lines.append(f"  {prefix}：{content}")
        return "对话历史：\n" + "\n".join(lines) + "\n"

    # ================================================================
    #  输入/输出护栏
    # ================================================================

    @staticmethod
    def _guardrail(question: str) -> Optional[str]:
        passed, reason = check_input(question)
        return None if passed else reason

    @staticmethod
    def _output_guardrail(answer: str) -> Tuple[bool, str]:
        return check_output(answer)

    # ================================================================
    #  日志与统计
    # ================================================================

    def _finalize_stats(self, full_answer: str, input_tokens: int, log_data: dict, start_time: float):
        output_tokens = count_tokens(full_answer)
        total_time = round(time.time() - start_time, 3)
        tokens_per_sec = round(output_tokens / total_time, 1) if total_time > 0 else 0
        cost = estimate_cost(input_tokens, output_tokens)

        log_data["input_tokens"] = input_tokens
        log_data["output_tokens"] = output_tokens
        log_data["tokens_per_sec"] = tokens_per_sec
        log_data["total_time_sec"] = total_time
        log_data["answer_len"] = len(full_answer)
        log_data["cost_yuan"] = cost["total_cost_yuan"]
        log_data["token_details"] = cost
        log_data["token_timing"] = {
            "first_token_sec": log_data.get("ttft_sec", 0),
            "generation_sec": round(total_time - log_data.get("ttft_sec", 0), 3),
            "avg_sec_per_token": round((total_time - log_data.get("ttft_sec", 0)) / output_tokens, 4) if output_tokens > 0 else 0,
        }
        self._log_access(log_data)

    def _log_access(self, log_data: dict):
        log_data["model"] = self.model_name
        logger.info(f"RAG_ACCESS_LOG: {json.dumps(log_data, ensure_ascii=False)}")
        os.makedirs("logs", exist_ok=True)
        with open("logs/access.json", "a", encoding="utf-8") as f:
            f.write(json.dumps(log_data, ensure_ascii=False, default=str) + "\n")

    async def _post_process_rag(self, session_id: str, question: str, full_answer: str,
                                 context: str, start_time: float, retrieval_time: float,
                                 ttft_sec: float, input_tokens: int, thread_config: dict):
        """RAG 流式输出完成后，后台执行缓存写入 + 状态同步 + 日志"""
        if getattr(self, 'cache', None):
            try:
                self.cache.set(question, full_answer)
            except Exception as e:
                logger.warning(f"[{session_id}]  Cache write failed: {e}")

        try:
            update_state = {
                "question": question,
                "messages": [HumanMessage(content=question), AIMessage(content=full_answer)],
                "context": context,
                "generation": full_answer,
            }
            self.graph.update_state(thread_config, update_state)
        except Exception as e:
            logger.warning(f"[{session_id}]  Graph state sync failed: {e}")

        log_data = {
            "session_id": session_id,
            "query": question,
            "route": "rag",
            "cache_hit": False,
            "ttft_sec": ttft_sec,
            "total_time_sec": round(time.time() - start_time, 3),
            "retrieval_time_sec": retrieval_time,
            "answer_len": len(full_answer),
            "output_tokens": count_tokens(full_answer),
            "input_tokens": input_tokens,
            "tokens_per_sec": 0.0,
            "cost_yuan": 0.0,
        }
        self._finalize_stats(full_answer, input_tokens, log_data, start_time)

    # ================================================================
    #  主入口：异步检索 + LCEL 流式生成
    # ================================================================

    def _retrieve_grade_rewrite_loop(self, question: str, thread_config: dict = None) -> Tuple[str, str, float, int]:
        """
        执行 agentic 检索循环（decide → retrieve → grade → rewrite → ...），
        返回 (context, generation, retrieval_time, retry_count)。
        如果 decide 判定直接回答，generation 非空，context 为空。
        """
        # 从 MemorySaver 加载历史消息（多轮对话）
        prior_messages = []
        if thread_config:
            try:
                prior_state = self.graph.get_state(thread_config)
                if prior_state and prior_state.values:
                    prior_messages = prior_state.values.get("messages", [])
            except Exception:
                pass

        state = GraphState(
            messages=list(prior_messages) + [HumanMessage(content=question)],
            question=question,
            context="",
            generation="",
            search_query=question,
            retry_count=0,
        )

        # ------ decide_retrieval ------
        decision = self._decide_retrieval(state)
        if decision.get("generation"):
            # 直接回答
            return "", decision["generation"], 0.0, 0

        search_query = decision.get("search_query", question)
        state["search_query"] = search_query

        # ------ retrieve + grade + (rewrite loop) ------
        retrieval_start = time.time()
        retry_count = 0

        while retry_count <= 2:
            # retrieve
            if retry_count > 0:
                print(f"  [Loop] 重试第{retry_count}次，检索: {state.get('search_query', '')}")
            retrieve_result = self._retrieve(state)
            state = {**state, **retrieve_result}

            # grade
            grade_result = self._grade_documents(state)
            if grade_result:
                state = {**state, **grade_result}
            if not grade_result.get("retry_count"):
                # 相关，跳出循环
                break

            retry_count = grade_result["retry_count"]
            if retry_count >= 2:
                break

            # rewrite
            rewrite_result = self._rewrite_query(state)
            state = {**state, **rewrite_result}
            print(f"  [Loop] 重试第{retry_count}次，检索: {state['search_query']}")

        retrieval_time = round(time.time() - retrieval_start, 3)

        # context 可能为空（检索无结果时）
        return state.get("context", ""), "", retrieval_time, retry_count

    async def ask_async(self, question: str, session_id: str = None) -> AsyncGenerator[str, None]:
        """
        异步流式问答（FastAPI SSE 流式）

        Agentic RAG 循环（decide → retrieve → grade → rewrite → ...）
        完成后用 LCEL 链 stream 输出。
        """
        if session_id is None:
            session_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        thread_config = {"configurable": {"thread_id": session_id}}

        logger.info(f"[{session_id}]  接收异步请求: {question}")

        # 1. 输入护栏
        guardrail_result = self._guardrail(question)
        if guardrail_result:
            yield guardrail_result
            return

        # 2. 语义缓存检查
        if self.cache:
            cached_answer = self.cache.get(question)
            if cached_answer:
                log_data = {
                    "session_id": session_id,
                    "query": question,
                    "route": "rag (cache)",
                    "cache_hit": True,
                    "ttft_sec": 0.0,
                    "total_time_sec": round(time.time() - start_time, 3),
                    "retrieval_time_sec": 0.0,
                    "answer_len": len(cached_answer),
                    "output_tokens": count_tokens(cached_answer),
                    "input_tokens": 0,
                    "tokens_per_sec": 0.0,
                    "cost_yuan": estimate_cost(0, count_tokens(cached_answer))["total_cost_yuan"],
                }
                self._log_access(log_data)
                logger.info(f"[{session_id}]  命中语义缓存，直接返回")
                yield cached_answer
                return

        # 3. Agentic 检索循环（同步执行，内部调用 LLM）
        print(f"\n[{session_id}]  接收到问题: {question}")
        print(f"[{session_id}]  [Agentic] decide → retrieve → grade ...")
        context, direct_answer, retrieval_time, _retry = \
            await asyncio.to_thread(self._retrieve_grade_rewrite_loop, question, thread_config)

        # 4. 直接回答（decide 阶段判定不需要检索）
        if direct_answer:
            yield direct_answer
            # 同步记忆
            try:
                self.graph.update_state(thread_config, {
                    "question": question,
                    "messages": [HumanMessage(content=question), AIMessage(content=direct_answer)],
                    "context": "",
                    "generation": direct_answer,
                })
            except Exception as e:
                logger.warning(f"[{session_id}]  Graph state sync failed: {e}")
            # 日志
            log_data = {
                "session_id": session_id,
                "query": question,
                "route": "rag",
                "cache_hit": False,
                "ttft_sec": 0.0,
                "total_time_sec": round(time.time() - start_time, 3),
                "retrieval_time_sec": 0.0,
                "answer_len": len(direct_answer),
                "output_tokens": count_tokens(direct_answer),
                "input_tokens": 0,
                "tokens_per_sec": 0.0,
                "cost_yuan": 0.0,
            }
            self._finalize_stats(direct_answer, 0, log_data, start_time)
            return

        # 5. LCEL 流式生成
        print(f"[{session_id}]  [Generate] 开始流式生成...")
        full_answer = ""
        first_token_received = False
        ttft_sec = 0.0
        input_tokens = count_tokens(self.GENERATE_PROMPT.format(context=context, question=question))

        chain = self.GENERATE_PROMPT | self.llm | StrOutputParser()
        async for chunk in chain.astream({"context": context, "question": question}):
            now = time.time()
            if not first_token_received and chunk.strip():
                ttft_sec = round(now - start_time, 3)
                first_token_received = True
            full_answer += chunk
            yield chunk

        # 6. 后台处理
        asyncio.ensure_future(self._post_process_rag(
            session_id=session_id,
            question=question,
            full_answer=full_answer,
            context=context,
            start_time=start_time,
            retrieval_time=retrieval_time,
            ttft_sec=ttft_sec,
            input_tokens=input_tokens,
            thread_config=thread_config,
        ))

    # ================================================================
    #  主入口：同步
    # ================================================================

    def ask(self, question: str, session_id: Optional[str] = None) -> str:
        """执行 Agentic RAG 问答（同步）"""
        if session_id is None:
            session_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        thread_config = {"configurable": {"thread_id": session_id}}

        print(f"\n[{session_id}]  接收到问题: {question}")

        # 1. 输入护栏
        guardrail_result = self._guardrail(question)
        if guardrail_result:
            print(f"[{session_id}]  [Guardrail] {guardrail_result}")
            return guardrail_result

        # 2. 语义缓存检查
        cache_hit = False
        cached_answer = None
        if self.cache:
            cached_answer = self.cache.get(question)
            if cached_answer:
                cache_hit = True

        if cache_hit and cached_answer:
            answer = cached_answer
            input_tokens = 0
            route = "rag (cache)"
            print(f"[{session_id}]  [Cache] 命中缓存，直接返回")

            passed, safe_answer = self._output_guardrail(answer)
            if not passed:
                answer = safe_answer

            log_data = {
                "session_id": session_id,
                "query": question,
                "route": route,
                "cache_hit": True,
                "ttft_sec": 0.0,
                "retrieval_time_sec": 0.0,
            }
            self._finalize_stats(answer, input_tokens, log_data, start_time)
            print(f"[{session_id}]  [{route}] {log_data['output_tokens']} tokens | 总耗时 {log_data['total_time_sec']}s")
            return answer

        # 3. Agentic 检索循环
        print(f"[{session_id}]  [Agentic] decide → retrieve → grade ...")
        context, direct_answer, retrieval_time, retry_count = \
            self._retrieve_grade_rewrite_loop(question, thread_config=thread_config)

        # 4. 直接回答
        if direct_answer:
            answer = direct_answer
            print(f"[{session_id}]  [Agentic] direct → 直接回答")

            passed, safe_answer = self._output_guardrail(answer)
            if not passed:
                answer = safe_answer

            input_tokens = 0
            log_data = {
                "session_id": session_id,
                "query": question,
                "route": "rag",
                "cache_hit": False,
                "ttft_sec": 0.0,
                "retrieval_time_sec": 0.0,
            }
            self._finalize_stats(answer, input_tokens, log_data, start_time)

            # 同步记忆
            try:
                self.graph.update_state(thread_config, {
                    "question": question,
                    "messages": [HumanMessage(content=question), AIMessage(content=answer)],
                    "context": "",
                    "generation": answer,
                })
            except Exception as e:
                logger.warning(f"[{session_id}]  Graph state sync failed: {e}")

            print(f"[{session_id}]  [direct] 生成 {log_data['output_tokens']} tokens | 总耗时 {log_data['total_time_sec']}s | ¥{log_data['cost_yuan']}")
            return answer

        # 5. LLM 生成
        print(f"[{session_id}]  [Generate] 生成回答...")
        input_tokens = count_tokens(self.GENERATE_PROMPT.format(context=context, question=question))
        response = self.llm.invoke(self.GENERATE_PROMPT.format(context=context, question=question))
        answer = response.content

        print(f"[{session_id}]  [RAG] 检索耗时 {retrieval_time}s | 重试 {retry_count} 次")

        # 6. 输出护栏检查
        passed, safe_answer = self._output_guardrail(answer)
        if not passed:
            print(f"[{session_id}]  [Guardrail] 输出拦截")
            answer = safe_answer

        # 7. 保存对话状态（多轮记忆）
        try:
            self.graph.update_state(thread_config, {
                "question": question,
                "messages": [HumanMessage(content=question), AIMessage(content=answer)],
                "context": context,
                "generation": answer,
            })
        except Exception as e:
            logger.warning(f"[{session_id}]  Graph state sync failed: {e}")

        # 8. 统计与日志
        log_data = {
            "session_id": session_id,
            "query": question,
            "route": "rag",
            "cache_hit": False,
            "ttft_sec": 0.0,
            "retrieval_time_sec": retrieval_time,
        }
        self._finalize_stats(answer, input_tokens, log_data, start_time)

        print(f"[{session_id}]  [rag] 生成 {log_data['output_tokens']} tokens | "
              f"{log_data['tokens_per_sec']} tok/s | 总耗时 {log_data['total_time_sec']}s | ¥{log_data['cost_yuan']}")

        return answer

    def ask_with_metrics(self, question: str, session_id: Optional[str] = None) -> Tuple[str, dict]:
        """同步问答，额外返回 metrics 字典"""
        answer = self.ask(question, session_id)
        return answer, {
            "tokens": count_tokens(answer),
            "characters": len(answer),
        }


if __name__ == "__main__":
    print("Agentic RAG framework initialized (LangGraph custom StateGraph).")
