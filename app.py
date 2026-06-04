import os
import time
import json
import logging
from fastapi import FastAPI, Request, Depends, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
import uvicorn
from pydantic import BaseModel

# 导入系统组件
from main import build_system

# ---------- 请求日志配置 ----------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/rag_product_access.log", encoding='utf-8'),
    ]
)
logger = logging.getLogger("RAG_API")

app = FastAPI(
    title="工程智答",
    description="工业级异步 RAG 问答服务",
    version="1.0.0"
)

# ---------- 频率限制 ----------
# 设置 DISABLE_RATE_LIMIT=1 可跳过限流（压力测试时使用）
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

SKIP_LIMIT = os.getenv("DISABLE_RATE_LIMIT") == "1"
if SKIP_LIMIT:
    print("[WARN] 频率限制已禁用！仅限测试环境使用。")

def _rate_limit(limit_str: str):
    """如果跳过限流则返回空装饰器，否则应用 slowapi 限制"""
    if SKIP_LIMIT:
        return lambda f: f
    return limiter.limit(limit_str)

# ---------- API 认证 ----------
async def verify_auth(request: Request):
    """API 认证依赖：设置 API_AUTH_TOKEN 后需 Bearer 认证"""
    token = os.getenv("API_AUTH_TOKEN")
    if not token:
        return  # 未设置时跳过（本地开发）
    auth = request.headers.get("Authorization")
    if not auth or auth != f"Bearer {token}":
        raise HTTPException(status_code=403, detail="API token required")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- ASGI 请求日志中间件 ----------
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """记录所有 HTTP 请求的耗时、状态码、IP"""
    start = time.perf_counter()
    client_ip = request.client.host if request.client else "unknown"

    # 路由到 /static 和 /api/health 的无需记 body
    response = await call_next(request)

    duration = round(time.perf_counter() - start, 3)
    log_entry = {
        "method": request.method,
        "path": request.url.path,
        "status": response.status_code,
        "duration_sec": duration,
        "client_ip": client_ip,
    }

    # SSE 流式接口不记 duration（由 agent 内部日志覆盖）
    if request.url.path != "/api/ask/stream":
        logger.info(json.dumps(log_entry, ensure_ascii=False))

    # 给响应加个 Server-Timing 头（方便浏览器 DevTools 查看）
    response.headers["Server-Timing"] = f"total;dur={int(duration * 1000)}"
    return response


# ---------- 启动初始化 ----------
agent, retriever, vsm = build_system()


class QueryRequest(BaseModel):
    question: str
    session_id: str | None = None


# ---------- 路由 ----------

@app.get("/api/health")
@_rate_limit("60/minute")
async def health_check(request: Request, auth: None = Depends(verify_auth)):
    return {
        "status": "ok",
        "message": "工程智答 is running!",
        "model": getattr(agent, 'model_name', 'unknown'),
    }


@app.get("/")
async def index(request: Request):
    return FileResponse(os.path.join("static", "index.html"))


@app.post("/api/ask/stream")
@_rate_limit("30/minute")
async def ask_question_stream(request: Request, query: QueryRequest, auth: None = Depends(verify_auth)):
    """
    SSE 流式问答接口
    """
    async def generate_response():
        try:
            async for chunk in agent.ask_async(query.question, session_id=query.session_id):
                # 将 token 以 SSE data 格式推送
                yield f"data: {chunk}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            logger.error(f"SSE stream error: {e}")
            yield f"data: [ERROR] 抱歉，生成回答时出现错误，请重试。\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(generate_response(), media_type="text/event-stream")


# ---------- 静态文件 ----------
static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
