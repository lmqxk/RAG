from fastapi import FastAPI
from fastapi.responses import StreamingResponse
import uvicorn
from pydantic import BaseModel

# 导入我们重构好的系统组件
from main import build_system

app = FastAPI(
    title="Engineering RAG API",
    description="工业级异步 RAG 问答服务",
    version="1.0.0"
)

# 在应用启动时初始化系统组件 (只执行一次)
# 注意：生产环境中这里应连接远端 TEI 和 vLLM，不再本地加载巨型模型
agent, retriever, vsm = build_system()

class QueryRequest(BaseModel):
    question: str

@app.get("/")
def health_check():
    return {"status": "ok", "message": "RAG API is running!"}

@app.post("/api/ask/stream")
async def ask_question_stream(request: QueryRequest):
    """
    接收用户问题，返回 SSE 流式响应
    支持万人高并发，因为这里的 agent.ask_async 全是 await 非阻塞调用
    """
    
    # SSE (Server-Sent Events) 响应生成器
    async def generate_response():
        # async for 能在等待大模型推理时，让出 CPU 给别的网络请求
        async for chunk in agent.ask_async(request.question):
            # 将输出格式化为前端 EventSource 可以识别的 SSE 格式
            yield f"data: {chunk}\n\n"
        
        # 结束标志
        yield "data: [DONE]\n\n"
        
    return StreamingResponse(generate_response(), media_type="text/event-stream")

if __name__ == "__main__":
    # 启动命令: uvicorn app:app --host 0.0.0.0 --port 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)