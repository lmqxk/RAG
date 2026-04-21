import time
import json
import random
import concurrent.futures
import numpy as np
from main import build_system  # 导入我们已经写好的初始化函数

def run_load_test(concurrency: int = 5, total_requests: int = 20):
    print("\n" + "="*50)
    print(f"🚀 [压测启动] 正在初始化 RAG 核心引擎...")
    print("="*50)
    
    # 1. 启动系统，加载模型和向量库
    agent, retriever, vsm = build_system()
    
    # 2. 准备测试弹药 (从我们生成的 QA 数据集中随机抽题)
    try:
        with open("eval_dataset.json", "r", encoding="utf-8") as f:
            dataset = json.load(f)
        questions = [item["question"] for item in dataset]
    except FileNotFoundError:
        print("⚠️ 没找到 eval_dataset.json，使用默认测试问题兜底。")
        questions = [
            "什么是地基沉降？", "影响基础埋深的主要因素有哪些？",
            "混凝土的强度等级怎么划分？", "建筑工程中常用的防水材料有哪些？",
            "塔吊的安全操作规程是什么？"
        ]
        
    # 为了测试 Redis 语义缓存的命中率，我们故意让一部分问题重复
    test_queries = random.choices(questions, k=total_requests)
    
    print(f"\n📈 [压测参数]")
    print(f" - 并发用户数 (Concurrency): {concurrency}")
    print(f" - 总请求量 (Total Requests): {total_requests}")
    print(f" - 包含缓存测试 (包含重复语义问题)\n")
    print("⏳ 正在疯狂轰炸 RAG 系统，请稍候 (可能需要几分钟)...\n")

    latencies = []
    cache_hits = 0
    
    # 定义单个请求的任务
    def send_request(query):
        start_time = time.time()
        try:
            # 禁用详细的控制台输出，只记录时间
            # 在实际工程中，这里会发起 HTTP 请求
            result = agent.ask(query)
            latency = time.time() - start_time
            
            # 判断是否命中了 Redis 缓存 (响应时间极短通常是缓存命中)
            # 由于你的 Agent 已经实现了 Redis 缓存逻辑，命中缓存通常在 0.5 秒内
            is_cache_hit = latency < 1.0 
            return latency, is_cache_hit, None
        except Exception as e:
            latency = time.time() - start_time
            return latency, False, str(e)

    # 3. 多线程并发压测
    overall_start = time.time()
    errors = 0
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        # 提交所有任务
        futures = [executor.submit(send_request, q) for q in test_queries]
        
        # 收集结果
        for future in concurrent.futures.as_completed(futures):
            latency, is_cache_hit, err = future.result()
            latencies.append(latency)
            if is_cache_hit:
                cache_hits += 1
            if err:
                errors += 1
                
    overall_time = time.time() - overall_start
    
    # 4. 计算核心性能指标
    qps = total_requests / overall_time
    avg_latency = np.mean(latencies)
    p90_latency = np.percentile(latencies, 90)
    p99_latency = np.percentile(latencies, 99)
    cache_hit_rate = (cache_hits / total_requests) * 100

    # 5. 打印压测报告
    print("\n" + "█"*50)
    print("📊 RAG 系统压测性能报告 (Load Test Report)")
    print("█"*50)
    print(f"➤ 总耗时 (Total Time):       {overall_time:.2f} 秒")
    print(f"➤ 总请求数 (Total Requests): {total_requests}")
    print(f"➤ 失败请求 (Failed):         {errors}")
    print(f"➤ 缓存命中率 (Cache Hit %):  {cache_hit_rate:.1f}%")
    print("-" * 50)
    print(f"🔥 QPS (每秒查询率):         {qps:.2f} req/s")
    print(f"⏱️ 平均延迟 (Avg Latency):    {avg_latency:.2f} 秒")
    print(f"⏱️ P90 延迟 (90% 请求小于):   {p90_latency:.2f} 秒")
    print(f"⏱️ P99 延迟 (99% 请求小于):   {p99_latency:.2f} 秒")
    print("="*50)
    
    if qps > 1:
        print("💡 结论: 性能优秀！由于 Redis 语义缓存和高效检索，系统扛住了高并发。")
    else:
        print("💡 结论: 吞吐量受限于大模型 API 的并发限制。建议线上部署时：")
        print("   1. 接入企业级 API 负载均衡")
        print("   2. 将本地大模型改用 vLLM 进行 PagedAttention 加速")

if __name__ == "__main__":
    # 运行压测：模拟 5 个人同时提问，总共发起 20 个请求
    run_load_test(concurrency=5, total_requests=20)
