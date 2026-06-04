"""
压力测试：通过 HTTP API 模拟多用户并发请求 RAG 系统

用法:
    # 1. 启动服务（跳过限流）
    python app.py

    # 2. 另开终端运行压测
    python docs/load_test.py                               # 默认 (并发5, 共20)
    python docs/load_test.py --concurrency 10 --total 50   # 中等
    python docs/load_test.py --concurrency 20 --total 100  # 高压

依赖: pip install requests
"""

import concurrent.futures
import time
import argparse
import sys

try:
    import requests as _req
except ImportError:
    print("请先安装: pip install requests")
    sys.exit(1)

QUESTIONS = [
    "混凝土结构有哪些分类？",
    "地基处理的常见方法有哪些？",
    "钢筋的力学性能指标包括什么？",
    "什么是预应力混凝土？",
    "建筑抗震设计的基本原则是什么？",
    "钢结构防火保护的常用方法有哪些？",
]


def send_request(url: str, question: str, idx: int) -> dict:
    """发送一个请求，收集耗时和内容"""
    payload = {"question": question, "session_id": f"load_test_{idx}"}
    start = time.time()
    first_token = None
    total_text = ""

    try:
        resp = _req.post(url, json=payload, timeout=180)
    except Exception as e:
        return {"idx": idx, "status": "error", "error": f"请求失败: {type(e).__name__}: {e}"}

    if resp.status_code != 200:
        body = resp.text[:150]
        return {"idx": idx, "status": "error", "error": f"HTTP {resp.status_code}: {body}"}

    # 逐行解析 SSE
    for line in resp.text.split("\n"):
        line = line.strip()
        if line.startswith("data: ") and line != "data: [DONE]":
            text = line[6:]
            total_text += text
            if first_token is None:
                first_token = time.time()

    elapsed = round(time.time() - start, 2)
    ttft = round(first_token - start, 2) if first_token else elapsed

    return {
        "idx": idx,
        "status": "ok",
        "total_sec": elapsed,
        "ttft_sec": ttft,
        "output_len": len(total_text),
    }


def main():
    parser = argparse.ArgumentParser(description="RAG 系统压力测试")
    parser.add_argument("--concurrency", type=int, default=5, help="并发数 (默认 5)")
    parser.add_argument("--total", type=int, default=20, help="总请求数 (默认 20)")
    parser.add_argument("--url", type=str, default="http://localhost:8000/api/ask/stream",
                        help="API 地址")
    args = parser.parse_args()

    print()
    print("=" * 55)
    print("  RAG 系统压力测试 (Load Test)")
    print("=" * 55)
    print(f"  目标:     {args.url}")
    print(f"  并发数:   {args.concurrency}")
    print(f"  总请求:   {args.total}")
    print("=" * 55)

    # 连通性检查
    print(f"\n  [连通性检查] ...", end=" ", flush=True)
    try:
        r = _req.post(args.url, json={"question": "test", "session_id": "warmup"}, timeout=10)
        print(f"HTTP {r.status_code}")
        if r.status_code != 200:
            print(f"  ❌ 服务异常，请确认 app.py 已启动")
            return
    except Exception as e:
        print(f"❌ 连接失败: {e}")
        print(f"     请确认 app.py 已启动\n")
        return

    print(f"  [开始压测] 共 {args.total} 请求，并发 {args.concurrency}\n")

    reqs = [(i, QUESTIONS[i % len(QUESTIONS)]) for i in range(args.total)]
    results = []

    overall_start = time.time()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futs = [executor.submit(send_request, args.url, q, i) for i, q in reqs]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            done += 1
            if r["status"] != "ok":
                print(f"  [{done:3d}/{args.total}] ❌ #{r['idx']} {r['error']}")
            else:
                print(f"  [{done:3d}/{args.total}] ✅ #{r['idx']:3d}  {r['total_sec']:5.2f}s  TTFT {r['ttft_sec']:5.2f}s  {r['output_len']}chr")
            results.append(r)

    total_time = round(time.time() - overall_start, 2)

    # ------ 统计 ------
    ok = [r for r in results if r["status"] == "ok"]
    real_ok = [r for r in ok if r["output_len"] > 0]
    empty = [r for r in ok if r["output_len"] == 0]
    err = [r for r in results if r["status"] == "error"]

    ttfts = sorted([r["ttft_sec"] for r in real_ok])
    totals_sec = sorted([r["total_sec"] for r in real_ok])
    lens = [r["output_len"] for r in real_ok]

    qps = round(len(real_ok) / total_time, 2) if total_time > 0 else 0

    def pct(data, p):
        idx = int(len(data) * p / 100)
        return data[min(idx, len(data) - 1)]

    print()
    print("=" * 55)
    print("  压测报告 (Load Test Report)")
    print("=" * 55)
    print(f"  总耗时 (Total Time):        {total_time:.2f}s")
    print(f"  总请求 (Total Requests):    {args.total}")
    print(f"  成功 (Success):             {len(real_ok) + len(empty)}")
    print(f"   ├─ 有内容:                  {len(real_ok)}")
    print(f"   ├─ 空回复:                  {len(empty)}")
    print(f"  失败 (Failed):              {len(err)}")
    print(f"  QPS (每秒查询率):           {qps} req/s")
    print(f"  缓存命中测试:               暂不统计（需下轮重复查询对比）")
    print("-" * 55)

    if ttfts:
        print(f"  TTFT (首 token 延迟):")
        print(f"    平均:  {round(sum(ttfts)/len(ttfts), 2):>6.2f}s")
        print(f"    最小:  {round(min(ttfts), 2):>6.2f}s")
        print(f"    最大:  {round(max(ttfts), 2):>6.2f}s")
        print(f"    P50:   {pct(ttfts, 50):>6.2f}s")
        print(f"    P90:   {pct(ttfts, 90):>6.2f}s")
        print(f"    P99:   {pct(ttfts, 99):>6.2f}s")

    if totals_sec:
        print(f"\n  端到端耗时 (E2E Latency):")
        print(f"    平均:  {round(sum(totals_sec)/len(totals_sec), 2):>6.2f}s")
        print(f"    最小:  {round(min(totals_sec), 2):>6.2f}s")
        print(f"    最大:  {round(max(totals_sec), 2):>6.2f}s")
        print(f"    P50:   {pct(totals_sec, 50):>6.2f}s")
        print(f"    P90:   {pct(totals_sec, 90):>6.2f}s")
        print(f"    P99:   {pct(totals_sec, 99):>6.2f}s")

    if lens:
        print(f"\n  输出长度 (字符):")
        print(f"    平均:  {round(sum(lens)/len(lens))}")
        print(f"    最小:  {min(lens)}")
        print(f"    最大:  {max(lens)}")

    print("=" * 55)

    # ------ 错误详情 ------
    if err:
        print(f"\n  错误详情 (前10):")
        for e in err[:10]:
            print(f"    #{e['idx']} {e['error'][:100]}")
        print()

    # ------ 结论分析 ------
    print()
    print("  [分析]")
    if qps < 0.5:
        print(f"  当前 QPS {qps}，主要瓶颈在 Agentic RAG 循环中多次 LLM API 调用")
        print(f"  (decide → grade → generate)，每次 2-5s，合计 6-15s。")
        print(f"  提升建议：启用 Redis 语义缓存、考虑本地 vLLM 部署。")
    elif qps < 5:
        print(f"  当前 QPS {qps}，缓存部分命中或 API 较稳定。")
    else:
        print(f"  当前 QPS {qps}，性能良好。")
    print()


if __name__ == "__main__":
    main()
