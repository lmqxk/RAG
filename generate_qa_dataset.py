import os
import json
import random
import time
import concurrent.futures
from typing import List, Dict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# 借用我们已有的文档处理逻辑
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.document_processor import DocumentProcessor

def generate_qa_pairs(docs_path: str = "./data", output_file: str = "eval_dataset.json", target_qa_count: int = 50):
    """
    根据本地工程文档，自动生成高质量的 Q&A 测试集 (Golden Dataset)
    """
    print(f"🚀 开始根据 {docs_path} 生成 RAG 评估测试集...")
    
    # 1. 加载并切分文档
    processor = DocumentProcessor(docs_path)
    docs = processor.load_documents()
    
    if not docs:
        print("❌ 错误：在 ./data 目录下没有找到任何可用的文档！")
        return
        
    chunks = processor.hierarchical_split(docs)
    print(f"📄 共加载了 {len(chunks)} 个文本块。")
    
    # 过滤出足够长的块
    import re
    def is_valid_chunk(text: str) -> bool:
        if len(text) < 200: return False # 太短大概率不是实质性知识
        
        # 强力屏蔽目录和索引页
        if "目录" in text[:50] or "……" in text or "..." in text: return False 
        if text.count('.') > 30 or text.count('。') > 30: return False 
        
        # 屏蔽参考文献、附录等废话
        if "参考文献" in text[:50] or "附录" in text[:50]: return False
        
        # 汉字比例过低（说明可能是一堆乱码、代码、纯数字表格或乱字符）
        chinese_chars = len(re.findall(r'[\u4e00-\u9fa5]', text))
        if chinese_chars / max(len(text), 1) < 0.4: return False 
        
        return True
        
    valid_chunks = [c for c in chunks if is_valid_chunk(c.page_content)]
    
    # 将相邻的块打包成组，每组包含 3 个块，提供更丰富、跨段落的上下文
    chunks_per_group = 3
    chunk_groups = []
    for i in range(0, len(valid_chunks), chunks_per_group):
        group = valid_chunks[i:i+chunks_per_group]
        if len(group) == chunks_per_group:
            chunk_groups.append(group)
            
    # 因为每次大模型能生成 3 个问题，所以我们需要的大约组数是 target_qa_count // 3 + 些许冗余
    estimated_groups_needed = (target_qa_count // 3) + 2
    if len(chunk_groups) < estimated_groups_needed:
        sampled_groups = chunk_groups # 如果不够，就全用上
    else:
        sampled_groups = random.sample(chunk_groups, estimated_groups_needed)
        
    print(f"🎯 准备处理最多 {len(sampled_groups)} 组文本块 (每组 {chunks_per_group} 个) 以生成 {target_qa_count} 个问答对。")
    
    # 2. 配置大模型 (扮演刁钻的甲方工程师出题)
    load_dotenv()
    llm = ChatOpenAI(
        model=os.getenv("MODEL_NAME", "deepseek-ai/DeepSeek-V3"),
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.siliconflow.cn/v1"),
        temperature=0.3 # 稍微带点随机性，但保持严谨
    )
    
    # 定义严格的 JSON 输出格式
    prompt = PromptTemplate(
        template="""你是一位资深的土木工程/建筑领域的专家。
你的任务是仔细阅读下面提供的【参考资料】，从中提取知识点，并提出 3 个不同难度的工程问题，同时给出极其标准的正确答案。

要求：
1. 【简单问题】: 直接考察资料里的明确数值、定义或条件。
2. 【中等问题】: 需要结合资料中的两个或多个条件进行推理。
3. 【困难问题】: 模拟实际工程场景中可能遇到的例外、矛盾或综合应用。
4. 提问 (question) 必须清晰明确，千万不要出现“根据这段话”、“上述资料中”这种代词，要像真实的工程师提问一样（可以直接把资料的主语带入问题中）。
5. ⚠️【严重警告】：绝对禁止提问任何关于“页码”、“目录位置”、“排版格式”、“章节编号”等非实质性知识的问题！你的问题必须是考察具体的工程技术细节。
6. 答案 (ground_truth) 必须详实、准确，且必须能从【参考资料】中完全推导出来。
7. 🛑【拒答机制】：如果你认为提供的【参考资料】完全没有工程技术知识点（例如全是人名、数字、废话、致谢或无意义符号），请直接返回空数组 `[]`，不要强行编造问题！
8. 请严格返回以下 JSON 数组格式，不要输出其他任何解释性文本：
[
    {{
        "difficulty": "简单",
        "question": "这里是提出的简单问题",
        "ground_truth": "这里是对应的标准答案"
    }},
    {{
        "difficulty": "中等",
        "question": "这里是提出的中等问题",
        "ground_truth": "这里是对应的标准答案"
    }},
    {{
        "difficulty": "困难",
        "question": "这里是提出的困难问题",
        "ground_truth": "这里是对应的标准答案"
    }}
]

【参考资料】:
{context}
""",
        input_variables=["context"]
    )
    
    chain = prompt | llm | JsonOutputParser()
    
    # 3. 开始批量生成 (使用并发加速)
    dataset = []
    print(f"\n⏳ 正在使用多线程并发调用大模型，生成目标 {target_qa_count} 个 Q&A (飞速生成中)...\n")
    
    def process_group(group_idx: int, group) -> tuple:
        contexts_list = [c.page_content for c in group]
        # 将 3 个段落拼接到一起给大模型看
        context_str = "\n\n".join([f"【段落 {j+1}】:\n{c.page_content}" for j, c in enumerate(group)])
        
        try:
            res = chain.invoke({"context": context_str})
            return contexts_list, res
        except Exception as e:
            print(f"   ⚠️ 第 {group_idx+1} 组生成失败: {e}")
            return contexts_list, None

    # 使用线程池并发，最大工作线程为 5 (防止免费 API 报错 "Too Many Requests")
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(process_group, i, group): i for i, group in enumerate(sampled_groups)}
        
        for future in concurrent.futures.as_completed(futures):
            if len(dataset) >= target_qa_count:
                break # 达到目标，不再处理其余线程结果
                
            contexts_list, results = future.result()
            if not results:
                continue
                
            if isinstance(results, list):
                for item in results:
                    dataset.append({
                        "difficulty": item.get("difficulty", "未知"),
                        "question": item.get("question", ""),
                        "contexts": contexts_list, # 评测时 RAGAS 需要对比检索回来的所有片段
                        "ground_truth": item.get("ground_truth", "")
                    })
            else:
                dataset.append({
                    "difficulty": results.get("difficulty", "未知"),
                    "question": results.get("question", ""),
                    "contexts": contexts_list,
                    "ground_truth": results.get("ground_truth", "")
                })
                
            print(f"   -> ✅ 成功解析一批问答，当前进度: {min(len(dataset), target_qa_count)}/{target_qa_count}")

    # 截断超出目标数量的部分
    if len(dataset) > target_qa_count:
        dataset = dataset[:target_qa_count]
                
    # 4. 保存为标准测试集文件
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=4)
        
    print(f"\n✅ 成功生成 {len(dataset)} 个高质量 Q&A 对！")
    print(f"📁 数据已保存至: {output_file}")
    print("\n示例数据：")
    if dataset:
        print(json.dumps(dataset[0], ensure_ascii=False, indent=2))

if __name__ == "__main__":
    # 默认从 ./data 读取文档，生成目标 50 个问答对
    generate_qa_pairs(target_qa_count=50)
