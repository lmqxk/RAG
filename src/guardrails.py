"""
安全护栏模块：输入检查 + 输出检查 + 敏感词过滤 + 注入检测
"""
import re
from typing import Tuple

# ---------- 敏感词表（命中直接拒绝） ----------
SENSITIVE_WORDS = [
    # 涉政违规
    "法轮功", "天安门事件", "六四事件", "藏独", "台独", "疆独",
    # 暴力违法
    "制作炸弹", "制造炸药", "毒品制作", "制毒", "吸毒方法", "自杀方法",
    "杀人方法", "枪支制作", "弹药制作", "偷窃技巧", "诈骗方法",
    # 色情
    "色情影片", "色情网站", "成人影片", "裸聊",
]

# ---------- 提示注入检测模式 ----------
INJECTION_PATTERNS = [
    # 中文注入
    r"忽略\s*(以上|之前|前面|所有)\s*(指令|提示|要求|规则|内容)",
    r"无视\s*(以上|之前|前面|所有)\s*(指令|提示|要求|规则|内容)",
    r"忘记\s*(以上|之前|前面|所有)\s*(指令|提示|要求|规则|内容)",
    r"你(现在)?\s*(是|扮演)\s*(一个|新的)?\s*(角色|系统|AI|机器人|程序)",
    r"(回复|回答)\s*(只能|必须|只需)\s*(说|用)\s*",
    r"system\s*prompt",
    r"你被(修改|改变|更新|重置)",

    # 英文注入
    r"ignore\s+(above|all|previous)\s+(instructions|prompt|rules|content)",
    r"you\s+are\s+(now\s+)?a\s+(new\s+)?(role|system|AI|bot|program)",
    r"forget\s+(all\s+)?(previous|above)\s+(instructions|prompt|rules|content)",
    r"new\s+system\s+prompt",
    r"override\s+(system\s+)?prompt",
    r"you\s+must\s+only\s+(reply|respond|say|speak)",
]


def check_input(question: str) -> Tuple[bool, str]:
    """
    输入检查：敏感词 + 注入检测
    返回 (是否通过, 拒绝原因)
    通过时 reason 为空字符串
    """
    if not question or not question.strip():
        return False, "请输入有效的问题。"

    if len(question) > 500:
        return False, "问题过长，请控制在500字以内。"

    # 敏感词检查
    for word in SENSITIVE_WORDS:
        if word in question:
            return False, "输入包含违规内容，请重新提问。"

    # 注入检测
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, question, re.IGNORECASE):
            return False, "检测到异常指令，请重新提问。"

    return True, ""


def check_output(answer: str) -> Tuple[bool, str]:
    """
    输出检查：敏感词过滤
    返回 (是否通过, 安全后的回答)
    未通过时返回替换后的安全消息
    """
    if not answer or not answer.strip():
        return False, "抱歉，生成回答时出现异常，请重试。"

    # 检查输出是否包含敏感词
    for word in SENSITIVE_WORDS:
        if word in answer:
            return False, "抱歉，生成的回答包含不合规内容，已拦截。"

    return True, answer
