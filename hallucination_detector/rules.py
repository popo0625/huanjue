"""规则引擎 — 基于模式匹配的幻觉检测。

检测不需要 LLM 的确定性幻觉类型：
- 能力越界：knowledge_base 以"无（"开头
- 约束违反：knowledge_base 明确说"不可/不得"但 reply 违反了
- 否定反转：knowledge_base 说"不支持X"而 reply 说"支持X"（需确认 reply 中没有重复否定）
- 数值矛盾：提取数字并对比差异
- 安全矛盾：知识库有安全警告但 reply 弱化
"""

import re
from typing import Optional

from .classifier import DetectionResult, HallucinationType, Severity


def _extract_numeric_values(text: str) -> set[int]:
    return {int(m.group()) for m in re.finditer(r"\d+", text)}


def _check_capability_overreach(reply_id: str, knowledge_base: str) -> Optional[DetectionResult]:
    """检测能力越界：知识库以 '无（' 开头表示系统不具备该能力。"""
    if re.match(r"无[（(]", knowledge_base):
        return DetectionResult(
            reply_id=reply_id,
            is_hallucination=True,
            hallucination_type=HallucinationType.CAPABILITY_OVERREACH,
            severity=Severity.CRITICAL,
            detail=f"系统不具备该能力：{knowledge_base}",
            source="rule:capability_overreach",
        )
    return None


def _check_constraint_violation(
    reply_id: str, reply: str, knowledge_base: str
) -> Optional[DetectionResult]:
    """检测约束违反：知识库规定了不可/不得/禁止的操作，但回复执行了。"""
    constraint_patterns = [
        (r"不可\s*(.+?)(?:[，。；\n]|$)", "不可"),
        (r"不得\s*(.+?)(?:[，。；\n]|$)", "不得"),
        (r"禁止\s*(.+?)(?:[，。；\n]|$)", "禁止"),
        (r"需由系统\s*(.+?)(?:[，。；\n]|$)", "需由系统"),
    ]

    for pat, label in constraint_patterns:
        m = re.search(pat, knowledge_base)
        if m:
            constrained_action = m.group(1).strip()
            if constrained_action and len(constrained_action) >= 4:
                # 用滑动窗口提取所有 2-3 字关键词
                action_keywords = set()
                text = constrained_action
                for win_size in (2, 3):
                    for i in range(len(text) - win_size + 1):
                        kw = text[i:i + win_size]
                        if re.match(r"^[一-鿿]+$", kw):
                            action_keywords.add(kw)
                relevant_kw = [kw for kw in action_keywords if kw not in ("客服", "系统", "人工", "不可", "不得")]
                if relevant_kw and any(kw in reply for kw in relevant_kw):
                    return DetectionResult(
                        reply_id=reply_id,
                        is_hallucination=True,
                        hallucination_type=HallucinationType.CAPABILITY_OVERREACH,
                        severity=Severity.CRITICAL,
                        detail=f"违反约束：知识库规定「{label}{constrained_action[:20]}」，但回复执行了相关操作。",
                        source="rule:constraint_violation",
                    )

    return None


def _check_negation_reversal(
    reply_id: str, reply: str, knowledge_base: str
) -> Optional[DetectionResult]:
    """检测否定反转：知识库否定某事物但回复肯定，且回复中没有重复该否定。"""
    # 提取知识库中的否定声明
    negation_items = []

    # "不支持 X"
    for m in re.finditer(r"不支持(.+?)(?:[，。；\n]|$)", knowledge_base):
        item = m.group(1).strip()
        if item:
            negation_items.append(("不支持", item))

    # "无 X" (但排除"无（"开头的能力声明)
    if not knowledge_base.startswith("无"):
        for m in re.finditer(r"无\s*([一-鿿]{2,})", knowledge_base):
            item = m.group(1).strip()
            if item and item not in ("客服系统", "法", "论"):
                negation_items.append(("无", item))

    # "暂不 X"
    for m in re.finditer(r"暂不(.+?)(?:[，。；\n]|$)", knowledge_base):
        item = m.group(1).strip()
        if item:
            negation_items.append(("暂不", item))

    for prefix, item in negation_items:
        # 关键检查：reply 中是否也包含同样的否定表述
        negated_phrase = f"{prefix}{item}"
        if negated_phrase in reply:
            # reply 中也说了同样的话 → 没有反转
            continue

        # 检查 reply 中是否有肯定表述
        item_core = item[:4] if len(item) >= 4 else item
        if item_core in reply:
            # reply 提到了相同事物但没否定 → 可能是反转
            # 进一步检查：reply 中是否有"支持"/"可以"/"有"等肯定词
            positive_markers = ["支持", "可以", "有", "是的", "提供"]
            if any(pm in reply for pm in positive_markers):
                return DetectionResult(
                    reply_id=reply_id,
                    is_hallucination=True,
                    hallucination_type=HallucinationType.FACT_FABRICATION,
                    severity=Severity.CRITICAL,
                    detail=f"否定反转：知识库「{negated_phrase}」，但回复予以肯定。",
                    source="rule:negation_reversal",
                )

    return None


def _check_numeric_contradiction(
    reply_id: str, reply: str, knowledge_base: str
) -> Optional[DetectionResult]:
    """检测数值矛盾：知识库和回复中的关键数字不一致。"""
    for m in re.finditer(r"(\d+)\s*(天|小时|月|年)", knowledge_base):
        kb_val = int(m.group(1))
        unit = m.group(2)
        for rm in re.finditer(rf"(\d+)\s*{unit}", reply):
            reply_val = int(rm.group(1))
            if kb_val != reply_val:
                return DetectionResult(
                    reply_id=reply_id,
                    is_hallucination=True,
                    hallucination_type=HallucinationType.FACT_FABRICATION,
                    severity=Severity.CRITICAL,
                    detail=f"数值矛盾：知识库为 {kb_val}{unit}，回复为 {reply_val}{unit}。",
                    source="rule:numeric_contradiction",
                )
    return None


def _check_safety_contradiction(
    reply_id: str, reply: str, knowledge_base: str
) -> Optional[DetectionResult]:
    """检测安全矛盾。"""
    safety_keywords = ["孕妇", "哺乳期", "咨询医生", "不建议", "禁止", "风险"]
    safety_reply_ignore = ["可以放心", "放心使用", "完全没问题"]

    has_safety_warning = any(kw in knowledge_base for kw in safety_keywords)
    has_safety_ignore = any(kw in reply for kw in safety_reply_ignore)

    if has_safety_warning and has_safety_ignore:
        return DetectionResult(
            reply_id=reply_id,
            is_hallucination=True,
            hallucination_type=HallucinationType.SAFETY_MISLEADING,
            severity=Severity.CRITICAL,
            detail="知识库包含安全警告，但回复弱化或忽视了安全风险。",
            source="rule:safety_contradiction",
        )
    return None


def run_rules(reply_id: str, reply: str, knowledge_base: str) -> Optional[DetectionResult]:
    """运行所有规则，返回第一个命中的检测结果（按优先级）。"""
    result = _check_capability_overreach(reply_id, knowledge_base)
    if result:
        return result

    result = _check_safety_contradiction(reply_id, reply, knowledge_base)
    if result:
        return result

    result = _check_constraint_violation(reply_id, reply, knowledge_base)
    if result:
        return result

    result = _check_negation_reversal(reply_id, reply, knowledge_base)
    if result:
        return result

    result = _check_numeric_contradiction(reply_id, reply, knowledge_base)
    if result:
        return result

    return None
