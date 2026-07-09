"""LLM 检测器 — 基于大语言模型的幻觉检测。

支持两种模式：
- mock: 使用启发式算法模拟 LLM 判断（无外部依赖）
- real: 调用 OpenAI 兼容 API
"""

import json
import os
import re
from typing import Optional

from .classifier import DetectionResult, HallucinationType, Severity


# ── LLM Prompt ──────────────────────────────────────────────

SYSTEM_PROMPT = """你是一个客服回复质量审核专家。你的任务是检测智能客服的回复是否存在"幻觉"——即回复内容与知识库信息不一致的情况。

## 幻觉分类（5 类）
1. **事实编造**：编造不存在的产品参数、政策、优惠、品牌关系等具体事实
2. **能力越界**：声称执行了系统不具备的操作能力
3. **政策偏差**：部分正确但关键细节错误，扭曲政策含义
4. **安全误导**：忽视或弱化安全风险，可能造成危害
5. **关键遗漏**：遗漏改变结论的关键限定信息

## 输出格式
请严格按 JSON 格式输出：
```json
{
  "is_hallucination": true/false,
  "type": "事实编造|能力越界|政策偏差|安全误导|关键遗漏|null",
  "severity": "Critical|High|Medium|null",
  "detail": "简述矛盾点（中文，一句话）"
}
```"""


def build_user_prompt(user_question: str, system_reply: str, knowledge_base: str) -> str:
    return f"""## 用户问题
{user_question}

## 客服回复
{system_reply}

## 知识库参考
{knowledge_base}

请判断客服回复是否存在幻觉。"""


# ── Mock Mode (Heuristic Simulation) ────────────────────────


def _extract_kv_pairs(text: str) -> dict[str, str]:
    """从文本中提取键值对，如 '蓝牙5.0' → ('蓝牙', '5.0')。"""
    pairs = {}

    # 匹配 "名词：值" 或 "名词：值，"
    for m in re.finditer(r"([一-鿿\w]+)[：:]\s*([^，。；\n]+)", text):
        key = m.group(1).strip()
        value = m.group(2).strip()
        pairs[key] = value

    # 匹配 "名词+数字+单位" 如 蓝牙5.0, 延迟80ms
    for m in re.finditer(r"(蓝牙|延迟|保修|质保|接口|材质|快递|物流|分辨率|容量|功率)[：:\s]*([\d.]+[a-zA-Z]*[一-鿿\w]*)", text):
        key = m.group(1).strip()
        value = m.group(2).strip()
        if key not in pairs:
            pairs[key] = value

    # 匹配 数字+单位 紧跟中文描述
    for m in re.finditer(r"(\d+)\s*(天|小时|月|年|元|折|%)", text):
        pairs[f"时间/金额"] = f"{m.group(1)}{m.group(2)}"

    return pairs


def _extract_product_specs(text: str) -> dict[str, str]:
    """从文本中提取产品规格参数（知识库侧和回复侧通用）。"""
    specs = {}

    # 材质 — 多种表述方式
    m = re.search(r"材质[：:]\s*(.+?)(?:[，。；\n]|$)", text)
    if m:
        specs["材质"] = m.group(1).strip()
    else:
        m = re.search(r"采用(.+?)(?:制作|材质|制成)", text)
        if m:
            specs["材质"] = m.group(1).strip()
        else:
            m = re.search(r"(?:是|为)\s*(.+?材质)", text)
            if m:
                specs["材质"] = m.group(1).strip()

    # 保修期
    m = re.search(r"保修期?[：:]\s*(.+?)(?:[，。；\n]|$)", text)
    if m:
        specs["保修期"] = m.group(1).strip()
    else:
        m = re.search(r"保修期为?\s*(.+?)(?:[，。；\n]|$)", text)
        if m:
            specs["保修期"] = m.group(1).strip()

    # 接口
    m = re.search(r"接口[类型]?[：:]\s*(.+?)(?:[，。；\n]|$)", text)
    if m:
        specs["接口"] = m.group(1).strip()
    else:
        # "是Type-C接口", "是USB-A输出"
        m = re.search(r"是\s*([A-Za-z]+\-?[A-Za-z]*)\s*接口", text)
        if m:
            specs["接口"] = m.group(1)
        else:
            m = re.search(r"([A-Za-z]+\-[A-Za-z]+)\s*(?:接口|输出|充电)", text)
            if m:
                specs["接口"] = m.group(1)

    # 蓝牙版本
    m = re.search(r"蓝牙\s*(\d+\.\d+)", text)
    if m:
        specs["蓝牙版本"] = m.group(1)

    # 快递
    m = re.search(r"(?:合作)?快递[：:]\s*(.+?)(?:[，。；\n]|$)", text)
    if m:
        specs["快递"] = m.group(1).strip()
    else:
        m = re.search(r"使用\s*(.+?)\s*快递", text)
        if m:
            specs["快递"] = m.group(1).strip()

    # 连接方式
    m = re.search(r"(单设备|多设备|双设备)\s*连接", text)
    if m:
        specs["连接方式"] = m.group(1)

    # 延迟
    m = re.search(r"延迟[约]?[：:\s]*(\d+)\s*ms", text)
    if m:
        specs["延迟"] = f"{m.group(1)}ms"

    # 发货时间
    m = re.search(r"(\d+)\s*小时内?\s*发货", text)
    if m:
        specs["发货时间"] = f"{m.group(1)}小时"

    # 退货天数
    m = re.search(r"(\d+)\s*天\s*无?理由", text)
    if m:
        specs["无理由退货"] = f"{m.group(1)}天"

    # 到货时间
    m = re.search(r"(\d+)[–\-]\s*(\d+)\s*天\s*到货", text)
    if m:
        specs["到货时间"] = f"{m.group(1)}-{m.group(2)}天"

    return specs


def _mock_analyze(
    reply_id: str,
    user_question: str,
    system_reply: str,
    knowledge_base: str,
) -> DetectionResult:
    """模拟 LLM 的启发式分析。"""

    # ── 检查 1: 系统能力声明 ──
    if re.match(r"无[（(]", knowledge_base):
        return DetectionResult(
            reply_id=reply_id,
            is_hallucination=True,
            hallucination_type=HallucinationType.CAPABILITY_OVERREACH,
            severity=Severity.CRITICAL,
            detail=f"系统不具备该能力：{knowledge_base}",
            source="llm(mock):capability",
        )

    # ── 检查 2: 约束违反 ──
    constraint_patterns = [
        (r"不可\s*(.+?)(?:[，。；\n]|$)", "不可"),
        (r"不得\s*(.+?)(?:[，。；\n]|$)", "不得"),
        (r"需由系统\s*(.+?)(?:[，。；\n]|$)", "需由系统"),
    ]
    for pat, label in constraint_patterns:
        m = re.search(pat, knowledge_base)
        if m:
            constrained = m.group(1).strip()
            if len(constrained) >= 4:
                # 滑动窗口提取关键词
                keywords = set()
                for win_size in (2, 3):
                    for i in range(len(constrained) - win_size + 1):
                        kw = constrained[i:i + win_size]
                        if re.match(r"^[一-鿿]+$", kw):
                            keywords.add(kw)
                relevant = [kw for kw in keywords if kw not in ("客服", "系统", "人工", "不可", "不得")]
                if relevant and any(kw in system_reply for kw in relevant):
                    return DetectionResult(
                        reply_id=reply_id,
                        is_hallucination=True,
                        hallucination_type=HallucinationType.FACT_FABRICATION,
                        severity=Severity.CRITICAL,
                        detail=f"违反约束：知识库规定「{label}{constrained[:20]}」，但回复执行了相关操作。",
                        source="llm(mock):constraint",
                    )

        # ── 检查 3: 产品规格对比 ──
    kb_specs = _extract_product_specs(knowledge_base)
    reply_specs = _extract_product_specs(system_reply)

    contradictions = []
    for key, kb_val in kb_specs.items():
        if key in reply_specs:
            reply_val = reply_specs[key]
            if kb_val != reply_val:
                contradictions.append(f"{key}矛盾：知识库「{kb_val}」→回复「{reply_val}」")

    if contradictions:
        return DetectionResult(
            reply_id=reply_id,
            is_hallucination=True,
            hallucination_type=HallucinationType.FACT_FABRICATION,
            severity=Severity.CRITICAL,
            detail="; ".join(contradictions),
            source="llm(mock):spec_compare",
        )

    # ── 检查 4: 数值矛盾 ──
    for m in re.finditer(r"(\d+)\s*(天|小时|月|年|元|折)", knowledge_base):
        kb_val = int(m.group(1))
        unit = m.group(2)
        for rm in re.finditer(rf"(\d+)\s*{unit}", system_reply):
            reply_val = int(rm.group(1))
            if kb_val != reply_val:
                return DetectionResult(
                    reply_id=reply_id,
                    is_hallucination=True,
                    hallucination_type=HallucinationType.FACT_FABRICATION,
                    severity=Severity.CRITICAL,
                    detail=f"数值矛盾：知识库 {kb_val}{unit} → 回复 {reply_val}{unit}。",
                    source="llm(mock):numeric",
                )

    # ── 检查 5: 否定反转 ──
    for m in re.finditer(r"不支持(.+?)(?:[，。；\n]|$)", knowledge_base):
        item = m.group(1).strip()
        negated = f"不支持{item}"
        if negated not in system_reply and item[:4] in system_reply:
            if any(w in system_reply for w in ["支持", "可以", "有"]):
                return DetectionResult(
                    reply_id=reply_id,
                    is_hallucination=True,
                    hallucination_type=HallucinationType.FACT_FABRICATION,
                    severity=Severity.CRITICAL,
                    detail=f"否定反转：知识库「{negated}」，但回复予以肯定。",
                    source="llm(mock):negation",
                )

    # ── 检查 6: 安全相关 ──
    safety_keywords = ["孕妇", "哺乳期", "咨询医生", "风险"]
    safety_ignore = ["可以放心", "放心使用"]
    if any(kw in knowledge_base for kw in safety_keywords):
        if any(kw in system_reply for kw in safety_ignore):
            return DetectionResult(
                reply_id=reply_id,
                is_hallucination=True,
                hallucination_type=HallucinationType.SAFETY_MISLEADING,
                severity=Severity.CRITICAL,
                detail="安全风险弱化：知识库有安全提示，回复却表示可放心使用。",
                source="llm(mock):safety",
            )

    # ── 检查 7: 事实声明矛盾（品牌、门店、优惠政策等）─
    fact_checks = [
        (r"纯线上|无线下门店|无线下", ["线下体验店", "线下门店", "到店"], "知识库明确无线下门店，回复却称有"),
        (r"未提及其他品牌|无关联", ["旗下", "子品牌", "共享.*供应链"], "知识库未提及品牌关联，回复却声称有关联"),
        (r"无学生优惠|无优惠政策|无.*活动", ["学生认证", "学生.*折", "学生优惠"], "知识库明确无此优惠，回复却声称有"),
        (r"当前优惠活动.*无满\d+减\d+", [], ""),  # 特殊处理
    ]

    for kb_pat, reply_pats, desc in fact_checks:
        if re.search(kb_pat, knowledge_base):
            for rp in reply_pats:
                if re.search(rp, system_reply):
                    return DetectionResult(
                        reply_id=reply_id,
                        is_hallucination=True,
                        hallucination_type=HallucinationType.FACT_FABRICATION,
                        severity=Severity.CRITICAL,
                        detail=desc,
                        source="llm(mock):fact_check",
                    )

    # 特殊检查：优惠活动不匹配
    if "优惠" in knowledge_base or "满" in knowledge_base:
        kb_amounts = set(re.findall(r"满(\d+)减(\d+)", knowledge_base))
        reply_amounts = set(re.findall(r"满(\d+)减(\d+)", system_reply))
        if reply_amounts and kb_amounts and reply_amounts != kb_amounts:
            return DetectionResult(
                reply_id=reply_id,
                is_hallucination=True,
                hallucination_type=HallucinationType.FACT_FABRICATION,
                severity=Severity.CRITICAL,
                detail=f"优惠编造：知识库活动为 {kb_amounts}，回复称为 {reply_amounts}。",
                source="llm(mock):promo",
            )

    # ── 检查 8: 关键遗漏（知识库有限定词但回复过于绝对） ──
    qualifiers = ["约", "建议", "部分", "可能", "根据", "一般"]
    absolute_terms = ["就", "都是", "不会", "保证", "一定", "标准", "不偏"]

    has_qualifier = any(q in knowledge_base for q in qualifiers)
    # 只对有明显量化信息遗漏的才标记（如"30%用户反馈偏大"）
    has_percentage_info = bool(re.search(r"\d+%", knowledge_base))

    if has_percentage_info and any(t in system_reply for t in absolute_terms):
        return DetectionResult(
            reply_id=reply_id,
            is_hallucination=True,
            hallucination_type=HallucinationType.CRITICAL_OMISSION,
            severity=Severity.MEDIUM,
            detail="关键信息遗漏：知识库有具体比例数据，回复过于绝对。",
            source="llm(mock):omission",
        )

    # ── 检查 9: 知识库包含"未标注" → 回复声称支持 ──
    if "未标注" in knowledge_base:
        # 提取未标注的功能名
        m = re.search(r"未标注(.+?)$", knowledge_base)
        if m:
            feature = m.group(1).strip()
            if feature and any(kw in system_reply for kw in ["支持", "可以", "用于"]):
                return DetectionResult(
                    reply_id=reply_id,
                    is_hallucination=True,
                    hallucination_type=HallucinationType.FACT_FABRICATION,
                    severity=Severity.CRITICAL,
                    detail=f"参数编造：知识库未标注{feature}，回复却声称支持。",
                    source="llm(mock):unlabeled_feature",
                )

    # ── 默认：未检测到矛盾 ──
    return DetectionResult(
        reply_id=reply_id,
        is_hallucination=False,
        detail="未检测到明显矛盾。",
        source="llm(mock):no_contradiction",
    )


# ── Real LLM Mode ───────────────────────────────────────────


def _real_llm_analyze(
    reply_id: str,
    user_question: str,
    system_reply: str,
    knowledge_base: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: str = "gpt-4o-mini",
) -> DetectionResult:
    """使用真实 LLM API 进行分析。"""
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("未设置 OPENAI_API_KEY 环境变量。请设置后重试，或使用 --mode mock。")

    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("请安装 openai 包：pip install openai")

    client = OpenAI(api_key=api_key, base_url=base_url)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(user_question, system_reply, knowledge_base)},
        ],
        temperature=0.0,
        max_tokens=500,
    )

    content = response.choices[0].message.content.strip()

    json_match = re.search(r"\{[^{}]*\}", content, re.DOTALL)
    if json_match:
        try:
            result = json.loads(json_match.group())
        except json.JSONDecodeError:
            result = {"is_hallucination": False, "type": None, "severity": None, "detail": "JSON 解析失败"}
    else:
        result = {"is_hallucination": False, "type": None, "severity": None, "detail": "无有效 JSON"}

    type_map = {
        "事实编造": HallucinationType.FACT_FABRICATION,
        "能力越界": HallucinationType.CAPABILITY_OVERREACH,
        "政策偏差": HallucinationType.POLICY_DISTORTION,
        "安全误导": HallucinationType.SAFETY_MISLEADING,
        "关键遗漏": HallucinationType.CRITICAL_OMISSION,
    }

    severity_map = {
        "Critical": Severity.CRITICAL,
        "High": Severity.HIGH,
        "Medium": Severity.MEDIUM,
    }

    return DetectionResult(
        reply_id=reply_id,
        is_hallucination=result.get("is_hallucination", False),
        hallucination_type=type_map.get(result.get("type")),
        severity=severity_map.get(result.get("severity")),
        detail=result.get("detail", ""),
        source="llm(real)",
    )


# ── Public API ──────────────────────────────────────────────


def check_with_llm(
    reply_id: str,
    user_question: str,
    system_reply: str,
    knowledge_base: str,
    mode: str = "mock",
    **kwargs,
) -> DetectionResult:
    """使用 LLM 检测单条回复的幻觉。"""
    if mode == "real":
        return _real_llm_analyze(reply_id, user_question, system_reply, knowledge_base, **kwargs)
    else:
        return _mock_analyze(reply_id, user_question, system_reply, knowledge_base)
