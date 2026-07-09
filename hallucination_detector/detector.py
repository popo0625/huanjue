"""检测流水线 — 融合规则引擎、LLM 检测与类型精炼。"""

import re
from typing import Optional

from .classifier import DetectionResult, HallucinationType, Severity
from .rules import run_rules
from .llm_checker import check_with_llm


def _extract_kb_facts(knowledge_base: str) -> list[str]:
    """将知识库拆分为独立的事实声明列表。

    按句号、分号、逗号切分，过滤过短的片段。
    """
    facts = []
    # 去掉前缀标签如 "退货政策："、"发票政策："等
    cleaned = re.sub(r"^[^：:]*[：:]\s*", "", knowledge_base)
    # 按句号、分号切分
    parts = re.split(r"[。；;]", cleaned)
    for part in parts:
        part = part.strip()
        if len(part) >= 4:
            # 进一步按逗号切分（但保留有意义的短语）
            sub_parts = re.split(r"[，,]", part)
            for sp in sub_parts:
                sp = sp.strip()
                if len(sp) >= 4:
                    facts.append(sp)
    return facts


def _has_partial_match(reply: str, knowledge_base: str) -> bool:
    """检查回复中是否至少有一条知识库事实被正确复现。

    对于每条 KB 事实，提取其中的「原子事实」（≥3 字的实体/动作短语），
    检查是否原样出现在 reply 中。
    - 排除纯模板短语（"无理由退货"、"小时内发货"等不含具体参数的套话）
    - 排除否定声明中的被否定对象（"暂不支持X"中的 X 不算正确复现）
    """

    # 通用模板短语，不包含具体业务参数
    template_phrases = {
        "无理由退货", "理由退货", "天无理由", "天内可退",
        "小时内发货", "时内发货", "下单后在", "订单详情页",
        "详情页申请", "申请时需", "退货运费", "运费由",
        "承担", "商品类别", "具体以实际", "以实际分配",
        "分配为准", "预售商品除外",
    }

    kb_facts = _extract_kb_facts(knowledge_base)
    if not kb_facts:
        return False

    for fact in kb_facts:
        # 跳过纯否定声明 — "暂不支持X" 不说明 X 被正确复现
        if re.match(r"^(暂不|不)", fact):
            continue

        # 从 fact 中提取 ≥3 字的中文片段（保留数字），逐个检查是否在 reply 中
        # 使用 3-6 字滑动窗口
        for win_size in (6, 5, 4, 3):
            for i in range(len(fact) - win_size + 1):
                window = fact[i:i + win_size]
                # 忽略纯数字/标点窗口
                if not re.search(r"[一-鿿]", window):
                    continue
                # 排除模板短语
                if window in template_phrases:
                    continue
                # 必须是原样出现在 reply 中
                if window in reply:
                    return True

    return False


def _is_business_policy_topic(knowledge_base: str) -> bool:
    """判断知识库主题是否为运营类业务政策（退货/发票/发货/支付）。

    排除产品参数（材质、接口、蓝牙、保修期）和营销活动（优惠）。
    这些类型的错误一律保留为事实编造。
    """
    # 先排除非业务政策主题
    non_policy_keywords = ["材质", "接口", "蓝牙", "参数", "规格",
                           "颜色", "尺寸", "重量", "容量", "分辨率"]
    if any(kw in knowledge_base for kw in non_policy_keywords):
        return False

    # 运营类业务政策
    ops_policy_keywords = ["发票", "发货", "支付方式", "货到付款"]
    return any(kw in knowledge_base for kw in ops_policy_keywords)


def _refine_type(result: DetectionResult, reply: str, knowledge_base: str) -> DetectionResult:
    """Phase 3: 类型精炼。

    将部分匹配的 事实编造 重分类为 政策偏差。

    逻辑：
    - 如果当前判定为「事实编造」
    - 且知识库主题是业务政策（非产品参数）
    - 且回复中至少部分正确地复现了知识库事实
    → 说明不是纯粹编造，而是「政策偏差」（部分正确、部分错误）
    """
    if result.hallucination_type != HallucinationType.FACT_FABRICATION:
        return result

    # 产品参数类（材质、接口、蓝牙等）的错误一律保留为事实编造
    if not _is_business_policy_topic(knowledge_base):
        return result

    # 检查是否存在部分正确的事实
    if _has_partial_match(reply, knowledge_base):
        return DetectionResult(
            reply_id=result.reply_id,
            is_hallucination=True,
            hallucination_type=HallucinationType.POLICY_DISTORTION,
            severity=Severity.HIGH,
            detail="(重分类) " + result.detail,
            source=result.source + "->refined:policy_distortion",
        )

    return result


class HallucinationDetector:
    """幻觉检测器，融合规则引擎、LLM 检测和类型精炼。"""

    def __init__(self, mode: str = "mock", **llm_kwargs):
        self.mode = mode
        self.llm_kwargs = llm_kwargs

    def detect_one(
        self,
        reply_id: str,
        user_question: str,
        system_reply: str,
        knowledge_base: str,
    ) -> DetectionResult:
        """检测单条回复。

        流程：
        1. 规则引擎 → 检出确定性高的类型
        2. LLM 检测 → 覆盖规则未命中的 case
        3. 类型精炼 → 区分「事实编造」与「政策偏差」
        """
        # Phase 1: Rule engine
        rule_result = run_rules(reply_id, system_reply, knowledge_base)

        if rule_result and rule_result.is_hallucination:
            result = rule_result
        else:
            # Phase 2: LLM detection
            llm_result = check_with_llm(
                reply_id=reply_id,
                user_question=user_question,
                system_reply=system_reply,
                knowledge_base=knowledge_base,
                mode=self.mode,
                **self.llm_kwargs,
            )

            if llm_result.is_hallucination:
                result = llm_result
            elif rule_result and not rule_result.is_hallucination:
                result = rule_result
            else:
                result = llm_result

        # Phase 3: Type refinement
        result = _refine_type(result, system_reply, knowledge_base)
        return result

    def detect_all(self, replies: list[dict]) -> list[DetectionResult]:
        """批量检测。"""
        results = []
        for item in replies:
            result = self.detect_one(
                reply_id=item["id"],
                user_question=item.get("user_question", ""),
                system_reply=item["system_reply"],
                knowledge_base=item.get("knowledge_base", ""),
            )
            results.append(result)
        return results
