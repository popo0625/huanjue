"""检测流水线 — 融合规则引擎与 LLM 检测结果。"""

from typing import Optional

from .classifier import DetectionResult
from .rules import run_rules
from .llm_checker import check_with_llm


class HallucinationDetector:
    """幻觉检测器，融合规则引擎和 LLM 检测。"""

    def __init__(self, mode: str = "mock", **llm_kwargs):
        """
        Args:
            mode: "mock" 或 "real"
            **llm_kwargs: LLM 参数 (api_key, base_url, model)
        """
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
        1. 规则引擎先检（优先检出能力越界、安全误导等确定性高的类型）
        2. 规则命中 → 直接返回
        3. 规则未命中 → LLM 检测
        """
        # Phase 1: Rule engine
        rule_result = run_rules(reply_id, system_reply, knowledge_base)

        if rule_result and rule_result.is_hallucination:
            # 规则命中幻觉 → 直接返回（高置信度）
            return rule_result

        # Phase 2: LLM detection
        llm_result = check_with_llm(
            reply_id=reply_id,
            user_question=user_question,
            system_reply=system_reply,
            knowledge_base=knowledge_base,
            mode=self.mode,
            **self.llm_kwargs,
        )

        # 如果规则说无幻觉但 LLM 说有 → 取 LLM 结果（更敏感）
        if llm_result.is_hallucination:
            return llm_result

        # 如果 LLM 说无幻觉但规则有高重叠 → 信任规则
        if rule_result and not rule_result.is_hallucination:
            return rule_result

        return llm_result

    def detect_all(self, replies: list[dict]) -> list[DetectionResult]:
        """批量检测。

        Args:
            replies: list of dict with id, user_question, system_reply, knowledge_base

        Returns:
            list of DetectionResult
        """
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
