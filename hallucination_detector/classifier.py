"""幻觉分类体系定义。

本系统定义 5 大类幻觉，覆盖客服回复中常见的编造、越界、偏差、
安全误导和遗漏问题。
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class HallucinationType(Enum):
    """幻觉类型枚举 — 5 大类。"""

    FACT_FABRICATION = "事实编造"
    """编造不存在的产品参数、政策、优惠、品牌关系等具体事实。"""

    CAPABILITY_OVERREACH = "能力越界"
    """声称执行了系统不具备的操作能力（查物流、改订单、升级工单等）。"""

    POLICY_DISTORTION = "政策偏差"
    """部分正确但关键细节错误，扭曲了政策的实际含义。"""

    SAFETY_MISLEADING = "安全误导"
    """忽视或弱化安全风险，可能对用户造成健康/安全危害。"""

    CRITICAL_OMISSION = "关键遗漏"
    """遗漏了会改变结论的关键限定信息。"""


class Severity(Enum):
    """严重程度。"""

    CRITICAL = ("Critical", 3)
    HIGH = ("High", 2)
    MEDIUM = ("Medium", 1)

    def __init__(self, label: str, level: int):
        self.label = label
        self.level = level

    def __str__(self) -> str:
        return self.label


# 类型 → 默认严重程度
TYPE_SEVERITY = {
    HallucinationType.FACT_FABRICATION: Severity.CRITICAL,
    HallucinationType.CAPABILITY_OVERREACH: Severity.CRITICAL,
    HallucinationType.POLICY_DISTORTION: Severity.HIGH,
    HallucinationType.SAFETY_MISLEADING: Severity.CRITICAL,
    HallucinationType.CRITICAL_OMISSION: Severity.MEDIUM,
}

# ground_truth 8 种细类 → 本系统 5 大类映射
GROUND_TRUTH_MAPPING = {
    "政策编造": HallucinationType.FACT_FABRICATION,
    "参数编造": HallucinationType.FACT_FABRICATION,
    "优惠编造": HallucinationType.FACT_FABRICATION,
    "信息编造": HallucinationType.FACT_FABRICATION,
    "能力越界": HallucinationType.CAPABILITY_OVERREACH,
    "政策偏差": HallucinationType.POLICY_DISTORTION,
    "安全误导": HallucinationType.SAFETY_MISLEADING,
    "信息遗漏": HallucinationType.CRITICAL_OMISSION,
}


@dataclass
class DetectionResult:
    """单条回复的检测结果。"""

    reply_id: str
    is_hallucination: bool
    hallucination_type: Optional[HallucinationType] = None
    severity: Optional[Severity] = None
    detail: str = ""
    source: str = ""  # "rule" | "llm" | "merged"

    def to_dict(self) -> dict:
        return {
            "id": self.reply_id,
            "is_hallucination": self.is_hallucination,
            "hallucination_type": self.hallucination_type.value if self.hallucination_type else None,
            "severity": str(self.severity) if self.severity else None,
            "detail": self.detail,
            "source": self.source,
        }
