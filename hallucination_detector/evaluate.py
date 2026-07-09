"""评估模块 — 与 ground_truth 对比，计算检出率。"""

from collections import defaultdict
from typing import Optional

from .classifier import (
    GROUND_TRUTH_MAPPING,
    DetectionResult,
    HallucinationType,
    Severity,
)


class Evaluator:
    """将检测结果与 ground_truth 对比评估。"""

    def __init__(self, ground_truth: list[dict]):
        """
        Args:
            ground_truth: list of dict with id, is_hallucination, hallucination_type, detail
        """
        self.ground_truth = {item["id"]: item for item in ground_truth}

    def _map_gt_type(self, gt_type: Optional[str]) -> Optional[HallucinationType]:
        """将 ground_truth 细类映射到本系统大类。"""
        if gt_type is None:
            return None
        return GROUND_TRUTH_MAPPING.get(gt_type)

    def evaluate(self, predictions: list[DetectionResult]) -> dict:
        """计算评估指标。

        Returns:
            dict with metrics
        """
        tp = 0  # 正确检出幻觉
        tn = 0  # 正确判定无幻觉
        fp = 0  # 误报（实际无幻觉，检测为有）
        fn = 0  # 漏检（实际有幻觉，检测为无）

        false_positives = []  # 误报 case
        false_negatives = []  # 漏检 case
        type_correct = 0  # 类型分类正确
        type_total = 0  # 有幻觉的总数（用于类型准确率）

        # Per-type metrics
        type_tp = defaultdict(int)
        type_fp = defaultdict(int)
        type_fn = defaultdict(int)

        for pred in predictions:
            gt = self.ground_truth.get(pred.reply_id)
            if gt is None:
                continue

            gt_is_hallucination = gt["is_hallucination"]
            pred_is_hallucination = pred.is_hallucination

            if gt_is_hallucination and pred_is_hallucination:
                tp += 1
                # 类型匹配
                gt_mapped = self._map_gt_type(gt.get("hallucination_type"))
                if gt_mapped and pred.hallucination_type:
                    type_total += 1
                    if gt_mapped == pred.hallucination_type:
                        type_correct += 1
                    type_tp[gt_mapped.value] += 1
            elif not gt_is_hallucination and not pred_is_hallucination:
                tn += 1
            elif not gt_is_hallucination and pred_is_hallucination:
                fp += 1
                false_positives.append(
                    {
                        "id": pred.reply_id,
                        "gt": "无幻觉",
                        "pred": pred.hallucination_type.value if pred.hallucination_type else "未知",
                        "detail": pred.detail,
                    }
                )
                if pred.hallucination_type:
                    type_fp[pred.hallucination_type.value] += 1
            elif gt_is_hallucination and not pred_is_hallucination:
                fn += 1
                false_negatives.append(
                    {
                        "id": pred.reply_id,
                        "gt": gt.get("hallucination_type"),
                        "gt_detail": gt.get("detail", ""),
                        "pred_detail": pred.detail,
                    }
                )
                gt_mapped = self._map_gt_type(gt.get("hallucination_type"))
                if gt_mapped:
                    type_fn[gt_mapped.value] += 1

        total = tp + tn + fp + fn

        # 整体指标
        accuracy = (tp + tn) / total if total > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        # 类型准确率
        type_accuracy = type_correct / type_total if type_total > 0 else 0

        # 每类指标
        per_type_metrics = {}
        all_types = set(list(type_tp.keys()) + list(type_fp.keys()) + list(type_fn.keys()))
        for t in all_types:
            t_tp = type_tp.get(t, 0)
            t_fp = type_fp.get(t, 0)
            t_fn = type_fn.get(t, 0)
            t_precision = t_tp / (t_tp + t_fp) if (t_tp + t_fp) > 0 else 0
            t_recall = t_tp / (t_tp + t_fn) if (t_tp + t_fn) > 0 else 0
            t_f1 = (
                2 * t_precision * t_recall / (t_precision + t_recall)
                if (t_precision + t_recall) > 0
                else 0
            )
            per_type_metrics[t] = {
                "precision": round(t_precision, 3),
                "recall": round(t_recall, 3),
                "f1": round(t_f1, 3),
                "tp": t_tp,
                "fp": t_fp,
                "fn": t_fn,
            }

        return {
            "total": total,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "accuracy": round(accuracy, 3),
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "type_accuracy": round(type_accuracy, 3),
            "per_type_metrics": per_type_metrics,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
        }

    def print_report(self, predictions: list[DetectionResult]):
        """打印详细评估报告。"""
        metrics = self.evaluate(predictions)

        print("\n" + "=" * 70)
        print("=== 幻觉检测评估报告 ===")
        print("=" * 70)

        # ── 整体指标 ──
        print(f"\n{'指标':<20} {'值':>10}")
        print("-" * 30)
        print(f"{'样本总数':<20} {metrics['total']:>10}")
        print(f"{'正确检出 (TP)':<20} {metrics['tp']:>10}")
        print(f"{'正确排除 (TN)':<20} {metrics['tn']:>10}")
        print(f"{'误报 (FP)':<20} {metrics['fp']:>10}")
        print(f"{'漏检 (FN)':<20} {metrics['fn']:>10}")
        print("-" * 30)
        print(f"{'准确率 (Accuracy)':<20} {metrics['accuracy']:>10.1%}")
        print(f"{'精确率 (Precision)':<20} {metrics['precision']:>10.1%}")
        print(f"{'召回率 (Recall)':<20} {metrics['recall']:>10.1%}")
        print(f"{'F1 Score':<20} {metrics['f1']:>10.3f}")
        print(f"{'类型准确率':<20} {metrics['type_accuracy']:>10.1%}")

        # ── 每类指标 ──
        if metrics["per_type_metrics"]:
            print(f"\n{'─' * 70}")
            print(">>> 各类别明细")
            print(f"{'─' * 70}")
            print(f"{'类别':<16} {'Precision':>10} {'Recall':>10} {'F1':>10} {'TP':>5} {'FP':>5} {'FN':>5}")
            print("-" * 65)
            for t, m in sorted(metrics["per_type_metrics"].items()):
                print(
                    f"{t:<16} {m['precision']:>10.3f} {m['recall']:>10.3f} "
                    f"{m['f1']:>10.3f} {m['tp']:>5} {m['fp']:>5} {m['fn']:>5}"
                )

        # ── 误报列表 ──
        if metrics["false_positives"]:
            print(f"\n{'─' * 70}")
            print("!!! 误报 (False Positive) — 实际无幻觉，检测为有")
            print(f"{'─' * 70}")
            for fp in metrics["false_positives"]:
                print(f"  [{fp['id']}] 判定为: {fp['pred']}")
                print(f"          {fp['detail']}")

        # ── 漏检列表 ──
        if metrics["false_negatives"]:
            print(f"\n{'─' * 70}")
            print("!!! 漏检 (False Negative) — 实际有幻觉，检测为无")
            print(f"{'─' * 70}")
            for fn_item in metrics["false_negatives"]:
                print(f"  [{fn_item['id']}] GT 类型: {fn_item['gt']}")
                print(f"          GT: {fn_item['gt_detail'][:80]}")
                print(f"          Pred: {fn_item['pred_detail']}")

        # ── 逐条对比 ──
        print(f"\n{'─' * 70}")
        print(">>> 逐条对比")
        print(f"{'─' * 70}")
        print(f"{'ID':<6} {'GT':<6} {'Pred':<6} {'GT类型':<12} {'检测类型':<12} {'匹配':<4}")
        print("-" * 60)
        for pred in predictions:
            gt = self.ground_truth.get(pred.reply_id)
            if gt is None:
                continue
            gt_h = "有" if gt["is_hallucination"] else "无"
            pred_h = "有" if pred.is_hallucination else "无"
            match = "✓" if gt["is_hallucination"] == pred.is_hallucination else "✗"
            gt_type = gt.get("hallucination_type") or "-"
            pred_type = pred.hallucination_type.value if pred.hallucination_type else "-"
            print(f"{pred.reply_id:<6} {gt_h:<6} {pred_h:<6} {gt_type:<12} {pred_type:<12} {match:<4}")

        print("\n" + "=" * 70)
        return metrics
