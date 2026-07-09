# -*- coding: utf-8 -*-
"""客服回复幻觉检测工具 — CLI 入口。

Usage:
    python main.py                    # mock 模式（默认）
    python main.py --mode real        # 使用真实 LLM API
    python main.py --mode real --model gpt-4o-mini
"""

import argparse
import json
import os
import sys
import io

# Fix Windows console encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from hallucination_detector import HallucinationDetector, Evaluator

REPLIES_FILE = os.path.join(os.path.dirname(__file__), "task4_replies.json")
GROUND_TRUTH_FILE = os.path.join(os.path.dirname(__file__), "task4_ground_truth.json")


def load_json(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(
        description="客服回复幻觉检测工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py                         # mock 模式
  python main.py --mode real             # 真实 LLM API (需设置 OPENAI_API_KEY)
  python main.py --mode real --model deepseek-chat --base-url https://api.deepseek.com
        """,
    )
    parser.add_argument(
        "--mode",
        choices=["mock", "real"],
        default="mock",
        help="检测模式: mock (启发式模拟) 或 real (真实 LLM API)",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o-mini",
        help="LLM 模型名称 (仅 real 模式)",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="API Base URL (仅 real 模式)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API Key (仅 real 模式，也可通过 OPENAI_API_KEY 环境变量设置)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="将检测结果输出到 JSON 文件",
    )

    args = parser.parse_args()

    # 加载数据
    print("[1/3] 加载数据...")
    replies = load_json(REPLIES_FILE)
    ground_truth = load_json(GROUND_TRUTH_FILE)
    print(f"     回复数: {len(replies)}")
    print(f"     Ground Truth: {len(ground_truth)} 条人工标注")

    # 初始化检测器
    print(f"\n[2/3] 初始化检测器 (mode={args.mode})...")
    detector = HallucinationDetector(
        mode=args.mode,
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.model,
    )

    # 执行检测
    print("     正在检测...")
    results = detector.detect_all(replies)

    # 输出逐条结果
    print(f"\n{'─' * 70}")
    print("[3/3] 检测结果")
    print(f"{'─' * 70}")
    print(f"{'ID':<6} {'幻觉':<6} {'类型':<16} {'严重程度':<10} {'来源':<25}")
    print("-" * 70)
    for r in results:
        h = "是" if r.is_hallucination else "否"
        t = r.hallucination_type.value if r.hallucination_type else "-"
        s = str(r.severity) if r.severity else "-"
        print(f"{r.reply_id:<6} {h:<6} {t:<16} {s:<10} {r.source:<25}")

    # 评估
    evaluator = Evaluator(ground_truth)
    metrics = evaluator.print_report(results)

    # 输出 JSON（可选）
    if args.output:
        output_data = {
            "results": [r.to_dict() for r in results],
            "metrics": {
                k: v
                for k, v in metrics.items()
                if k not in ("false_positives", "false_negatives", "per_type_metrics")
            },
            "false_positives": metrics["false_positives"],
            "false_negatives": metrics["false_negatives"],
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        print(f"\n>> 结果已输出到: {args.output}")


if __name__ == "__main__":
    main()
