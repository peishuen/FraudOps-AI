'''
eval/run_eval.py
This file runs our evaluation suite comparing All-Strong Qwen vs Routed Qwen.
It measures triage accuracy, policy citation accuracy, latency, and cost savings.
'''

import argparse
import json
from pathlib import Path

from agents.graph import FraudTriageGraph


class BenchmarkEvaluator:
    '''Benchmarks All-Strong vs Routed Qwen configurations on labeled test cases.'''

    def __init__(
        self,
        test_cases_path="eval/test_cases.json",
        results_path="eval/benchmark_results.json",
    ):
        '''Load labeled test cases and set the output path for benchmark results.'''
        self.test_cases_path = Path(test_cases_path)
        self.results_path = Path(results_path)
        self.test_cases = json.loads(self.test_cases_path.read_text(encoding="utf-8"))

    def _score_case(self, case, output):
        '''Check whether triage action and policy citations match expectations.'''
        report = output.get("report")
        metrics = output.get("metrics", {})

        # If guardrail failed and no report was produced, both checks fail
        if not report or not metrics.get("guardrail_passed"):
            return False, False

        # Check 1: Triage action matches expected actions
        predicted_action = report.get("recommended_action")
        triage_ok = predicted_action in case["expected_actions"]

        # Check 2: Policy citation accuracy (valid policies + overlaps expected)
        cited = set(report.get("cited_policies", []))
        expected = set(case.get("expected_policies", []))

        if expected:
            citation_ok = len(cited.intersection(expected)) > 0
        else:
            citation_ok = len(cited) > 0

        return triage_ok, citation_ok

    def evaluate_mode(self, routing_mode, limit=None):
        '''Run all test cases under one routing mode and return summary metrics.'''
        cases = self.test_cases[:limit] if limit else self.test_cases
        graph = FraudTriageGraph(routing_mode=routing_mode)

        triage_hits = 0
        citation_hits = 0
        total_latency = 0.0
        total_cost = 0.0
        total_retries = 0
        case_logs = []

        print(f"\n=== Evaluating mode: {routing_mode} ({len(cases)} cases) ===")

        for idx, case in enumerate(cases, start=1):
            tid = case["transaction_id"]
            output = graph.investigate(tid)
            triage_ok, citation_ok = self._score_case(case, output)

            metrics = output["metrics"]
            report = output["report"] or {}

            triage_hits += int(triage_ok)
            citation_hits += int(citation_ok)
            total_latency += metrics["latency_seconds"]
            total_cost += metrics["estimated_api_cost_usd"]
            total_retries += metrics["guardrail_retries"]

            print(
                f"[{idx}/{len(cases)}] {case['case_type']} | "
                f"pred={report.get('recommended_action')} | "
                f"triage_ok={triage_ok} | cite_ok={citation_ok} | "
                f"time={metrics['latency_seconds']}s | cost=${metrics['estimated_api_cost_usd']:.5f}"
            )

            case_logs.append(
                {
                    "transaction_id": tid,
                    "case_type": case["case_type"],
                    "expected_actions": case["expected_actions"],
                    "predicted_action": report.get("recommended_action"),
                    "expected_policies": case["expected_policies"],
                    "cited_policies": report.get("cited_policies", []),
                    "triage_ok": triage_ok,
                    "citation_ok": citation_ok,
                    "metrics": metrics,
                }
            )

        n = max(len(cases), 1)
        summary = {
            "routing_mode": routing_mode,
            "num_cases": len(cases),
            "triage_accuracy_pct": round((triage_hits / n) * 100, 1),
            "citation_accuracy_pct": round((citation_hits / n) * 100, 1),
            "avg_latency_sec": round(total_latency / n, 2),
            "avg_cost_usd": round(total_cost / n, 6),
            "total_cost_usd": round(total_cost, 6),
            "total_guardrail_retries": total_retries,
        }

        return {"summary": summary, "cases": case_logs}

    def run_comparison(self, limit=None):
        '''Compare All-Strong vs Routed Qwen, save JSON results, and print table.'''
        all_strong = self.evaluate_mode("all_strong", limit=limit)
        routed = self.evaluate_mode("routed", limit=limit)

        strong_cost = all_strong["summary"]["avg_cost_usd"]
        routed_cost = routed["summary"]["avg_cost_usd"]
        cost_savings_pct = (
            round(((strong_cost - routed_cost) / strong_cost) * 100, 1)
            if strong_cost > 0
            else 0.0
        )

        # Save full results to disk
        payload = {
            "all_strong": all_strong,
            "routed": routed,
            "cost_savings_pct": cost_savings_pct,
        }
        self.results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        # Print Markdown table ready for README.md
        s = all_strong["summary"]
        r = routed["summary"]

        print("\n=== BENCHMARK TABLE (READY FOR README.MD) ===")
        print("| Model Configuration | Triage Accuracy | Policy Citation Accuracy | Avg Latency | Avg Cost / Case |")
        print("| :--- | :---: | :---: | :---: | :---: |")
        print(
            f"| **All-Strong Qwen** *(Baseline)* | {s['triage_accuracy_pct']}% | "
            f"{s['citation_accuracy_pct']}% | {s['avg_latency_sec']} s | ${s['avg_cost_usd']:.5f} |"
        )
        print(
            f"| **Routed Qwen** *(Fast + Strong)* | {r['triage_accuracy_pct']}% | "
            f"{r['citation_accuracy_pct']}% | {r['avg_latency_sec']} s | ${r['avg_cost_usd']:.5f} |"
        )
        print(f"\nEstimated Cost Savings with Routing: {cost_savings_pct}%")
        print(f"Full results saved to {self.results_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Day 5 Qwen routing benchmark")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of test cases to run (for example --limit 6 for quick test)",
    )
    args = parser.parse_args()

    evaluator = BenchmarkEvaluator()
    evaluator.run_comparison(limit=args.limit)
