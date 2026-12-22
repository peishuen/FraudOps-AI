'''
app.py
Clean, top-down Streamlit dashboard for the FraudOps AI Copilot.
Guides an analyst from top to bottom: select alert, inspect ML risk, investigate, and sign off.
'''

from datetime import datetime
import json
from pathlib import Path
import time
import duckdb
import pandas as pd
import streamlit as st

from agents.graph import FraudTriageGraph
from agents.schemas import RunMetrics
from agents.tools import FraudSQLTools
from ml.scorer import FraudScorer


@st.cache_resource
def load_scorer():
    '''Load LightGBM model and SHAP explainer once.'''
    return FraudScorer()


@st.cache_resource
def load_sql_tools():
    '''Initialize read-only DuckDB SQL helper once.'''
    return FraudSQLTools()


@st.cache_resource
def load_graph(routing_mode):
    '''Compile and cache the LangGraph workflow per routing mode.'''
    return FraudTriageGraph(routing_mode=routing_mode)


class FraudDashboardApp:
    '''Clean OOP controller for the top-down FraudOps AI dashboard.'''

    def __init__(self):
        '''Configure Streamlit page, clean spacing, and session state.'''
        st.set_page_config(
            page_title="FraudOps AI Copilot",
            page_icon="🛡️",
            layout="wide",
            initial_sidebar_state="collapsed",
        )

        # Clean spacing, bold KPI values, bold tab headers, and safe table wrapping
        st.markdown(
            """
            <style>
            .block-container { padding-top: 2rem !important }
            .block-container { padding-left: 2.5rem !important }
            .block-container { padding-right: 2.5rem !important }
            [data-testid="stMetricValue"] { font-weight: 700 !important }
            [data-testid="stMetricValue"] { font-size: 1.6rem !important }
            [data-testid="stMetricDelta"] svg { display: none !important }
            button[kind="primary"] p { white-space: nowrap !important }
            button[data-baseweb="tab"] p { font-size: 1.05rem !important }
            button[data-baseweb="tab"] p { font-weight: 700 !important }
            [data-testid="stMarkdownContainer"] table { width: 100% !important }
            [data-testid="stMarkdownContainer"] table { table-layout: fixed !important }
            [data-testid="stMarkdownContainer"] td { overflow-wrap: break-word !important }
            [data-testid="stMarkdownContainer"] th { overflow-wrap: break-word !important }
            </style>
            """,
            unsafe_allow_html=True,
        )

        # Store completed investigations in session state and load persistent audit log
        self.audit_path = Path("data/audit_log.json")
        if "results_by_txn" not in st.session_state:
            st.session_state.results_by_txn = {}
        if "audit_log" not in st.session_state:
            st.session_state.audit_log = self._load_audit_log()
        if "active_tab" not in st.session_state:
            st.session_state.active_tab = "📋 Decision & SAR"
        if "flash_msg" not in st.session_state:
            st.session_state.flash_msg = ""

    def _load_audit_log(self):
        '''Load saved analyst audit decisions from disk so they survive reloads.'''
        if self.audit_path.exists():
            return json.loads(self.audit_path.read_text(encoding="utf-8"))
        return []

    def _load_cases(self):
        '''Load curated test cases from Day 5 or fall back to DuckDB.'''
        cases_path = Path("eval/test_cases.json")
        if cases_path.exists():
            return json.loads(cases_path.read_text(encoding="utf-8"))

        con = duckdb.connect("data/transactions.duckdb", read_only=True)
        rows = con.execute(
            "SELECT trans_num, amt, is_fraud FROM transactions ORDER BY unix_time DESC LIMIT 20"
        ).fetchall()
        con.close()

        return [
            {
                "transaction_id": str(r[0]),
                "case_type": "clear_fraud" if r[2] == 1 else "clear_normal",
                "ml_fraud_probability": 0.9 if r[2] == 1 else 0.1,
                "amount": float(r[1]),
            }
            for r in rows
        ]

    def _load_benchmark(self):
        '''Load Day 5 benchmark summary JSON if available.'''
        bench_path = Path("eval/benchmark_results.json")
        if bench_path.exists():
            return json.loads(bench_path.read_text(encoding="utf-8"))
        return None

    def _format_case_label(self, case):
        '''Create a compact single-line dropdown label that fits neatly.'''
        icon_map = {
            "clear_fraud": "🔴",
            "borderline_fp": "🟡",
            "clear_normal": "🟢",
        }
        dot = icon_map.get(case.get("case_type", ""), "⚪")
        amt = case.get("amount", 0.0)
        prob_pct = round(case.get("ml_fraud_probability", 0.0) * 100)
        return f"{dot} ${amt:,.2f} ({prob_pct}%)"

    def render_control_bar(self, cases):
        '''Render all 4 controls on one single line with 4 equal columns.'''
        filter_map = {
            "⚪ All": None,
            "🔴 Fraud": "clear_fraud",
            "🟡 Borderline": "borderline_fp",
            "🟢 Normal": "clear_normal",
        }

        with st.container(border=True):
            c1, c2, c3, c4 = st.columns(
                [1.5, 2.2, 1.0, 1.3],
                vertical_alignment="bottom",
                gap="medium",
            )

            # 1. Category filter dropdown
            chosen_filter = c1.selectbox(
                "Alert Category",
                options=list(filter_map.keys()),
                index=0,
            )
            target_type = filter_map[chosen_filter]
            filtered = [
                c for c in cases if target_type is None or c.get("case_type") == target_type
            ]

            # 2. Transaction picker dropdown
            labels = [self._format_case_label(c) for c in filtered]
            idx = c2.selectbox(
                f"Transaction ({len(filtered)})",
                options=list(range(len(filtered))),
                format_func=lambda i: labels[i],
            )
            selected_txn = filtered[idx]["transaction_id"]

            # 3. Smart Qwen routing toggle
            use_routed = c3.toggle(
                "Smart Routing",
                value=True,
            )
            routing_mode = "routed" if use_routed else "all_strong"

            # 4. Primary Investigate button
            run_clicked = c4.button(
                "🔍 Investigate",
                type="primary",
                use_container_width=True,
            )

        return selected_txn, routing_mode, run_clicked

    def render_transaction_overview(self, trans_id):
        '''Show a spacious KPI summary card and side-by-side risk charts.'''
        scorer = load_scorer()
        sql_tools = load_sql_tools()

        ml_result = scorer.score_transaction(trans_id, top_k=3)
        spending = sql_tools.get_user_spending_stats(trans_id)

        # Split timestamp into readable clock time and date so it never truncates
        ts = pd.to_datetime(ml_result["trans_time"])
        time_display = ts.strftime("%I:%M %p")
        date_display = ts.strftime("%Y-%m-%d")

        # Spacious bordered KPI card row with 4 equal columns
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns(4, gap="medium")
            c1.metric("Amount", f"${ml_result['amount']:,.2f}")
            c2.metric("ML Fraud Risk", f"{ml_result['fraud_probability'] * 100:.1f}%")
            c3.metric("Category", ml_result["category"].replace("_", " ").title())
            c4.metric("Time", time_display, date_display, delta_color="off")

        st.write("")

        # Two spacious bordered chart cards side by side
        col1, col2 = st.columns(2, gap="large")

        with col1:
            with st.container(border=True):
                st.markdown("**Why ML Flagged It (Top 3 SHAP Drivers)**")
                st.write("")
                shap_df = pd.DataFrame(ml_result["top_risk_factors"])
                st.bar_chart(
                    shap_df.set_index("feature")["shap_impact"],
                    horizontal=True,
                    height=210,
                )

        with col2:
            with st.container(border=True):
                ratio = spending.get("amount_to_avg_ratio")
                title_suffix = f" ({ratio}x normal)" if ratio is not None else ""
                st.markdown(f"**Spending vs. Cardholder History{title_suffix}**")
                st.write("")
                spend_df = pd.DataFrame(
                    {
                        "Metric": ["User Avg", "User Max", "This Txn"],
                        "USD": [
                            spending["user_avg_amount"],
                            spending["user_max_amount"],
                            spending["current_amount"],
                        ],
                    }
                )
                st.bar_chart(spend_df.set_index("Metric")["USD"], height=210)

    def run_live_investigation(self, trans_id, routing_mode):
        '''Stream the 5 LangGraph steps live inside a clean status box.'''
        graph = load_graph(routing_mode)
        start_time = time.perf_counter()

        state = {
            "transaction_id": str(trans_id),
            "retry_count": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_cost_usd": 0.0,
        }

        with st.status("AI Agents investigating transaction...", expanded=True) as status:
            for update in graph.app.stream(state, stream_mode="updates"):
                for node_name, node_output in update.items():
                    state.update(node_output)

                    if node_name == "ml_scorer":
                        prob = node_output["ml_result"]["fraud_probability"] * 100
                        st.write(f"1. **ML Scorer:** Fraud risk scored at **{prob:.1f}%**")
                    elif node_name == "investigator":
                        st.write("2. **Investigator Agent:** Checked cardholder history, velocity, and merchant risk in DuckDB")
                    elif node_name == "policy_checker":
                        pids = ", ".join([p["policy_id"] for p in node_output["retrieved_policies"]])
                        st.write(f"3. **Policy Agent:** Matched bank rules ({pids})")
                    elif node_name == "decision_maker":
                        st.write("4. **Decision Agent:** Drafted compliance verdict and SAR summary")
                    elif node_name == "guardrail":
                        if node_output.get("guardrail_passed"):
                            st.write("5. **Guardrail:** Verified JSON schema and real policy citations")
                        else:
                            st.warning("5. **Guardrail:** Found an issue, retrying once automatically...")

            latency = round(time.perf_counter() - start_time, 2)
            status.update(label=f"Investigation finished in {latency}s", state="complete", expanded=False)

        in_tok = state.get("input_tokens", 0)
        out_tok = state.get("output_tokens", 0)
        metrics = RunMetrics(
            routing_mode=routing_mode,
            latency_seconds=latency,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            estimated_api_cost_usd=round(state.get("estimated_cost_usd", 0.0), 6),
            guardrail_passed=bool(state.get("guardrail_passed", False)),
            guardrail_retries=int(state.get("retry_count", 0)),
        )

        return {
            "report": state.get("final_report"),
            "metrics": metrics.model_dump(),
            "trace": {
                "investigator_summary": state.get("investigator_summary", ""),
                "policy_summary": state.get("policy_summary", ""),
                "sql_evidence": state.get("sql_evidence", {}),
            },
        }

    def _clean_markdown(self, text):
        '''Escape dollar signs so Streamlit does not render prices as LaTeX math.'''
        if not text:
            return ""
        # Escape literal $ signs so two prices in one sentence do not trigger math mode
        safe = str(text).replace("\\$", "$").replace("$", "\\$")
        # Scale down oversized LLM headings (# or ##) so card titles stay consistent
        lines = []
        for line in safe.splitlines():
            stripped = line.lstrip()
            if stripped.startswith("### "):
                lines.append("##### " + stripped[4:])
            elif stripped.startswith("## "):
                lines.append("##### " + stripped[3:])
            elif stripped.startswith("# "):
                lines.append("##### " + stripped[2:])
            else:
                lines.append(line)
        return "\n".join(lines)

    def render_verdict(self, trans_id, result, benchmark):
        '''Show the clear decision banner, 1-click sign-off, and 3 clean tabs.'''
        report = result.get("report")
        metrics = result.get("metrics", {})
        trace = result.get("trace", {})

        if not report:
            st.error("Validation failed after retry. Please escalate manually.")
            return

        st.write("")
        st.divider()
        st.write("")

        # Clear color-coded decision banner
        action = report["recommended_action"]
        confidence = report["confidence"]
        cited = ", ".join(report["cited_policies"])
        verdict_line = (
            f"### Recommended Action: `{action}`  \n"
            f"**Confidence:** {confidence} | **Cited Policies:** `{cited}` | "
            f"**Time:** {metrics['latency_seconds']}s | **Est. Cost:** ${metrics['estimated_api_cost_usd']:.5f}"
        )

        if action == "BLOCK_AND_ESCALATE":
            st.error(verdict_line)
        elif action == "ESCALATE":
            st.warning(verdict_line)
        else:
            st.success(verdict_line)

        st.write("")

        # Simple 1-click Human-in-the-Loop sign-off buttons (auto-navigates to Audit Log)
        b1, b2, b3 = st.columns([2, 2, 2], gap="medium")
        if b1.button("✅ Confirm AI Decision", key=f"ok_{trans_id}", use_container_width=True):
            self._log_decision(trans_id, action, action, cited, metrics["estimated_api_cost_usd"])
            st.session_state.active_tab = "📊 Benchmark & Log"
            st.session_state.flash_msg = f"Confirmed {action} and logged to Analyst Audit Log."
            st.rerun()

        override_choice = "APPROVE" if action != "APPROVE" else "ESCALATE"
        if b2.button(f"↩️ Override to {override_choice}", key=f"ov_{trans_id}", use_container_width=True):
            self._log_decision(trans_id, action, override_choice, cited, metrics["estimated_api_cost_usd"])
            st.session_state.active_tab = "📊 Benchmark & Log"
            st.session_state.flash_msg = f"Overridden to {override_choice} and logged to Analyst Audit Log."
            st.rerun()

        b3.download_button(
            label="⬇️ Download JSON Report",
            data=json.dumps(report, indent=2),
            file_name=f"case_{trans_id[:10]}.json",
            mime="application/json",
            use_container_width=True,
        )

        st.write("")

        # State-controlled navigation bar so buttons can switch tabs automatically
        selected_tab = st.radio(
            "Section",
            options=["📋 Decision & SAR", "🔎 Agent Reasoning", "📊 Benchmark & Log"],
            horizontal=True,
            label_visibility="collapsed",
            key="active_tab",
        )

        if selected_tab == "📋 Decision & SAR":
            st.write("")
            with st.container(border=True):
                st.markdown("#### **Key Findings**")
                for bullet in report["key_evidence"][:5]:
                    st.markdown(f"- {self._clean_markdown(bullet)}")

            st.write("")
            with st.container(border=True):
                st.markdown("#### **SAR Compliance Draft**")
                st.markdown(self._clean_markdown(report["sar_summary"]))

        elif selected_tab == "🔎 Agent Reasoning":
            st.write("")
            with st.container(border=True):
                st.markdown("#### **Investigator Agent (DuckDB SQL)**")
                st.markdown(self._clean_markdown(trace.get("investigator_summary", "")))

            st.write("")
            with st.container(border=True):
                st.markdown("#### **Policy Agent (ChromaDB RAG)**")
                st.markdown(self._clean_markdown(trace.get("policy_summary", "")))

            st.write("")
            with st.expander("View Raw SQL Numbers"):
                st.json(trace.get("sql_evidence", {}))

        else:
            st.write("")
            if st.session_state.flash_msg:
                st.success(st.session_state.flash_msg)
                st.session_state.flash_msg = ""
            self._render_benchmark_and_log(benchmark)

    def _log_decision(self, trans_id, ai_action, final_action, cited, cost):
        '''Append an analyst sign-off entry and save it to data/audit_log.json.'''
        entry = {
            "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Transaction": trans_id[:12] + "...",
            "AI Verdict": ai_action,
            "Analyst Final": final_action,
            "Policies": cited,
            "Cost ($)": round(cost, 5),
        }
        st.session_state.audit_log.append(entry)
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        self.audit_path.write_text(
            json.dumps(st.session_state.audit_log, indent=2),
            encoding="utf-8",
        )

    def _render_benchmark_and_log(self, benchmark):
        '''Show Analyst Audit Log first and Day 5 benchmark summary below in matching cards.'''
        with st.container(border=True):
            st.markdown("#### **Session Analyst Audit Log**")
            if st.session_state.audit_log:
                st.dataframe(pd.DataFrame(st.session_state.audit_log), use_container_width=True, hide_index=True)
            else:
                st.caption("No decisions confirmed yet. Click Confirm or Override above to log a case.")

        if benchmark:
            s = benchmark["all_strong"]["summary"]
            r = benchmark["routed"]["summary"]
            savings = benchmark.get("cost_savings_pct", 0.0)

            st.write("")
            with st.container(border=True):
                st.markdown(f"#### **Day 5 Routing Benchmark ({r['num_cases']} Unseen Cases)**")
                bench_df = pd.DataFrame(
                    [
                        {
                            "Mode": "All-Strong (qwen4-max)",
                            "Triage Acc": f"{s['triage_accuracy_pct']}%",
                            "Citations": f"{s['citation_accuracy_pct']}%",
                            "Avg Time": f"{s['avg_latency_sec']} s",
                            "Avg Cost": f"${s['avg_cost_usd']:.5f}",
                        },
                        {
                            "Mode": "Routed (qwen4-35b-a3b + qwen4-max)",
                            "Triage Acc": f"{r['triage_accuracy_pct']}%",
                            "Citations": f"{r['citation_accuracy_pct']}%",
                            "Avg Time": f"{r['avg_latency_sec']} s",
                            "Avg Cost": f"${r['avg_cost_usd']:.5f}",
                        },
                    ]
                )
                st.dataframe(bench_df, use_container_width=True, hide_index=True)
                st.caption(f"Smart routing reduces API cost by **{savings}%** while running faster.")

    def run(self):
        '''Render the complete top-down FraudOps AI dashboard.'''
        head_left, head_right = st.columns([4, 1], vertical_alignment="bottom")
        with head_left:
            st.markdown(
                "<h1 style='margin: 0'>🛡️ FraudOps AI Copilot</h1>",
                unsafe_allow_html=True,
            )
            st.markdown(
                "<p style='margin: 0'>Hybrid LightGBM + SHAP Risk Scoring with Cost-Optimized Qwen Multi-Agent Triage</p>",
                unsafe_allow_html=True,
            )
        with head_right:
            reviewed = len(st.session_state.audit_log)
            st.markdown(f"**Reviewed:** `{reviewed}` cases")

        st.write("")

        cases = self._load_cases()
        benchmark = self._load_benchmark()

        # Top horizontal control bar (replaces sidebar)
        selected_txn, routing_mode, run_clicked = self.render_control_bar(cases)

        st.write("")

        # Instant ML overview and charts
        self.render_transaction_overview(selected_txn)

        # Run live multi-agent flow on button click
        result_key = f"{selected_txn}_{routing_mode}"
        if run_clicked:
            st.write("")
            result = self.run_live_investigation(selected_txn, routing_mode)
            st.session_state.results_by_txn[result_key] = result
            st.session_state.active_tab = "📋 Decision & SAR"

        # Show AI verdict if this transaction was investigated
        if result_key in st.session_state.results_by_txn:
            self.render_verdict(selected_txn, st.session_state.results_by_txn[result_key], benchmark)
        else:
            st.write("")
            st.info("Click **🔍 Investigate** in the top bar above to run the Qwen multi-agent team.")


if __name__ == "__main__":
    app = FraudDashboardApp()
    app.run()
