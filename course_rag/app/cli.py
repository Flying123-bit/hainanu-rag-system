from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional, Sequence

from course_rag.app.demo_data import ensure_demo_docs
from course_rag.app.evaluation import RagEvaluator
from course_rag.app.formatting import print_answer, print_audit_answer, print_brief_answer, serialize_answer
from course_rag.app.http_api import RagHttpServer
from course_rag.app.memory import ConversationMemory
from course_rag.app.system import CourseRAGSystem
from course_rag.app.watcher import DynamicUpdateWatcher
from course_rag.core.models import EvaluationCase


def cmd_demo(args: argparse.Namespace) -> None:
    demo_dir = Path(args.demo_dir)
    kb_path = Path(args.kb)
    ensure_demo_docs(demo_dir)
    rag = CourseRAGSystem(kb_path, llm_mode=args.llm)
    try:
        print("[demo] indexing Hainan University demo documents...")
        print(json.dumps(rag.index([demo_dir], delete_missing=True), ensure_ascii=False, indent=2))
        questions = [
            "介绍一下海南大学",
            "海南大学在哪个城市，有哪些校区？",
            "海南大学学科实力怎么样？",
            "你推荐海南大学吗？",
        ]
        for q in questions:
            ans = rag.ask(q, top_k=5)
            print("\n" + "=" * 80)
            print("Question:", q)
            print_answer(ans)
        cases = [
            EvaluationCase("海南大学是什么层次的学校？", ["双一流", "部省合建"]),
            EvaluationCase("海南大学有哪些校区？", ["海甸", "儋州", "观澜湖"]),
            EvaluationCase("海南大学的校训是什么？", ["海纳百川", "大道致远"]),
        ]
        ev = RagEvaluator(rag).evaluate(cases)
        print("\n=== Evaluation ===")
        print(json.dumps(ev, ensure_ascii=False, indent=2))
    finally:
        rag.close()


def cmd_index(args: argparse.Namespace) -> None:
    rag = CourseRAGSystem(Path(args.kb), llm_mode=args.llm)
    try:
        result = rag.index([Path(p) for p in args.paths], delete_missing=args.delete_missing)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        rag.close()


def cmd_ask(args: argparse.Namespace) -> None:
    rag = CourseRAGSystem(Path(args.kb), llm_mode=args.llm)
    try:
        filters = {}
        if args.title:
            filters["title"] = args.title
        if args.section:
            filters["section"] = args.section
        if args.extension:
            filters["extension"] = args.extension
        ans = rag.ask(args.question, top_k=args.top_k, filters=filters or None)
        if args.json:
            print(json.dumps(serialize_answer(ans), ensure_ascii=False, indent=2))
        elif args.brief:
            print_brief_answer(ans)
        else:
            print_answer(ans)
    finally:
        rag.close()


def cmd_audit(args: argparse.Namespace) -> None:
    rag = CourseRAGSystem(Path(args.kb), llm_mode=args.llm)
    try:
        ans = rag.ask(args.question, top_k=args.top_k)
        if args.json:
            print(json.dumps(serialize_answer(ans), ensure_ascii=False, indent=2))
        else:
            print_audit_answer(ans)
    finally:
        rag.close()


def cmd_chat(args: argparse.Namespace) -> None:
    rag = CourseRAGSystem(Path(args.kb), llm_mode=args.llm)
    memory = ConversationMemory()
    try:
        if args.demo_docs:
            result = rag.index([Path(args.demo_docs)], delete_missing=False)
            print(
                f"[ready] optional documents indexed. documents={result['stats']['documents']}, "
                f"chunks={result['stats']['chunks']}"
            )
        else:
            stats = rag.kb.stats()
            if stats["documents"] == 0:
                print("[ready] 海南大学知识库为空，请先运行 index 导入资料。")
            else:
                print(f"[ready] 海南大学知识助手已启动：{stats['documents']} 篇资料，{stats['chunks']} 个知识片段。")

        print("可以问：海南大学怎么样、有哪些学院、招生计划在哪查、学费多少、科研实力如何。")
        print("支持智能追问和上下文记忆：例如先问“海南大学分数线”，再补“湖北省 物理类 网络空间安全”。")
        print("系统会记住身份、省份、科类/选科、专业和校区。输入 /memory 查看记忆，/clear 清空，q 退出。")
        while True:
            try:
                question = input("\n你问> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not question:
                continue
            if question.lower() in {"q", "quit", "exit", "退出"}:
                break
            if question.lower() in {"/clear", "clear", "清空"}:
                memory.clear()
                print("已清空上下文记忆。")
                continue
            if question.lower() in {"/memory", "memory", "上下文"}:
                print("当前记忆：" + memory.describe())
                continue
            memory.observe(question)
            resolved_question = memory.resolve(question)
            if resolved_question != question:
                print(f"已结合上文理解为：{resolved_question}")
            ans = rag.ask(resolved_question, top_k=args.top_k, profile=memory.profile())
            memory.remember(question, resolved_question, ans)
            print_brief_answer(ans)
    finally:
        rag.close()


def cmd_eval(args: argparse.Namespace) -> None:
    rag = CourseRAGSystem(Path(args.kb), llm_mode=args.llm)
    try:
        cases: List[EvaluationCase] = []
        with Path(args.cases).open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                cases.append(
                    EvaluationCase(
                        question=obj["question"],
                        expected_keywords=obj.get("expected_keywords", []),
                        gold_source_hint=obj.get("gold_source_hint"),
                    )
                )
        print(json.dumps(RagEvaluator(rag).evaluate(cases), ensure_ascii=False, indent=2))
    finally:
        rag.close()


def cmd_watch(args: argparse.Namespace) -> None:
    rag = CourseRAGSystem(Path(args.kb), llm_mode=args.llm)
    watcher = DynamicUpdateWatcher(
        rag,
        [Path(p) for p in args.paths],
        interval_sec=args.interval,
        delete_missing=args.delete_missing,
    )
    try:
        watcher.start()
    except KeyboardInterrupt:
        watcher.stop()
    finally:
        rag.close()


def cmd_serve(args: argparse.Namespace) -> None:
    rag = CourseRAGSystem(Path(args.kb), llm_mode=args.llm)
    try:
        RagHttpServer(rag, host=args.host, port=args.port).serve_forever()
    finally:
        rag.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hainan University knowledge assistant.")
    parser.add_argument("--kb", default="course_rag.sqlite", help="SQLite knowledge base path")
    parser.add_argument(
        "--llm",
        choices=["offline", "openai", "deepseek"],
        default="deepseek",
        help="Generation backend. deepseek is default; use offline to disable external APIs.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Create Hainan University demo docs, index them, ask sample questions, evaluate.")
    p_demo.add_argument("--demo-dir", default="course_rag_demo_docs")
    p_demo.set_defaults(func=cmd_demo)

    p_index = sub.add_parser("index", help="Index files/directories into the knowledge base.")
    p_index.add_argument("paths", nargs="+")
    p_index.add_argument("--delete-missing", action="store_true")
    p_index.set_defaults(func=cmd_index)

    p_ask = sub.add_parser("ask", help="Ask a question about Hainan University.")
    p_ask.add_argument("question")
    p_ask.add_argument("--top-k", type=int, default=6)
    p_ask.add_argument("--title")
    p_ask.add_argument("--section")
    p_ask.add_argument("--extension")
    p_ask.add_argument("--json", action="store_true")
    p_ask.add_argument("--brief", action="store_true", help="Only print the answer and short source list.")
    p_ask.set_defaults(func=cmd_ask)

    p_chat = sub.add_parser("chat", help="Ask one question at a time in an interactive loop.")
    p_chat.add_argument("--top-k", type=int, default=5)
    p_chat.add_argument(
        "--demo-docs",
        default=None,
        help="Optionally index an additional Hainan University document directory before chatting.",
    )
    p_chat.set_defaults(func=cmd_chat)

    p_audit = sub.add_parser("audit", help="Ask a question and print query plan, evidence audit, and retrieval trace.")
    p_audit.add_argument("question")
    p_audit.add_argument("--top-k", type=int, default=8)
    p_audit.add_argument("--json", action="store_true")
    p_audit.set_defaults(func=cmd_audit)

    p_eval = sub.add_parser("eval", help="Evaluate with JSONL cases.")
    p_eval.add_argument("cases", help='JSONL lines: {"question": "...", "expected_keywords": ["..."]}')
    p_eval.set_defaults(func=cmd_eval)

    p_watch = sub.add_parser("watch", help="Watch paths and dynamically update the KB.")
    p_watch.add_argument("paths", nargs="+")
    p_watch.add_argument("--interval", type=float, default=5.0)
    p_watch.add_argument("--delete-missing", action="store_true")
    p_watch.set_defaults(func=cmd_watch)

    p_serve = sub.add_parser("serve", help="Run a visual Web dashboard and HTTP API.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.set_defaults(func=cmd_serve)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0
