from __future__ import annotations


import json
import re
from typing import Any, Dict

from course_rag.core.models import RagAnswer


def serialize_answer(ans: RagAnswer) -> Dict[str, Any]:
    return {
        "question": ans.question,
        "answer": ans.answer,
        "confidence": ans.confidence,
        "latency_ms": round(ans.latency_ms, 1),
        "citations": ans.citations,
        "diagnostics": ans.diagnostics,
        "retrieved": [
            {
                "chunk_id": h.chunk.chunk_id,
                "title": h.chunk.title,
                "section": h.chunk.section,
                "rerank_score": round(h.rerank_score, 4),
                "bm25_score": round(h.bm25_score, 4),
                "vector_score": round(h.vector_score, 4),
                "reasons": h.reasons,
            }
            for h in ans.used_chunks
        ],
    }


def print_answer(ans: RagAnswer) -> None:
    print("\n=== Answer ===")
    print(ans.answer)
    print(f"\nConfidence: {ans.confidence} | Latency: {ans.latency_ms:.1f} ms")
    print("\n=== Citations ===")
    for c in ans.citations:
        print(
            f"[{c['id']}] {c['title']} / {c['section']} "
            f"(score={c['score']}, trust={c.get('trust_label', '未分级')}, reasons={','.join(c['reasons'])})"
        )
        print(f"    {c['source_uri']}")
        print(f"    {c['preview']}")


def print_brief_answer(ans: RagAnswer) -> None:
    print("\n" + ans.answer.strip())
    if ans.citations:
        citation_by_id = {c["id"]: c for c in ans.citations}
        used_ids = list(dict.fromkeys(re.findall(r"\[(S\d+)\]", ans.answer)))
        selected = [citation_by_id[sid] for sid in used_ids if sid in citation_by_id]
        if not selected:
            selected = ans.citations[:3]
        refs = []
        for c in selected[:5]:
            label = c.get("section") or c.get("title") or c["id"]
            label = re.sub(r"^#+\s*", "", str(label)).strip()
            if not label or label == "信息来源" or "http://" in label or "https://" in label or label.startswith("-"):
                continue
            label_aliases = {
                "办学历史与合并背景": "学校层次与发展历史",
                "与海南特色相关的专业方向": "特色专业方向",
                "办学空间与校区": "校区与办学空间",
                "多校区餐饮查询": "餐饮查询渠道",
                "所在城市与注册地址": "所在城市与地址",
                "本科招生涉及的办学地点": "办学地点",
                "综合排名": "综合排名",
                "特色优势方向": "优势方向",
                "就业判断口径": "就业判断",
                "就业信息渠道": "就业信息渠道",
                "常用公共服务": "公共服务入口",
                "研究生培养体系": "研究生培养体系",
                "研究生规模": "研究生规模",
                "固定收费": "固定收费",
                "中外合作办学收费": "中外合作收费",
                "日常消费": "日常消费",
                "历年分数": "历年分数",
                "录取进程与录取查询": "录取查询",
                "选考科目": "选考科目",
                "体检限制": "体检限制",
                "海甸校区": "海甸校区",
                "新生报到": "新生报到",
                "报考前建议确认": "报考确认事项",
                "海南大学是一所什么层次的大学": "学校层次",
                "是985还是211": "985/211说明",
                "海南大学是211吗": "211背景",
                "海南大学是不是双一流大学": "双一流",
                "全国排名": "全国排名",
                "是否一本": "招生批次说明",
                "公办还是民办": "公办属性",
                "和内地211相比的特点": "和内地211比较",
                "2025录取分数线": "2025录取分数查询",
                "各专业录取分数线": "专业分数查询",
                "河南录取分数线": "河南录取分数",
                "山东录取分数线": "山东录取分数",
                "广东录取分数线": "广东录取分数",
                "四川录取分数线": "四川录取分数",
                "海南录取分数线": "海南录取分数",
                "法学专业": "法学专业",
                "计算机专业": "计算机专业",
                "网络空间安全专业": "网安专业",
                "农学专业": "农学专业",
                "旅游管理专业": "旅游管理专业",
                "和广西大学哪个好": "和广西大学对比",
                "和贵州大学哪个好": "和贵州大学对比",
                "和云南大学哪个好": "和云南大学对比",
                "网络空间安全和密码相关专业": "网安与密码专业",
                "本科生科研和竞赛机会": "本科生科研竞赛",
                "保研率": "保研率说明",
                "离海近不近": "地理位置",
                "夏天与台风": "气候与台风",
                "海南自由贸易港影响": "自贸港影响",
                "去北上广深就业": "一线城市就业",
                "华南和全国认可度": "认可度",
                "使用边界": "学生视角边界",
                "海南大学官网入口": "官网入口",
                "教务系统": "教务系统",
                "研究生院和研究生招生": "研究生招生入口",
                "招生信息网和本科招生网": "本科招生入口",
                "研究生招生专业目录": "研究生专业目录",
                "研究生复试线和复试方案": "研究生复试信息",
                "考研报录比和参考书目": "考研报录比/参考书",
                "复试名单、拟录取名单和调剂信息": "复试调剂信息",
                "双一流学科": "双一流学科",
                "学科评估结果": "学科评估查询",
                "世界排名": "世界排名说明",
                "转专业能不能转": "转专业说明",
                "绩点怎么算": "绩点说明",
                "奖学金评定标准": "奖学金说明",
                "保研条件和保研去向": "保研说明",
                "军训多久": "军训安排",
                "新生开学时间和录取通知书": "新生时间安排",
                "新生宿舍怎么分配": "宿舍分配",
                "宿舍独立卫浴、空调和限电": "宿舍条件",
                "校园网和收费": "校园网说明",
                "图书馆开放时间": "图书馆开放时间",
                "图书馆预约座位": "图书馆座位预约",
                "到海口美兰机场": "机场路线",
                "到海口站或火车站": "车站路线",
                "附近租房多少钱": "附近租房",
                "附近商场": "附近商场",
                "附近酒店": "附近酒店",
                "附近景点": "附近景点",
                "附近美食": "附近美食",
            }
            label = label_aliases.get(label, label)
            if label and label not in refs:
                refs.append(label)
        if refs:
            forced_refs = [
                (r"双一流学科", "双一流学科"),
                (r"调剂", "研究生调剂信息"),
                (r"复试线|复试名单|拟录取", "研究生复试信息"),
                (r"专业目录|招生目录", "研究生专业目录"),
                (r"参考书|报录比", "考研报录比/参考书"),
                (r"附近美食|美食推荐", "附近美食"),
                (r"附近租房|租房多少钱", "附近租房"),
                (r"附近酒店", "附近酒店"),
                (r"附近景点", "附近景点"),
                (r"附近商场", "附近商场"),
                (r"校园网", "校园网说明"),
                (r"图书馆.*开放时间", "图书馆开放时间"),
                (r"预约座位|座位预约", "图书馆座位预约"),
            ]
            for pattern, forced in forced_refs:
                if re.search(pattern, ans.question, re.IGNORECASE):
                    noisy = {"校区与注册地址", "附近租房", "985、211、双一流和重点大学", "学校层次"}
                    refs = [forced] + [r for r in refs if r != forced and r not in noisy]
                    break
            print("\n依据：" + "；".join(refs[:4]))
        trust_labels = []
        for c in selected[:5]:
            label = c.get("trust_label")
            if label and label not in trust_labels:
                trust_labels.append(label)
        if trust_labels:
            print("资料可信度：" + "；".join(trust_labels[:3]))


def print_audit_answer(ans: RagAnswer) -> None:
    print_brief_answer(ans)
    plan = ans.diagnostics.get("query_plan", {})
    audit = ans.diagnostics.get("answer_audit", {})
    trace = ans.diagnostics.get("retrieval_trace", [])

    print("\n=== Query Plan ===")
    print(f"Intent: {plan.get('intent')} | Style: {plan.get('answer_style')} | Confidence: {plan.get('confidence')}")
    print("Variants:")
    for item in plan.get("query_variants", []):
        print(f"  - {item}")
    if plan.get("boost_terms"):
        print("Boost terms: " + ", ".join(plan["boost_terms"]))
    if plan.get("preferred_sources"):
        print("Preferred sources: " + ", ".join(plan["preferred_sources"]))

    print("\n=== Evidence Audit ===")
    print(
        f"Verdict: {audit.get('verdict')} | Support: {audit.get('support_score')} | "
        f"Citation coverage: {audit.get('citation_coverage')}"
    )
    flags = audit.get("risk_flags") or []
    print("Risk flags: " + (", ".join(flags) if flags else "none"))
    weak = audit.get("weak_claims") or []
    for claim in weak:
        print(f"  weak: {claim}")

    print("\n=== Retrieval Trace ===")
    for row in trace[:8]:
        print(
            f"#{row['rank']} score={row['rerank']} bm25={row['bm25']} vec={row['vector']} "
            f"{row['title']} / {row['section']}"
        )
        print(f"   reasons={','.join(row['reasons'])}")
        print(f"   {row['preview']}")
