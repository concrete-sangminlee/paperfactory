"""Provenance of manuscript checks, independent of their blocking severity."""

PROJECT_DOC = "https://github.com/concrete-sangminlee/paperfactory/blob/e0bd034/CLAUDE.md"
PUBLISHER = "https://www.elsevier.com/"
PROJECT_RULES = {
    "placeholders",
    "body_word_count",
    "required_sections",
    "reference_count",
    "duplicate_references",
    "recent_references",
    "reference_dois",
    "figure_count",
    "figure_files",
    "figure_captions",
    "figure_caption_count",
    "table_count",
    "title",
    "authors",
    "prior_comparisons",
    "limitations",
    "citations",
    "number_consistency",
    "references_verified",
    "strict_review",
    "complete_step",
}
PUBLISHER_POLICIES = {
    "ai_declaration": "about/policies-and-standards/generative-ai-policies-for-journals",
    "competing_interests": "declaration-of-competing-interests",
    "credit_statement": "researcher/author/policies-and-guidelines/credit-author-statement",
}
STYLE_CHECKS = {"reference_style", "reference_format", "citation_format"}


def rule_source(guideline: dict, name: str, required: bool) -> dict | None:
    if name in PROJECT_RULES:
        line = {
            "references_verified": 192,
            "figure_files": 208,
            "strict_review": 208,
            "complete_step": 187,
        }.get(name, 215)
        return {"kind": "PaperFactory rule", "url": f"{PROJECT_DOC}#L{line}"}
    audit = guideline.get("rule_sources")
    if not isinstance(audit, dict) or not audit.get("guide_url") or not audit.get("checked_on"):
        return None
    url = audit["guide_url"]
    kind = "Journal requirement" if required else "Journal guidance"
    basis = "Recorded in the bundled guideline"
    if name in PUBLISHER_POLICIES and guideline.get("publisher", "").startswith("Elsevier"):
        url = PUBLISHER + PUBLISHER_POLICIES[name]
        kind = "Publisher requirement" if required else "Publisher guidance"
        basis = "Publisher policy recorded in the guideline audit"
    elif name in STYLE_CHECKS and audit.get("style_url"):
        url = audit["style_url"]
        kind = "Journal style guidance"
        basis = "CSL mapping; the publisher accepts consistent styling at initial submission"
    elif name in audit.get("excerpt_checks", []):
        basis = "Official guide excerpt recorded in the guideline audit"
    result = {
        "kind": kind,
        "url": url,
        "checked_on": audit["checked_on"],
        "basis": basis,
        "audit_url": audit.get("audit_url", url),
    }
    if question := audit.get("open_questions", {}).get(name):
        result["open_question"] = question
        result["kind"] = "Unconfirmed journal rule"
    return result


def source_note(source: dict | None, *, markdown: bool = False) -> str:
    if not source:
        return ""
    label, url = source["kind"], source["url"]
    parts = [f"[{label}]({url})" if markdown else f"{label} ({url})"]
    if source.get("checked_on"):
        parts.extend(("Audit " + source["checked_on"], source["basis"]))
    if source.get("audit_url") and source["audit_url"] != url:
        audit = source["audit_url"]
        parts.append(f"[audit record]({audit})" if markdown else audit)
    if source.get("open_question"):
        parts.append("Open question: " + source["open_question"])
    return " · ".join(parts)
