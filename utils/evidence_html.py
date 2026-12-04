"""Self-contained HTML for the results of a manuscript claim check."""

import json
from collections import Counter
from html import escape

from utils.claim_evidence import SOURCE_STATUSES, source_review_note

STATUS_LABELS = {
    "matched": "Matched",
    "source_review": "Review source",
    "needs_attention": "Needs attention",
    "source_supported": "Supported by reviewer",
    "source_disputed": "Revision requested",
}


def claim_status_labels(report):
    statuses = ["matched", "source_review", "needs_attention"]
    if any(c["status"] == "source_supported" for c in report["claims"]):
        statuses.append("source_supported")
    return {status: STATUS_LABELS[status] for status in statuses}


_STYLE = """
:root { color-scheme: light; --ink: #172e37; --muted: #495e66; --line: #ccd5d6; }
* { box-sizing: border-box; }
body { margin: 0; background: #f5f6f2; color: var(--ink);
  font: 1rem/1.55 "Source Sans 3", system-ui, sans-serif; overflow-wrap: anywhere; }
main { max-width: 57rem; margin: 0 auto; padding: clamp(1rem, 5vw, 3.5rem); }
h1,h2 { font-family: "STIX Two Text", Georgia, serif; }
h1 { margin: .4rem 0 1.5rem; font-size: clamp(2rem, 5vw, 3.4rem); line-height: 1.06; }
h2 { font-size: clamp(1.25rem, 3vw, 1.65rem); line-height: 1.3; margin: .7rem 0; }
p { margin: .45rem 0; }
.byline, .location, .label, legend { color: var(--muted); font-size: .9rem; }
.byline { font-weight: 650; }
fieldset { display: flex; flex-wrap: wrap; gap: .5rem; border: 0; padding: 0; margin: 0 0 1.5rem; }
legend { margin: 0 0 .45rem; padding: 0; }
label { border: 1px solid var(--line); border-radius: .35rem; background: white;
  padding: .35rem .55rem; cursor: pointer; }
input { accent-color: #075a68; }
label:has(:checked) { border-color: #075a68; background: #e3f1ef; }
article { margin: 0 0 1rem; padding: clamp(1rem, 3vw, 1.65rem); background: white;
  border: 1px solid var(--line); border-radius: .4rem; }
article header { display: flex; gap: 1rem; justify-content: space-between; font-weight: 650; }
.state { color: #17614f; }
.source_review .state { color: #755116; }
.needs_attention .state, .issues { color: #8b301f; }
ol { padding-left: 1.5rem; margin: .9rem 0 0; }
li { padding: .55rem 0; border-top: 1px solid var(--line); }
li::marker { color: var(--muted); }
pre,code { font-family: "IBM Plex Mono", ui-monospace, monospace; font-size: .875rem; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; background: #f2f5f5;
  padding: .55rem .75rem; margin: .15rem 0 .35rem; }
blockquote { border-left: 3px solid var(--line); margin: .5rem 0; padding-left: .8rem; }
a { color: #075a68; text-underline-offset: .16em; }
.issues { margin-top: .75rem; }
@media screen {
  main:has(#matched:checked) article:not(.matched),
  main:has(#source_review:checked) article:not(.source_review),
  main:has(#source_supported:checked) article:not(.source_supported),
  main:has(#needs_attention:checked) article:not(.needs_attention) { display: none; }
}
@media print {
  body, article { background: white; }
  main { max-width: none; padding: 0; }
  fieldset { display: none; }
  article header,h2 { break-after: avoid; }
  li { break-inside: avoid; }
}
"""


def _text(value):
    return escape(str(value)) if value is not None else ""


def _evidence_item(link):
    if "url" in link:
        url = _text(link["url"])
        source = url
        if link["status"] in SOURCE_STATUSES and url.lower().startswith(("https://", "http://")):
            source = f'<a href="{url}" rel="noreferrer">{url}</a>'
        parts = [source, f"<p>{_text(link.get('locator'))}</p>"]
        if link.get("quote"):
            parts.append(f"<blockquote>{_text(link['quote'])}</blockquote>")
        if note := source_review_note(link):
            parts.append(f"<p>{_text(note)}</p>")
    elif "artifact" in link:
        location = f"{_text(link['artifact'])}#{_text(link.get('pointer'))}"
        parts = [f"<code>{location}</code>"]
        for key, label in (("value", "Recorded value"), ("observed_value", "Value in result file")):
            if key in link:
                value = escape(json.dumps(link[key], ensure_ascii=False, indent=2))
                parts.append(f'<div class="label">{label}</div><pre>{value}</pre>')
    else:
        parts = []
    state = STATUS_LABELS[link["status"]]
    return f'<li><div class="label">{state}</div>{"".join(parts)}</li>'


def _claim_section(claim, labels):
    status = claim["status"]
    parts = [
        f'<article class="{status}"><header><span>Claim {claim["index"]}</span>',
        f'<span class="state">{labels[status]}</span></header>',
        f"<h2>{_text(claim['text']) or 'Missing claim text'}</h2>",
        '<p class="location">Manuscript passage · '
        f"<code>{_text(claim['passage']) or 'Missing'}</code></p>",
    ]
    if claim["evidence"]:
        parts.extend(["<ol>", *(_evidence_item(link) for link in claim["evidence"]), "</ol>"])
    parts.extend(f'<p class="issues">{_text(issue)}</p>' for issue in claim["issues"])
    return "".join(parts) + "</article>"


def render_evidence_html(title, report: dict) -> str:
    """Render a verified report with status filters and a complete print view."""
    title = _text(title) or "Untitled manuscript"
    claims = report["claims"]
    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        '<meta name="referrer" content="no-referrer">',
        f"<title>{title} · Claim evidence</title><style>{_STYLE}</style></head><body><main>",
        f'<header><p class="byline">PaperFactory · Claim evidence</p><h1>{title}</h1></header>',
    ]
    if claims:
        counts = Counter(c["status"] for c in claims)
        labels = claim_status_labels(report)
        parts.append("<fieldset><legend>Filter claims by status</legend>")
        for key, label in {"all": "All claims", **labels}.items():
            count = len(claims) if key == "all" else counts[key]
            selected = " checked" if key == "all" else ""
            parts.append(
                f'<label><input type="radio" name="status" id="{key}"{selected}'
                f"{' disabled' if count == 0 else ''}> {label} ({count})</label>"
            )
        parts.append("</fieldset>")
        parts.extend(_claim_section(claim, labels) for claim in claims)
    elif not report.get("issues"):
        parts.append("<p>No registered claims.</p>")
    parts.extend(f'<p class="issues">{_text(issue)}</p>' for issue in report.get("issues", []))
    parts.append("</main></body></html>")
    return "\n".join(parts) + "\n"
