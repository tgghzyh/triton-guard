"""A self-contained, progressively enhanced view of a sanitized diagnosis."""

from __future__ import annotations

import base64
import hashlib
from html import escape
from typing import Any

_CSS = """
:root{--ink:#102a38;--muted:#49616e;--accent:#00645f;--red:#a22925;--edge:#d2dfe3}
*{box-sizing:border-box}body{margin:0;background:#f4f7f7;color:var(--ink);
font:1rem/1.55 system-ui,sans-serif}main,header div,footer{max-width:72rem;margin:auto;
padding:1rem clamp(1rem,4vw,3rem)}header{background:var(--ink);color:#fff}
header div,.bar{display:flex;align-items:center;justify-content:space-between;gap:1rem;flex-wrap:wrap}
header b,.eyebrow,th{font-size:.78rem;letter-spacing:.09em;text-transform:uppercase}
header span{color:#a5ebe0}h1,h2,h3,p{margin:0 0 .7rem}h1{font-size:clamp(1.7rem,5vw,3rem);
line-height:1.2;letter-spacing:-.035em;overflow-wrap:anywhere}h2{font-size:1.26rem}
h3{font-size:1rem}.eyebrow{font-weight:750;color:var(--muted)}
section{margin:1rem 0;padding:clamp(1rem,3vw,1.6rem);background:white;border:1px solid var(--edge);
border-radius:.75rem}.lead{border-top:4px solid var(--red)}.lead .eyebrow,.fault strong{color:var(--red)}
.lead p{max-width:48rem;font-size:1.08rem}.metrics{display:grid;gap:1rem;
grid-template-columns:repeat(auto-fit,minmax(min(100%,15rem),1fr))}
.metrics section{margin:0}.metric{font-size:1.65rem;font-weight:750;letter-spacing:-.03em}
progress{display:block;width:100%;height:.8rem;accent-color:var(--accent);margin:.4rem 0 .8rem}
.muted,footer{color:var(--muted);font-size:.92rem}.chain,dl{display:flex;gap:.75rem;flex-wrap:wrap;
list-style:none;margin:1rem 0 0;padding:0}.chain li,dl div{background:#edf5f4;padding:.65rem .9rem;
border-radius:.45rem;flex:1 0 auto;max-width:100%}.chain li{border-top:3px solid var(--accent)}
.chain .fault,tr.fault{background:#fff1ee;border-color:var(--red)}dd{margin:0;font-weight:700}
dt,td,th{overflow-wrap:anywhere}dt{font-size:.86rem;color:var(--muted)}
a{color:var(--accent);font-weight:650;text-underline-offset:.2em}
input,select{display:block;padding:.6rem .8rem;border:1px solid #77929c;border-radius:.35rem;
color:inherit;font:inherit;background:#fff;max-width:100%}label{min-width:0}input{width:20rem}
:focus-visible,tr:target{outline:3px solid #a15b03;outline-offset:2px}
.scroll{overflow:auto;padding:.2rem}table{border-collapse:collapse;width:100%;text-align:left;
font-variant-numeric:tabular-nums}td,th{padding:.7rem;border-bottom:1px solid var(--edge)}
th{color:var(--muted)}.cause{background:#edf8f6}tbody tr:hover{box-shadow:inset 4px 0 var(--accent)}
td small{display:block;color:var(--muted)}code{overflow-wrap:anywhere}
summary{cursor:pointer;font-weight:650;color:var(--accent)}details{margin-top:1rem}
#status{margin:.7rem 0}.skip{position:absolute;left:-100vw}.skip:focus{left:1rem;background:white;padding:.6rem}
@media(max-width:46rem){.chain{display:grid}.scroll table{min-width:36rem}.scroll{margin-inline:-.7rem}}
@media print{body{background:white}header{background:white;color:var(--ink)}header span{color:inherit}
#filters,#status{display:none}.scroll{overflow:visible}.scroll table{min-width:0}tr[hidden]{display:table-row}
section{break-inside:avoid}section#events{break-inside:auto}tr{break-inside:avoid}}
"""

_JS = r"""
const search = document.getElementById('search');
const scope = document.getElementById('scope');
const statusLine = document.getElementById('status');
const records = Array.from(document.querySelectorAll('#events tbody tr'),
  row => [row, row.textContent.toLowerCase()]);
function filter() {
  const words = search.value.trim().toLowerCase().split(/\s+/);
  let count = 0;
  for (const [row, text] of records) {
    const show = scope.value === 'all' || row.className === scope.value ||
      (scope.value === 'witness' && row.className !== 'removed');
    row.hidden = !(show && words.every(word => text.includes(word)));
    if (!row.hidden) count++;
  }
  statusLine.textContent = count + ' of ' + records.length + ' events shown';
}
search.addEventListener('input', filter);
scope.addEventListener('change', filter);
for (const link of document.querySelectorAll('.chain a')) {
  link.addEventListener('click', () => {
    scope.value = 'all';
    search.value = '';
    filter();
  });
}
document.getElementById('filters').hidden = false;
filter();
"""

_GUARANTEE = {
    "minimum": "Shortest witness with the required lines",
    "one_minimal": "No single optional line can be removed",
    "budget": "Trial limit reached. Minimality is unknown.",
}
_ROLES = {
    "cause": "Related",
    "fault": "First failure",
    "kept": "Retained",
    "removed": "Removed",
}


def _pin(content: str) -> str:
    return base64.b64encode(hashlib.sha256(content.encode()).digest()).decode()


def _text(value: Any) -> str:
    return escape(str(value), quote=True)


def render(report: dict[str, Any]) -> str:
    """Only constant CSS and JS execute. Dynamic values are escaped text nodes."""
    finding, search = report["finding"], report["search"]
    events = report["timeline"]
    kept, total = len(search["lines"]), len(events)
    mode = "AnTT + Rattle" if report["full_check"] else "Python replay only"
    coverage = (
        "Full plan checked. The witness uses the same selected lines of that plan."
        if report["coverage"] == "original_and_projection"
        else "No scheduler plan supplied. Missing events cannot be ruled out."
    )
    policy = (
        f"default-src 'none'; style-src 'sha256-{_pin(_CSS)}'; script-src 'sha256-{_pin(_JS)}'; "
        "base-uri 'none'; form-action 'none'; object-src 'none'"
    )
    parts = [
        f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="{policy}">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Triton Guard · {_text(finding["kind"])} · recorded failure</title>
<style>{_CSS}</style></head><body>
<a class="skip" href="#events">Skip to timeline</a>
<header><div><b>Triton Guard / Diagnosis</b><span>{mode}</span></div></header>
<main><section class="lead">
<div class="eyebrow">{_text(report["model"])} · First failure · line {int(finding["line"])} · step {int(finding["step"])}</div>
<h1>{_text(finding["kind"])}</h1><p>{_text(finding["summary"])}</p>"""
    ]
    if finding["coordinates"]:
        parts.append("<dl>")
        for field, value in finding["coordinates"].items():
            parts.append(
                f"<div><dt>{_text(field.replace('_', ' ').capitalize())}</dt><dd>{_text(value)}</dd></div>"
            )
        parts.append("</dl>")
    parts.append(f"""</section><div class="metrics"><section>
<div class="eyebrow">Witness length</div><div class="metric">{kept} of {total} events</div>
<progress aria-label="Events retained" value="{kept}" max="{total}">{kept} of {total}</progress>
{_GUARANTEE[search["guarantee"]]}<br>
<span class="muted">{len(search["required_lines"])} required · {int(search["trials"])} of {int(search["budget"])} trials used</span>
</section><section><h2>Evidence boundary</h2><p>{coverage}</p>
<div class="muted">Replay checks the recorded model. It cannot identify unobserved device instructions.</div></section></div>
<section><h2>Failure sequence</h2>
<p class="muted">Follow each link to its original event. Related lines stay fixed during reduction.</p>
<ol class="chain">""")
    for n in [*finding["related_lines"], finding["line"]]:
        row = events[n - 1]
        label = row["relation"] or "First failure"
        role = "fault" if n == finding["line"] else "cause"
        parts.append(
            f'<li class="{role}"><strong>{_text(label)}</strong><br><a href="#line-{int(n)}">Line {int(n)} · {_text(row["op"])}</a></li>'
        )
    parts.append("""</ol></section>
<section id="events" tabindex="-1"><h2>Event timeline</h2>
<p class="muted">Source and witness line numbers start at 1. Steps retain their recorded values.
A and T labels identify actors and tickets within this report.</p>
<div id="filters" hidden><div class="bar">
<label>Search events<input id="search" type="search" placeholder="Operation, actor, block…" aria-controls="history"></label>
<label>Show<select id="scope" aria-controls="history">
<option value="all">All events</option><option value="witness">Witness only</option>
<option value="cause">Related events</option><option value="fault">First failure</option>
<option value="removed">Removed events</option></select></label></div>
<div id="status" role="status" aria-live="polite"></div></div>
<div class="scroll" role="region" aria-label="Event table" tabindex="0"><table id="history" aria-label="Original history and retained events">
<thead><tr><th scope="col">Source</th><th scope="col">Step</th><th scope="col">Operation</th>
<th scope="col">Role</th><th scope="col">Witness</th></tr></thead><tbody>""")
    for row in events:
        role = row["role"]
        parts.append(f"""<tr id="line-{int(row["line"])}" class="{_text(role)}" tabindex="-1">
<th scope="row">{int(row["line"])}</th> <td>{int(row["step"])}</td>
<td><strong>{_text(row["op"])}</strong> <small>{_text(row["description"])}</small></td>
<td>{_text(row["relation"] or _ROLES[role])}</td> <td>{_text(row["witness_line"] or "—")}</td></tr>""")
    parts.append("""</tbody></table></div></section><section><h2>Replay evidence</h2>
<div class="scroll" role="region" tabindex="0" aria-label="Proof details">
<table aria-label="Verification results"><thead><tr><th scope="col">Trace</th><th scope="col">Decisions</th>
<th scope="col">Claims</th><th scope="col">AnTT</th><th scope="col">Rattle</th></tr></thead><tbody>""")
    for label in ("original", "witness"):
        check = report[label]
        parts.append(f"""<tr><th scope="row">{label.title()}</th><td>{int(check["decisions"])}</td>
<td>{int(check["claims"])}</td><td>{_text(check["antt"])}</td><td>{_text(check["rattle"])}</td></tr>""")
    parts.append(
        "</tbody></table></div><details><summary>File fingerprints · SHA-256</summary>"
    )
    for file, digest in sorted(report["files"].items()):
        parts.append(
            f"<p><strong>{_text(file)}</strong><br><code>{_text(digest)}</code></p>"
        )
    parts.append(f"""</details></section></main>
<footer>Offline report · Request labels, ticket IDs and cache payloads are hidden here.
Raw recordings and proofs in the bundle may contain sensitive data.</footer>
<script>{_JS}</script></body></html>
""")
    return "".join(parts)
