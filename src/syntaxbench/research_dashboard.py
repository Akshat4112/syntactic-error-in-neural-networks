"""Self-contained local dashboard for aggregate fictional report data only."""
import html
import json
from pathlib import Path

from .report_sources import ReportSource

FILTER_SCRIPT = r"""
function filterBenchmark(rows, selection) {
  return rows.filter(row => ["model", "split", "group", "bin"].every(key =>
    selection[key] === "all" || row[key] === selection[key]));
}
function filterHuman(rows, selection) {
  return rows.filter(row => ["paradigm", "condition"].every(key =>
    selection[key] === "all" || row[key] === selection[key]));
}
if (typeof module !== "undefined" && module.exports) {
  module.exports = {filterBenchmark, filterHuman};
} else {
  const data = JSON.parse(document.getElementById("aggregate-data").textContent);
  function options(id, rows, key, initial) {
    const select = document.getElementById(id);
    const values = ["all", ...new Set(rows.map(row => row[key]))];
    values.forEach(value => {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = value === "all" ? "All" : (value === "overall" ? "Overall" : value);
      select.appendChild(option);
    });
    select.value = values.includes(initial) ? initial : "all";
  }
  function display(value) {
    if (value === null || value === undefined) return "Unavailable";
    if (typeof value === "number" && !Number.isInteger(value)) return value.toFixed(3);
    return String(value);
  }
  function tableRows(id, rows, keys) {
    const body = document.getElementById(id);
    body.replaceChildren();
    rows.forEach(row => {
      const tr = document.createElement("tr");
      keys.forEach((key, index) => {
        const cell = document.createElement(index === 0 ? "th" : "td");
        if (index === 0) cell.scope = "row";
        cell.textContent = display(row[key]);
        tr.appendChild(cell);
      });
      body.appendChild(tr);
    });
  }
  const bKeys = ["model", "split", "group", "bin", "status", "total", "answered",
                 "abstained", "correct", "errors", "accuracy", "coverage"];
  const hKeys = ["paradigm", "condition", "items", "participants", "trials",
                 "human_answered_accuracy", "model_item_accuracy", "rt_median_ms"];
  for (const key of ["model", "split", "group", "bin"]) {
    options("benchmark-" + key, data.benchmark, key, key === "group" ? "overall" : "all");
  }
  for (const key of ["paradigm", "condition"]) options("human-" + key, data.human, key, "all");
  function refreshBenchmark() {
    const selection = {};
    for (const key of ["model", "split", "group", "bin"]) {
      selection[key] = document.getElementById("benchmark-" + key).value;
    }
    const rows = filterBenchmark(data.benchmark, selection);
    tableRows("benchmark-body", rows, bKeys);
    document.getElementById("benchmark-status").textContent =
      rows.length ? rows.length + " aggregate rows. Overlapping cohorts are not pooled." : "No aggregate rows match.";
  }
  function refreshHuman() {
    const selection = {};
    for (const key of ["paradigm", "condition"]) selection[key] = document.getElementById("human-" + key).value;
    const rows = filterHuman(data.human, selection);
    tableRows("human-body", rows, hKeys);
    document.getElementById("human-status").textContent =
      rows.length ? rows.length + " fictional condition groups." : "No human fixture groups match or were supplied.";
  }
  for (const key of ["model", "split", "group", "bin"]) {
    document.getElementById("benchmark-" + key).addEventListener("change", refreshBenchmark);
  }
  for (const key of ["paradigm", "condition"]) {
    document.getElementById("human-" + key).addEventListener("change", refreshHuman);
  }
  refreshBenchmark();
  refreshHuman();
}
"""


def dashboard_rows(benchmark, human=None):
    if not isinstance(benchmark, ReportSource) or benchmark.payload.get("data_scope") != "fictional-fixture":
        raise ValueError("Verified fictional benchmark source required.")
    result = {"benchmark": [], "human": []}
    for model in benchmark.payload["models"]:
        for split, entry in model["splits"].items():
            grouping = {"overall": {"overall": entry["overall"]}, "length": entry["length"],
                        "distance": entry["distance"]}
            for group, bins in grouping.items():
                for name, row in bins.items():
                    result["benchmark"].append({
                        "model": model["model_id"], "split": split, "group": group,
                        "bin": name, "status": ("empty-bin" if entry["status"] == "evaluated" and row["total"] == 0
                                                else entry["status"]), "total": row["total"],
                        "answered": row["answered"], "abstained": row["abstained"],
                        "correct": row["correct"], "errors": row["total"] - row["correct"],
                        "accuracy": row["accuracy"], "coverage": row["coverage"],
                    })
    if human is not None:
        if not isinstance(human, ReportSource) or human.payload.get("scope") != "fictional-fixture":
            raise ValueError("Verified fictional human source required.")
        for group in human.payload["groups"]:
            result["human"].append({
                "paradigm": group["paradigm"], "condition": group["condition"],
                "items": group["items"], "participants": group["participants"], "trials": group["trials"],
                "human_answered_accuracy": group["human"]["answered_accuracy"],
                "model_item_accuracy": group["model_item_metrics"]["accuracy"],
                "rt_median_ms": group["rt"]["median_ms"],
            })
    return result


def _select(prefix, key, label):
    field = f"{prefix}-{key}"
    return f'<label for="{field}">{html.escape(label)}</label><select id="{field}" name="{field}"></select>'


def _headers(names):
    return "".join(f'<th scope="col">{html.escape(name)}</th>' for name in names)


def _fallback(rows):
    if not rows:
        return "<p>No aggregate data provided.</p>"
    keys = list(rows[0])
    header = _headers(keys)
    body = []
    for row in rows:
        cells = [f'<th scope="row">{html.escape(str(row[keys[0]]))}</th>']
        cells.extend(f"<td>{html.escape(str(row[key]) if row[key] is not None else 'Unavailable')}</td>"
                     for key in keys[1:])
        body.append("<tr>" + "".join(cells) + "</tr>")
    return "<table><caption>Unfiltered aggregate rows</caption><thead><tr>" + header + "</tr></thead><tbody>" + "".join(body) + "</tbody></table>"


def write_dashboard(path, benchmark, human=None):
    rows = dashboard_rows(benchmark, human)
    # Only aggregate keys above are embedded; escape script closing sequences.
    serialized = json.dumps(rows, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c").replace("&", "\\u0026")
    benchmark_controls = "".join(_select("benchmark", key, label) for key, label in
                                 (("model", "Model"), ("split", "Primary/attractor split"),
                                  ("group", "Analysis group"), ("bin", "Bin")))
    human_controls = "".join(_select("human", key, label) for key, label in
                             (("paradigm", "Fictional paradigm"), ("condition", "Fictional condition")))
    benchmark_headers = _headers(("Model", "Split", "Group", "Bin", "Status", "N", "Answered", "Abstained",
                                  "Correct", "Strict errors", "Strict accuracy", "Coverage"))
    human_headers = _headers(("Paradigm", "Condition", "Items", "Participants", "Trials",
                              "Human answered accuracy", "Model item accuracy", "RT median (ms)"))
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Fictional Agreement Error Analysis</title>
<style>
:root {{color-scheme:light;--navy:#11243a;--teal:#086f70;--muted:#e7f0f3}}
body {{font:16px/1.5 system-ui,sans-serif;background:#f8fafc;color:var(--navy);margin:0}}
main {{max-width:1180px;margin:auto;padding:1.5rem}} a {{color:var(--teal)}} .scope {{background:#e8f7f5;border-left:5px solid var(--teal);padding:.8rem}}
section {{background:white;border:1px solid #d5e0e5;border-radius:12px;padding:1rem;margin:1.3rem 0}}
fieldset {{border:1px solid #c1d5db;display:flex;flex-wrap:wrap;gap:.8rem;align-items:center}}
select {{font:inherit;min-height:44px;background:white;color:var(--navy);padding:.35rem}}
:focus-visible {{outline:3px solid #086f70;outline-offset:3px}}
.table-wrap {{overflow-x:auto}} table {{border-collapse:collapse;width:100%;font-size:.9rem}}
th,td {{text-align:left;padding:.45rem;border-bottom:1px solid #dde6eb;white-space:nowrap}}
thead th {{background:var(--muted)}} caption {{text-align:left;font-weight:bold;padding:.5rem 0}}
@media(max-width:640px) {{main {{padding:.65rem}} fieldset {{display:grid}}}}
</style></head>
<body><main id="main"><h1>Agreement error analysis</h1>
<p class="scope"><strong>FICTIONAL FIXTURE ONLY.</strong> No original human behavioral records or official benchmark results.
Strict errors include abstentions. Attractor cohorts overlap and must not be added together.</p>
<p>Benchmark source SHA-256: <code>{benchmark.payload_sha256}</code></p>
<section><h2>Benchmark aggregates</h2><fieldset><legend>Filter aggregate results</legend>{benchmark_controls}</fieldset>
<p id="benchmark-status" role="status" aria-live="polite"></p>
<div class="table-wrap" tabindex="0" aria-label="Benchmark results scrollable table">
<table><caption>Strict error and coverage by model, split and analysis bin</caption><thead><tr>{benchmark_headers}</tr></thead>
<tbody id="benchmark-body"></tbody></table></div></section>
<section><h2>Separate fictional condition groups</h2>
<p>Human condition groups are not joined to benchmark attractor cohorts. No participant-level rows are available.</p>
<fieldset><legend>Filter fictional condition results</legend>{human_controls}</fieldset>
<p id="human-status" role="status" aria-live="polite"></p>
<div class="table-wrap" tabindex="0" aria-label="Fictional condition results scrollable table">
<table><caption>Fictional paradigm/condition aggregates, not human evidence</caption><thead><tr>{human_headers}</tr></thead>
<tbody id="human-body"></tbody></table></div></section>
<noscript><section><h2>Static benchmark aggregates (JavaScript disabled)</h2>{_fallback(rows["benchmark"])}
<h2>Static fictional condition aggregates</h2>{_fallback(rows["human"])}</section></noscript>
</main><script id="aggregate-data" type="application/json">{serialized}</script>
<script>{FILTER_SCRIPT}</script></body></html>"""
    Path(path).write_text(page, encoding="utf-8")
    return Path(path)
