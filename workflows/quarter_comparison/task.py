# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Aditi Jain (SmartWrapperOSS)

"""
workflows/quarter_comparison/task.py

What a quarter-comparison benchmark task looks like, how it's loaded from
YAML, the shared prompt text, and the output format every runner returns.

A task holds several quarterly reports, a closed list of metrics, a focus
quarter with its comparison bases (QoQ, YoY), and an answer key: the value
of each metric in each period, the drivers the explanation must cover, and
traps (numbers that look right but aren't). Expected comparisons are
DERIVED from the expected values in code, so the key can't contain an
arithmetic slip. See benchmarks/quarter_comparison/northwind_q3_fy2026.yaml.

THE OUTPUT FORMAT (all runners):
{
  "values": [{"source": doc id, "metric", "period", "value", "quote"}],
  "comparisons": [{"metric", "basis", "current_period", "prior_period",
                   "current", "prior", "change", "pct_change"}],
  "drivers": [{"metric", "basis", "explanation", "source", "quote"}]
}
Every value and driver carries a verbatim quote from its source report.
That's the property a financial reader needs most: any number can be
traced back to the page it came from.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import yaml

from workflows.guidance_extraction.task import norm_metric, norm_period, parse_output  # noqa: F401

PERIOD_RE = re.compile(r"^Q[1-4]FY\d{4}$")
BASES = ("QoQ", "YoY")


def norm_basis(b) -> str:
    s = str(b or "").strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    return {"qoq": "QoQ", "yoy": "YoY"}.get(s, str(b or ""))


@dataclass
class Document:
    id: str
    label: str
    text: str
    # Real reports loaded from PDF keep their pages, so quotes can cite a
    # page number. Benchmark excerpts have none.
    pages: Optional[List[str]] = None

    @classmethod
    def from_pages(cls, id: str, label: str, pages: List[str]) -> "Document":
        return cls(id, label, "\n".join(pages), list(pages))


@dataclass
class Metric:
    name: str
    unit: str
    tol: float
    description: str
    bases: List[str]

    @property
    def is_percent(self) -> bool:
        return self.unit.strip().lower() == "percent"


@dataclass
class ExpectedComparison:
    metric: str
    basis: str
    current_period: str
    prior_period: str
    current: float
    prior: float
    change: float
    pct_change: Optional[float]   # None for percent metrics (change is in points)


@dataclass
class ExpectedDriver:
    metric: str
    basis: str
    keywords: List[List[str]]


@dataclass
class Trap:
    metric: str
    period: str
    value: float
    description: str


@dataclass
class QuarterComparisonTask:
    task_id: str
    company: str
    documents: List[Document]
    focus_period: str
    bases: Dict[str, str]                       # basis -> prior period
    metrics: Dict[str, Metric]
    expected_values: Dict[tuple, float]         # (metric, period) -> value
    expected_comparisons: List[ExpectedComparison]
    expected_drivers: List[ExpectedDriver]
    traps: List[Trap] = field(default_factory=list)

    @property
    def doc_ids(self) -> List[str]:
        return [d.id for d in self.documents]

    def doc(self, doc_id: str) -> Optional[Document]:
        return next((d for d in self.documents if d.id == doc_id), None)

    def required_comparisons(self) -> List[tuple]:
        """(metric, basis, prior_period) for every comparison the task asks for."""
        return [(m.name, b, self.bases[b]) for m in self.metrics.values() for b in m.bases]


def compute_change(current: float, prior: float, percent_metric: bool) -> Dict[str, Optional[float]]:
    """The ONE place comparison arithmetic is defined. Used to derive the
    answer key, by the graph runner, and by the agent's compare tool, so a
    model is never trusted with subtraction it doesn't need to do."""
    change = round(current - prior, 6)
    pct = None if percent_metric or prior == 0 else round(change / abs(prior) * 100, 4)
    return {"change": change, "pct_change": pct}


def load_task(yaml_path: str) -> QuarterComparisonTask:
    """Load and sanity-check a task, so a typo in the answer key fails at
    load time instead of silently skewing every score."""
    with open(yaml_path) as f:
        data = yaml.safe_load(f)
    if data.get("draft"):
        raise ValueError(f"{yaml_path}: this is an unverified draft benchmark (draft: true). Check every "
                         f"expected value against the reports, then delete the `draft: true` line.")

    documents = [Document(d["id"], d.get("label", d["id"]), d["text"]) for d in data["documents"]]
    if len(documents) < 2:
        raise ValueError(f"{yaml_path}: needs at least two reports to compare")

    focus = norm_period(data["focus_period"])
    bases = {norm_basis(k): norm_period(v) for k, v in data["bases"].items()}
    for p in [focus, *bases.values()]:
        if not PERIOD_RE.match(p):
            raise ValueError(f"{yaml_path}: period {p!r} must look like Q3FY2026")
    bad = [b for b in bases if b not in BASES]
    if bad:
        raise ValueError(f"{yaml_path}: unknown basis {bad}; use {list(BASES)}")

    metrics = {}
    for name, m in data["metrics"].items():
        mb = [norm_basis(b) for b in m.get("bases", list(bases))]
        if any(b not in bases for b in mb):
            raise ValueError(f"{yaml_path}: metric {name!r} uses a basis not defined in `bases`")
        metrics[norm_metric(name)] = Metric(norm_metric(name), m["unit"], float(m.get("tol", 0)),
                                            m.get("description", ""), mb)

    def check(metric, period, where):
        if norm_metric(metric) not in metrics:
            raise ValueError(f"{where}: metric {metric!r} is not in the task's metrics list")
        if not PERIOD_RE.match(norm_period(period)):
            raise ValueError(f"{where}: period {period!r} must look like Q3FY2026")

    values = {}
    for i, v in enumerate(data["expected_values"]):
        where = f"{yaml_path}: expected_values[{i}]"
        check(v["metric"], v["period"], where)
        values[(norm_metric(v["metric"]), norm_period(v["period"]))] = float(v["value"])

    comparisons = []
    for m in metrics.values():
        for b in m.bases:
            cur, pri = values.get((m.name, focus)), values.get((m.name, bases[b]))
            if cur is None or pri is None:
                raise ValueError(f"{yaml_path}: expected_values needs {m.name} for {focus} and {bases[b]}")
            c = compute_change(cur, pri, m.is_percent)
            comparisons.append(ExpectedComparison(m.name, b, focus, bases[b], cur, pri,
                                                  c["change"], c["pct_change"]))

    drivers = []
    for i, d in enumerate(data.get("expected_drivers", [])):
        where = f"{yaml_path}: expected_drivers[{i}]"
        if norm_metric(d["metric"]) not in metrics or norm_basis(d["basis"]) not in bases:
            raise ValueError(f"{where}: unknown metric or basis")
        groups = [[str(k).lower() for k in g] for g in d["keywords"]]
        drivers.append(ExpectedDriver(norm_metric(d["metric"]), norm_basis(d["basis"]), groups))

    traps = []
    for i, t in enumerate(data.get("traps", [])):
        where = f"{yaml_path}: traps[{i}]"
        check(t["metric"], t["period"], where)
        key = (norm_metric(t["metric"]), norm_period(t["period"]))
        tol = metrics[key[0]].tol
        if key in values and abs(values[key] - float(t["value"])) <= tol:
            raise ValueError(f"{where}: trap value equals the expected value for {key}")
        traps.append(Trap(key[0], key[1], float(t["value"]), t.get("description", "trap")))

    return QuarterComparisonTask(
        task_id=data["task_id"], company=data.get("company", ""), documents=documents,
        focus_period=focus, bases=bases, metrics=metrics, expected_values=values,
        expected_comparisons=comparisons, expected_drivers=drivers, traps=traps,
    )


# --- Evidence checks (shared by the agent's tools and the evaluator) ---------

def _squash(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def quote_in_document(quote: str, doc: Optional[Document]) -> bool:
    """Verbatim up to whitespace and case. Table rows wrap and indent
    differently in every rendering, so whitespace can't be load-bearing."""
    q = _squash(quote)
    return bool(doc) and len(q) >= 3 and q in _squash(doc.text)


def page_of(quote: str, doc: Optional[Document]) -> Optional[int]:
    """1-based page the quote appears on, or None (no pages, or the quote
    spans a page break)."""
    if not doc or not doc.pages:
        return None
    q = _squash(quote)
    for i, page in enumerate(doc.pages, 1):
        if q and q in _squash(page):
            return i
    return None


_STOPWORDS = {"the", "and", "of", "for", "in", "to", "a", "an", "on", "by", "per", "with", "at", "from",
              "is", "was", "were", "q1", "q2", "q3", "q4", "fy", "quarter", "three", "months"}
_WORD_RE = re.compile(r"[a-z0-9+]+")


def search_passages(doc: Document, query: str, max_results: int = 6) -> List[dict]:
    """Keyword search over a report's lines, returning short passages
    (the matching line plus one line either side) with their page. Lines
    that hold numbers rank a little higher, because the agent is usually
    looking for a figure. Deliberately simple and deterministic: no
    embeddings, no extra service, same answer every run."""
    terms = {t for t in _WORD_RE.findall(str(query).lower()) if t not in _STOPWORDS and len(t) > 1}
    if not terms:
        return []
    pages = doc.pages or [doc.text]
    scored = []
    for p_no, page in enumerate(pages, 1):
        lines = page.splitlines()
        words = [set(_WORD_RE.findall(line.lower())) for line in lines]
        for i, line in enumerate(lines):
            own = len(terms & words[i])
            if not own:
                continue
            near = len(terms & (words[i - 1] if i else set())) + len(terms & (words[i + 1] if i + 1 < len(lines) else set()))
            score = 2 * own + near + (0.5 if re.search(r"\d", line) else 0)
            window = "\n".join(x for x in lines[max(0, i - 1):i + 2] if x.strip())
            scored.append((score, p_no, i, window))
    scored.sort(key=lambda r: (-r[0], r[1], r[2]))
    picked = []
    for score, p_no, i, window in scored:
        if any(p == p_no and abs(j - i) <= 1 for _, p, j, _ in picked):
            continue
        picked.append((score, p_no, i, window))
        if len(picked) >= max_results:
            break
    return [{"page": p if doc.pages else None, "text": w} for _, p, _, w in picked]


_NUM_RE = re.compile(r"\(?-?\$?\d[\d,]*\.?\d*\)?")


def numbers_in(text: str) -> List[float]:
    out = []
    for tok in _NUM_RE.findall(str(text or "")):
        neg = tok.startswith("(") and tok.endswith(")")
        t = tok.strip("()$").replace("$", "").replace(",", "")
        try:
            v = float(t)
        except ValueError:
            continue
        out.append(-v if neg else v)
    return out


def quote_supports(value: float, quote: str, tol: float) -> bool:
    """Does the quote contain the number, allowing the unit scalings a
    report legitimately uses (thousands -> millions, billions -> millions)?
    A derived figure (e.g. gross margin computed from gross profit and
    revenue) won't appear in any quote; it fails this check on purpose, and
    should be quoted from the sentence that states it instead."""
    for n in numbers_in(quote):
        for scale in (1, 0.001, 1000):
            if abs(n * scale - value) <= max(tol, 1e-9):
                return True
    return False


# --- Shared prompt pieces -----------------------------------------------------
#
# Every runner describes the job with the same text, so a score difference
# reflects orchestration, not a different spec.

def metrics_block(task: QuarterComparisonTask) -> str:
    return "\n".join(f"- {m.name}: {m.description} (unit: {m.unit}; compare: {', '.join(m.bases)})"
                     for m in task.metrics.values())


def plan_block(task: QuarterComparisonTask) -> str:
    lines = [f"Focus quarter: {task.focus_period}"]
    lines += [f"{b}: compare against {p}" for b, p in task.bases.items()]
    return "\n".join(lines)


def documents_block(task: QuarterComparisonTask, ids: Optional[List[str]] = None) -> str:
    docs = [d for d in task.documents if ids is None or d.id in ids]
    return "\n\n".join(f"[document id: {d.id}] {d.label}\n{d.text.strip()}" for d in docs)


RULES = """RULES
- Report only the metrics listed above, using the metric names exactly as
  written, and numbers in the stated unit (a report "in thousands" showing
  935,000 is 935.0 USD millions; $1.02 billion is 1020.0 USD millions).
- Use three-month (quarterly) figures. Year-to-date columns (six months,
  nine months) are not the quarter. Use GAAP figures, not adjusted/non-GAAP.
  Use company totals, not segments.
- If a later report recasts (restates) a prior period, the recast figure is
  the correct comparison base, not the figure originally reported.
- Balance-sheet items are end-of-quarter values. A balance sheet's
  comparative column may be fiscal year-end, not the prior quarter.
- Periods use the form Q3FY2026.
- Every value needs a short VERBATIM quote from its source report that
  contains the number (copy a table row or a sentence exactly).
- change = current - prior, in the metric's unit (percentage points for
  percent metrics). pct_change = change / |prior| * 100, rounded to 2
  decimals; use null for percent metrics.
- For each comparison, explain the main drivers the reports give, with a
  verbatim quote. Do not speculate beyond what the reports say."""

OUTPUT_FORMAT = """Respond with ONLY a JSON object, no prose and no Markdown fences:
{
  "values": [
    {"source": "<document id>", "metric": "<metric>", "period": "<period>",
     "value": <number>, "quote": "<verbatim text from the source>"}
  ],
  "comparisons": [
    {"metric": "<metric>", "basis": "QoQ" or "YoY", "current_period": "<period>",
     "prior_period": "<period>", "current": <number>, "prior": <number>,
     "change": <number>, "pct_change": <number or null>}
  ],
  "drivers": [
    {"metric": "<metric>", "basis": "QoQ" or "YoY", "explanation": "<one or two sentences>",
     "source": "<document id>", "quote": "<verbatim text from the source>"}
  ]
}"""
