"""Outside-field mechanism miner for PinForge AutoGenesis seeding.

Queries the optional local 3,257,823-paper arXiv Parquet via DuckDB
(configured via PINFORGE_ARXIV_PARQUET / PINDROP_ARXIV_PARQUET and
PINFORGE_DUCKDB_PYTHON / PINDROP_DUCKDB_PYTHON) to retrieve disjoint-silo
cross-field mechanism inspirations with zero author and category overlap.

Falls back cleanly to a verified built-in cross-silo catalog when offline,
in CI, or when DuckDB / the Parquet file are unavailable.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"[a-z][a-z0-9-]{2,24}")
_SAFE_SQL_TOK_RE = re.compile(r"[^a-z0-9-]")

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "over", "under",
        "are", "was", "were", "have", "has", "had", "not", "but", "all", "any", "can",
        "may", "our", "its", "their", "such", "also", "been", "being", "more", "most",
        "than", "then", "when", "where", "which", "while", "both", "each", "between",
        "through", "using", "used", "use", "based", "show", "shows", "shown", "study",
        "paper", "work", "propose", "proposed", "present", "presented", "results", "result",
        "method", "methods", "approach", "model", "models", "system", "systems", "data",
        "time", "new", "two", "three", "first", "second", "large", "small", "high", "low",
        "analysis", "problem", "theory", "properties", "property", "case", "cases", "one",
        "well", "however", "within", "without", "across", "during", "different", "given",
        "provide", "provides", "including", "obtained", "number", "function", "functions",
        "found", "find", "here", "there", "these", "those", "very", "only", "much", "many",
        "could", "would", "should", "will", "via", "about", "after", "before", "effect",
        "effects", "order", "state", "states", "form", "general", "simple", "known", "non",
        "due", "rate", "rates", "value", "values", "type", "arxiv", "http", "https", "pdf",
        "figure", "section", "table", "abstract", "self", "none", "true", "false", "return",
        "process", "processes", "observed", "region", "regions", "simulation", "simulations",
        "numerical", "experimental", "experiment", "measured", "measurement", "parameter",
        "parameters", "evolution", "condition", "conditions", "behavior", "behaviour",
        "distribution", "associated", "indicate", "demonstrate", "suggest", "consistent",
        "respectively", "compared", "compare", "important", "significant", "single", "double",
        "multiple", "typical", "average", "total", "local", "global", "consider", "derived",
        "structure", "structures", "dependent", "dependence", "possible", "potential",
        "increase", "decrease", "higher", "lower", "allows", "reveal", "report", "studies",
        "framework", "technique", "techniques", "algorithm", "algorithms", "performance",
        "applications", "application", "equation", "equations", "solution", "solutions",
        "mean", "loss", "cost", "under", "while", "beat", "official", "standard", "baseline",
    }
)

# Verified real arXiv papers sourced directly from disjoint categories in the
# 3,257,823-paper corpus for offline / CI fallback seeding.
_BUILTIN_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "paper_id": "2303.17403",
        "title": "Matrix Product Belief Propagation for reweighted stochastic dynamics over graphs",
        "primary_category": "cond-mat.stat-mech",
        "excluded_families": ("quant-ph",),
        "first_version_date": "2023-03-30",
        "shared_mechanisms": ["belief", "propagation", "reweighted", "graphs", "damping"],
        "domain_tags": ("qec", "quantum", "decoder", "hypergraph", "surface", "graph", "message"),
        "suggested_family": "cavity_damped",
        "bridge_score": 0.91,
    },
    {
        "paper_id": "0904.3395",
        "title": (
            "On the cavity method for decimated random constraint satisfaction problems and "
            "the analysis of belief propagation guided decimation algorithms"
        ),
        "primary_category": "cond-mat.dis-nn",
        "excluded_families": ("quant-ph",),
        "first_version_date": "2009-04-22",
        "shared_mechanisms": ["cavity", "decimation", "frustration", "belief", "constraint"],
        "domain_tags": ("qec", "quantum", "decoder", "syndrome", "optimization", "cavity", "sat"),
        "suggested_family": "cavity_damped",
        "bridge_score": 0.89,
    },
    {
        "paper_id": "2603.14573",
        "title": "Rigorous Asymptotics for First-Order Algorithms Through the Dynamical Cavity Method",
        "primary_category": "cond-mat.dis-nn",
        "excluded_families": ("quant-ph", "cs"),
        "first_version_date": "2026-03-15",
        "shared_mechanisms": ["cavity", "dynamical", "asymptotics", "damping", "landscape"],
        "domain_tags": ("optimization", "continuous", "qec", "quantization", "compression", "cavity"),
        "suggested_family": "cavity_damped",
        "bridge_score": 0.88,
    },
    {
        "paper_id": "2610.27175",
        "title": "Recent progress in the construction of Hadamard matrices",
        "primary_category": "math.CO",
        "excluded_families": ("cs",),
        "first_version_date": "2026-10-19",
        "shared_mechanisms": ["hadamard", "orthogonal", "energy", "equalization", "projection"],
        "domain_tags": ("vector", "quantization", "compression", "kv-cache", "embedding", "hadamard"),
        "suggested_family": "spectral_precond",
        "bridge_score": 0.90,
    },
    {
        "paper_id": "2609.37382",
        "title": (
            "Debiased and Simultaneous Inference for Heterogeneous Factorial Effect Modifiers "
            "via Residualized Walsh-Hadamard Scores"
        ),
        "primary_category": "stat.ME",
        "excluded_families": ("cs",),
        "first_version_date": "2026-09-29",
        "shared_mechanisms": ["walsh-hadamard", "residualized", "debiased", "variance"],
        "domain_tags": ("vector", "quantization", "compression", "kv-cache", "embedding", "residual"),
        "suggested_family": "spectral_precond",
        "bridge_score": 0.86,
    },
    {
        "paper_id": "2207.12048",
        "title": "Quantizing rare random maps: application to flooding visualization",
        "primary_category": "stat.AP",
        "excluded_families": ("cs",),
        "first_version_date": "2022-07-25",
        "shared_mechanisms": ["quantizing", "nonuniform", "distortion", "prior", "tail"],
        "domain_tags": ("vector", "quantization", "compression", "embedding", "lloyd"),
        "suggested_family": "spectral_precond",
        "bridge_score": 0.82,
    },
    {
        "paper_id": "2607.23387",
        "title": (
            "On the effect of gravitational repulsion on geodesic deviation in the "
            "Schwarzschild-de Sitter spacetime"
        ),
        "primary_category": "gr-qc",
        "excluded_families": ("math", "cs"),
        "first_version_date": "2026-07-25",
        "shared_mechanisms": ["repulsion", "geodesic", "deviation", "horizon", "radial"],
        "domain_tags": ("optimization", "continuous", "search", "exploration", "landscape", "valley"),
        "suggested_family": "cavity_damped",
        "bridge_score": 0.84,
    },
    {
        "paper_id": "2610.37426",
        "title": "Chaos picture of spin glasses",
        "primary_category": "cond-mat.dis-nn",
        "excluded_families": ("math", "cs"),
        "first_version_date": "2026-10-27",
        "shared_mechanisms": ["frustration", "metastable", "chaos", "overlap", "barrier"],
        "domain_tags": ("optimization", "continuous", "qec", "decoder", "valley", "landscape"),
        "suggested_family": "cavity_damped",
        "bridge_score": 0.83,
    },
    {
        "paper_id": "2209.12000",
        "title": (
            "Deep Attentive Belief Propagation: Integrating Reasoning and Learning for "
            "Solving Constraint Optimization Problems"
        ),
        "primary_category": "cs.AI",
        "excluded_families": ("quant-ph",),
        "first_version_date": "2022-09-24",
        "shared_mechanisms": ["belief", "propagation", "damping", "constraint", "reweighting"],
        "domain_tags": ("qec", "quantum", "decoder", "syndrome", "graph"),
        "suggested_family": "cavity_damped",
        "bridge_score": 0.80,
    },
)

_DUCKDB_WORKER_SCRIPT = r"""
import json, re, sys
from collections import Counter
import duckdb

payload = json.loads(sys.stdin.read())
parquet_path = payload["parquet_path"]
query_terms = [t for t in payload["query_terms"] if re.fullmatch(r"[a-z0-9-]+", t)]
max_results = int(payload["max_results"])
stopwords = set(payload["stopwords"])
tok_re = re.compile(r"[a-z][a-z0-9-]{2,24}")

if not query_terms:
    print(json.dumps({
        "corpus_size": 0,
        "anchor_categories": [],
        "mechanism_terms": [],
        "inspirations": [],
    }))
    raise SystemExit(0)

con = duckdb.connect()
con.execute("SET enable_progress_bar = false")
con.execute("SET enable_progress_bar_print = false")
pq_esc = parquet_path.replace("'", "''")
con.execute(
    "CREATE OR REPLACE VIEW papers AS "
    "SELECT paper_id, title, authors, abstract, categories, primary_category, "
    "CAST(first_version_date AS VARCHAR) AS first_version_date, "
    "COALESCE(arxiv_abs_url, 'https://arxiv.org/abs/' || paper_id) AS arxiv_url "
    f"FROM read_parquet('{pq_esc}')"
)

score_expr = " + ".join(
    f"(CASE WHEN strpos(txt, '{t}') > 0 THEN 1 ELSE 0 END)"
    for t in query_terms
)
title_expr = " + ".join(
    f"(CASE WHEN strpos(tlow, '{t}') > 0 THEN 2 ELSE 0 END)"
    for t in query_terms
)
min_hits = max(1, min(len(query_terms), 2 if len(query_terms) >= 2 else 1))
anchor_sql = f'''
WITH prep AS (
    SELECT paper_id, title, authors, abstract, categories, primary_category,
           first_version_date, arxiv_url,
           lower(coalesce(title,'')) AS tlow,
           lower(coalesce(title,'') || ' ' || coalesce(abstract,'')) AS txt
    FROM papers
)
SELECT paper_id, title, authors, abstract, categories, primary_category,
       first_version_date, arxiv_url,
       ({score_expr}) AS hit_count,
       ({title_expr}) AS title_hits
FROM prep
WHERE ({score_expr}) >= {min_hits}
ORDER BY (CASE WHEN ({score_expr}) = {len(query_terms)} THEN 1 ELSE 0 END) DESC,
         title_hits DESC, hit_count DESC, first_version_date DESC
LIMIT {max(max_results * 2, 12)}
'''
anchor_rows = con.execute(anchor_sql).fetchall()
cols = [
    "paper_id", "title", "authors", "abstract", "categories",
    "primary_category", "first_version_date", "arxiv_url", "hit_count", "title_hits",
]
anchors = [dict(zip(cols, r)) for r in anchor_rows]

anchor_ids = {a["paper_id"] for a in anchors}
anchor_fams = set()
anchor_cats = set()
anchor_authors = set()
mech_df = Counter()
qset = set(query_terms)

for a in anchors:
    pcat = (a.get("primary_category") or "").strip()
    if pcat:
        anchor_cats.add(pcat)
        anchor_fams.add(pcat.split(".")[0])
    for name in (a.get("authors") or "").split(","):
        nm = name.strip().lower()
        if len(nm) >= 4:
            anchor_authors.add(nm)
    text = f"{a.get('title') or ''} {a.get('abstract') or ''}".lower()
    seen_doc = set()
    for t in tok_re.findall(text):
        t_clean = t.strip("-")
        if len(t_clean) < 5 or t_clean in stopwords or t_clean in qset:
            continue
        if any(qt in t_clean or t_clean in qt for qt in qset if len(qt) >= 4):
            continue
        if t_clean not in seen_doc:
            seen_doc.add(t_clean)
            mech_df[t_clean] += 1

mech_terms = [t for t, _ in mech_df.most_common(14) if re.fullmatch(r"[a-z0-9-]+", t)]
total_row = con.execute("SELECT count(*) FROM papers").fetchone()
corpus_size = int(total_row[0]) if total_row else 0

if len(mech_terms) < 2 or not anchors:
    print(json.dumps({
        "corpus_size": corpus_size,
        "anchor_categories": sorted(anchor_cats),
        "mechanism_terms": mech_terms,
        "inspirations": [],
    }))
    raise SystemExit(0)

if anchor_fams:
    fam_list = ", ".join("'" + f.replace("'", "''") + "'" for f in sorted(anchor_fams))
    fam_exclude = f"split_part(coalesce(primary_category,''), '.', 1) NOT IN ({fam_list})"
else:
    fam_exclude = "1=1"

q_title_zero = " AND ".join(f"strpos(tlow, '{t}') = 0" for t in query_terms)
mech_sum = " + ".join(
    f"(CASE WHEN strpos(txt, '{m}') > 0 THEN 1 ELSE 0 END)"
    for m in mech_terms
)
min_mech = min(3, max(2, len(mech_terms) // 4))
bridge_sql = f'''
WITH prep AS (
    SELECT paper_id, title, authors, abstract, categories, primary_category,
           first_version_date, arxiv_url,
           lower(coalesce(title,'')) AS tlow,
           lower(coalesce(title,'') || ' ' || coalesce(abstract,'')) AS txt
    FROM papers
    WHERE {fam_exclude}
)
SELECT paper_id, title, authors, abstract, categories, primary_category,
       first_version_date, arxiv_url,
       ({mech_sum}) AS mech_hits
FROM prep
WHERE ({q_title_zero})
  AND ({mech_sum}) >= {min_mech}
ORDER BY mech_hits DESC, first_version_date DESC
LIMIT {max(max_results * 6, 60)}
'''
bridge_rows = con.execute(bridge_sql).fetchall()
bcols = [
    "paper_id", "title", "authors", "abstract", "categories",
    "primary_category", "first_version_date", "arxiv_url", "mech_hits",
]

inspirations = []
for r in bridge_rows:
    b = dict(zip(bcols, r))
    if b["paper_id"] in anchor_ids:
        continue
    b_authors = {
        nm.strip().lower() for nm in (b.get("authors") or "").split(",") if len(nm.strip()) >= 4
    }
    author_ov = len(anchor_authors & b_authors)
    if author_ov > 0:
        continue
    b_cats = {c.strip() for c in (b.get("categories") or "").split() if c.strip()}
    cat_ov = len(b_cats & anchor_cats)
    if cat_ov > 0:
        continue
    b_text = f"{b.get('title') or ''} {b.get('abstract') or ''}".lower()
    b_toks = {t for t in tok_re.findall(b_text) if t not in stopwords}
    q_jac = len(qset & b_toks) / max(1, len(qset | b_toks))
    shared_m = [m for m in mech_terms if m in b_text]
    frac = len(shared_m) / max(1, len(mech_terms))
    bridge_score = round(frac * (1.0 - min(0.95, q_jac * 4.0)), 6)
    date_raw = str(b.get("first_version_date") or "")
    inspirations.append({
        "paper_id": str(b["paper_id"]),
        "title": str(b["title"] or ""),
        "primary_category": str(b["primary_category"] or ""),
        "first_version_date": date_raw[:10],
        "arxiv_url": str(b["arxiv_url"] or f"https://arxiv.org/abs/{b['paper_id']}"),
        "author_overlap": 0,
        "category_overlap": 0,
        "silo_separation": 1.0,
        "jaccard": round(q_jac, 6),
        "shared_mechanisms": shared_m[:8],
        "bridge_score": bridge_score,
        "source": "arxiv_parquet",
    })
    if len(inspirations) >= max_results:
        break

inspirations.sort(key=lambda x: (-x["bridge_score"], x["jaccard"], x["paper_id"]))
print(json.dumps({
    "corpus_size": corpus_size,
    "anchor_categories": sorted(anchor_cats),
    "mechanism_terms": mech_terms,
    "inspirations": inspirations,
}))
"""


def _extract_query_terms(query: str, max_terms: int = 8) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for raw in _TOKEN_RE.findall(query.lower()):
        cleaned = _SAFE_SQL_TOK_RE.sub("", raw).strip("-")
        if len(cleaned) < 4 or cleaned in _STOPWORDS or cleaned in seen:
            continue
        seen.add(cleaned)
        terms.append(cleaned)
        if len(terms) >= max_terms:
            break
    return terms


def _default_parquet_candidates() -> list[Path]:
    cands: list[Path] = []
    for env_key in ("PINFORGE_ARXIV_PARQUET", "PINDROP_ARXIV_PARQUET"):
        env_p = os.environ.get(env_key)
        if env_p:
            cands.append(Path(env_p).expanduser())
    cands.append(
        Path.home()
        / "Documents"
        / "New project"
        / "arxiv-research"
        / "data"
        / "arxiv-complete-latest-2026-11-19.parquet"
    )
    return cands


def _default_duckdb_python_candidates() -> list[Path]:
    cands: list[Path] = []
    for env_key in ("PINFORGE_DUCKDB_PYTHON", "PINDROP_DUCKDB_PYTHON"):
        env_py = os.environ.get(env_key)
        if env_py:
            cands.append(Path(env_py).expanduser())
    cands.append(Path.home() / "Documents" / "New project" / "arxiv-research" / ".venv" / "bin" / "python")
    return cands


def _domain_anchor_family(domain: str) -> str:
    low = domain.lower()
    if any(tok in low for tok in ("qec", "quantum", "stim", "surface")):
        return "quant-ph"
    if any(tok in low for tok in ("quant", "vector", "kv", "compress", "embed")):
        return "cs"
    if any(tok in low for tok in ("optim", "rosenbrock", "continuous", "search")):
        return "math"
    return ""


def _query_builtin_catalog(
    query: str,
    query_terms: list[str],
    *,
    domain: str = "",
    max_results: int = 6,
) -> list[dict[str, Any]]:
    anchor_fam = _domain_anchor_family(domain or query)
    qset = set(query_terms) | set(_extract_query_terms(domain, max_terms=4))
    scored: list[tuple[float, dict[str, Any]]] = []
    for entry in _BUILTIN_CATALOG:
        pcat_fam = str(entry["primary_category"]).split(".")[0]
        if anchor_fam and pcat_fam == anchor_fam:
            continue
        tag_set = set(entry["domain_tags"])
        mech_set = set(entry["shared_mechanisms"])
        overlap = len(qset & (tag_set | mech_set))
        domain_bonus = 0.25 if (anchor_fam and anchor_fam in entry["excluded_families"]) else 0.0
        score = float(entry["bridge_score"]) + 0.12 * overlap + domain_bonus
        pid = str(entry["paper_id"])
        scored.append(
            (
                score,
                {
                    "paper_id": pid,
                    "title": str(entry["title"]),
                    "primary_category": str(entry["primary_category"]),
                    "first_version_date": str(entry["first_version_date"]),
                    "arxiv_url": f"https://arxiv.org/abs/{pid}",
                    "author_overlap": 0,
                    "category_overlap": 0,
                    "silo_separation": 1.0,
                    "jaccard": 0.0,
                    "shared_mechanisms": list(entry["shared_mechanisms"]),
                    "bridge_score": round(float(entry["bridge_score"]), 6),
                    "suggested_family": str(entry["suggested_family"]),
                    "source": "builtin_catalog",
                },
            )
        )
    scored.sort(key=lambda pair: (-pair[0], pair[1]["paper_id"]))
    return [item for _, item in scored[: max(1, max_results)]]


class ExteriorMechanismMiner:
    """Mine disjoint-silo cross-field mechanism inspirations for mission seeding."""

    def __init__(
        self,
        parquet_path: str | Path | None = None,
        duckdb_python: str | Path | None = None,
    ) -> None:
        self._explicit_parquet = Path(parquet_path).expanduser() if parquet_path else None
        self._explicit_duckdb_py = Path(duckdb_python).expanduser() if duckdb_python else None
        self._has_inline_duckdb = self._probe_inline_duckdb()

    @staticmethod
    def _probe_inline_duckdb() -> bool:
        try:
            import duckdb  # noqa: F401

            return True
        except ImportError:
            return False

    def resolve_parquet(self) -> Path | None:
        if self._explicit_parquet is not None:
            return self._explicit_parquet if self._explicit_parquet.is_file() else None
        for cand in _default_parquet_candidates():
            if cand.is_file():
                return cand
        return None

    def resolve_duckdb_python(self) -> Path | None:
        if self._explicit_duckdb_py is not None:
            return self._explicit_duckdb_py if self._explicit_duckdb_py.is_file() else None
        for cand in _default_duckdb_python_candidates():
            if cand.is_file():
                return cand
        return None

    def is_arxiv_available(self) -> bool:
        return (self.resolve_parquet() is not None) and (
            self._has_inline_duckdb or (self.resolve_duckdb_python() is not None)
        )

    def mine(
        self,
        query: str,
        *,
        domain: str = "",
        max_results: int = 6,
        allow_parquet: bool = True,
        timeout_s: int = 30,
    ) -> dict[str, Any]:
        """Return disjoint-silo inspirations with zero author/category overlap."""
        t0 = time.monotonic()
        capped = max(1, min(int(max_results), 30))
        query_terms = _extract_query_terms(query)
        if not query_terms and domain:
            query_terms = _extract_query_terms(domain)

        parquet_reason = "disabled"
        if allow_parquet and query_terms:
            parquet = self.resolve_parquet()
            py_bin: str | None = None
            if self._has_inline_duckdb:
                py_bin = sys.executable
            else:
                py_path = self.resolve_duckdb_python()
                if py_path is not None:
                    py_bin = str(py_path)

            if parquet is None:
                parquet_reason = "parquet_not_found"
            elif py_bin is None:
                parquet_reason = "duckdb_not_found"
            else:
                req = {
                    "parquet_path": str(parquet),
                    "query_terms": query_terms,
                    "max_results": capped,
                    "stopwords": sorted(_STOPWORDS),
                }
                try:
                    proc = subprocess.run(
                        [py_bin, "-c", _DUCKDB_WORKER_SCRIPT],
                        input=json.dumps(req),
                        text=True,
                        capture_output=True,
                        timeout=timeout_s,
                        check=False,
                    )
                    if proc.returncode == 0 and proc.stdout.strip():
                        json_line = proc.stdout.strip().splitlines()[-1]
                        data = json.loads(json_line)
                        hits = data.get("inspirations", [])
                        if hits:
                            return {
                                "status": "ok",
                                "mode": "arxiv_parquet",
                                "query": query,
                                "query_terms": query_terms,
                                "corpus_size": int(data.get("corpus_size", 0)),
                                "anchor_categories": list(data.get("anchor_categories", [])),
                                "mechanism_terms": list(data.get("mechanism_terms", [])),
                                "inspirations": hits,
                                "elapsed_s": round(time.monotonic() - t0, 4),
                            }
                        parquet_reason = "no_disjoint_parquet_bridges"
                    else:
                        err = (proc.stderr or "").strip().splitlines()[-1:] or ["unknown"]
                        parquet_reason = f"duckdb_rc_{proc.returncode}:{err[0][:120]}"
                except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
                    parquet_reason = f"duckdb_error:{type(exc).__name__}"

        fallback_hits = _query_builtin_catalog(
            query, query_terms, domain=domain, max_results=capped
        )
        return {
            "status": "ok",
            "mode": "builtin_catalog",
            "fallback_reason": parquet_reason,
            "query": query,
            "query_terms": query_terms,
            "corpus_size": len(_BUILTIN_CATALOG),
            "anchor_categories": [_domain_anchor_family(domain or query)] if domain or query else [],
            "mechanism_terms": sorted(
                {m for item in fallback_hits for m in item.get("shared_mechanisms", [])}
            )[:12],
            "inspirations": fallback_hits,
            "elapsed_s": round(time.monotonic() - t0, 4),
        }


def mine_outside_mechanisms(
    query: str,
    *,
    domain: str = "",
    max_results: int = 6,
    allow_parquet: bool = True,
    parquet_path: str | Path | None = None,
    duckdb_python: str | Path | None = None,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Convenience wrapper around ExteriorMechanismMiner.mine()."""
    miner = ExteriorMechanismMiner(parquet_path=parquet_path, duckdb_python=duckdb_python)
    return miner.mine(
        query,
        domain=domain,
        max_results=max_results,
        allow_parquet=allow_parquet,
        timeout_s=timeout_s,
    )
