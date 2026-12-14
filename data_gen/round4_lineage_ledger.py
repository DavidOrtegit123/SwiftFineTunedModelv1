"""Round 4 §2 disposition ledger for the ten ambiguous v3 lineage cases.

Read-only and offline. Follows the clearance review (Astra 6.3 Medium, 2026-12-13):

* **Attribution (proven ancestry).** A historical row is attributed to one candidate only
  when the archived conversion code rebuilds it exactly from that candidate. Names, row
  order and comment-free normalized keys are not evidence. Missing or conflicting
  evidence leaves the case open.
  - MBPP joins: `scripts/colab_phase1_data.py::build_stream1_mbpp_swift` wraps the RL
    `problem.prompt` (doc comment and case intact) in one of two user templates.
  - Context splits: `scripts/colab_round3_data.py::build_auto_context_splits` builds the
    whole child row (task text included) from its own parent.
* **Containment (contained risk).** Every candidate edge is retained whatever the
  attribution. Each standalone row and every candidate joined view is matched against all
  Round 4 SFT, RL and joined rows with the frozen `CorpusDedupIndex` defaults, and
  affected families are unioned across alternatives.

The ledger never grants clearance. It only reports blocks for Astra's containment review.
"""
from __future__ import annotations

import ast
from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from data_gen.dedup import CorpusDedupIndex
from data_gen.round4_quality import ROOT
from data_gen.round4_split import normalize_lineage_token
from data_gen.round4_v3_decision import join_paired_sft_rl
from data_gen.round4_v3_exposure_audit import (
    EXTRA_LINEAGE_KEYS,
    EXTRA_WRAPPER_PHRASES,
    _fingerprint_with_preserved_lineage,
    _strip_all_wrappers,
    normalize_export_row,
)
from eval.benchmarks import SYSTEM_PROMPT, extract_code
from scripts.augment_context_splits import extract_context_split
from scripts.colab_round2_data import format_context_prompt

LEDGER_SCHEMA_VERSION = "round4.s2.lineage_ledger.v1"
ARCHIVED_MBPP_CONVERSION = ROOT / "scripts/colab_phase1_data.py"

# Verbatim copy of `user_templates` in `build_stream1_mbpp_swift`; checked against the source.
MBPP_USER_TEMPLATES: tuple[str, ...] = (
    (
        "Complete the following Swift function.\n\n"
        "```swift\n{prompt}\n```\n\n"
        "Return only the complete Swift implementation (including the full function "
        "declaration and any needed imports or helpers) in a single ```swift code block. "
        "Do not include tests, assert statements, or example usage."
    ),
    (
        "Implement this Swift function according to its doc comment and signature:\n\n"
        "```swift\n{prompt}\n```\n\n"
        "Provide only the complete Swift code inside one ```swift fenced block."
    ),
)

R4_VIEWS: tuple[str, ...] = ("r4_sft", "r4_rl", "r4_joined")
SURVIVING_STATUSES: frozenset[str] = frozenset({"kept", "quarantined"})
BLOCKED_STATUSES: frozenset[str] = frozenset({"excluded", "blocked_v3_exposure"})
PROVEN_EDGES: frozenset[str] = frozenset({"standalone", "attributed_edge"})
SFT_SPLITS: tuple[str, ...] = ("sft_train", "sft_val")

_MISSING_PREFIXES = ("missing_", "candidate_missing_", "sft_missing_", "parent_missing")
_CONFLICT_PREFIXES = (
    "sft_copy_mismatch", "candidate_id_conflict:", "multiple_candidates_reconstruct",
    "child_copy_mismatch", "unexpected_child_copy", "parent_copy_conflict:",
    "multiple_parents_reconstruct", "occurrence_content_mismatch", "split_mismatch",
)


def _canon(row: Mapping[str, Any]) -> str:
    return json.dumps(row, sort_keys=True, ensure_ascii=False)


def _status_from_issues(issues: set[str], reconstructing: list[str]) -> tuple[str, str | None]:
    if any(i.startswith(_MISSING_PREFIXES) for i in issues):
        return "missing_evidence", None
    if any(i.startswith(_CONFLICT_PREFIXES) for i in issues):
        return "conflicting_evidence", None
    if len(reconstructing) == 1:
        return "unique", reconstructing[0]
    return "no_match", None


def load_archived_mbpp_templates(path: Path = ARCHIVED_MBPP_CONVERSION) -> tuple[str, ...]:
    """Read `user_templates` from the archived MBPP conversion without importing it."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name == "build_stream1_mbpp_swift":
            for node in ast.walk(fn):
                if (
                    isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "user_templates" for t in node.targets)
                ):
                    return tuple(ast.literal_eval(node.value))
    raise ValueError(f"user_templates not found in {path}")


def content_key_of(row: Mapping[str, Any], split: str) -> str:
    return normalize_export_row(dict(row), split=split, row_index=0)["content_key"]


# ---------------------------------------------------------------------------
# Attribution
# ---------------------------------------------------------------------------
def attribute_mbpp_sft(
    sft_rows: Sequence[Mapping[str, Any]],
    candidates: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    templates: Sequence[str] = MBPP_USER_TEMPLATES,
) -> dict[str, Any]:
    """Attribute an ID-less `mbpp_swift_verified` SFT row by exact archived reconstruction."""
    issues: set[str] = set()
    if not sft_rows:
        issues.add("missing_sft_copy")
    copies = {"count": len(sft_rows), "identical": len({_canon(r) for r in sft_rows}) <= 1}
    if not copies["identical"]:
        issues.add("sft_copy_mismatch")
    sft_user = str(sft_rows[0].get("user") or "") if sft_rows else ""
    if sft_rows and not sft_user:
        issues.add("sft_missing_user")

    out: dict[str, dict[str, Any]] = {}
    reconstructing: list[str] = []
    for cid in sorted(candidates):
        rows = list(candidates[cid])
        entry: dict[str, Any] = {
            "row_count": len(rows),
            "reconstructs_exactly": False,
            "template_index": None,
            "signature_case_exact": False,
        }
        if not rows:
            issues.add(f"missing_candidate:{cid}")
        else:
            if len({_canon(r) for r in rows}) > 1:
                issues.add(f"candidate_id_conflict:{cid}")
            prob = rows[0].get("problem")
            prompt = str(prob.get("prompt") or "") if isinstance(prob, dict) else ""
            tests = str(prob.get("tests") or "") if isinstance(prob, dict) else ""
            if not prompt.strip():
                issues.add(f"candidate_missing_prompt:{cid}")
            if not tests.strip():
                issues.add(f"candidate_missing_tests:{cid}")
            if prompt.strip() and sft_user:
                hits = [i for i, t in enumerate(templates) if t.replace("{prompt}", prompt.strip()) == sft_user]
                if hits:
                    entry["reconstructs_exactly"] = True
                    entry["template_index"] = hits[0]
                    reconstructing.append(cid)
                lines = [ln for ln in prompt.strip().splitlines() if ln.strip()]
                entry["signature_case_exact"] = bool(lines) and lines[-1].strip() in sft_user
        out[cid] = entry

    if len(reconstructing) > 1:
        issues.add("multiple_candidates_reconstruct")
    attribution, attributed = _status_from_issues(issues, reconstructing)
    return {
        "attribution": attribution,
        "attributed_id": attributed,
        "issues": sorted(issues),
        "copies": copies,
        "candidates": out,
    }


def reconstruct_context_child(parent_row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Rebuild the `auto_context_split` row the archived Round 3 code makes from a parent."""
    user, asst = parent_row.get("user"), parent_row.get("assistant")
    if not isinstance(user, str) or not isinstance(asst, str):
        return None
    split = extract_context_split(user, extract_code(asst))
    if not split:
        return None
    task, ctx, entry, sol = split
    return {
        "source": "auto_context_split",
        "category": parent_row.get("category", "general_swift"),
        "system": SYSTEM_PROMPT,
        "user": format_context_prompt(task, ctx, entry),
        "assistant": f"```swift\n{sol}\n```",
        "verified": "swiftc_context_split_no_redecl",
    }


def context_split_dedup_key(parent_row: Mapping[str, Any]) -> str | None:
    """The archived `(entry + '::' + ctx[:80]).lower()` key; only the first parent per key yields a child."""
    user, asst = parent_row.get("user"), parent_row.get("assistant")
    if not isinstance(user, str) or not isinstance(asst, str):
        return None
    split = extract_context_split(user, extract_code(asst))
    if not split:
        return None
    _task, ctx, entry, _sol = split
    return (entry + "::" + ctx[:80]).lower()


def attribute_context_child(
    child_rows: Sequence[Mapping[str, Any]],
    parents: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    expected_copies: int | None = None,
) -> dict[str, Any]:
    """Attribute an `auto_context_split` child by exact full-row reconstruction from each parent."""
    issues: set[str] = set()
    if not child_rows:
        issues.add("missing_child_copy")
    if expected_copies is not None:
        if len(child_rows) < expected_copies:
            issues.add("missing_child_copy")
        elif len(child_rows) > expected_copies:
            issues.add("unexpected_child_copy")
    copies = {"count": len(child_rows), "identical": len({_canon(r) for r in child_rows}) <= 1}
    if not copies["identical"]:
        issues.add("child_copy_mismatch")
    child = dict(child_rows[0]) if child_rows else None

    out: dict[str, dict[str, Any]] = {}
    reconstructing: list[str] = []
    for pck in sorted(parents):
        rows = list(parents[pck])
        recon = [reconstruct_context_child(r) for r in rows]
        matches = [rc is not None and child is not None and rc == child for rc in recon]
        keys = sorted({k for k in (context_split_dedup_key(r) for r in rows) if k is not None})
        if not rows:
            issues.add(f"parent_missing:{pck}")
        elif any(matches) and not all(matches):
            issues.add(f"parent_copy_conflict:{pck}")
        ok = bool(rows) and all(matches)
        if ok:
            reconstructing.append(pck)
        out[pck] = {
            "row_count": len(rows),
            "reconstructs_exactly": ok,
            "split_extractable": bool(rows) and all(rc is not None for rc in recon),
            "dedup_key": keys[0] if len(keys) == 1 else None,
        }

    if len(reconstructing) > 1:
        issues.add("multiple_parents_reconstruct")
    keys_all = [v["dedup_key"] for v in out.values()]
    shared = len(keys_all) > 1 and None not in keys_all and len(set(keys_all)) == 1
    attribution, attributed = _status_from_issues(issues, reconstructing)
    return {
        "attribution": attribution,
        "attributed_parent": attributed,
        "issues": sorted(issues),
        "copies": copies,
        "candidates": out,
        "shared_dedup_key": shared,
    }


# ---------------------------------------------------------------------------
# Containment
# ---------------------------------------------------------------------------
class Round4Index:
    """All Round 4 SFT, RL and joined rows under the frozen `CorpusDedupIndex` defaults."""

    def __init__(self, r4_sft_rows: Sequence[Mapping[str, Any]], r4_rl_rows: Sequence[Mapping[str, Any]]):
        sft, rl = [dict(r) for r in r4_sft_rows], [dict(r) for r in r4_rl_rows]
        joined = join_paired_sft_rl(sft, rl, label="Round 4")
        self.pair_count = len(joined)
        self.row_count = len(sft) + len(rl)
        self._idx = {v: CorpusDedupIndex() for v in R4_VIEWS}
        self._meta: dict[str, list[dict[str, str]]] = {v: [] for v in R4_VIEWS}
        self._lineage: dict[str, list[dict[str, str]]] = defaultdict(list)
        for view, rows in (("r4_sft", sft), ("r4_rl", rl), ("r4_joined", joined)):
            for r in sorted(rows, key=lambda x: str(x["id"])):
                meta = {"r4_id": str(r["id"]), "r4_family_id": str(r["family_id"]), "r4_track": str(r.get("track", ""))}
                self._idx[view].add_record(r, label=meta["r4_id"])
                self._meta[view].append(meta)
                if view == "r4_joined":
                    continue
                toks = {meta["r4_id"], meta["r4_family_id"]} if view == "r4_sft" else set()
                for k in EXTRA_LINEAGE_KEYS:
                    v = r.get(k)
                    if v is not None and str(v).strip():
                        toks.add(str(v).strip())
                for tok in list(toks):
                    nt = normalize_lineage_token(tok)
                    if nt:
                        toks.add(nt)
                for tok in toks:
                    if meta not in self._lineage[tok]:
                        self._lineage[tok].append(meta)
        self.family_ids = sorted({m["r4_family_id"] for m in self._meta["r4_sft"]})

    def match(
        self,
        record: Mapping[str, Any],
        *,
        label: str,
        preserved_ids: Iterable[str] = (),
        preserved_lineage: Iterable[str] = (),
        views: Sequence[str] = R4_VIEWS,
        unwrap: bool = True,
        lineage_tokens: bool = True,
    ) -> list[dict[str, str]]:
        ids, lin = set(preserved_ids), set(preserved_lineage)
        rec = dict(record)
        fps = [_fingerprint_with_preserved_lineage(rec, label=label, preserved_ids=ids, preserved_lineage=lin)]
        user = str(rec.get("user") or "")
        if unwrap and any(p in user for p in EXTRA_WRAPPER_PHRASES):
            fps.append(_fingerprint_with_preserved_lineage(
                dict(rec, user=_strip_all_wrappers(user)), label=f"{label}:unwrapped",
                preserved_ids=ids, preserved_lineage=lin,
            ))
        hits: dict[tuple[str, str, str], dict[str, str]] = {}
        for fp in fps:
            for view in views:
                for mi, reason in self._idx[view].find_matches(fp):
                    m = self._meta[view][mi]
                    hits.setdefault((m["r4_id"], view, reason), {**m, "r4_view": view, "reason": reason})
        if lineage_tokens:
            for tok in sorted(lin | ids):
                for m in self._lineage.get(tok, []):
                    reason = f"lineage_token_match:{tok}"
                    hits.setdefault((m["r4_id"], "r4_lineage", reason), {**m, "r4_view": "r4_lineage", "reason": reason})
        return [hits[k] for k in sorted(hits)]


def partition_family_hits(views: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Split affected families into proven exposure and contained risk only."""
    affected: set[str] = set()
    proven: set[str] = set()
    for v in views:
        fams = {h["r4_family_id"] for h in v.get("hits", [])}
        affected |= fams
        if v.get("edge") in PROVEN_EDGES:
            proven |= fams
    return {
        "affected_family_ids": sorted(affected),
        "proven_exposure_family_ids": sorted(proven),
        "contained_risk_only_family_ids": sorted(affected - proven),
    }


def summarize_blocks(
    affected_family_ids: Iterable[str],
    family_status: Mapping[str, Mapping[str, str]],
) -> dict[str, Any]:
    """Block every affected surviving family. Never downgrade a prior block. Unknown families fail closed."""
    affected = sorted(set(affected_family_ids))
    unknown = [f for f in affected if f not in family_status]
    if unknown:
        raise ValueError(f"Affected families without a verified status: {unknown}")
    bad = sorted({v["status"] for v in family_status.values()} - SURVIVING_STATUSES - BLOCKED_STATUSES)
    if bad:
        raise ValueError(f"Unrecognised family statuses: {bad}")
    new_blocks = [f for f in affected if family_status[f]["status"] in SURVIVING_STATUSES]
    already = [f for f in affected if family_status[f]["status"] in BLOCKED_STATUSES]

    def _counts(exclude: set[str]) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for fid, v in family_status.items():
            tr = out.setdefault(v["track"], {"kept": 0, "quarantined": 0})
            if v["status"] in SURVIVING_STATUSES and fid not in exclude:
                tr[v["status"]] += 1
        return {k: out[k] for k in sorted(out)}

    return {
        "affected_family_ids": affected,
        "new_block_family_ids": new_blocks,
        "already_blocked_family_ids": already,
        "new_blocks_by_prior_status": {
            s: [f for f in new_blocks if family_status[f]["status"] == s] for s in sorted(SURVIVING_STATUSES)
        },
        "track_counts_before": _counts(set()),
        "track_counts_after": _counts(set(new_blocks)),
    }


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------
class _Export:
    def __init__(self, export_rows: Mapping[str, Sequence[Mapping[str, Any]]]):
        self.raw = {sp: [dict(r) for r in export_rows.get(sp, [])] for sp in (*SFT_SPLITS, "rl_problems")}
        self.norm = {
            sp: [normalize_export_row(r, split=sp, row_index=i) for i, r in enumerate(rows)]
            for sp, rows in self.raw.items()
        }
        self.sft_by_ck: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for sp in SFT_SPLITS:
            for nr in self.norm[sp]:
                self.sft_by_ck[nr["content_key"]].append(nr)
        self.rl_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for nr in self.norm["rl_problems"]:
            if nr["explicit_id"]:
                self.rl_by_id[nr["explicit_id"]].append(nr)

    def raw_of(self, nr: Mapping[str, Any]) -> dict[str, Any]:
        return self.raw[nr["split"]][nr["row_index"]]


def _cluster_view(nrs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rep = nrs[0]
    ids: set[str] = set()
    lin: set[str] = set()
    for nr in nrs:
        ids.update(nr["raw_ids"])
        if nr["explicit_id"]:
            ids.add(nr["explicit_id"])
        lin.update(nr["lineage_tokens"])
    return {"record": rep["canonical_record"], "preserved_ids": sorted(ids), "preserved_lineage": sorted(lin)}


def build_joined_mbpp_view(sft_nrs: Sequence[Mapping[str, Any]], rl_nrs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The audit's §7d joined MBPP record (SFT prompt + RL prompt, SFT code, RL tests)."""
    rep, r_rep = sft_nrs[0], rl_nrs[0]
    rid = r_rep["explicit_id"]
    lin: set[str] = set()
    for nr in (*sft_nrs, *rl_nrs):
        lin.update(nr["lineage_tokens"])
    return {
        "record": {
            "id": rid,
            "source": "mbpp_swift_joined",
            "system": rep["canonical_record"]["system"],
            "user": f"{rep['user']}\n\n{r_rep['user']}".strip(),
            "assistant": rep["assistant"],
            "context": "",
            "tests": r_rep["tests"],
        },
        "preserved_ids": [rid],
        "preserved_lineage": sorted(lin),
    }


def _screen(view_id: str, view_kind: str, edge: str, payload: dict[str, Any] | None, idx: Round4Index,
            **match_kw: Any) -> dict[str, Any]:
    if payload is None:
        return {"view_id": view_id, "view_kind": view_kind, "edge": edge, "complete": False, "hits": []}
    hits = idx.match(payload["record"], label=view_id, preserved_ids=payload["preserved_ids"],
                     preserved_lineage=payload["preserved_lineage"], **match_kw)
    return {"view_id": view_id, "view_kind": view_kind, "edge": edge, "complete": True, "hits": hits}


def _mbpp_case(case: Mapping[str, Any], ex: _Export, idx: Round4Index) -> dict[str, Any]:
    ck = str(case.get("sft_content_key") or "")
    sft_nrs = sorted(ex.sft_by_ck.get(ck, []), key=lambda n: (SFT_SPLITS.index(n["split"]), n["row_index"]))
    cand_ids = sorted({str(c) for c in case.get("candidate_rl_ids", [])})
    cands = {cid: sorted(ex.rl_by_id.get(cid, []), key=lambda n: n["row_index"]) for cid in cand_ids}
    attr = attribute_mbpp_sft([ex.raw_of(n) for n in sft_nrs], {c: [ex.raw_of(n) for n in v] for c, v in cands.items()})
    issues = set(attr["issues"])
    if sft_nrs and sorted({n["split"] for n in sft_nrs}) != sorted(case.get("sft_splits", [])):
        issues.add("split_mismatch")
    if len(cand_ids) < 2:
        issues.add("fewer_than_two_candidates")

    unique = attr["attribution"] == "unique" and "split_mismatch" not in issues
    views = [_screen(f"sft_cluster:{ck[:12]}", "sft_cluster", "standalone",
                     _cluster_view(sft_nrs) if sft_nrs else None, idx)]
    edges = []
    for cid in cand_ids:
        rl_nrs = cands[cid]
        edge = ("attributed_edge" if cid == attr["attributed_id"] else "alternative_edge") if unique else "unattributed_edge"
        views.append(_screen(f"rl_candidate:{cid}", "rl_candidate", "standalone",
                             _cluster_view(rl_nrs) if rl_nrs else None, idx))
        joined = build_joined_mbpp_view(sft_nrs, rl_nrs) if (sft_nrs and rl_nrs) else None
        views.append(_screen(f"joined_mbpp:{ck[:12]}+{cid}", "joined_mbpp", edge, joined, idx))
        edges.append({"candidate": cid, "edge": edge, "retained": True})
    return {"content_key": ck, "attribution": attr, "views": views, "lineage_edges": edges, "issues": issues,
            "attributed": unique}


def _context_case(case: Mapping[str, Any], ex: _Export, idx: Round4Index) -> dict[str, Any]:
    ck = str(case.get("derived_content_key") or "")
    issues: set[str] = set()
    occ = sorted({(str(o["split"]), int(o["row_index"])) for o in case.get("derived_occurrences", [])},
                 key=lambda t: (SFT_SPLITS.index(t[0]) if t[0] in SFT_SPLITS else 9, t[1]))
    child_nrs = []
    for sp, ri in occ:
        if sp not in ex.norm or not (0 <= ri < len(ex.norm[sp])):
            issues.add(f"missing_child_occurrence:{sp}:{ri}")
            continue
        nr = ex.norm[sp][ri]
        if nr["content_key"] != ck:
            issues.add(f"occurrence_content_mismatch:{sp}:{ri}")
            continue
        child_nrs.append(nr)
    listed = set(occ)
    for nr in ex.sft_by_ck.get(ck, []):
        if (nr["split"], nr["row_index"]) not in listed:
            issues.add(f"unexpected_child_copy:{nr['split']}:{nr['row_index']}")
    pcks = sorted({str(p) for p in case.get("candidate_parent_content_keys", [])})
    parents = {p: sorted(ex.sft_by_ck.get(p, []), key=lambda n: (SFT_SPLITS.index(n["split"]), n["row_index"]))
               for p in pcks}
    attr = attribute_context_child([ex.raw_of(n) for n in child_nrs],
                                   {p: [ex.raw_of(n) for n in v] for p, v in parents.items()},
                                   expected_copies=len(occ))
    issues |= set(attr["issues"])
    if len(pcks) < 2:
        issues.add("fewer_than_two_candidates")
    unique = attr["attribution"] == "unique" and not any(i.startswith(_MISSING_PREFIXES + _CONFLICT_PREFIXES)
                                                         for i in issues)

    # Alternative children: does any other derived row equal a parent's reconstruction?
    derived_rows = {_canon(ex.raw_of(nr)): nr for nrs in ex.sft_by_ck.values() for nr in nrs if nr["is_derived"]}
    views = [_screen(f"derived_child:{ck[:12]}", "derived_child", "standalone",
                     _cluster_view(child_nrs) if child_nrs else None, idx)]
    edges = []
    for p in pcks:
        nrs = parents[p]
        edge = ("attributed_edge" if p == attr["attributed_parent"] else "alternative_edge") if unique else "unattributed_edge"
        pv = _screen(f"parent_candidate:{p[:12]}", "parent_candidate", "standalone",
                     _cluster_view(nrs) if nrs else None, idx)
        views.append(pv)
        rc = reconstruct_context_child(ex.raw_of(nrs[0])) if nrs else None
        alt = derived_rows.get(_canon(rc)) if rc is not None else None
        edges.append({
            "candidate": p,
            "edge": edge,
            "retained": True,
            "parent_hit_family_ids": sorted({h["r4_family_id"] for h in pv["hits"]}),
            "reconstruction_present_in_export": alt is not None,
            "reconstruction_content_key": alt["content_key"] if alt is not None else None,
        })
    return {"content_key": ck, "attribution": attr, "views": views, "lineage_edges": edges, "issues": issues,
            "attributed": unique}


def build_lineage_ledger(
    unresolved_matches: Sequence[Mapping[str, Any]],
    *,
    export_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    r4_index: Round4Index,
    family_status: Mapping[str, Mapping[str, str]],
) -> dict[str, Any]:
    """Build the per-case disposition ledger and the union block summary. Never clears."""
    ex = _Export(export_rows)
    unknown_r4 = sorted(set(r4_index.family_ids) - set(family_status))
    if unknown_r4:
        raise ValueError(f"Round 4 families without a verified status: {unknown_r4[:5]}")
    cases: list[dict[str, Any]] = []
    for case in unresolved_matches:
        kind = str(case.get("kind") or "")
        if kind == "ambiguous_mbpp_join":
            res = _mbpp_case(case, ex, r4_index)
        elif kind == "ambiguous_parent":
            res = _context_case(case, ex, r4_index)
        else:
            key = str(case.get("sft_content_key") or case.get("derived_content_key") or _canon(case))
            res = {"content_key": key, "attribution": None, "views": [], "lineage_edges": [],
                   "issues": {"unsupported_case_kind"}, "attributed": False}
        views = sorted(res["views"], key=lambda v: v["view_id"])
        complete = bool(views) and all(v["complete"] for v in views)
        part = partition_family_hits(views)
        cases.append({
            "case_key": f"{kind}:{res['content_key']}",
            "kind": kind,
            "content_key": res["content_key"],
            "attribution": res["attribution"],
            "lineage_edges": sorted(res["lineage_edges"], key=lambda e: e["candidate"]),
            "views": views,
            "comparisons_complete": complete,
            **part,
            "issues": sorted(res["issues"]),
            "open": not (res["attributed"] and complete),
        })
    cases.sort(key=lambda c: c["case_key"])

    affected = sorted({f for c in cases for f in c["affected_family_ids"]})
    proven = sorted({f for c in cases for f in c["proven_exposure_family_ids"]})
    blocks = summarize_blocks(affected, family_status)
    attributed_to: dict[str, list[str]] = defaultdict(list)
    for c in cases:
        if c["kind"] == "ambiguous_mbpp_join" and c["attribution"] and c["attribution"]["attributed_id"]:
            attributed_to[c["attribution"]["attributed_id"]].append(c["content_key"])
    all_cands = sorted({e["candidate"] for c in cases if c["kind"] == "ambiguous_mbpp_join" for e in c["lineage_edges"]})
    return {
        "schema_version": LEDGER_SCHEMA_VERSION,
        "clearance_granted": False,
        "round4_index": {"rows": r4_index.row_count, "pairs": r4_index.pair_count,
                         "families": len(r4_index.family_ids)},
        "cases": cases,
        "summary": {
            "case_count": len(cases),
            "open_case_count": sum(c["open"] for c in cases),
            "attributed_case_count": sum(1 for c in cases if c["attribution"] and c["attribution"]["attribution"] == "unique"),
            "incomplete_comparison_case_count": sum(not c["comparisons_complete"] for c in cases),
            "proven_exposure_family_ids": proven,
            "contained_risk_only_family_ids": sorted(set(affected) - set(proven)),
            "mbpp_sft_clusters_by_attributed_rl_id": {
                cid: sorted(attributed_to.get(cid, [])) for cid in all_cands
            },
            **blocks,
        },
    }
