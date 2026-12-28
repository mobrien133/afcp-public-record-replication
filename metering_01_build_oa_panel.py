#!/usr/bin/env python3
r"""
metering_01_build_oa_panel.py - Metering article, stage 1: office-action event panel
with examiner-of-record, built directly from the USPTO ODP Patent File Wrapper JSON.

PURPOSE
    Build the office-action-level dataset the production-incentive (metering) study needs:
    one row per mapped prosecution event (non-final, final, allowance, RCE, abandonment,
    advisory action, restriction, interview), carrying the EXAMINER OF RECORD, the art
    unit, the event date, and application covariates. This is the atom the FY2010 count
    reform and AFCP 2.0 designs aggregate from.

WHY A FRESH BUILD (not the existing oa_allrej CSV)
    oa_allrej*.csv is the ODP Office Action Rejections product: rejection-filtered,
    CTNF/CTFR only, and it carries NO examiner field. The same-examiner control this
    study wants must come from the full file wrapper, whose eventDataBag holds the full
    prosecution timeline and whose applicationMetaData holds the examiner. Same source
    and parser core as Essays 1-3 (01_ingest_filewrapper.py); a schema-path fix never
    propagates past this file.

SAME SOURCE AS THE ESSAYS (READ IN PLACE, NO UNZIP)
    <indir> holds the 2001-2010, 2011-2020, 2021-2026 file-wrapper archives as *.zip
    (e.g. E:\Storage\Google Drive\Dissertation\bulk). This script reads the json
    members straight out of each zip; do NOT unzip them (the uncompressed json is many
    times larger and need not touch disk). A loose 20YY.json is also accepted if present.
    Each json member is a single top-level object:
        {"count": N, "patentFileWrapperDataBag": [ {...record...} ]}
    Records are streamed with a raw_decode cursor over the zip member (memory-bounded).

TWO DESIGN REALITIES, STATED NOT BURIED
    1. EXAMINER OF RECORD, NOT PER-ACTION. The file wrapper gives one examinerNameText
       per application, not an examiner stamp per event. The same-examiner control is
       therefore an examiner-of-record fixed effect: it holds constant who owns the case
       and identifies within an examiner's caseload across the reform. Case reassignment
       is a small, documentable source of noise; no per-event examiner field is known to
       exist, and --schema-probe reports whether one does.
    2. EXAMINER KEY SOURCE. A stable numeric examiner id is UNCONFIRMED in the bulk file
       wrapper. examinerNameText IS confirmed. resolve_examiner() prefers an id if the
       probe finds one and falls back to a normalized name key, logging which it used.
       A name key is unique for the large majority of examiners; combined with art unit
       it is a sound within-examiner control. examiner_key_source is written per row so
       the caveat is auditable downstream.

VERIFY FIRST (the make-or-break data question), run --schema-probe BEFORE a full run
    eventDataBag sub-field names (eventCode / eventDescriptionText / eventDate) and the
    exact action codes for allowance / RCE / abandonment / advisory are NOT enumerated in
    the ODP query spec. --schema-probe N dumps, for the first N records per file: the raw
    eventDataBag, every examiner-related field found, and a (code -> description) tally so
    the action map is locked from real data. Action typing uses the human-readable
    eventDescriptionText as the AUTHORITY (keyword map) and the event code only as a
    fallback; CTNF/CTFR are the only codes confirmed so far (from oa_allrej). Everything
    unmapped is written as action_type="other" with its raw code+description, so nothing
    is silently dropped and the audit log shows exactly what to add to the map.

OUTPUTS (in --outdir, default ./metering_out)
    oa_events_panel.csv    one row per mapped prosecution event:
                           app_num, source_year, filing_date, art_unit, examiner_key,
                           examiner_key_source, entity_size, is_software, is_ai,
                           primary_cpc, status_code, fitf, event_date, event_code,
                           event_desc, action_type
    event_code_audit.log   (event_code, sample description) -> count, and action_type
                           totals; the ground truth for locking the action map
    field_resolution.log   candidate path that resolved each field (or UNRESOLVED)
    ingest.log             per-file timing, scanned/kept counts
    checkpoint.json        resume state (completed files); re-run skips them

STAGE 2 (separate script) aggregates oa_events_panel.csv to examiner x art-unit x period
    cells, freezes the pre-2009-09-30 RCE-intensity dose, and runs the dose-response DiD.

SCOPE
    The file wrapper covers applications FILED from Jan 2001. Office actions MAILED in the
    FY2010 window (2008-2012) are therefore near-complete for the filed-2001+ population;
    the only gap is the thin tail of pre-2001 applications still live after 2008, which is
    documented, not corrected. Identification ends at the close of 2024 (the Jan-2025
    administration bundle is out of scope).

USAGE (reads the zips in place; point --indir at the folder that holds them)
    python metering_01_build_oa_panel.py --self-test
        # planted-effect harness (sequential + parallel), no data needed

    python metering_01_build_oa_panel.py --indir "E:\Storage\Google Drive\Dissertation\bulk" --schema-probe 8
        # LOCK eventDataBag keys + examiner id/name + action map on real data FIRST

    python metering_01_build_oa_panel.py --indir "E:\Storage\Google Drive\Dissertation\bulk" --outdir "E:\Storage\Google Drive\Dissertation\metering_out" --jobs 8
        # full build; --jobs N runs one worker per member (independent) and merges
        # shards, so wall time approaches the slowest single member, not the sum.
        # Omit --jobs (or --jobs 1) for the sequential path.

PARALLELISM AND RESUME
    --jobs N writes one headerless shard per member (oa_events_panel.part_<label>.csv),
    then byte-merges them into oa_events_panel.csv. checkpoint.json records completed
    members; an interrupted run resumes and reuses finished shards. To force a clean
    full rebuild (e.g. after changing the action map), delete checkpoint.json and any
    part_*.csv in --outdir first. Shards may be deleted after a successful merge.
"""

import argparse
import csv
import datetime as dt
import glob
import io
import json
import logging
import os
import re
import sys
import tempfile
import time
import zipfile
from collections import Counter, defaultdict

# --- classification baskets (identical to the Essay pipelines) ---------------
SOFTWARE_BASKET = {"G06F", "G06N", "G06Q", "H04L"}
AI_SUBCLASS = "G06N"
SMALL_LIKE = {"SMALL", "MICRO", "SMALL ENTITY", "MICRO ENTITY"}
LARGE_LIKE = {"UNDISCOUNTED", "REGULAR", "REGULAR UNDISCOUNTED", "LARGE"}

# --- action taxonomy ----------------------------------------------------------
# Description keywords are the AUTHORITY (human-readable, stable across code drift).
# Order matters: the first matching rule wins, so "non-final" is tested before "final".
DESC_RULES = [
    ("non_final",    ("NON-FINAL REJECTION", "NONFINAL REJECTION", "NON FINAL REJECTION")),
    ("final",        ("FINAL REJECTION",)),
    ("allowance",    ("NOTICE OF ALLOWANCE", "NOTICE OF ALLOWABILITY")),
    ("rce",          ("REQUEST FOR CONTINUED EXAMINATION", "CONTINUED EXAMINATION")),
    ("abandonment",  ("ABAND",)),   # matches "Abandonment" and abbreviated "Aband."
    ("advisory",     ("ADVISORY ACTION",)),
    ("restriction",  ("RESTRICTION", "ELECTION")),
    ("interview",    ("INTERVIEW SUMMARY", "EXAMINER INITIATED INTERVIEW")),
]
# Event-code fallback. CTNF/CTFR are CONFIRMED from oa_allrej. The rest are UNCONFIRMED
# candidates the schema probe validates; description typing normally fires before this.
CODE_MAP = {
    "CTNF": "non_final",   # confirmed
    "CTFR": "final",       # confirmed
    # --- UNCONFIRMED candidates; --schema-probe locks the real strings ---
    "MCTNF": "non_final", "MCTFR": "final",
    "CTAV": "advisory", "CTRS": "restriction",
    "RCEX": "rce", "EXIN": "interview",
    "N/=.": "allowance", "MN/=.": "allowance", "NOA": "allowance",
    "ABN": "abandonment", "MABN": "abandonment", "EXAB": "abandonment",
}

# After-final / AFCP family. Confirmed codes from the --grep diagnostic. Mapped by CODE
# (not description) and checked BEFORE the applicant-response guard, because A.NE's
# description begins "Response after Final Action" and would otherwise be dropped.
#   A.NE = plain after-final response (the non-AFCP control group)
#   RAFC = applicant's AFCP request (take-up)
#   AFAC = examiner spent AFCP consideration time; AFNE = declined (amendment too
#   extensive); AFIR = improper request.  M-prefixed = mailed twin (is_mail=1).
AFTER_FINAL_CODE_MAP = {
    "A.NE": "after_final_response", "MA.NE": "after_final_response",
    "RAFC": "afcp_request", "MRAFC": "afcp_request",
    "AFAC": "afcp_considered", "MAFAC": "afcp_considered",
    "AFNE": "afcp_declined", "MAFNE": "afcp_declined",
    "AFIR": "afcp_improper", "MAFIR": "afcp_improper",
}

# --- ordered candidate paths relative to the file-wrapper record --------------
# dig() auto-descends single-element lists, so "applicationMetaData.x" also reaches [0].x
# The applicationMetaData paths below are CONFIRMED (Essay 1 field_resolution.log).
PATHS = {
    "app_num":     ["applicationNumberText",
                    "applicationMetaData.applicationNumberText"],
    "filing_date": ["applicationMetaData.filingDate",
                    "applicationMetaData.effectiveFilingDate", "filingDate"],
    "art_unit":    ["applicationMetaData.groupArtUnitNumber"],
    "cpc_bag":     ["applicationMetaData.cpcClassificationBag",
                    "applicationMetaData.cpcClassification", "cpcClassificationBag"],
    "entity":      ["applicationMetaData.entityStatusData.businessEntityStatusCategory",
                    "applicationMetaData.businessEntityStatusCategory",
                    "businessEntityStatusCategory"],
    "status_code": ["applicationMetaData.applicationStatusCode",
                    "applicationMetaData.applicationStatusDescriptionText"],
    "fitf":        ["applicationMetaData.firstInventorToFileIndicator"],
    # --- examiner. examinerNameText CONFIRMED; id candidates UNCONFIRMED (probe). ---
    "examiner_id": ["applicationMetaData.examinerEmployeeNumber",
                    "applicationMetaData.examinerNumber",
                    "applicationMetaData.primaryExaminerEmployeeNumber",
                    "examinerEmployeeNumber"],
    "examiner_name": ["applicationMetaData.examinerNameText",
                      "examinerNameText"],
    # --- event history. eventDataBag CONFIRMED present; sub-fields via candidates. ---
    "event_bag":   ["eventDataBag",
                    "applicationMetaData.eventDataBag",
                    "patentFileWrapperData.eventDataBag",
                    "transactionHistoryDataBag", "prosecutionHistoryDataBag"],
}
# Per-event candidate keys (resolved once against the real bag by the probe).
EVENT_CODE_KEYS = ("eventCode", "caseActionCode", "code", "eventTypeCode")
EVENT_DESC_KEYS = ("eventDescriptionText", "caseActionDescriptionText",
                   "eventDescription", "description")
EVENT_DATE_KEYS = ("eventDate", "recordedDate", "eventRecordedDate", "date")

OUT_COLUMNS = ["app_num", "source_year", "filing_date", "art_unit", "examiner_key",
               "examiner_key_source", "entity_size", "is_software", "is_ai",
               "primary_cpc", "status_code", "fitf", "event_date", "event_code",
               "event_desc", "action_type", "is_mail"]


# -----------------------------------------------------------------------------
# Generic helpers (parser core reused from 01_ingest_filewrapper.py)
# -----------------------------------------------------------------------------
def dig(obj, dotted):
    """Walk a dotted path; auto-descend single-element lists. None if absent."""
    cur = obj
    for part in dotted.split("."):
        if isinstance(cur, list):
            cur = cur[0] if cur else None
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


def resolve(record, field, resolved_log):
    """First candidate path yielding a non-empty value; remember which resolved."""
    for path in PATHS[field]:
        val = dig(record, path)
        if val not in (None, "", [], {}):
            resolved_log.setdefault(field, path)
            return val
    return None


def resolve_bag(record, field, resolved_log):
    """Like resolve() but returns the raw value even if it is a list (event bag)."""
    for path in PATHS[field]:
        cur = record
        ok = True
        for part in path.split("."):
            if isinstance(cur, list):
                cur = cur[0] if cur else None
            if not isinstance(cur, dict):
                ok = False
                break
            cur = cur.get(part)
        if ok and cur:
            resolved_log.setdefault(field, path)
            return cur
    return None


def first_key(d, keys):
    for k in keys:
        if isinstance(d, dict) and d.get(k) not in (None, "", [], {}):
            return d[k]
    return None


def parse_date(raw):
    """Return a date from YYYY-MM-DD or YYYYMMDD, else None."""
    if not raw:
        return None
    s = str(raw).strip()
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", s) or re.match(r"^(\d{4})(\d{2})(\d{2})", s)
    if m:
        try:
            return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    return None


def cpc_subclasses(cpc_bag):
    """Normalize a CPC bag (strings or dicts) to a set of 4-char subclasses."""
    subs = set()
    if not cpc_bag:
        return subs
    items = cpc_bag if isinstance(cpc_bag, list) else [cpc_bag]
    for it in items:
        sym = None
        if isinstance(it, str):
            sym = it
        elif isinstance(it, dict):
            for k in ("cpcSymbolText", "symbolText", "classificationSymbolText",
                      "cpcClassificationSymbolText", "symbol"):
                if it.get(k):
                    sym = it[k]
                    break
        if sym:
            s = re.sub(r"\s+", "", str(sym)).upper()
            if len(s) >= 4:
                subs.add(s[:4])
    return subs


def primary_cpc(cpc_bag):
    if not cpc_bag:
        return ""
    items = cpc_bag if isinstance(cpc_bag, list) else [cpc_bag]
    primary = None
    for it in items:
        if isinstance(it, dict):
            flag = str(it.get("classificationValueCode")
                       or it.get("cpcClassificationValueCode") or "").upper()
            if flag in ("I", "PRIMARY", "INVENTIVE", "F"):
                primary = it
                break
    target = primary if primary is not None else items[0]
    subs = cpc_subclasses([target])
    return sorted(subs)[0] if subs else ""


def map_entity(raw):
    if raw is None:
        return "unknown"
    v = str(raw).strip().upper()
    if v in SMALL_LIKE:
        return "small"
    if v in LARGE_LIKE:
        return "large"
    return "unknown"


def normalize_name_key(name):
    """Uppercase, collapse whitespace/punctuation: a stable-ish examiner name key."""
    return re.sub(r"[^A-Z0-9]+", "_", str(name).strip().upper()).strip("_")


def resolve_examiner(record, resolved_log):
    """Prefer a stable id if present; else a normalized name key. Return (key, source)."""
    eid = resolve(record, "examiner_id", resolved_log)
    if eid not in (None, ""):
        return str(eid).strip(), "id"
    ename = resolve(record, "examiner_name", resolved_log)
    if ename not in (None, ""):
        return normalize_name_key(ename), "name"
    return "", "none"


def is_mail_event(desc):
    """1 if this is the clerical 'Mail ...' twin of an action (dated a few days after
    the examiner's own action record). Every office action appears twice in
    eventDataBag: the action (CTNF, dated when the examiner completes it) and its
    mailed twin (MCTNF, 'Mail Non-Final Rejection'). Stage 2 keeps one convention;
    default recommendation is is_mail == 0 (the examiner action, matching oa_allrej's
    CTNF/CTFR document codes). Timing is immaterial: the pair is days apart."""
    return int(str(desc or "").strip().upper().startswith("MAIL "))


def action_type(code, desc):
    """Description-first action typing; event code as fallback; else 'other'."""
    d = str(desc or "").upper()
    c = str(code or "").strip().upper()
    # After-final / AFCP family first (by code): some carry "Response ..." descriptions
    # that the guard below would otherwise drop.
    if c in AFTER_FINAL_CODE_MAP:
        return AFTER_FINAL_CODE_MAP[c]
    # Applicant papers are not examiner output actions. Guard so that
    # "Response to Election / Restriction" is not miscounted as a restriction.
    if d.startswith("RESPONSE"):
        return "other"
    for label, needles in DESC_RULES:
        if any(n in d for n in needles):
            return label
    return CODE_MAP.get(c, "other")


def iter_records(fh, chunk_chars=1 << 20):
    """Stream record objects from an ODP bulk file wrapper (raw_decode cursor)."""
    dec = json.JSONDecoder()
    skip = " \t\r\n,"
    key = '"patentFileWrapperDataBag"'
    buf = fh.read(chunk_chars)
    while key not in buf and len(buf) < (8 << 20):
        more = fh.read(chunk_chars)
        if not more:
            break
        buf += more
    if key in buf:
        k = buf.index(key) + len(key)
        while "[" not in buf[k:]:
            more = fh.read(chunk_chars)
            if not more:
                break
            buf += more
        pos = buf.index("[", k) + 1
    else:
        pos = 0
        while pos < len(buf) and buf[pos] in " \t\r\n":
            pos += 1
        if pos < len(buf) and buf[pos] == "[":
            pos += 1
    while True:
        while pos < len(buf) and buf[pos] in skip:
            pos += 1
        if pos >= len(buf):
            chunk = fh.read(chunk_chars)
            if not chunk:
                return
            buf = buf[pos:] + chunk
            pos = 0
            continue
        if buf[pos] == "]":
            return
        try:
            obj, end = dec.raw_decode(buf, pos)
        except json.JSONDecodeError:
            chunk = fh.read(chunk_chars)
            if not chunk:
                return
            buf = buf[pos:] + chunk
            pos = 0
            continue
        yield obj
        pos = end
        if pos > chunk_chars:
            buf = buf[pos:]
            pos = 0


def to_record(obj):
    if isinstance(obj, dict) and ("applicationMetaData" in obj
                                  or "applicationNumberText" in obj):
        return obj
    return None


# -----------------------------------------------------------------------------
# Input discovery: loose 20YY.json OR json members inside *.zip (read in place)
# -----------------------------------------------------------------------------
def discover_sources(indir):
    """Return [(label, zip_path_or_None, member_or_path)] for every json input.

    Reads json members straight out of *.zip so the 15-30 GB archives never have
    to be unzipped. A loose 20YY.json (already extracted) is still accepted.
    label is the checkpoint/provenance key, unique per member.
    """
    sources = []
    for p in sorted(glob.glob(os.path.join(indir, "20[0-9][0-9].json"))):
        sources.append((os.path.basename(p), None, p))
    for zp in sorted(glob.glob(os.path.join(indir, "*.zip"))):
        try:
            with zipfile.ZipFile(zp) as zf:
                members = [m for m in zf.namelist() if m.lower().endswith(".json")]
        except zipfile.BadZipFile:
            continue
        for m in members:
            sources.append((f"{os.path.basename(zp)}::{m}", zp, m))
    return sources


def open_source_text(zip_path, member):
    """Return a UTF-8 text stream for a source, whether loose or inside a zip.

    For a zip member the ZipFile handle is stashed on the wrapper so it is not
    closed while streaming; close the returned object when done.
    """
    if zip_path is None:
        return open(member, "r", encoding="utf-8")
    zf = zipfile.ZipFile(zip_path)
    txt = io.TextIOWrapper(zf.open(member, "r"), encoding="utf-8")
    txt._owner_zip = zf  # keep a reference so the archive stays open while reading
    return txt


def flatten(obj, prefix=""):
    """Yield (path, sample_value) pairs for schema probing."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(obj, list):
        yield from (flatten(obj[0], f"{prefix}[0]") if obj else iter(()))
    else:
        s = str(obj)
        yield prefix, (s[:60] + "...") if len(s) > 60 else s


def iter_events(record, resolved_log):
    """Yield (code, desc, date_str) per prosecution event, tolerant to sub-field names."""
    bag = resolve_bag(record, "event_bag", resolved_log)
    if not bag:
        return
    items = bag if isinstance(bag, list) else [bag]
    for e in items:
        if not isinstance(e, dict):
            continue
        code = first_key(e, EVENT_CODE_KEYS)
        desc = first_key(e, EVENT_DESC_KEYS)
        date = first_key(e, EVENT_DATE_KEYS)
        yield (str(code or "").strip(), str(desc or "").strip(),
               str(date or "").strip()[:10])


# -----------------------------------------------------------------------------
# Schema probe (extends the generic dump with an event + examiner view)
# -----------------------------------------------------------------------------
def grep_events(sources, pattern, cap, outdir, log):
    """Find which event codes carry a description matching PATTERN. Purpose: locate
    codes that action_type currently sends to 'other' (e.g. AFCP requests, after-final
    amendments) so they can be added to the map. Writes grep_hits.txt."""
    rx = re.compile(pattern, re.IGNORECASE)
    code_hits = Counter()
    code_sample = {}
    resolved_log = {}
    total = 0
    for label, zip_path, member in sources:
        fh = open_source_text(zip_path, member)
        seen = 0
        try:
            for obj in iter_records(fh):
                rec = to_record(obj)
                if rec is None:
                    continue
                seen += 1
                for code, desc, edate in iter_events(rec, resolved_log):
                    if desc and rx.search(desc):
                        code_hits[code] += 1
                        code_sample.setdefault(code, desc[:90])
                        total += 1
                if cap and seen >= cap:
                    break
        finally:
            fh.close()
        log.info("  %s: %d matching events so far", label, total)
    path = os.path.join(outdir, "grep_hits.txt")
    with open(path, "w", encoding="utf-8") as out:
        out.write(f"pattern: {pattern}   (cap = {cap or 'all'} records/member)\n")
        out.write(f"total matching events: {total:,}\n\n")
        out.write(f"{'count':>13}  {'code':<12}  sample description\n")
        for code, k in code_hits.most_common():
            out.write(f"{k:>13,}  {code:<12}  {code_sample.get(code, '')}\n")
    log.info("Wrote %s (%d distinct codes match)", path, len(code_hits))


def schema_probe(sources, n, outdir, log):
    path = os.path.join(outdir, "schema_probe.txt")
    code_tally = Counter()
    examiner_paths = Counter()
    resolved_log = {}
    with open(path, "w", encoding="utf-8") as out:
        for label, zip_path, member in sources:
            out.write(f"\n===== {label} (first {n} records) =====\n")
            fh = open_source_text(zip_path, member)
            try:
                shown = 0
                for obj in iter_records(fh):
                    rec = to_record(obj)
                    if rec is None:
                        continue
                    out.write(f"\n--- record {shown + 1} ---\n")
                    for p, v in flatten(rec):
                        if "EXAMINER" in p.upper():
                            examiner_paths[p] += 1
                        if any(t in p for t in ("event", "Event", "transaction",
                                                "Transaction", "prosecution")):
                            out.write(f"[event-path] {p} = {v}\n")
                    # examiner resolution on this record
                    ekey, esrc = resolve_examiner(rec, resolved_log)
                    out.write(f"[examiner] key={ekey!r} source={esrc}\n")
                    # event bag dump + action typing
                    evs = list(iter_events(rec, resolved_log))
                    out.write(f"[eventDataBag n={len(evs)}]\n")
                    for code, desc, date in evs[:40]:
                        at = action_type(code, desc)
                        code_tally[(code, at)] += 1
                        out.write(f"    {date}  {code:<8}  {at:<12}  {desc[:50]}\n")
                    shown += 1
                    if shown >= n:
                        break
            finally:
                fh.close()
        out.write("\n===== (event_code, action_type) tally across probed records =====\n")
        for (code, at), k in code_tally.most_common():
            out.write(f"{code:<10} {at:<12} {k}\n")
        out.write("\n===== examiner-related field paths seen =====\n")
        for p, k in examiner_paths.most_common():
            out.write(f"{p}: {k}\n")
        out.write("\nLOCK the action map: every (code, 'other') row above whose "
                  "description names a real action should be added to CODE_MAP or "
                  "DESC_RULES before the full run.\n")
    log.info("Schema probe written to %s (confirm eventDataBag keys, examiner id/name, "
             "and the action map)", path)


# -----------------------------------------------------------------------------
# One record -> action rows (shared by the sequential and parallel builders)
# -----------------------------------------------------------------------------
def record_rows(rec, year, resolved_log):
    """Yield (action_type, event_code, row_dict) for each dated event in a record.
    App-level fields are resolved once; the event loop reuses them."""
    app_num = resolve(rec, "app_num", resolved_log)
    art_unit = resolve(rec, "art_unit", resolved_log) or ""
    fd = parse_date(resolve(rec, "filing_date", resolved_log))
    entity = map_entity(resolve(rec, "entity", resolved_log))
    subs = cpc_subclasses(resolve(rec, "cpc_bag", resolved_log))
    is_sw = int(bool(subs & SOFTWARE_BASKET))
    is_ai = int(AI_SUBCLASS in subs)
    pcpc = primary_cpc(resolve(rec, "cpc_bag", resolved_log))
    status = resolve(rec, "status_code", resolved_log) or ""
    fitf = resolve(rec, "fitf", resolved_log) or ""
    ekey, esrc = resolve_examiner(rec, resolved_log)
    for code, desc, edate in iter_events(rec, resolved_log):
        if not edate:
            continue
        at = action_type(code, desc)
        yield at, code, {
            "app_num": app_num,
            "source_year": year,
            "filing_date": fd.isoformat() if fd else "",
            "art_unit": art_unit,
            "examiner_key": ekey,
            "examiner_key_source": esrc,
            "entity_size": entity,
            "is_software": is_sw,
            "is_ai": is_ai,
            "primary_cpc": pcpc,
            "status_code": status,
            "fitf": fitf,
            "event_date": edate,
            "event_code": code,
            "event_desc": desc[:120],
            "action_type": at,
            "is_mail": is_mail_event(desc),
        }


def _shard_path(outdir, label):
    safe = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")
    return os.path.join(outdir, f"oa_events_panel.part_{safe}.csv")


def process_one_source(source, outdir, keep_other):
    """Stream one source into its own headerless shard CSV. Returns a summary dict
    with per-source counters. Top-level and picklable so it runs under a Pool."""
    label, zip_path, member = source
    m = re.search(r"(20\d\d)", label)
    year = m.group(1) if m else ""
    resolved_log, code_tally, action_tally = {}, Counter(), Counter()
    scanned = kept = 0
    t0 = time.time()
    shard = _shard_path(outdir, label)
    fh = open_source_text(zip_path, member)
    try:
        with open(shard, "w", newline="", encoding="utf-8") as sf:
            writer = csv.DictWriter(sf, fieldnames=OUT_COLUMNS)
            for obj in iter_records(fh):
                rec = to_record(obj)
                if rec is None:
                    continue
                scanned += 1
                for at, code, row in record_rows(rec, year, resolved_log):
                    code_tally[(code, at)] += 1
                    action_tally[at] += 1
                    if at == "other" and not keep_other:
                        continue
                    writer.writerow(row)
                    kept += 1
    finally:
        fh.close()
    return {"label": label, "shard": shard, "scanned": scanned, "kept": kept,
            "seconds": time.time() - t0, "code_tally": code_tally,
            "action_tally": action_tally, "resolved_log": resolved_log}


def _write_side_logs(outdir, resolved_log, code_tally, action_tally):
    with open(os.path.join(outdir, "field_resolution.log"), "w", encoding="utf-8") as fr:
        for field in PATHS:
            fr.write(f"{field}: {resolved_log.get(field, 'NEVER RESOLVED')}\n")
    with open(os.path.join(outdir, "event_code_audit.log"), "w", encoding="utf-8") as ca:
        ca.write("=== action_type totals ===\n")
        for at, k in action_tally.most_common():
            ca.write(f"{at}: {k:,}\n")
        ca.write("\n=== (event_code, action_type) -> count ===\n")
        for (code, at), k in code_tally.most_common():
            ca.write(f"{code:<12} {at:<12} {k:,}\n")
        ca.write("\nNote: every office action appears twice in eventDataBag (the "
                 "examiner action, e.g. CTNF, and its mailed twin, e.g. MCTNF). Rows "
                 "carry is_mail; stage 2 keeps one convention (recommended is_mail==0).\n")
        ca.write("\nEvery (code, 'other') whose description names a real action should be "
                 "added to the map, then re-run.\n")


def merge_shards(outdir, labels, log):
    """Byte-concatenate the per-source shards into oa_events_panel.csv (header once)."""
    out_path = os.path.join(outdir, "oa_events_panel.csv")
    header = ",".join(OUT_COLUMNS) + "\r\n"
    with open(out_path, "w", encoding="utf-8", newline="") as out:
        out.write(header)
        for label in labels:
            shard = _shard_path(outdir, label)
            if not os.path.exists(shard):
                continue
            with open(shard, "r", encoding="utf-8") as sf:
                for line in sf:
                    out.write(line)
    log.info("Merged %d shard(s) into %s", len(labels), out_path)


# -----------------------------------------------------------------------------
# Full build
# -----------------------------------------------------------------------------
def build(sources, outdir, log, keep_other=False):
    ckpt_path = os.path.join(outdir, "checkpoint.json")
    done = set()
    if os.path.exists(ckpt_path):
        done = set(json.load(open(ckpt_path)).get("completed", []))
    out_path = os.path.join(outdir, "oa_events_panel.csv")
    write_header = not os.path.exists(out_path)
    resolved_log = {}
    code_tally = Counter()
    action_tally = Counter()

    with open(out_path, "a", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=OUT_COLUMNS)
        if write_header:
            writer.writeheader()
        for label, zip_path, member in sources:
            name = label
            if name in done:
                log.info("SKIP %s (checkpoint)", name)
                continue
            m = re.search(r"(20\d\d)", name)
            year = m.group(1) if m else ""
            t0, scanned, kept = time.time(), 0, 0
            fh = open_source_text(zip_path, member)
            try:
                for obj in iter_records(fh):
                    rec = to_record(obj)
                    if rec is None:
                        continue
                    scanned += 1
                    if scanned % 50000 == 0:
                        sys.stderr.write(
                            f"\r{name}: scanned {scanned:,} events {kept:,} "
                            f"({time.time() - t0:.0f}s)")
                        sys.stderr.flush()

                    for at, code, row in record_rows(rec, year, resolved_log):
                        code_tally[(code, at)] += 1
                        action_tally[at] += 1
                        if at == "other" and not keep_other:
                            continue   # raw stream is mostly fee/docket/address noise
                        writer.writerow(row)
                        kept += 1
            finally:
                fh.close()
            log.info("%s: scanned=%d events_written=%d (%.1fs)",
                     name, scanned, kept, time.time() - t0)
            sys.stderr.write(f"\r{name}: scanned {scanned:,} events {kept:,}  done\n")
            sys.stderr.flush()
            done.add(name)
            json.dump({"completed": sorted(done)}, open(ckpt_path, "w"))

    _write_side_logs(outdir, resolved_log, code_tally, action_tally)
    log.info("Done. oa_events_panel.csv ready; READ event_code_audit.log + "
             "field_resolution.log before trusting stage 2.")


# -----------------------------------------------------------------------------
# Parallel build: one worker per source (member), shards merged at the end
# -----------------------------------------------------------------------------
def build_parallel(sources, outdir, log, jobs, keep_other=False):
    """Process members concurrently (they are independent), each to its own shard,
    then byte-merge. Wall time approaches the slowest single member. Resumable:
    completed labels are checkpointed and their shards reused on re-run."""
    import multiprocessing as mp

    ckpt_path = os.path.join(outdir, "checkpoint.json")
    done = set()
    if os.path.exists(ckpt_path):
        done = set(json.load(open(ckpt_path)).get("completed", []))

    todo = [s for s in sources if s[0] not in done
            or not os.path.exists(_shard_path(outdir, s[0]))]
    for s in sources:
        if s[0] in done and os.path.exists(_shard_path(outdir, s[0])):
            log.info("SKIP %s (checkpoint + shard present)", s[0])

    resolved_log, code_tally, action_tally = {}, Counter(), Counter()
    jobs = max(1, min(jobs, len(todo))) if todo else 1
    log.info("Parallel build: %d worker(s) over %d member(s)", jobs, len(todo))

    if todo:
        with mp.Pool(processes=jobs) as pool:
            results = [pool.apply_async(process_one_source, (s, outdir, keep_other))
                       for s in todo]
            for r in results:
                res = r.get()
                log.info("%s: scanned=%d events_written=%d (%.1fs)",
                         res["label"], res["scanned"], res["kept"], res["seconds"])
                code_tally.update(res["code_tally"])
                action_tally.update(res["action_tally"])
                for k, v in res["resolved_log"].items():
                    resolved_log.setdefault(k, v)
                done.add(res["label"])
                json.dump({"completed": sorted(done)}, open(ckpt_path, "w"))

    # merge every shard we have for the requested sources, in the given order
    merge_shards(outdir, [s[0] for s in sources], log)

    # side logs: if this run skipped everything (all cached), tallies are empty,
    # so only overwrite them when we actually processed members this run
    if todo:
        _write_side_logs(outdir, resolved_log, code_tally, action_tally)
    log.info("Done (parallel). oa_events_panel.csv ready; READ event_code_audit.log + "
             "field_resolution.log before trusting stage 2.")


# -----------------------------------------------------------------------------
# Self-test: planted events, assert the extractor recovers them
# -----------------------------------------------------------------------------
def self_test(log):
    planted = {
        "count": 2,
        "patentFileWrapperDataBag": [
            {
                "applicationNumberText": "10000001",
                "applicationMetaData": {
                    "filingDate": "2007-03-01",
                    "groupArtUnitNumber": "2168",
                    "examinerNameText": "SMITH, JOHN Q",
                    "entityStatusData": {"businessEntityStatusCategory": "Small"},
                    "cpcClassificationBag": ["G06F  16/00"],
                    "applicationStatusCode": "150",
                    "firstInventorToFileIndicator": "N",
                },
                "eventDataBag": [
                    {"eventCode": "CTNF", "eventDescriptionText": "Non-Final Rejection",
                     "eventDate": "2008-06-10"},
                    {"eventCode": "CTFR", "eventDescriptionText": "Final Rejection",
                     "eventDate": "2009-01-15"},
                    {"eventCode": "RCEX",
                     "eventDescriptionText": "Request for Continued Examination (RCE)",
                     "eventDate": "2009-04-20"},
                    {"eventCode": "N/=.", "eventDescriptionText": "Notice of Allowance",
                     "eventDate": "2010-08-01"},
                ],
            },
            {
                "applicationNumberText": "10000002",
                "applicationMetaData": {
                    "filingDate": "2006-11-01",
                    "groupArtUnitNumber": "1793",
                    "examinerNameText": "DOE, JANE",
                    "entityStatusData": {"businessEntityStatusCategory": "Undiscounted"},
                    "cpcClassificationBag": ["A61K  31/00"],
                    "applicationStatusCode": "161",
                },
                "eventDataBag": [
                    {"eventCode": "CTNF", "eventDescriptionText": "Non-Final Rejection",
                     "eventDate": "2008-02-02"},
                    {"eventCode": "CTAV", "eventDescriptionText": "Advisory Action",
                     "eventDate": "2008-09-09"},
                    {"eventCode": "ABN", "eventDescriptionText":
                     "Abandonment for Failure to Respond", "eventDate": "2009-03-03"},
                ],
            },
        ],
    }
    tmp = tempfile.mkdtemp(prefix="metering_selftest_")
    fp = os.path.join(tmp, "2099.json")
    with open(fp, "w", encoding="utf-8") as f:
        json.dump(planted, f)
    # exercise both code paths: a loose json source and a zipped json source
    zp = os.path.join(tmp, "planted_archive.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("2098.json", json.dumps(planted))
    build([("2099.json", None, fp), ("planted_archive.zip::2098.json", zp, "2098.json")],
          tmp, log)

    # unit checks for the two probe-driven fixes
    assert is_mail_event("Mail Non-Final Rejection") == 1
    assert is_mail_event("Non-Final Rejection") == 0
    assert action_type("MCTNF", "Mail Non-Final Rejection") == "non_final"
    assert action_type("ELC.", "Response to Election / Restriction") == "other"
    assert action_type("ABN2", "Aband. for Failure to Respond to O. A.") == "abandonment"
    assert action_type("MABN2", "Mail Abandonment for Failure to Respond") == "abandonment"
    assert action_type("A.NE", "Response after Final Action") == "after_final_response"
    assert action_type("RAFC", "PILOT- Request for After Final Consideration "
                       "Program") == "afcp_request"
    assert action_type("AFAC", "After Final Consideration Program Additional "
                       "Consideration and/or updated search") == "afcp_considered"
    assert action_type("AFNE", "After Final Consideration Program Amendment too "
                       "Extensive") == "afcp_declined"
    assert action_type("CTRS", "Requirement for Restriction/Election") == "restriction"
    log.info("  self-test unit checks (is_mail, response guard): OK")

    rows = list(csv.DictReader(open(os.path.join(tmp, "oa_events_panel.csv"),
                                    encoding="utf-8")))
    tally = Counter(r["action_type"] for r in rows)
    # each planted action appears once per source; two sources (loose + zip) => x2
    expected = {"non_final": 4, "final": 2, "rce": 2, "allowance": 2,
                "advisory": 2, "abandonment": 2}
    ok = True
    for k, v in expected.items():
        got = tally.get(k, 0)
        status = "OK" if got == v else "FAIL"
        if got != v:
            ok = False
        log.info("  self-test %-12s expected=%d got=%d [%s]", k, v, got, status)
    src = {r["examiner_key_source"] for r in rows}
    log.info("  self-test examiner_key_source values: %s (expect {'name'})", src)
    ent = {r["entity_size"] for r in rows}
    sw = {r["is_software"] for r in rows}
    log.info("  self-test entity_size=%s is_software=%s", ent, sw)
    # exercise the parallel path (shard + merge) and confirm identical action counts
    tmp2 = tempfile.mkdtemp(prefix="metering_selftest_par_")
    build_parallel([("2099.json", None, fp),
                    ("planted_archive.zip::2098.json", zp, "2098.json")],
                   tmp2, log, jobs=2)
    prows = list(csv.DictReader(open(os.path.join(tmp2, "oa_events_panel.csv"),
                                     encoding="utf-8")))
    ptally = Counter(r["action_type"] for r in prows)
    par_ok = all(ptally.get(k, 0) == v for k, v in expected.items())
    log.info("  self-test parallel(jobs=2) action counts match sequential: %s", par_ok)

    if ok and src == {"name"} and par_ok:
        log.info("SELF-TEST PASSED")
    else:
        log.error("SELF-TEST FAILED (see rows above)")
        sys.exit(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--indir", default=".")
    ap.add_argument("--outdir", default="./metering_out")
    ap.add_argument("--schema-probe", type=int, default=0, metavar="N",
                    help="Dump events + examiner fields of first N records/file, then exit.")
    ap.add_argument("--self-test", action="store_true",
                    help="Run the planted-effect harness, then exit.")
    ap.add_argument("--keep-other", action="store_true",
                    help="Also write action_type=='other' rows (fee/docket/address "
                         "noise). Default off; everything is still tallied in the audit.")
    ap.add_argument("--jobs", type=int, default=1, metavar="N",
                    help="Parallel workers, one member per worker (independent). N>1 "
                         "shards then merges; wall time approaches the slowest member.")
    ap.add_argument("--grep", default=None, metavar="REGEX",
                    help="Diagnostic: tally event CODES whose description matches REGEX "
                         "(case-insensitive), then exit. e.g. --grep \"AFTER FINAL|AFCP\"")
    ap.add_argument("--grep-cap", type=int, default=0, metavar="N",
                    help="Records per member to scan in --grep mode (0 = all).")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    log = logging.getLogger("metering_oa")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(os.path.join(args.outdir, "ingest.log"))
    fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(sh)

    if args.self_test:
        self_test(log)
        return

    sources = discover_sources(args.indir)
    if not sources:
        log.error("No 20YY.json files or *.zip archives in %s. Point --indir at the "
                  "folder holding the file-wrapper zips (no need to unzip them).",
                  args.indir)
        sys.exit(1)
    log.info("Found %d json source(s): %s", len(sources),
             ", ".join(lbl for lbl, _, _ in sources))

    if args.grep:
        grep_events(sources, args.grep, args.grep_cap, args.outdir, log)
    elif args.schema_probe > 0:
        schema_probe(sources, args.schema_probe, args.outdir, log)
    elif args.jobs > 1:
        build_parallel(sources, args.outdir, log, args.jobs, keep_other=args.keep_other)
    else:
        build(sources, args.outdir, log, keep_other=args.keep_other)


if __name__ == "__main__":
    main()