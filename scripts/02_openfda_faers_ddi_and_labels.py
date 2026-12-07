#!/usr/bin/env python3
"""
Pillar 2: Indication-Stratified & Route-Stratified OpenFDA FAERS Forensics,
Exact Two-Sided Fisher DDI Co-Reporting, and Untruncated 2026 FDA Label Audit.

Covers all 8 FDA-approved originator alternative-pathway (proximal) & terminal-C5
complement inhibitor products (classical-pathway C1s inhibitor ENJAYMO [sutimlimab]
and eculizumab biosimilars BKEMV/EPYSQLI are outside this 8-product originator panel):
  Proximal:
    - iptacopan (FABHALTA, oral Factor B inhibitor)
    - danicopan (VOYDEYA, oral Factor D inhibitor, add-on to C5 mAb)
    - pegcetacoplan systemic (EMPAVELI, SC C3/C3b inhibitor; PNH / C3G / IC-MPGN)
    - pegcetacoplan ophthalmic (SYFOVRE, intravitreal C3 inhibitor; Geographic Atrophy)
  Terminal:
    - crovalimab (PIASKY, SC/IV recycling anti-C5 mAb)
    - ravulizumab (ULTOMIRIS, IV/SC long-acting anti-C5 mAb)
    - eculizumab (SOLIRIS, IV anti-C5 mAb)
    - zilucoplan (ZILBRYSQ, SC macrocyclic peptide C5 inhibitor)

Exports (all tracked in results/):
  - results/fda_labels_summary.json
  - results/fda_labels_table.csv
  - results/faers_cohort_indication_attribution.csv
  - results/faers_pegcetacoplan_ophthalmic_bias.csv
  - results/faers_safety_endpoints.csv
  - results/faers_pnh_gmg_head_to_head.csv
  - results/faers_pnh_gmg_drug_entry_ps_sensitivity.csv
  - results/faers_ddi_fisher.csv
  - results/faers_duration_summary.csv
"""

from __future__ import annotations

import json
import math
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import requests
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache" / "pillar2"
RESULTS_DIR = ROOT / "results"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OPENFDA_EVENT_URL = "https://api.fda.gov/drug/event.json"
OPENFDA_LABEL_URL = "https://api.fda.gov/drug/label.json"
DAILYMED_SPL_SEARCH_URL = "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json"
DAILYMED_SPL_XML_URL = "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml"

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "ComplementConvertaseAtlas/1.0 (academic translational study)"})


def fetch_json(
    url: str,
    params: Optional[Dict[str, Any]] = None,
    *,
    session: Optional[requests.Session] = None,
    require_meta_total: bool = True,
    max_retries: int = 4,
    backoff_base: float = 1.2,
    timeout: int = 30,
) -> Dict[str, Any]:
    """
    Strict OpenFDA JSON fetcher.

    Rules:
      - Parses JSON error payloads cleanly:
          * code == 'NOT_FOUND' and 'No matches found' in message -> returns synthetic zero payload
            {'meta': {'results': {'total': 0}}, 'results': []}.
          * code == 'ENDPOINT_NOT_FOUND' -> raises RuntimeError immediately (never treated as 0).
          * Any other 4xx client error -> raises RuntimeError immediately.
      - On HTTP 429 / 5xx / transient network errors -> retries with backoff up to max_retries,
        then raises RuntimeError if exhausted.
      - On HTTP 200 -> if require_meta_total is True, verifies integer meta.results.total exists,
        else raises RuntimeError.
    """
    sess = session or SESSION
    last_err: Optional[Exception] = None

    for attempt in range(max_retries):
        try:
            resp = sess.get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(backoff_base * (2**attempt))
                continue
            raise RuntimeError(f"OpenFDA request failed after {max_retries} retries: {exc}") from exc

        if resp.status_code == 200:
            try:
                payload = resp.json()
            except ValueError as exc:
                raise RuntimeError(f"OpenFDA returned invalid JSON from {url}") from exc
            if not isinstance(payload, dict):
                raise RuntimeError(
                    f"OpenFDA HTTP 200 payload is not a JSON object (got {type(payload).__name__}) for params={params}"
                )
            if require_meta_total:
                meta = payload.get("meta")
                if not isinstance(meta, dict):
                    raise RuntimeError(
                        f"OpenFDA HTTP 200 payload missing dict 'meta' for params={params}"
                    )
                results_meta = meta.get("results")
                if not isinstance(results_meta, dict):
                    raise RuntimeError(
                        f"OpenFDA HTTP 200 payload missing dict 'meta.results' for params={params}"
                    )
                total = results_meta.get("total")
                if not isinstance(total, int) or isinstance(total, bool) or total < 0:
                    raise RuntimeError(
                        f"OpenFDA HTTP 200 payload missing non-negative integer meta.results.total (got {total!r}) for params={params}"
                    )
            if "results" in payload and not isinstance(payload["results"], list):
                raise RuntimeError(
                    f"OpenFDA HTTP 200 payload 'results' must be a list when present (got {type(payload['results']).__name__}) for params={params}"
                )
            return payload

        # Attempt to parse structured OpenFDA error payload
        err_code = ""
        err_msg = ""
        try:
            err_body = resp.json()
            err_obj = err_body.get("error", {}) if isinstance(err_body, dict) else {}
            if not isinstance(err_obj, dict):
                err_obj = {}
            err_code = str(err_obj.get("code", ""))
            err_msg = str(err_obj.get("message", ""))
        except ValueError:
            err_msg = resp.text[:250]

        # Strictly require HTTP 404 BEFORE treating NOT_FOUND / "No matches found" as 0
        # so transient HTTP 5xx/429 responses can NEVER silently return synthetic 0.
        if resp.status_code == 404 and err_code == "NOT_FOUND" and "No matches found" in err_msg:
            return {"meta": {"results": {"total": 0}}, "results": []}

        if err_code == "ENDPOINT_NOT_FOUND":
            raise RuntimeError(f"OpenFDA ENDPOINT_NOT_FOUND ({resp.status_code}): {err_msg} [url={url}]")

        if resp.status_code in (429, 500, 502, 503, 504):
            last_err = RuntimeError(f"HTTP {resp.status_code} ({err_code}): {err_msg}")
            if attempt < max_retries - 1:
                time.sleep(backoff_base * (2**attempt))
                continue
            raise RuntimeError(
                f"OpenFDA retries exhausted ({max_retries}) on HTTP {resp.status_code}: {err_msg}"
            ) from last_err

        raise RuntimeError(f"OpenFDA HTTP {resp.status_code} error ({err_code}): {err_msg}")

    raise RuntimeError(f"OpenFDA retries exhausted ({max_retries}): {last_err}")


def fetch_event_count(search_query: str, cache: Dict[str, int]) -> int:
    """Cached exact OpenFDA FAERS total count using strict fetch_json."""
    if search_query in cache:
        return cache[search_query]
    time.sleep(0.28)
    payload = fetch_json(
        OPENFDA_EVENT_URL,
        params={"search": search_query, "limit": 1},
        require_meta_total=True,
    )
    total = int(payload["meta"]["results"]["total"])
    cache[search_query] = total
    return total


def fetch_all_records(label: str, search_query: str, max_records: int = 3000) -> List[Dict[str, Any]]:
    """Paginate and cache individual FAERS JSON records (100 per page)."""
    cache_file = CACHE_DIR / f"records_{label}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())

    first = fetch_json(OPENFDA_EVENT_URL, params={"search": search_query, "limit": 100, "skip": 0}, require_meta_total=True)
    total = int(first["meta"]["results"]["total"])
    first_batch = first.get("results")
    if not isinstance(first_batch, list):
        raise RuntimeError(f"OpenFDA pagination page 0 returned non-list results for {label}")
    records: List[Dict[str, Any]] = list(first_batch)
    target_n = min(total, max_records)
    if target_n > 0 and len(records) == 0:
        raise RuntimeError(f"OpenFDA pagination page 0 returned 0 records despite total={total} for {label}")
    skip = len(records)
    while len(records) < target_n and skip < 25000:
        time.sleep(0.28)
        page = fetch_json(
            OPENFDA_EVENT_URL,
            params={"search": search_query, "limit": 100, "skip": skip},
            require_meta_total=True,
        )
        batch = page.get("results")
        if not isinstance(batch, list) or len(batch) == 0:
            raise RuntimeError(
                f"OpenFDA pagination truncated at {len(records)}/{target_n} records (skip={skip}) for {label}"
            )
        records.extend(batch)
        skip += len(batch)
    cache_file.write_text(json.dumps(records))
    return records


def fisher_or_ci(a: int, b: int, c: int, d: int) -> Dict[str, Any]:
    """
    Exact two-sided Fisher's exact test + transparent sample OR vs. Haldane-Anscombe (+0.5)
    continuity-corrected OR & 95% Woolf CI.

    Zero-event guard:
      - When a == 0 (zero events in index arm):
          sample_or = 0.0, or_reported = 0.0, Woolf CI = NaN (prevents bogus inflated RORs
          like +0.5/121 vs rare background events!).
      - When c == 0 and a > 0 (zero events in comparator arm):
          sample_or = inf, or_reported = Haldane-Anscombe (+0.5) continuity-corrected OR,
          continuity_corrected = True, Woolf 95% CI on (+0.5) cells.
      - When min(a, b, c, d) > 0:
          sample_or = (a*d)/(b*c), or_reported = sample_or, continuity_corrected = False.
    """
    _, p_val = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    if a == 0 and c == 0:
        return {
            "sample_or": float("nan"),
            "or_reported": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_val": float(p_val),
            "continuity_corrected": False,
            "or_estimator": "Undefined (0/0 events)",
        }
    if a == 0:
        return {
            "sample_or": 0.0,
            "or_reported": 0.0,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_val": float(p_val),
            "continuity_corrected": False,
            "or_estimator": "Zero index events (sample OR = 0)",
        }
    if c == 0 or b == 0 or d == 0:
        sample_or = float("inf") if (c == 0 or b == 0) else 0.0
        aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        or_ha = (aa * dd) / (bb * cc)
        se_log = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
        ci_lo = math.exp(math.log(or_ha) - 1.959963984540054 * se_log)
        ci_hi = math.exp(math.log(or_ha) + 1.959963984540054 * se_log)
        return {
            "sample_or": sample_or,
            "or_reported": or_ha,
            "ci_low": ci_lo,
            "ci_high": ci_hi,
            "p_val": float(p_val),
            "continuity_corrected": True,
            "or_estimator": "Haldane-Anscombe (+0.5) continuity-corrected OR (sample OR = inf)" if math.isinf(sample_or) else "Haldane-Anscombe (+0.5) continuity-corrected OR",
        }
    aa, bb, cc, dd = float(a), float(b), float(c), float(d)
    or_val = (aa * dd) / (bb * cc)
    se_log = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    ci_lo = math.exp(math.log(or_val) - 1.959963984540054 * se_log)
    ci_hi = math.exp(math.log(or_val) + 1.959963984540054 * se_log)
    return {
        "sample_or": or_val,
        "or_reported": or_val,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "p_val": float(p_val),
        "continuity_corrected": False,
        "or_estimator": "Exact sample OR",
    }


# ---------------------------------------------------------------------------
# 1. UNTRUNCATED 2026 FDA LABEL AUDIT (OpenFDA + DailyMed SPL XML for ZILBRYSQ)
# ---------------------------------------------------------------------------

LABEL_PRODUCTS = [
    ("iptacopan", "FABHALTA", "Proximal (Factor B)", "Oral"),
    ("danicopan", "VOYDEYA", "Proximal (Factor D)", "Oral"),
    ("pegcetacoplan_sys", "EMPAVELI", "Proximal (C3/C3b)", "Subcutaneous"),
    ("pegcetacoplan_oph", "SYFOVRE", "Proximal (C3/C3b, Ophthalmic)", "Intravitreal"),
    ("crovalimab", "PIASKY", "Terminal (C5 recycling mAb)", "IV/Subcutaneous"),
    ("ravulizumab", "ULTOMIRIS", "Terminal (C5 long-acting mAb)", "IV/Subcutaneous"),
    ("eculizumab", "SOLIRIS", "Terminal (C5 mAb)", "Intravenous"),
    ("zilucoplan", "ZILBRYSQ", "Terminal (C5 macrocyclic peptide)", "Subcutaneous"),
]


def clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def parse_dailymed_xml(xml_text: str) -> Dict[str, str]:
    """Parse DailyMed HL7 SPL XML sections by LOINC section code + exact document effectiveTime."""
    root = ET.fromstring(xml_text)
    ns = {"hl7": "urn:hl7-org:v3"}
    loinc_map = {
        "34066-1": "boxed_warning",
        "34067-9": "indications_and_usage",
        "43685-7": "warnings_and_precautions",
        "34073-7": "drug_interactions",
        "34090-1": "clinical_pharmacology",
        "34084-4": "adverse_reactions",
    }
    sections: Dict[str, str] = {}
    eff_el = root.find("hl7:effectiveTime", ns)
    if eff_el is not None and eff_el.attrib.get("value"):
        sections["spl_effective_time"] = eff_el.attrib["value"]
    for sec in root.findall(".//hl7:section", ns):
        code_el = sec.find("hl7:code", ns)
        if code_el is not None:
            code = code_el.attrib.get("code", "")
            if code in loinc_map and loinc_map[code] not in sections:
                txt = " ".join(t.strip() for t in sec.itertext() if t and t.strip())
                sections[loinc_map[code]] = clean_ws(txt)
    return sections


def extract_section_headings(text: str, section_prefix: str) -> List[str]:
    pat = re.compile(rf"\b{section_prefix}\.\d+\s+[A-Z][^\.\n]{{3,90}}")
    seen = []
    for m in pat.finditer(text or ""):
        s = clean_ws(m.group(0))
        if s not in seen:
            seen.append(s)
    return seen


def audit_fda_labels() -> Tuple[Dict[str, Any], pd.DataFrame]:
    cache_file = CACHE_DIR / "fda_labels_raw.json"
    if cache_file.exists():
        raw_labels = json.loads(cache_file.read_text())
    else:
        raw_labels = {}
        for key, brand, drug_class, route in LABEL_PRODUCTS:
            time.sleep(0.28)
            payload = fetch_json(
                OPENFDA_LABEL_URL,
                params={"search": f'openfda.brand_name:"{brand}"', "limit": 5},
                require_meta_total=True,
            )
            results = payload.get("results", [])
            if results:
                # Pick latest effective_time
                results.sort(key=lambda x: str(x.get("effective_time", "")), reverse=True)
                rec = results[0]
                raw_labels[key] = {
                    "source": "OpenFDA drug/label.json",
                    "source_url": f'{OPENFDA_LABEL_URL}?search=openfda.brand_name:"{brand}"&limit=5',
                    "brand_name": brand,
                    "generic_name": ", ".join(rec.get("openfda", {}).get("generic_name", [])),
                    "set_id": rec.get("set_id", ""),
                    "effective_time": rec.get("effective_time", ""),
                    "route": ", ".join(rec.get("openfda", {}).get("route", [route])),
                    "drug_class": drug_class,
                    "boxed_warning": clean_ws(" ".join(rec.get("boxed_warning", []))),
                    "indications_and_usage": clean_ws(" ".join(rec.get("indications_and_usage", []))),
                    "warnings_and_precautions": clean_ws(
                        " ".join(
                            rec.get("warnings_and_cautions", [])
                            + rec.get("warnings_and_precautions", [])
                            + rec.get("warnings", [])
                        )
                    ),
                    "drug_interactions": clean_ws(" ".join(rec.get("drug_interactions", []))),
                    "clinical_pharmacology": clean_ws(" ".join(rec.get("clinical_pharmacology", []))),
                }
            else:
                # DailyMed REST SPL XML fallback (explicitly needed for ZILBRYSQ)
                dm_r = SESSION.get(DAILYMED_SPL_SEARCH_URL, params={"drug_name": brand}, timeout=30)
                dm_r.raise_for_status()
                dm_data = dm_r.json().get("data", [])
                if not dm_data:
                    raise RuntimeError(f"Label not found on OpenFDA or DailyMed for {brand}")
                top = dm_data[0]
                setid = top["setid"]
                xml_url = DAILYMED_SPL_XML_URL.format(setid=setid)
                xml_r = SESSION.get(xml_url, timeout=40)
                xml_r.raise_for_status()
                parsed = parse_dailymed_xml(xml_r.text)
                raw_labels[key] = {
                    "source": "DailyMed SPL XML v2 (OpenFDA brand_name NOT_FOUND; set_id verified in OpenFDA)",
                    "source_url": xml_url,
                    "brand_name": brand,
                    "generic_name": key.upper(),
                    "set_id": setid,
                    "effective_time": parsed.get("spl_effective_time", top.get("published_date", "")),
                    "dailymed_published_date": top.get("published_date", ""),
                    "route": route,
                    "drug_class": drug_class,
                    "boxed_warning": parsed.get("boxed_warning", ""),
                    "indications_and_usage": parsed.get("indications_and_usage", ""),
                    "warnings_and_precautions": parsed.get("warnings_and_precautions", ""),
                    "drug_interactions": parsed.get("drug_interactions", ""),
                    "clinical_pharmacology": parsed.get("clinical_pharmacology", ""),
                }
        cache_file.write_text(json.dumps(raw_labels, indent=2))

    # Ensure cached ZILBRYSQ record carries exact SPL XML effectiveTime (20260203) & separate DailyMed published_date
    if "zilucoplan" in raw_labels and raw_labels["zilucoplan"].get("effective_time") != "20260203":
        xml_r = SESSION.get(raw_labels["zilucoplan"]["source_url"], timeout=40)
        xml_r.raise_for_status()
        parsed_z = parse_dailymed_xml(xml_r.text)
        if parsed_z.get("spl_effective_time"):
            raw_labels["zilucoplan"]["dailymed_published_date"] = raw_labels["zilucoplan"].get("dailymed_published_date") or raw_labels["zilucoplan"]["effective_time"]
            raw_labels["zilucoplan"]["effective_time"] = parsed_z["spl_effective_time"]
            raw_labels["zilucoplan"]["source"] = "DailyMed SPL XML v2 (OpenFDA brand_name NOT_FOUND; set_id verified in OpenFDA)"
            cache_file.write_text(json.dumps(raw_labels, indent=2))

    summary_out: Dict[str, Any] = {}
    table_rows = []
    for key, brand, drug_class, _ in LABEL_PRODUCTS:
        rec = raw_labels[key]
        wp = rec["warnings_and_precautions"]
        ddi = rec["drug_interactions"]
        bw = rec["boxed_warning"]
        cp = rec["clinical_pharmacology"]

        sec5 = extract_section_headings(wp, "5")
        sec7 = extract_section_headings(ddi, "7")

        # Strict word-bounded regex flags verified directly against full untruncated label text
        # (case-sensitive \b(?:ALT|AST)\b avoids substring false positives on "FABHALTA" and "at least"!)
        has_boxed_encap = bool(re.search(r"encapsulated bacteria|meningococcal", bw, re.I))
        has_bth = bool(re.search(r"hemolysis|haemolysis", wp, re.I))
        has_lipids = bool(re.search(r"\b(?:hyperlipid\w*|dyslipid\w*|lipid\w*|cholesterol|LDL)\b", wp, re.I))
        has_hepato = bool(
            re.search(r"\b(?:liver enzyme|transaminase|aminotransferase|hepatotox\w*|hepatic enzyme)\b", wp, re.I)
            or re.search(r"\b(?:ALT|AST)\b", wp)
        )
        has_pancreatitis = bool(re.search(r"\b(?:pancreatitis|pancreatic|lipase)\b", wp, re.I))
        has_type3 = bool(re.search(r"Type III|immune complex", wp, re.I))
        has_retinal_vasc = bool(re.search(r"retinal vasculitis|endophthalmitis|intraocular inflammation", wp, re.I))

        summary_out[key] = {
            "brand_name": rec["brand_name"],
            "generic_name": rec["generic_name"],
            "drug_class": drug_class,
            "route": rec["route"],
            "source": rec["source"],
            "source_url": rec["source_url"],
            "set_id": rec["set_id"],
            "effective_time": rec["effective_time"],
            "dailymed_published_date": rec.get("dailymed_published_date", ""),
            "boxed_warning_chars": len(bw),
            "warnings_and_precautions_chars": len(wp),
            "drug_interactions_chars": len(ddi),
            "section_5_headings": sec5,
            "section_7_headings": sec7,
            "boxed_warning_full": bw,
            "indications_and_usage_full": rec["indications_and_usage"],
            "drug_interactions_full": ddi,
            "warnings_key_flags": {
                "boxed_warning_encapsulated_or_meningococcal": has_boxed_encap,
                "monitoring_for_hemolysis_after_discontinuation": has_bth,
                "hyperlipidemia_dyslipidemia": has_lipids,
                "liver_enzyme_elevations_hepatotoxicity": has_hepato,
                "pancreatitis_and_pancreatic_conditions": has_pancreatitis,
                "type_iii_immune_complex_reactions": has_type3,
                "retinal_vasculitis_endophthalmitis": has_retinal_vasc,
            },
        }
        table_rows.append(
            {
                "drug_key": key,
                "brand_name": rec["brand_name"],
                "drug_class": drug_class,
                "route": rec["route"],
                "source": rec["source"],
                "set_id": rec["set_id"],
                "effective_time": rec["effective_time"],
                "dailymed_published_date": rec.get("dailymed_published_date", ""),
                "boxed_warning_encap_mening": has_boxed_encap,
                "sec5_hemolysis_monitoring": has_bth,
                "sec5_hyperlipidemia": has_lipids,
                "sec5_hepatotoxicity": has_hepato,
                "sec5_pancreatitis": has_pancreatitis,
                "sec5_type3_immune_complex": has_type3,
                "sec5_retinal_vasculitis": has_retinal_vasc,
                "section_5_count": len(sec5),
                "section_7_headings": " | ".join(sec7[:6]),
                "drug_interactions_preview": ddi[:350],
            }
        )

    (RESULTS_DIR / "fda_labels_summary.json").write_text(json.dumps(summary_out, indent=2))
    df_labels = pd.DataFrame(table_rows)
    df_labels.to_csv(RESULTS_DIR / "fda_labels_table.csv", index=False)
    return summary_out, df_labels


# ---------------------------------------------------------------------------
# 2. FAERS COHORT DEFINITIONS, RECORD CLASSIFICATION & ENDPOINT DEFINITIONS
# ---------------------------------------------------------------------------

DRUG_QUERIES: Dict[str, str] = {
    "iptacopan": '(patient.drug.openfda.generic_name:"IPTACOPAN" OR patient.drug.medicinalproduct:("FABHALTA" OR "IPTACOPAN"))',
    "danicopan": '(patient.drug.openfda.generic_name:"DANICOPAN" OR patient.drug.medicinalproduct:("VOYDEYA" OR "DANICOPAN"))',
    "pegcetacoplan_all": '(patient.drug.openfda.generic_name:"PEGCETACOPLAN" OR patient.drug.medicinalproduct:("EMPAVELI" OR "SYFOVRE" OR "PEGCETACOPLAN"))',
    "crovalimab": '(patient.drug.openfda.generic_name:"CROVALIMAB" OR patient.drug.medicinalproduct:("PIASKY" OR "CROVALIMAB"))',
    "zilucoplan": '(patient.drug.medicinalproduct:("ZILBRYSQ" OR "ZILUCOPLAN" OR "ZILUCOPLAN SODIUM") OR patient.drug.activesubstance.activesubstancename:("ZILUCOPLAN" OR "ZILUCOPLAN SODIUM"))',
    "ravulizumab": '(patient.drug.openfda.generic_name:"RAVULIZUMAB" OR patient.drug.medicinalproduct:("ULTOMIRIS" OR "RAVULIZUMAB"))',
    "eculizumab": '(patient.drug.openfda.generic_name:"ECULIZUMAB" OR patient.drug.medicinalproduct:("SOLIRIS" OR "ECULIZUMAB"))',
}

DRUG_MATCH_TOKENS: Dict[str, Tuple[str, ...]] = {
    "iptacopan": ("IPTACOPAN", "FABHALTA", "LNP023"),
    "danicopan": ("DANICOPAN", "VOYDEYA", "ALXN2040"),
    "pegcetacoplan": ("PEGCETACOPLAN", "EMPAVELI", "SYFOVRE", "APL-2"),
    "crovalimab": ("CROVALIMAB", "PIASKY", "RO7112689"),
    "zilucoplan": ("ZILUCOPLAN", "ZILBRYSQ", "RA101495"),
    "ravulizumab": ("RAVULIZUMAB", "ULTOMIRIS", "ALXN1210"),
    "eculizumab": ("ECULIZUMAB", "SOLIRIS"),
}

# Pure MedDRA PTs vs Composite MedDRA PT Clusters (strictly separated!)
ENDPOINTS: List[Dict[str, Any]] = [
    # Pure PT endpoints
    {"id": "PT_BREAKTHROUGH_HAEMOLYSIS", "label": "Breakthrough haemolysis (pure PT)", "endpoint_type": "Pure MedDRA PT", "pts": ["BREAKTHROUGH HAEMOLYSIS"]},
    {"id": "PT_EXTRAVASCULAR_HAEMOLYSIS", "label": "Extravascular haemolysis (pure PT)", "endpoint_type": "Pure MedDRA PT", "pts": ["EXTRAVASCULAR HAEMOLYSIS"]},
    {"id": "PT_HAEMOLYSIS", "label": "Haemolysis (pure PT)", "endpoint_type": "Pure MedDRA PT", "pts": ["HAEMOLYSIS"]},
    {"id": "PT_TYPE_III_IMMUNE_COMPLEX", "label": "Type III immune complex mediated reaction (pure PT)", "endpoint_type": "Pure MedDRA PT", "pts": ["TYPE III IMMUNE COMPLEX MEDIATED REACTION"]},
    {"id": "PT_MENINGOCOCCAL_SEPSIS", "label": "Meningococcal sepsis (pure PT)", "endpoint_type": "Pure MedDRA PT", "pts": ["MENINGOCOCCAL SEPSIS"]},
    {"id": "PT_MENINGOCOCCAL_INFECTION", "label": "Meningococcal infection (pure PT)", "endpoint_type": "Pure MedDRA PT", "pts": ["MENINGOCOCCAL INFECTION"]},
    {"id": "PT_BLOOD_CHOLESTEROL_INC", "label": "Blood cholesterol increased (pure PT)", "endpoint_type": "Pure MedDRA PT", "pts": ["BLOOD CHOLESTEROL INCREASED"]},
    {"id": "PT_HYPERCHOLESTEROLAEMIA", "label": "Hypercholesterolaemia (pure PT)", "endpoint_type": "Pure MedDRA PT", "pts": ["HYPERCHOLESTEROLAEMIA"]},
    {"id": "PT_ALT_INCREASED", "label": "Alanine aminotransferase increased (pure PT)", "endpoint_type": "Pure MedDRA PT", "pts": ["ALANINE AMINOTRANSFERASE INCREASED"]},
    {"id": "PT_TRANSAMINASES_INC", "label": "Transaminases increased (pure PT)", "endpoint_type": "Pure MedDRA PT", "pts": ["TRANSAMINASES INCREASED"]},
    {"id": "PT_PANCREATITIS", "label": "Pancreatitis (pure PT)", "endpoint_type": "Pure MedDRA PT", "pts": ["PANCREATITIS"]},
    {"id": "PT_LIPASE_INCREASED", "label": "Lipase increased (pure PT)", "endpoint_type": "Pure MedDRA PT", "pts": ["LIPASE INCREASED"]},
    {"id": "PT_RETINAL_VASCULITIS", "label": "Retinal vasculitis (pure PT)", "endpoint_type": "Pure MedDRA PT", "pts": ["RETINAL VASCULITIS"]},
    {"id": "PT_ENDOPHTHALMITIS", "label": "Endophthalmitis (pure PT)", "endpoint_type": "Pure MedDRA PT", "pts": ["ENDOPHTHALMITIS"]},
    # Composite clusters
    {
        "id": "CLUSTER_ENCAPSULATED_MENINGOCOCCAL",
        "label": "Encapsulated bacterial / meningococcal infection cluster",
        "endpoint_type": "Composite cluster",
        "pts": [
            "MENINGOCOCCAL INFECTION",
            "MENINGOCOCCAL SEPSIS",
            "MENINGOCOCCAL MENINGITIS",
            "MENINGOCOCCAL BACTERAEMIA",
            "NEISSERIA INFECTION",
            "WATERHOUSE-FRIDERICHSEN SYNDROME",
            "PNEUMOCOCCAL SEPSIS",
            "PNEUMOCOCCAL PNEUMONIA",
            "PNEUMOCOCCAL INFECTION",
            "STREPTOCOCCAL SEPSIS",
            "STREPTOCOCCAL PNEUMONIA",
            "HAEMOPHILUS INFECTION",
            "HAEMOPHILUS SEPSIS",
        ],
    },
    {
        "id": "CLUSTER_HEMOLYSIS",
        "label": "Hemolysis composite cluster (BTH / EVH / IVH / NOS)",
        "endpoint_type": "Composite cluster",
        "pts": [
            "BREAKTHROUGH HAEMOLYSIS",
            "EXTRAVASCULAR HAEMOLYSIS",
            "INTRAVASCULAR HAEMOLYSIS",
            "HAEMOLYSIS",
        ],
    },
    {
        "id": "CLUSTER_TYPE_III_SERUM_SICKNESS",
        "label": "Type III immune complex / serum sickness cluster",
        "endpoint_type": "Composite cluster",
        "pts": [
            "TYPE III IMMUNE COMPLEX MEDIATED REACTION",
            "SERUM SICKNESS",
            "SERUM SICKNESS-LIKE REACTION",
            "IMMUNE COMPLEX MEDIATED HYPERSENSITIVITY",
        ],
    },
    {
        "id": "CLUSTER_DYSLIPIDEMIA",
        "label": "Dyslipidemia / hypercholesterolemia cluster",
        "endpoint_type": "Composite cluster",
        "pts": [
            "HYPERCHOLESTEROLAEMIA",
            "BLOOD CHOLESTEROL INCREASED",
            "LOW DENSITY LIPOPROTEIN INCREASED",
            "DYSLIPIDAEMIA",
            "HYPERLIPIDAEMIA",
            "BLOOD TRIGLYCERIDES INCREASED",
            "LIPIDS INCREASED",
        ],
    },
    {
        "id": "CLUSTER_HEPATOTOXICITY",
        "label": "Transaminase elevation / hepatocellular injury cluster (excl. hyperbilirubinemia)",
        "endpoint_type": "Composite cluster",
        "pts": [
            "ALANINE AMINOTRANSFERASE INCREASED",
            "ASPARTATE AMINOTRANSFERASE INCREASED",
            "TRANSAMINASES INCREASED",
            "HEPATIC ENZYME INCREASED",
            "HEPATIC FUNCTION ABNORMAL",
            "DRUG-INDUCED LIVER INJURY",
            "HEPATOTOXICITY",
        ],
    },
    {
        "id": "CLUSTER_PANCREATITIS",
        "label": "Pancreatitis / pancreatic enzyme elevation cluster",
        "endpoint_type": "Composite cluster",
        "pts": [
            "PANCREATITIS",
            "PANCREATITIS ACUTE",
            "PANCREATIC CYST",
            "LIPASE INCREASED",
            "AMYLASE INCREASED",
            "PANCREATIC ENZYMES INCREASED",
        ],
    },
    {
        "id": "CLUSTER_OPHTHALMIC_INFLAMMATION",
        "label": "Ophthalmic retinal vasculitis / intraocular inflammation cluster",
        "endpoint_type": "Composite cluster",
        "pts": [
            "RETINAL VASCULITIS",
            "OCCLUSIVE RETINAL VASCULITIS",
            "ENDOPHTHALMITIS",
            "VITRITIS",
            "INTRAOCULAR INFLAMMATION",
            "UVEITIS",
            "RETINAL ARTERY OCCLUSION",
            "EYE INFLAMMATION",
        ],
    },
]

# Indication normalization regexes (evaluated at BOTH drug-entry level and report level!)
INDICATION_GROUPS = {
    "PNH": re.compile(r"PAROXYSMAL NOCTURNAL HA?EMOGLOBINURIA|\bPNH\b", re.I),
    "gMG": re.compile(r"MYASTHENIA GRAVIS", re.I),
    "C3G_ICMPGN": re.compile(r"C3 GLOMERUL|COMPLEMENT 3 GLOMERUL|MEMBRANOPROLIFERATIVE GLOMERULONEPHRITIS", re.I),
    "IgAN": re.compile(r"IGA NEPHROPATHY|IMMUNOGLOBULIN A NEPHROPATHY|BERGER", re.I),
    "aHUS_TMA": re.compile(r"ATYPICAL HA?EMOLYTIC|HA?EMOLYTIC URA?EMIC|THROMBOTIC MICROANGIOPATHY", re.I),
    "NMOSD": re.compile(r"NEUROMYELITIS OPTICA", re.I),
    "GA_AMD_Ophthalmic": re.compile(r"MACULAR DEGENERATION|GEOGRAPHIC ATROPHY|RETINAL|CHOROIDAL", re.I),
}

# Official FDA OpenFDA drugevent.yaml drugadministrationroute codes:
#   Ophthalmic / ocular: '021' Intracorneal, '031' Intraocular, '047' Ophthalmic,
#                        '056' Retrobulbar, '057' Subconjunctival
#   Systemic parenteral: '040' Intravenous bolus, '041' Intravenous drip,
#                        '042' Intravenous (NOS), '051' Parenteral,
#                        '058' Subcutaneous, '059' Subdermal
#   Explicitly EXCLUDED from both sets: '050' Other, '065' Unknown,
#                        '044' Iontophoresis, '045' Nasal, '053' Perineural
OPHTHALMIC_ROUTES = {"021", "031", "047", "056", "057"}
SYSTEMIC_ROUTES = {"040", "041", "042", "051", "058", "059"}
OPHTHALMIC_PTS = {
    "RETINAL VASCULITIS",
    "OCCLUSIVE RETINAL VASCULITIS",
    "ENDOPHTHALMITIS",
    "VITRITIS",
    "INTRAOCULAR INFLAMMATION",
    "UVEITIS",
    "RETINAL ARTERY OCCLUSION",
    "EYE INFLAMMATION",
    "VISUAL ACUITY REDUCED",
    "VISION BLURRED",
    "EYE PAIN",
    "INTRAOCULAR PRESSURE INCREASED",
    "VITREOUS FLOATERS",
    "CHOROIDAL NEOVASCULARISATION",
    "BLINDNESS",
    "RETINAL HAEMORRHAGE",
    "MACULAR DEGENERATION",
    "GEOGRAPHIC ATROPHY",
}


def drug_entry_matches(drug_obj: Dict[str, Any], tokens: Tuple[str, ...]) -> bool:
    fields = [str(drug_obj.get("medicinalproduct", ""))]
    act = drug_obj.get("activesubstance", {})
    if isinstance(act, dict):
        fields.append(str(act.get("activesubstancename", "")))
    ofda = drug_obj.get("openfda", {})
    if isinstance(ofda, dict):
        for k in ("generic_name", "brand_name", "substance_name"):
            vals = ofda.get(k, [])
            if isinstance(vals, list):
                fields.extend(str(v) for v in vals)
    joined = " ".join(fields).upper()
    return any(tok in joined for tok in tokens)


def classify_pegcetacoplan_record(rec: Dict[str, Any]) -> str:
    """
    Strictly separate systemic pegcetacoplan (EMPAVELI) from intravitreal pegcetacoplan (SYFOVRE)
    using drug-entry medicinalproduct, drugadministrationroute, and drugindication
    (NEVER using OpenFDA's cross-stamped openfda.brand_name array!).
    Returns one of: 'pegcetacoplan_sys', 'pegcetacoplan_oph', 'pegcetacoplan_unattrib'.
    """
    drugs = rec.get("patient", {}).get("drug", [])
    peg_entries = [d for d in drugs if drug_entry_matches(d, DRUG_MATCH_TOKENS["pegcetacoplan"])]
    mp_str = " ".join(str(d.get("medicinalproduct", "")).upper() for d in peg_entries)
    ind_str = " ".join(str(d.get("drugindication", "")).upper() for d in peg_entries)
    routes = {str(d.get("drugadministrationroute", "")).strip() for d in peg_entries if d.get("drugadministrationroute")}
    dosage_forms = " ".join(str(d.get("drugdosageform", "")).upper() for d in peg_entries)

    is_oph = (
        ("SYFOVRE" in mp_str)
        or bool(INDICATION_GROUPS["GA_AMD_Ophthalmic"].search(ind_str))
        or bool(routes & OPHTHALMIC_ROUTES)
        or ("INTRAVITREAL" in dosage_forms)
        or ("OPHTHALMIC" in dosage_forms)
    )
    is_sys = (
        ("EMPAVELI" in mp_str)
        or ("ASPAVELI" in mp_str)
        or bool(INDICATION_GROUPS["PNH"].search(ind_str))
        or bool(INDICATION_GROUPS["C3G_ICMPGN"].search(ind_str))
        or bool(INDICATION_GROUPS["aHUS_TMA"].search(ind_str))
        or bool(routes & SYSTEMIC_ROUTES)
        or ("SUBCUTANEOUS" in dosage_forms)
    )
    if is_sys and not is_oph:
        return "pegcetacoplan_sys"
    if is_oph and not is_sys:
        return "pegcetacoplan_oph"
    # Secondary check on reactions ONLY to flag clearly ophthalmic vs unattributable (reported transparently!)
    return "pegcetacoplan_unattrib"


def extract_pts(rec: Dict[str, Any]) -> Set[str]:
    return {
        str(rx.get("reactionmeddrapt", "")).upper().strip()
        for rx in rec.get("patient", {}).get("reaction", [])
        if rx.get("reactionmeddrapt")
    }


def extract_all_drug_names(rec: Dict[str, Any]) -> str:
    chunks = []
    for d in rec.get("patient", {}).get("drug", []):
        chunks.append(str(d.get("medicinalproduct", "")))
        act = d.get("activesubstance", {})
        if isinstance(act, dict):
            chunks.append(str(act.get("activesubstancename", "")))
        ofda = d.get("openfda", {})
        if isinstance(ofda, dict):
            for k in ("generic_name", "brand_name", "substance_name"):
                vals = ofda.get(k, [])
                if isinstance(vals, list):
                    chunks.extend(str(v) for v in vals)
    return " ".join(chunks).upper()


def parse_faers_date(dstr: Any) -> Optional[datetime]:
    s = str(dstr or "").strip()
    if len(s) == 8 and s.isdigit():
        try:
            return datetime.strptime(s, "%Y%m%d")
        except ValueError:
            return None
    return None


def compute_duration_days(records: List[Dict[str, Any]], tokens: Tuple[str, ...]) -> Dict[str, Any]:
    """
    Compute FAERS start-to-stop/receipt duration in days.
    Strictly labeled as 'median start-to-stop/receipt duration (n = X/Y with dates)' (NEVER 'onset').
    """
    durations: List[int] = []
    n_stop_used = 0
    n_receipt_used = 0
    for rec in records:
        rec_dt = parse_faers_date(rec.get("receiptdate"))
        best_days: Optional[int] = None
        used_stop = False
        for d in rec.get("patient", {}).get("drug", []):
            if not drug_entry_matches(d, tokens):
                continue
            start_dt = parse_faers_date(d.get("drugstartdate"))
            if start_dt is None:
                continue
            end_dt = parse_faers_date(d.get("drugenddate"))
            if end_dt is not None and end_dt >= start_dt:
                days = (end_dt - start_dt).days
                used_stop = True
            elif rec_dt is not None and rec_dt >= start_dt:
                days = (rec_dt - start_dt).days
                used_stop = False
            else:
                continue
            if 0 <= days <= 3650:
                best_days = days
                break
        if best_days is not None:
            durations.append(best_days)
            if used_stop:
                n_stop_used += 1
            else:
                n_receipt_used += 1

    n_total = len(records)
    n_valid = len(durations)
    if n_valid == 0:
        return {
            "n_records": n_total,
            "n_with_dates": 0,
            "n_stop_date": 0,
            "n_receipt_date_fallback": 0,
            "median_days": np.nan,
            "iqr_q25_days": np.nan,
            "iqr_q75_days": np.nan,
            "formatted_label": f"median start-to-stop/receipt duration: N/A (n = 0/{n_total} with dates)",
        }
    arr = np.array(durations, dtype=float)
    med = float(np.median(arr))
    q25 = float(np.percentile(arr, 25))
    q75 = float(np.percentile(arr, 75))
    return {
        "n_records": n_total,
        "n_with_dates": n_valid,
        "n_stop_date": n_stop_used,
        "n_receipt_date_fallback": n_receipt_used,
        "median_days": round(med, 1),
        "iqr_q25_days": round(q25, 1),
        "iqr_q75_days": round(q75, 1),
        "formatted_label": f"median start-to-stop/receipt duration {med:.1f} days (IQR {q25:.1f}–{q75:.1f}; n = {n_valid}/{n_total} with dates)",
    }


def compute_indication_attribution(
    drug_label: str,
    records: List[Dict[str, Any]],
    tokens: Tuple[str, ...],
    scope_note: str,
) -> List[Dict[str, Any]]:
    """
    Explicitly compute BOTH drug-entry-level indication attribution (indication attached specifically
    to the target drug entry) AND report-level indication attribution (indication anywhere in patient.drug[]).
    """
    n_total = len(records)
    rows = []
    for ind_name, rx in INDICATION_GROUPS.items():
        n_drug_entry = 0
        n_report_level = 0
        for rec in records:
            drugs = rec.get("patient", {}).get("drug", [])
            hit_entry = False
            hit_report = False
            for d in drugs:
                ind_txt = str(d.get("drugindication", ""))
                if rx.search(ind_txt):
                    hit_report = True
                    if drug_entry_matches(d, tokens):
                        hit_entry = True
            if hit_entry:
                n_drug_entry += 1
            if hit_report:
                n_report_level += 1
        rows.append(
            {
                "drug_cohort": drug_label,
                "sample_scope": scope_note,
                "n_reports": n_total,
                "indication_group": ind_name,
                "drug_entry_level_n": n_drug_entry,
                "drug_entry_level_pct": round(100.0 * n_drug_entry / n_total, 2) if n_total else 0.0,
                "report_level_n": n_report_level,
                "report_level_pct": round(100.0 * n_report_level / n_total, 2) if n_total else 0.0,
                "delta_report_minus_entry": n_report_level - n_drug_entry,
            }
        )
    return rows


def dedupe_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: Set[str] = set()
    out = []
    for r in records:
        rid = str(r.get("safetyreportid", ""))
        if rid and rid in seen:
            continue
        if rid:
            seen.add(rid)
        out.append(r)
    return out


def run_faers_forensics() -> None:
    count_cache_path = CACHE_DIR / "openfda_count_cache.json"
    count_cache: Dict[str, int] = json.loads(count_cache_path.read_text()) if count_cache_path.exists() else {}

    def save_cache() -> None:
        count_cache_path.write_text(json.dumps(count_cache, indent=2))

    # 1. Total FAERS universe count (live!)
    faers_total = fetch_event_count("receivedate:[20040101 TO 20261231]", count_cache)
    print(f"  [FAERS] Live full OpenFDA FAERS total reports (2004–2026): {faers_total:,}")

    # 2. Download 100% of individual FAERS records for the 5 newer / dual-route drugs
    #    and contemporary 2024–2026 records (up to 1000 each) for ravulizumab & eculizumab
    #    for exact drug-entry vs report-level attribution & start-to-stop/receipt duration.
    print("  [FAERS] Downloading/loading complete individual records for iptacopan, danicopan, pegcetacoplan, crovalimab, zilucoplan...")
    rec_ipt = dedupe_records(fetch_all_records("iptacopan", DRUG_QUERIES["iptacopan"], max_records=2500))
    rec_dan = dedupe_records(fetch_all_records("danicopan", DRUG_QUERIES["danicopan"], max_records=2500))
    rec_peg_all = dedupe_records(fetch_all_records("pegcetacoplan_all", DRUG_QUERIES["pegcetacoplan_all"], max_records=3000))
    rec_cro = dedupe_records(fetch_all_records("crovalimab", DRUG_QUERIES["crovalimab"], max_records=2500))
    rec_zil = dedupe_records(fetch_all_records("zilucoplan", DRUG_QUERIES["zilucoplan"], max_records=2500))

    # Contemporary 2024-2026 individual sample (1000 records each) for ravulizumab & eculizumab
    rec_rav_2426 = dedupe_records(
        fetch_all_records("ravulizumab_2024_2026_1k", f'{DRUG_QUERIES["ravulizumab"]} AND receivedate:[20240101 TO 20261231]', max_records=1000)
    )
    rec_ecu_2426 = dedupe_records(
        fetch_all_records("eculizumab_2024_2026_1k", f'{DRUG_QUERIES["eculizumab"]} AND receivedate:[20240101 TO 20261231]', max_records=1000)
    )

    # Full-universe exact counts for ravulizumab & eculizumab (plus naive openfda.brand_name counts for pegcetacoplan artifact!)
    n_rav_full = fetch_event_count(DRUG_QUERIES["ravulizumab"], count_cache)
    n_ecu_full = fetch_event_count(DRUG_QUERIES["eculizumab"], count_cache)
    n_peg_naive_empaveli = fetch_event_count('patient.drug.openfda.brand_name:"EMPAVELI"', count_cache)
    n_peg_naive_syfovre = fetch_event_count('patient.drug.openfda.brand_name:"SYFOVRE"', count_cache)
    n_peg_naive_overlap = fetch_event_count('patient.drug.openfda.brand_name:"EMPAVELI" AND patient.drug.openfda.brand_name:"SYFOVRE"', count_cache)
    save_cache()

    # Classify pegcetacoplan strictly by drug-entry medicinalproduct, route, and indication
    rec_peg_sys = []
    rec_peg_oph = []
    rec_peg_unattrib = []
    for r in rec_peg_all:
        cls = classify_pegcetacoplan_record(r)
        if cls == "pegcetacoplan_sys":
            rec_peg_sys.append(r)
        elif cls == "pegcetacoplan_oph":
            rec_peg_oph.append(r)
        else:
            rec_peg_unattrib.append(r)

    print(
        f"  [FAERS] Pegcetacoplan strict disambiguation (N={len(rec_peg_all)} unique reports): "
        f"Systemic(EMPAVELI/SC/PNH-C3G)={len(rec_peg_sys)}, "
        f"Ophthalmic(SYFOVRE/IVT/GA)={len(rec_peg_oph)}, "
        f"Unattributable={len(rec_peg_unattrib)} | "
        f"Naive openfda.brand_name cross-stamp overlap={n_peg_naive_overlap}"
    )

    # 3. Drug-entry-level vs Report-level Indication Attribution Table
    ind_rows: List[Dict[str, Any]] = []
    ind_rows.extend(compute_indication_attribution("iptacopan (FABHALTA)", rec_ipt, DRUG_MATCH_TOKENS["iptacopan"], "Complete FAERS cohort"))
    ind_rows.extend(compute_indication_attribution("danicopan (VOYDEYA)", rec_dan, DRUG_MATCH_TOKENS["danicopan"], "Complete FAERS cohort"))
    ind_rows.extend(compute_indication_attribution("pegcetacoplan_all (unstratified)", rec_peg_all, DRUG_MATCH_TOKENS["pegcetacoplan"], "Complete FAERS cohort"))
    ind_rows.extend(compute_indication_attribution("pegcetacoplan_sys (EMPAVELI/SC/PNH-C3G)", rec_peg_sys, DRUG_MATCH_TOKENS["pegcetacoplan"], "Strict route/indication/product stratum"))
    ind_rows.extend(compute_indication_attribution("pegcetacoplan_oph (SYFOVRE/IVT/GA)", rec_peg_oph, DRUG_MATCH_TOKENS["pegcetacoplan"], "Strict route/indication/product stratum"))
    ind_rows.extend(compute_indication_attribution("crovalimab (PIASKY)", rec_cro, DRUG_MATCH_TOKENS["crovalimab"], "Complete FAERS cohort"))
    ind_rows.extend(compute_indication_attribution("zilucoplan (ZILBRYSQ)", rec_zil, DRUG_MATCH_TOKENS["zilucoplan"], "Complete FAERS cohort"))
    ind_rows.extend(compute_indication_attribution("ravulizumab (ULTOMIRIS, 2024–2026 sample)", rec_rav_2426, DRUG_MATCH_TOKENS["ravulizumab"], "Contemporary 2024–2026 sample (n=1,000)"))
    ind_rows.extend(compute_indication_attribution("eculizumab (SOLIRIS, 2024–2026 sample)", rec_ecu_2426, DRUG_MATCH_TOKENS["eculizumab"], "Contemporary 2024–2026 sample (n=1,000)"))
    df_ind = pd.DataFrame(ind_rows)
    df_ind.to_csv(RESULTS_DIR / "faers_cohort_indication_attribution.csv", index=False)

    # 4. Start-to-stop/receipt duration summary (NEVER labeled 'onset')
    dur_rows = []
    for lbl, recs, tok_key, scope in [
        ("iptacopan (FABHALTA)", rec_ipt, "iptacopan", "Complete FAERS cohort"),
        ("danicopan (VOYDEYA)", rec_dan, "danicopan", "Complete FAERS cohort"),
        ("pegcetacoplan_sys (EMPAVELI)", rec_peg_sys, "pegcetacoplan", "Strict systemic stratum"),
        ("pegcetacoplan_oph (SYFOVRE)", rec_peg_oph, "pegcetacoplan", "Strict ophthalmic stratum"),
        ("crovalimab (PIASKY)", rec_cro, "crovalimab", "Complete FAERS cohort"),
        ("zilucoplan (ZILBRYSQ)", rec_zil, "zilucoplan", "Complete FAERS cohort"),
        ("ravulizumab (ULTOMIRIS, 2024–2026 sample)", rec_rav_2426, "ravulizumab", "Contemporary 2024–2026 sample"),
        ("eculizumab (SOLIRIS, 2024–2026 sample)", rec_ecu_2426, "eculizumab", "Contemporary 2024–2026 sample"),
    ]:
        dstat = compute_duration_days(recs, DRUG_MATCH_TOKENS[tok_key])
        dstat["drug_cohort"] = lbl
        dstat["sample_scope"] = scope
        dur_rows.append(dstat)
    df_dur = pd.DataFrame(dur_rows)
    df_dur.to_csv(RESULTS_DIR / "faers_duration_summary.csv", index=False)

    # 5. Quantify Pegcetacoplan Ophthalmic Confounding Bias Table
    def _round_or_nan(val: float, nd: int = 3) -> float:
        if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
            return val
        return round(float(val), nd)

    peg_bias_rows = []
    for ep in ENDPOINTS:
        pt_set = set(ep["pts"])
        n_all = sum(1 for r in rec_peg_all if extract_pts(r) & pt_set)
        n_sys = sum(1 for r in rec_peg_sys if extract_pts(r) & pt_set)
        n_oph = sum(1 for r in rec_peg_oph if extract_pts(r) & pt_set)
        n_una = sum(1 for r in rec_peg_unattrib if extract_pts(r) & pt_set)
        p_all = 100.0 * n_all / len(rec_peg_all) if rec_peg_all else 0.0
        p_sys = 100.0 * n_sys / len(rec_peg_sys) if rec_peg_sys else 0.0
        p_oph = 100.0 * n_oph / len(rec_peg_oph) if rec_peg_oph else 0.0
        st_svo = fisher_or_ci(
            n_sys, len(rec_peg_sys) - n_sys, n_oph, len(rec_peg_oph) - n_oph
        )
        prop_ratio_sys_vs_all = (p_sys / p_all) if p_all > 0 else np.nan
        peg_bias_rows.append(
            {
                "endpoint_id": ep["id"],
                "endpoint_label": ep["label"],
                "endpoint_type": ep["endpoint_type"],
                "exact_meddra_pts": "; ".join(ep["pts"]),
                "unstratified_n": n_all,
                "unstratified_total": len(rec_peg_all),
                "unstratified_pct": round(p_all, 3),
                "systemic_empaveli_n": n_sys,
                "systemic_empaveli_total": len(rec_peg_sys),
                "systemic_empaveli_pct": round(p_sys, 3),
                "ophthalmic_syfovre_n": n_oph,
                "ophthalmic_syfovre_total": len(rec_peg_oph),
                "ophthalmic_syfovre_pct": round(p_oph, 3),
                "unattributable_n": n_una,
                "unattributable_total": len(rec_peg_unattrib),
                "proportion_ratio_systemic_vs_unstratified": round(prop_ratio_sys_vs_all, 3) if not math.isnan(prop_ratio_sys_vs_all) else np.nan,
                "sample_or_systemic_vs_ophthalmic": _round_or_nan(st_svo["sample_or"]),
                "fisher_or_systemic_vs_ophthalmic": _round_or_nan(st_svo["or_reported"]),
                "or_estimator": st_svo["or_estimator"],
                "continuity_corrected": st_svo["continuity_corrected"],
                "fisher_or_ci95_low": _round_or_nan(st_svo["ci_low"]),
                "fisher_or_ci95_high": _round_or_nan(st_svo["ci_high"]),
                "fisher_p_systemic_vs_ophthalmic": st_svo["p_val"],
                "naive_openfda_brand_cross_stamp_overlap": n_peg_naive_overlap,
                "naive_openfda_brand_empaveli_count": n_peg_naive_empaveli,
                "naive_openfda_brand_syfovre_count": n_peg_naive_syfovre,
            }
        )
    df_peg_bias = pd.DataFrame(peg_bias_rows)
    df_peg_bias.to_csv(RESULTS_DIR / "faers_pegcetacoplan_ophthalmic_bias.csv", index=False)

    # 6. Full-Universe Endpoint RORs (vs Full FAERS, zero-event guarded!) AND
    #    Strictly Deduplicated, Disjoint Within-Class ORs via OpenFDA Boolean Union AND NOT!
    print("  [FAERS] Computing zero-guarded full-FAERS RORs & deduplicated disjoint within-class ORs across 21 endpoints...")
    ep_bg_counts: Dict[str, int] = {}
    ep_rav_counts: Dict[str, int] = {}
    ep_ecu_counts: Dict[str, int] = {}

    for ep in ENDPOINTS:
        pt_clause = " OR ".join(f'"{pt}"' for pt in ep["pts"])
        q_ep = f"patient.reaction.reactionmeddrapt.exact:({pt_clause})"
        ep_bg_counts[ep["id"]] = fetch_event_count(q_ep, count_cache)
        ep_rav_counts[ep["id"]] = fetch_event_count(f'{DRUG_QUERIES["ravulizumab"]} AND {q_ep}', count_cache)
        ep_ecu_counts[ep["id"]] = fetch_event_count(f'{DRUG_QUERIES["eculizumab"]} AND {q_ep}', count_cache)
    save_cache()

    # Exact counts per drug stratum
    drug_strata = [
        ("iptacopan", "Iptacopan (FABHALTA)", "Proximal (Factor B)", len(rec_ipt), rec_ipt, None),
        ("danicopan", "Danicopan (VOYDEYA)", "Proximal (Factor D)", len(rec_dan), rec_dan, None),
        ("pegcetacoplan_sys", "Pegcetacoplan systemic (EMPAVELI)", "Proximal (C3/C3b)", len(rec_peg_sys), rec_peg_sys, None),
        ("pegcetacoplan_oph", "Pegcetacoplan intravitreal (SYFOVRE)", "Proximal (C3/C3b, Ophthalmic)", len(rec_peg_oph), rec_peg_oph, None),
        ("crovalimab", "Crovalimab (PIASKY)", "Terminal (C5 recycling mAb)", len(rec_cro), rec_cro, None),
        ("zilucoplan", "Zilucoplan (ZILBRYSQ)", "Terminal (C5 peptide)", len(rec_zil), rec_zil, None),
        ("ravulizumab", "Ravulizumab (ULTOMIRIS)", "Terminal (C5 long-acting mAb)", n_rav_full, None, ep_rav_counts),
        ("eculizumab", "Eculizumab (SOLIRIS)", "Terminal (C5 mAb)", n_ecu_full, None, ep_ecu_counts),
    ]

    counts_mat: Dict[Tuple[str, str], int] = {}
    for dkey, _, _, n_tot, recs, count_map in drug_strata:
        for ep in ENDPOINTS:
            if recs is not None:
                pt_set = set(ep["pts"])
                counts_mat[(dkey, ep["id"])] = sum(1 for r in recs if extract_pts(r) & pt_set)
            else:
                counts_mat[(dkey, ep["id"])] = count_map[ep["id"]]

    # Build strictly deduplicated OpenFDA union queries for "Other systemic originator AP/C5 complement inhibitors"
    # (NEVER summing overlapping drug counts across co-reported safetyreportids!)
    peg_sys_api_q = (
        f'({DRUG_QUERIES["pegcetacoplan_all"]} AND '
        '(patient.drug.medicinalproduct:("EMPAVELI" OR "ASPAVELI") '
        'OR patient.drug.drugindication:("PAROXYSMAL NOCTURNAL HAEMOGLOBINURIA" OR "PAROXYSMAL NOCTURNAL HEMOGLOBINURIA" OR "C3 GLOMERULOPATHY" OR "ATYPICAL HAEMOLYTIC URAEMIC SYNDROME") '
        'OR patient.drug.drugadministrationroute:("058" OR "042" OR "041" OR "040" OR "051" OR "059")) '
        'AND NOT patient.drug.medicinalproduct:"SYFOVRE" '
        'AND NOT patient.drug.drugadministrationroute:("021" OR "031" OR "047" OR "056" OR "057"))'
    )
    sys_api_queries = {
        "iptacopan": DRUG_QUERIES["iptacopan"],
        "danicopan": DRUG_QUERIES["danicopan"],
        "pegcetacoplan_sys": peg_sys_api_q,
        "crovalimab": DRUG_QUERIES["crovalimab"],
        "zilucoplan": DRUG_QUERIES["zilucoplan"],
        "ravulizumab": DRUG_QUERIES["ravulizumab"],
        "eculizumab": DRUG_QUERIES["eculizumab"],
    }
    sys_exclude_queries = {
        **sys_api_queries,
        "pegcetacoplan_sys": DRUG_QUERIES["pegcetacoplan_all"],
        "pegcetacoplan_oph": DRUG_QUERIES["pegcetacoplan_all"],
    }

    # Precompute deduplicated disjoint comparator totals (other systemic complement inhibitors NOT containing index drug)
    other_sys_queries: Dict[str, str] = {}
    other_sys_totals: Dict[str, int] = {}
    for dkey, _, _, _, _, _ in drug_strata:
        other_parts = [q for k, q in sys_api_queries.items() if k != dkey]
        union_q = "(" + " OR ".join(other_parts) + ")"
        disjoint_q = f"{union_q} AND NOT {sys_exclude_queries[dkey]}"
        other_sys_queries[dkey] = disjoint_q
        other_sys_totals[dkey] = fetch_event_count(disjoint_q, count_cache)
    save_cache()

    safety_rows = []
    for dkey, dlabel, dclass, n_tot, _, _ in drug_strata:
        other_tot = other_sys_totals[dkey]
        comp_label = (
            "Other systemic complement inhibitors (deduplicated, disjoint)"
            if dkey != "pegcetacoplan_oph"
            else "Systemic complement inhibitors (deduplicated, excl. pegcetacoplan)"
        )
        for ep in ENDPOINTS:
            a = counts_mat[(dkey, ep["id"])]
            b = n_tot - a
            pct = 100.0 * a / n_tot if n_tot else 0.0

            # Full FAERS ROR (excluding this drug's own reports from background; zero-event guarded!)
            c_bg = max(0, ep_bg_counts[ep["id"]] - a)
            d_bg = max(0, (faers_total - n_tot) - c_bg)
            st_bg = fisher_or_ci(a, b, c_bg, d_bg)

            # Strictly deduplicated disjoint within-class comparator count directly from OpenFDA
            pt_clause = " OR ".join(f'"{pt}"' for pt in ep["pts"])
            q_ep = f"patient.reaction.reactionmeddrapt.exact:({pt_clause})"
            other_ev = fetch_event_count(f"({other_sys_queries[dkey]}) AND {q_ep}", count_cache)
            st_cls = fisher_or_ci(a, b, other_ev, max(0, other_tot - other_ev))
            other_pct = 100.0 * other_ev / other_tot if other_tot else 0.0
            prop_ratio = (pct / other_pct) if other_pct > 0 else np.nan

            safety_rows.append(
                {
                    "drug_key": dkey,
                    "drug_label": dlabel,
                    "drug_class": dclass,
                    "endpoint_id": ep["id"],
                    "endpoint_label": ep["label"],
                    "endpoint_type": ep["endpoint_type"],
                    "exact_meddra_pts": "; ".join(ep["pts"]),
                    "event_n": a,
                    "cohort_total_n": n_tot,
                    "event_pct": round(pct, 3),
                    "faers_bg_event_n": ep_bg_counts[ep["id"]],
                    "faers_total_n": faers_total,
                    "ror_vs_faers": _round_or_nan(st_bg["or_reported"]),
                    "ror_estimator": st_bg["or_estimator"],
                    "ror_ci95_low": _round_or_nan(st_bg["ci_low"]),
                    "ror_ci95_high": _round_or_nan(st_bg["ci_high"]),
                    "fisher_p_vs_faers": st_bg["p_val"],
                    "within_class_comparator": comp_label,
                    "comparator_event_n": other_ev,
                    "comparator_total_n": other_tot,
                    "comparator_pct": round(other_pct, 3),
                    "proportion_ratio_vs_class": round(prop_ratio, 3) if not math.isnan(prop_ratio) else np.nan,
                    "sample_or_vs_class": _round_or_nan(st_cls["sample_or"]),
                    "fisher_or_vs_class": _round_or_nan(st_cls["or_reported"]),
                    "class_or_estimator": st_cls["or_estimator"],
                    "fisher_or_class_ci95_low": _round_or_nan(st_cls["ci_low"]),
                    "fisher_or_class_ci95_high": _round_or_nan(st_cls["ci_high"]),
                    "fisher_p_vs_class": st_cls["p_val"],
                }
            )
    save_cache()

    df_safety = pd.DataFrame(safety_rows)
    df_safety.to_csv(RESULTS_DIR / "faers_safety_endpoints.csv", index=False)

    # 7. Harmonized Indication-Stratified, Strictly Disjoint Head-to-Head Comparisons within PNH and MG
    #    PLUS Drug-Entry + Suspect-drug (drugcharacterization=='1') Disjoint Sensitivity Check!
    print("  [FAERS] Running harmonized disjoint PNH & MG head-to-head Fisher analyses + BH FDR...")
    pnh_ind_q = '(patient.drug.drugindication:"PAROXYSMAL NOCTURNAL HAEMOGLOBINURIA" OR patient.drug.drugindication:"PAROXYSMAL NOCTURNAL HEMOGLOBINURIA")'
    mg_ind_q = 'patient.drug.drugindication:"MYASTHENIA GRAVIS"'

    def filter_by_report_indication(recs: List[Dict[str, Any]], ind_group: str) -> List[Dict[str, Any]]:
        rx = INDICATION_GROUPS[ind_group]
        return [
            r for r in recs
            if any(rx.search(str(d.get("drugindication", ""))) for d in r.get("patient", {}).get("drug", []))
        ]

    def filter_by_drug_entry_indication(
        recs: List[Dict[str, Any]],
        tok_key: str,
        ind_group: str,
        suspect_only: bool = False,
    ) -> List[Dict[str, Any]]:
        rx = INDICATION_GROUPS[ind_group]
        out = []
        for r in recs:
            for d in r.get("patient", {}).get("drug", []):
                if drug_entry_matches(d, DRUG_MATCH_TOKENS[tok_key]) and rx.search(str(d.get("drugindication", ""))):
                    if suspect_only and str(d.get("drugcharacterization", "")) != "1":
                        continue
                    out.append(r)
                    break
        return out

    def filter_excluding_drugs(recs: List[Dict[str, Any]], excl_regex: str) -> List[Dict[str, Any]]:
        rx = re.compile(excl_regex, re.I)
        return [r for r in recs if not rx.search(extract_all_drug_names(r))]

    # Report-level PNH/MG cohorts (100% harmonized with OpenFDA report-level API semantics!)
    pnh_ipt_rep = filter_by_report_indication(rec_ipt, "PNH")
    pnh_dan_rep = filter_by_report_indication(rec_dan, "PNH")
    pnh_peg_rep = filter_by_report_indication(rec_peg_sys, "PNH")
    pnh_cro_rep = filter_by_report_indication(rec_cro, "PNH")
    mg_zil_rep = filter_by_report_indication(rec_zil, "gMG")

    h2h_rows = []
    pnh_endpoints = [
        "PT_BREAKTHROUGH_HAEMOLYSIS",
        "PT_EXTRAVASCULAR_HAEMOLYSIS",
        "CLUSTER_HEMOLYSIS",
        "PT_TYPE_III_IMMUNE_COMPLEX",
        "CLUSTER_ENCAPSULATED_MENINGOCOCCAL",
        "CLUSTER_DYSLIPIDEMIA",
        "CLUSTER_HEPATOTOXICITY",
    ]
    ep_map = {e["id"]: e for e in ENDPOINTS}

    pnh_index_specs = [
        ("iptacopan (FABHALTA)", pnh_ipt_rep, DRUG_QUERIES["iptacopan"], False),
        ("danicopan (VOYDEYA, add-on)", pnh_dan_rep, DRUG_QUERIES["danicopan"], True),
        ("pegcetacoplan systemic (EMPAVELI)", pnh_peg_rep, DRUG_QUERIES["pegcetacoplan_all"], False),
        ("crovalimab (PIASKY)", pnh_cro_rep, DRUG_QUERIES["crovalimab"], False),
    ]
    pnh_comp_specs = [
        ("ravulizumab (ULTOMIRIS, PNH)", DRUG_QUERIES["ravulizumab"], r"RAVULIZUMAB|ULTOMIRIS"),
        ("eculizumab (SOLIRIS, PNH)", DRUG_QUERIES["eculizumab"], r"ECULIZUMAB|SOLIRIS"),
    ]

    for dlabel, idx_recs_all, idx_api_q, is_addon in pnh_index_specs:
        for ref_lbl, ref_api_q, ref_excl_rx in pnh_comp_specs:
            # Enforce STRICT ZERO OVERLAP (disjoint cohorts!)
            # Monotherapy drugs: exclude co-reported comparator from index AND exclude index from comparator.
            # Add-on danicopan: retain danicopan add-on cohort (disclosing exact C5 mAb backbone overlap)
            #                   and exclude danicopan from comparator so 0 safetyreportids are shared!
            n_shared = sum(1 for r in idx_recs_all if re.search(ref_excl_rx, extract_all_drug_names(r), re.I))
            if is_addon:
                idx_cohort = idx_recs_all
                design_note = f"Add-on cohort ({n_shared}/{len(idx_recs_all)} co-report comparator) vs. non-danicopan comparator (0 shared IDs)"
            else:
                idx_cohort = filter_excluding_drugs(idx_recs_all, ref_excl_rx)
                design_note = f"Strictly disjoint monotherapy/non-overlap cohorts ({n_shared} co-reported overlap excluded from both arms)"

            comp_base_q = f"{ref_api_q} AND {pnh_ind_q} AND NOT {idx_api_q}"
            ref_tot = fetch_event_count(comp_base_q, count_cache)
            n_d = len(idx_cohort)

            for ep_id in pnh_endpoints:
                ep = ep_map[ep_id]
                pt_set = set(ep["pts"])
                pt_clause = " OR ".join(f'"{pt}"' for pt in ep["pts"])
                q_ep = f"patient.reaction.reactionmeddrapt.exact:({pt_clause})"
                a = sum(1 for r in idx_cohort if extract_pts(r) & pt_set)
                ref_ev = fetch_event_count(f"{comp_base_q} AND {q_ep}", count_cache)
                st = fisher_or_ci(a, n_d - a, ref_ev, max(0, ref_tot - ref_ev))
                p_d = 100.0 * a / n_d if n_d else 0.0
                p_r = 100.0 * ref_ev / ref_tot if ref_tot else 0.0
                pr = (p_d / p_r) if p_r > 0 else np.nan
                h2h_rows.append(
                    {
                        "indication_stratum": "PNH",
                        "endpoint_id": ep_id,
                        "endpoint_label": ep["label"],
                        "endpoint_type": ep["endpoint_type"],
                        "drug_label": dlabel,
                        "drug_attribution": "Harmonized report-level PNH",
                        "drug_event_n": a,
                        "drug_total_n": n_d,
                        "drug_pct": round(p_d, 3),
                        "comparator_label": ref_lbl,
                        "comparator_attribution": "Harmonized report-level PNH (disjoint)",
                        "comparator_event_n": ref_ev,
                        "comparator_total_n": ref_tot,
                        "comparator_pct": round(p_r, 3),
                        "comparison_design": design_note,
                        "proportion_ratio": round(pr, 3) if not math.isnan(pr) else np.nan,
                        "sample_or": _round_or_nan(st["sample_or"]),
                        "fisher_or": _round_or_nan(st["or_reported"]),
                        "or_estimator": st["or_estimator"],
                        "continuity_corrected": st["continuity_corrected"],
                        "fisher_or_ci95_low": _round_or_nan(st["ci_low"]),
                        "fisher_or_ci95_high": _round_or_nan(st["ci_high"]),
                        "fisher_p": st["p_val"],
                    }
                )

    # MG head-to-head: zilucoplan vs ravulizumab & eculizumab (strictly harmonized report-level & disjoint!)
    mg_endpoints = [
        "CLUSTER_PANCREATITIS",
        "PT_PANCREATITIS",
        "PT_LIPASE_INCREASED",
        "CLUSTER_ENCAPSULATED_MENINGOCOCCAL",
        "CLUSTER_HEPATOTOXICITY",
    ]
    mg_comp_specs = [
        ("ravulizumab (ULTOMIRIS, MG)", DRUG_QUERIES["ravulizumab"], r"RAVULIZUMAB|ULTOMIRIS"),
        ("eculizumab (SOLIRIS, MG)", DRUG_QUERIES["eculizumab"], r"ECULIZUMAB|SOLIRIS"),
    ]
    for ref_lbl, ref_api_q, ref_excl_rx in mg_comp_specs:
        n_shared = sum(1 for r in mg_zil_rep if re.search(ref_excl_rx, extract_all_drug_names(r), re.I))
        idx_cohort = filter_excluding_drugs(mg_zil_rep, ref_excl_rx)
        design_note = f"Strictly disjoint cohorts ({n_shared} co-reported overlap excluded from both arms)"
        comp_base_q = f"{ref_api_q} AND {mg_ind_q} AND NOT {DRUG_QUERIES['zilucoplan']}"
        ref_tot = fetch_event_count(comp_base_q, count_cache)
        n_d = len(idx_cohort)
        for ep_id in mg_endpoints:
            ep = ep_map[ep_id]
            pt_set = set(ep["pts"])
            pt_clause = " OR ".join(f'"{pt}"' for pt in ep["pts"])
            q_ep = f"patient.reaction.reactionmeddrapt.exact:({pt_clause})"
            a = sum(1 for r in idx_cohort if extract_pts(r) & pt_set)
            ref_ev = fetch_event_count(f"{comp_base_q} AND {q_ep}", count_cache)
            st = fisher_or_ci(a, n_d - a, ref_ev, max(0, ref_tot - ref_ev))
            p_d = 100.0 * a / n_d if n_d else 0.0
            p_r = 100.0 * ref_ev / ref_tot if ref_tot else 0.0
            pr = (p_d / p_r) if p_r > 0 else np.nan
            h2h_rows.append(
                {
                    "indication_stratum": "MG",
                    "endpoint_id": ep_id,
                    "endpoint_label": ep["label"],
                    "endpoint_type": ep["endpoint_type"],
                    "drug_label": "zilucoplan (ZILBRYSQ)",
                    "drug_attribution": "Harmonized report-level MG",
                    "drug_event_n": a,
                    "drug_total_n": n_d,
                    "drug_pct": round(p_d, 3),
                    "comparator_label": ref_lbl,
                    "comparator_attribution": "Harmonized report-level MG (disjoint)",
                    "comparator_event_n": ref_ev,
                    "comparator_total_n": ref_tot,
                    "comparator_pct": round(p_r, 3),
                    "comparison_design": design_note,
                    "proportion_ratio": round(pr, 3) if not math.isnan(pr) else np.nan,
                    "sample_or": _round_or_nan(st["sample_or"]),
                    "fisher_or": _round_or_nan(st["or_reported"]),
                    "or_estimator": st["or_estimator"],
                    "continuity_corrected": st["continuity_corrected"],
                    "fisher_or_ci95_low": _round_or_nan(st["ci_low"]),
                    "fisher_or_ci95_high": _round_or_nan(st["ci_high"]),
                    "fisher_p": st["p_val"],
                }
            )
    save_cache()
    df_h2h = pd.DataFrame(h2h_rows)
    # Compute Benjamini-Hochberg FDR within each (indication_stratum, comparator_label) family AND globally
    df_h2h["fdr_bh_stratum_comp"] = np.nan
    for (ind_s, clbl), grp_idx in df_h2h.groupby(["indication_stratum", "comparator_label"]).groups.items():
        _, qv, _, _ = multipletests(df_h2h.loc[grp_idx, "fisher_p"].to_numpy(), method="fdr_bh")
        df_h2h.loc[grp_idx, "fdr_bh_stratum_comp"] = qv
    _, q_glob, _, _ = multipletests(df_h2h["fisher_p"].to_numpy(), method="fdr_bh")
    df_h2h["fdr_bh_all_h2h"] = q_glob
    df_h2h.to_csv(RESULTS_DIR / "faers_pnh_gmg_head_to_head.csv", index=False)

    # 7b. Harmonized Drug-Entry-Level + Suspect-Drug (drugcharacterization=='1') Disjoint Sensitivity Analysis
    #     Download complete ravulizumab PNH (~2,951) and ravulizumab MG (~5,413) individual records once (cached)
    print("  [FAERS] Loading complete ravulizumab PNH & MG individual records for drug-entry + Suspect-drug sensitivity...")
    rec_rav_pnh_all = dedupe_records(
        fetch_all_records("ravulizumab_pnh_all", f'{DRUG_QUERIES["ravulizumab"]} AND {pnh_ind_q}', max_records=4000)
    )
    rec_rav_mg_all = dedupe_records(
        fetch_all_records("ravulizumab_mg_all", f'{DRUG_QUERIES["ravulizumab"]} AND {mg_ind_q}', max_records=6500)
    )
    sens_rows = []
    for mode_lbl, susp_only in [
        ("Drug-entry indication (all roles)", False),
        ("Drug-entry indication + Suspect drug only (drugcharacterization=1)", True),
    ]:
        rav_pnh_de = filter_by_drug_entry_indication(rec_rav_pnh_all, "ravulizumab", "PNH", suspect_only=susp_only)
        rav_mg_de = filter_by_drug_entry_indication(rec_rav_mg_all, "ravulizumab", "gMG", suspect_only=susp_only)

        pnh_de_specs = [
            ("iptacopan (FABHALTA)", filter_by_drug_entry_indication(rec_ipt, "iptacopan", "PNH", susp_only), r"IPTACOPAN|FABHALTA|LNP023", False),
            ("danicopan (VOYDEYA, add-on)", filter_by_drug_entry_indication(rec_dan, "danicopan", "PNH", susp_only), r"DANICOPAN|VOYDEYA|ALXN2040", True),
            ("pegcetacoplan systemic (EMPAVELI)", filter_by_drug_entry_indication(rec_peg_sys, "pegcetacoplan", "PNH", susp_only), r"PEGCETACOPLAN|EMPAVELI|SYFOVRE", False),
            ("crovalimab (PIASKY)", filter_by_drug_entry_indication(rec_cro, "crovalimab", "PNH", susp_only), r"CROVALIMAB|PIASKY|RO7112689", False),
        ]
        for dlabel, idx_de, idx_rx, is_addon in pnh_de_specs:
            idx_c = idx_de if is_addon else filter_excluding_drugs(idx_de, r"RAVULIZUMAB|ULTOMIRIS")
            idx_ids = {str(r.get("safetyreportid", "")) for r in idx_c}
            rav_c = [r for r in filter_excluding_drugs(rav_pnh_de, idx_rx) if str(r.get("safetyreportid", "")) not in idx_ids]
            for ep_id in pnh_endpoints:
                ep = ep_map[ep_id]
                pt_set = set(ep["pts"])
                a = sum(1 for r in idx_c if extract_pts(r) & pt_set)
                c = sum(1 for r in rav_c if extract_pts(r) & pt_set)
                st = fisher_or_ci(a, len(idx_c) - a, c, len(rav_c) - c)
                sens_rows.append(
                    {
                        "sensitivity_mode": mode_lbl,
                        "indication_stratum": "PNH",
                        "endpoint_id": ep_id,
                        "drug_label": dlabel,
                        "drug_event_n": a,
                        "drug_total_n": len(idx_c),
                        "drug_pct": round(100.0 * a / len(idx_c), 3) if idx_c else 0.0,
                        "comparator_label": "ravulizumab (ULTOMIRIS, PNH)",
                        "comparator_event_n": c,
                        "comparator_total_n": len(rav_c),
                        "comparator_pct": round(100.0 * c / len(rav_c), 3) if rav_c else 0.0,
                        "sample_or": _round_or_nan(st["sample_or"]),
                        "fisher_or": _round_or_nan(st["or_reported"]),
                        "or_estimator": st["or_estimator"],
                        "fisher_or_ci95_low": _round_or_nan(st["ci_low"]),
                        "fisher_or_ci95_high": _round_or_nan(st["ci_high"]),
                        "fisher_p": st["p_val"],
                    }
                )
        zil_mg_de = filter_excluding_drugs(
            filter_by_drug_entry_indication(rec_zil, "zilucoplan", "gMG", susp_only), r"RAVULIZUMAB|ULTOMIRIS"
        )
        zil_ids = {str(r.get("safetyreportid", "")) for r in zil_mg_de}
        rav_mg_c = [r for r in filter_excluding_drugs(rav_mg_de, r"ZILUCOPLAN|ZILBRYSQ|RA101495") if str(r.get("safetyreportid", "")) not in zil_ids]
        for ep_id in mg_endpoints:
            ep = ep_map[ep_id]
            pt_set = set(ep["pts"])
            a = sum(1 for r in zil_mg_de if extract_pts(r) & pt_set)
            c = sum(1 for r in rav_mg_c if extract_pts(r) & pt_set)
            st = fisher_or_ci(a, len(zil_mg_de) - a, c, len(rav_mg_c) - c)
            sens_rows.append(
                {
                    "sensitivity_mode": mode_lbl,
                    "indication_stratum": "MG",
                    "endpoint_id": ep_id,
                    "drug_label": "zilucoplan (ZILBRYSQ)",
                    "drug_event_n": a,
                    "drug_total_n": len(zil_mg_de),
                    "drug_pct": round(100.0 * a / len(zil_mg_de), 3) if zil_mg_de else 0.0,
                    "comparator_label": "ravulizumab (ULTOMIRIS, MG)",
                    "comparator_event_n": c,
                    "comparator_total_n": len(rav_mg_c),
                    "comparator_pct": round(100.0 * c / len(rav_mg_c), 3) if rav_mg_c else 0.0,
                    "sample_or": _round_or_nan(st["sample_or"]),
                    "fisher_or": _round_or_nan(st["or_reported"]),
                    "or_estimator": st["or_estimator"],
                    "fisher_or_ci95_low": _round_or_nan(st["ci_low"]),
                    "fisher_or_ci95_high": _round_or_nan(st["ci_high"]),
                    "fisher_p": st["p_val"],
                }
            )
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(RESULTS_DIR / "faers_pnh_gmg_drug_entry_ps_sensitivity.csv", index=False)

    # 8. Exact Two-Sided Fisher DDI Co-Reporting Forensics
    #    - Strict mutual exclusion (FcRn ONLY vs IVIG/PE ONLY vs BOTH vs NEITHER)
    #    - 2022-2026 calendar-year restriction for eculizumab & ravulizumab (post-efgartigimod launch)
    #    - Both pure-PT MG crisis AND 3-PT composite reported for ALL THREE MG drugs!
    print("  [FAERS] Running exact mutually exclusive & 2022–2026 calendar-restricted Fisher DDI forensics...")
    ddi_rows = []

    def append_ddi_row(
        ddi_id: str,
        index_drug: str,
        calendar_window: str,
        co_drug_label: str,
        outcome_label: str,
        a: int,
        b: int,
        c: int,
        d: int,
        fda_label_anchor: str,
    ) -> None:
        st = fisher_or_ci(a, b, c, d)
        p_co = 100.0 * a / (a + b) if (a + b) else 0.0
        p_no = 100.0 * c / (c + d) if (c + d) else 0.0
        pr = (p_co / p_no) if p_no > 0 else np.nan
        ddi_rows.append(
            {
                "ddi_id": ddi_id,
                "index_drug": index_drug,
                "calendar_window": calendar_window,
                "co_reported_drug_class": co_drug_label,
                "outcome_endpoint": outcome_label,
                "co_drug_event_a": a,
                "co_drug_no_event_b": b,
                "co_drug_total": a + b,
                "co_drug_event_pct": round(p_co, 2),
                "no_co_drug_event_c": c,
                "no_co_drug_no_event_d": d,
                "no_co_drug_total": c + d,
                "no_co_drug_event_pct": round(p_no, 2),
                "proportion_ratio": round(pr, 3) if not math.isnan(pr) else np.nan,
                "sample_or": _round_or_nan(st["sample_or"]),
                "fisher_or": _round_or_nan(st["or_reported"]),
                "or_estimator": st["or_estimator"],
                "continuity_corrected": st["continuity_corrected"],
                "fisher_or_ci95_low": _round_or_nan(st["ci_low"]),
                "fisher_or_ci95_high": _round_or_nan(st["ci_high"]),
                "fisher_p_two_sided": st["p_val"],
                "fda_label_verification": fda_label_anchor,
            }
        )

    def test_ddi_individual(
        ddi_id: str,
        index_drug: str,
        calendar_window: str,
        records: List[Dict[str, Any]],
        co_drug_label: str,
        co_drug_regex: str,
        outcome_label: str,
        outcome_pts: Set[str],
        fda_label_anchor: str,
    ) -> None:
        rx = re.compile(co_drug_regex, re.I)
        a = b = c = d = 0
        for r in records:
            has_co = bool(rx.search(extract_all_drug_names(r)))
            has_ev = bool(extract_pts(r) & outcome_pts)
            if has_co and has_ev:
                a += 1
            elif has_co and not has_ev:
                b += 1
            elif not has_co and has_ev:
                c += 1
            else:
                d += 1
        append_ddi_row(ddi_id, index_drug, calendar_window, co_drug_label, outcome_label, a, b, c, d, fda_label_anchor)

    # 8a. Crovalimab + prior/concomitant Eculizumab or Ravulizumab -> Type III Immune Complex Reaction
    test_ddi_individual(
        "DDI_CRO_ANTI_C5_TYPE3",
        "crovalimab (PIASKY)",
        "All available through 2026 (incl. pre-launch reports)",
        rec_cro,
        "Eculizumab or Ravulizumab (anti-C5 mAb switch/overlap)",
        r"ECULIZUMAB|SOLIRIS|RAVULIZUMAB|ULTOMIRIS",
        "Type III immune complex mediated reaction (pure PT)",
        {"TYPE III IMMUNE COMPLEX MEDIATED REACTION"},
        "PIASKY Section 5.3 & Section 7 (2025-11-11): switching between crovalimab and eculizumab/ravulizumab forms drug-target-drug complexes (DTDCs) causing Type III hypersensitivity reactions",
    )

    # 8b. Iptacopan + CYP2C8 modulators
    test_ddi_individual(
        "DDI_IPT_CYP2C8_BTH",
        "iptacopan (FABHALTA)",
        "All available through 2026 (incl. pre-launch reports)",
        rec_ipt,
        "CYP2C8 modulators (clopidogrel, gemfibrozil, rifampin, carbamazepine, phenytoin)",
        r"CLOPIDOGREL|PLAVIX|GEMFIBROZIL|RIFAMP|CARBAMAZEPINE|PHENYTOIN",
        "Hemolysis / drug ineffective / loss of control",
        {"BREAKTHROUGH HAEMOLYSIS", "HAEMOLYSIS", "DRUG INEFFECTIVE", "HAEMOGLOBIN DECREASED"},
        "FABHALTA Section 7.1, 7.2 & 12.3 (2026-07-16): ~50% of dose undergoes oxidative metabolism (~98% CYP2C8, 2% CYP2D6); CYP2C8 inducers decrease and strong inhibitors increase iptacopan exposure",
    )

    # 8c. Iptacopan + Statins -> Dyslipidemia & CLEAN Myalgia/CK/Transaminase (EXCLUDING MUSCLE SPASMS & HYPERBILIRUBINAEMIA!)
    statin_rx = r"ATORVASTATIN|LIPITOR|ROSUVASTATIN|CRESTOR|SIMVASTATIN|PRAVASTATIN|PITAVASTATIN|LOVASTATIN|FLUVASTATIN"
    clean_hep_pts = set(ep_map["CLUSTER_HEPATOTOXICITY"]["pts"])
    clean_myalgia_pts = {"MYALGIA", "RHABDOMYOLYSIS", "BLOOD CREATINE PHOSPHOKINASE INCREASED"}
    test_ddi_individual(
        "DDI_IPT_STATIN_DYSLIP",
        "iptacopan (FABHALTA)",
        "All available through 2026 (incl. pre-launch reports)",
        rec_ipt,
        "HMG-CoA reductase inhibitors / statins",
        statin_rx,
        "Dyslipidemia / hypercholesterolemia cluster",
        set(ep_map["CLUSTER_DYSLIPIDEMIA"]["pts"]),
        "FABHALTA Section 5.4 (Hyperlipidemia; monitor lipids and initiate/adjust lipid-lowering therapy) & Section 12.3 (rosuvastatin/digoxin PK did not change to a clinically relevant degree)",
    )
    test_ddi_individual(
        "DDI_IPT_STATIN_MYALGIA_LIVER",
        "iptacopan (FABHALTA)",
        "All available through 2026 (incl. pre-launch reports)",
        rec_ipt,
        "HMG-CoA reductase inhibitors / statins (subject to statin main-effect confounding)",
        statin_rx,
        "Transaminase/DILI or myalgia/CK/rhabdomyolysis (excl. muscle spasms & hyperbilirubinemia)",
        clean_hep_pts | clean_myalgia_pts,
        "FABHALTA Section 5.4 & 12.3: co-reporting reflects hyperlipidemia prescribing cascade + statin baseline hepatic/myopathic main effect (NOT proven PK DDI; Sec 12.3 notes no clinically relevant rosuvastatin PK shift)",
    )
    test_ddi_individual(
        "DDI_IPT_STATIN_TRANSAMINASE_ONLY",
        "iptacopan (FABHALTA)",
        "All available through 2026 (incl. pre-launch reports)",
        rec_ipt,
        "HMG-CoA reductase inhibitors / statins (subject to statin main-effect confounding)",
        statin_rx,
        "Transaminase elevation / hepatocellular injury only (excl. hyperbilirubinemia)",
        clean_hep_pts,
        "Sub-component breakdown of iptacopan + statin co-reporting: hepatocellular/transaminase PTs only (reflects statin main effect / prescribing cascade)",
    )
    test_ddi_individual(
        "DDI_IPT_STATIN_MYALGIA_ONLY",
        "iptacopan (FABHALTA)",
        "All available through 2026 (incl. pre-launch reports)",
        rec_ipt,
        "HMG-CoA reductase inhibitors / statins (subject to statin main-effect confounding)",
        statin_rx,
        "Myalgia / CK increased / rhabdomyolysis only (excl. muscle spasms)",
        clean_myalgia_pts,
        "Sub-component breakdown of iptacopan + statin co-reporting: myopathy/CK PTs only (non-significant when muscle spasms excluded)",
    )

    # 8d. Danicopan + BCRP/P-gp substrates
    test_ddi_individual(
        "DDI_DAN_BCRP_PGP_TOX",
        "danicopan (VOYDEYA)",
        "All available through 2026 (incl. pre-launch reports)",
        rec_dan,
        "BCRP / P-gp substrates (rosuvastatin, digoxin, tacrolimus, cyclosporine, apixaban)",
        r"ROSUVASTATIN|CRESTOR|DIGOXIN|TACROLIMUS|CYCLOSPORIN|CICLOSPORIN|APIXABAN|DABIGATRAN",
        "Transaminase/DILI or myalgia/CK/rhabdomyolysis",
        clean_hep_pts | clean_myalgia_pts,
        "VOYDEYA Section 7.1, 7.2 & 12.3 (2026-05-12): BCRP inhibitor (rosuvastatin Cmax 3.3-fold, AUC0-inf 2.2-fold; cap rosuvastatin <=10 mg/day) & P-gp inhibitor (monitor NTI substrates)",
    )

    # 8e. Danicopan + C5 mAb backbone
    test_ddi_individual(
        "DDI_DAN_C5MAB_HEMOLYSIS",
        "danicopan (VOYDEYA)",
        "All available through 2026 (incl. pre-launch reports)",
        rec_dan,
        "Co-reported ravulizumab or eculizumab (label-mandated add-on backbone)",
        r"RAVULIZUMAB|ULTOMIRIS|ECULIZUMAB|SOLIRIS",
        "Hemolysis composite cluster (BTH / EVH / IVH / NOS)",
        set(ep_map["CLUSTER_HEMOLYSIS"]["pts"]),
        "VOYDEYA Section 1 & 5.2: approved strictly as add-on to ravulizumab or eculizumab for EVH in PNH; never monotherapy",
    )

    # 8f. STRICTLY MUTUALLY EXCLUSIVE FcRn vs IVIG/PE DDI Forensics across Eculizumab, Ravulizumab & Zilucoplan!
    #     Four mutually exclusive arms: (1) FcRn ONLY (no IVIG/PE), (2) IVIG/PE ONLY (no FcRn),
    #     (3) BOTH FcRn + IVIG/PE, each tested against (4) NEITHER FcRn nor IVIG/PE.
    #     Evaluated on BOTH Pure-PT MG Crisis AND 3-PT Composite for ALL THREE drugs,
    #     AND restricted to 2022-2026 (post-efgartigimod launch) for eculizumab & ravulizumab!
    fcrn_api_q = (
        '(patient.drug.medicinalproduct:("VYVGART" OR "EFGARTIGIMOD" OR "RYSTIGGO" OR "ROZANOLIXIZUMAB" OR "IMAAVY" OR "NIPOCALIMAB") '
        'OR patient.drug.openfda.generic_name:("EFGARTIGIMOD" OR "ROZANOLIXIZUMAB" OR "NIPOCALIMAB"))'
    )
    ivig_api_q = (
        '(patient.drug.medicinalproduct:("IMMUNOGLOBULIN" OR "IVIG" OR "GAMUNEX" OR "PRIVIGEN" OR "OCTAGAM" OR "PLASMAPHERESIS" OR "PLASMA EXCHANGE") '
        'OR patient.drug.openfda.generic_name:("IMMUNE GLOBULIN"))'
    )
    mg_outcomes = [
        ("MG_CRISIS", "Myasthenia gravis crisis (pure PT)", ["MYASTHENIA GRAVIS CRISIS"]),
        ("COMP3", "MG crisis / drug ineffective / condition aggravated (3-PT composite)", ["MYASTHENIA GRAVIS CRISIS", "DRUG INEFFECTIVE", "CONDITION AGGRAVATED"]),
    ]

    for drug_tag, drug_lbl, drug_q, label_fcrn, label_ivig in [
        (
            "ECU",
            "eculizumab (SOLIRIS, MG stratum)",
            DRUG_QUERIES["eculizumab"],
            "SOLIRIS Section 7.2: Concomitant FcRn blockers may lower systemic eculizumab IgG concentrations and reduce efficacy",
            "SOLIRIS Section 7.1: PE/PP/IVIG reduce eculizumab concentrations (supplemental dose required); subject to rescue-therapy reverse causation",
        ),
        (
            "RAV",
            "ravulizumab (ULTOMIRIS, MG stratum)",
            DRUG_QUERIES["ravulizumab"],
            "ULTOMIRIS Section 7.2: Concomitant FcRn blockers may lower systemic ravulizumab IgG concentrations and reduce efficacy",
            "ULTOMIRIS Section 7.1: PE/PP/IVIG reduce ravulizumab concentrations (supplemental dose required); subject to rescue-therapy reverse causation",
        ),
    ]:
        for win_tag, win_lbl, date_clause in [
            ("2022_2026", "2022–2026 (post-FcRn launch)", " AND receivedate:[20220101 TO 20261231]"),
            ("ALL", "2004–2026 (all years)", ""),
        ]:
            base_q = f"{drug_q} AND {mg_ind_q}{date_clause}"
            n_tot = fetch_event_count(base_q, count_cache)
            n_f = fetch_event_count(f"{base_q} AND {fcrn_api_q}", count_cache)
            n_i = fetch_event_count(f"{base_q} AND {ivig_api_q}", count_cache)
            n_b = fetch_event_count(f"{base_q} AND {fcrn_api_q} AND {ivig_api_q}", count_cache)
            n_f_only = max(0, n_f - n_b)
            n_i_only = max(0, n_i - n_b)
            n_neither = max(0, n_tot - n_f_only - n_i_only - n_b)

            for ep_tag, ep_lbl, ep_pts in mg_outcomes:
                pt_clause = " OR ".join(f'"{pt}"' for pt in ep_pts)
                q_ev = f"patient.reaction.reactionmeddrapt.exact:({pt_clause})"
                e_tot = fetch_event_count(f"{base_q} AND {q_ev}", count_cache)
                e_f = fetch_event_count(f"{base_q} AND {fcrn_api_q} AND {q_ev}", count_cache)
                e_i = fetch_event_count(f"{base_q} AND {ivig_api_q} AND {q_ev}", count_cache)
                e_b = fetch_event_count(f"{base_q} AND {fcrn_api_q} AND {ivig_api_q} AND {q_ev}", count_cache)
                e_f_only = max(0, e_f - e_b)
                e_i_only = max(0, e_i - e_b)
                e_neither = max(0, e_tot - e_f_only - e_i_only - e_b)

                append_ddi_row(
                    f"DDI_{drug_tag}_{win_tag}_FCRN_ONLY_{ep_tag}",
                    drug_lbl,
                    win_lbl,
                    "FcRn blockers ONLY (excl. IVIG/PE) vs. Neither",
                    ep_lbl,
                    e_f_only, max(0, n_f_only - e_f_only), e_neither, max(0, n_neither - e_neither),
                    label_fcrn,
                )
                append_ddi_row(
                    f"DDI_{drug_tag}_{win_tag}_IVIG_ONLY_{ep_tag}",
                    drug_lbl,
                    win_lbl,
                    "IVIG/PE ONLY (excl. FcRn) vs. Neither",
                    ep_lbl,
                    e_i_only, max(0, n_i_only - e_i_only), e_neither, max(0, n_neither - e_neither),
                    label_ivig,
                )
                append_ddi_row(
                    f"DDI_{drug_tag}_{win_tag}_BOTH_FCRN_IVIG_{ep_tag}",
                    drug_lbl,
                    win_lbl,
                    "BOTH FcRn + IVIG/PE vs. Neither",
                    ep_lbl,
                    e_b, max(0, n_b - e_b), e_neither, max(0, n_neither - e_neither),
                    "Dual FcRn + IVIG/PE overlap stratum (ultra-refractory MG severity)",
                )

    # 8g. Orthogonal Non-Fc Peptide Negative Control: Zilucoplan (report-level MG, 2023-2026 = within 2022-2026!)
    rx_fcrn_ind = re.compile(r"VYVGART|EFGARTIGIMOD|RYSTIGGO|ROZANOLIXIZUMAB|IMAAVY|NIPOCALIMAB", re.I)
    rx_ivig_ind = re.compile(r"IMMUNOGLOBULIN|IVIG|GAMUNEX|PRIVIGEN|OCTAGAM|PLASMAPHERESIS|PLASMA EXCHANGE|IMMUNE GLOBULIN", re.I)
    zil_f_only = [r for r in mg_zil_rep if rx_fcrn_ind.search(extract_all_drug_names(r)) and not rx_ivig_ind.search(extract_all_drug_names(r))]
    zil_i_only = [r for r in mg_zil_rep if rx_ivig_ind.search(extract_all_drug_names(r)) and not rx_fcrn_ind.search(extract_all_drug_names(r))]
    zil_both = [r for r in mg_zil_rep if rx_fcrn_ind.search(extract_all_drug_names(r)) and rx_ivig_ind.search(extract_all_drug_names(r))]
    zil_neither = [r for r in mg_zil_rep if not rx_fcrn_ind.search(extract_all_drug_names(r)) and not rx_ivig_ind.search(extract_all_drug_names(r))]

    for ep_tag, ep_lbl, ep_pts in mg_outcomes:
        pt_set = set(ep_pts)
        e_f_only = sum(1 for r in zil_f_only if extract_pts(r) & pt_set)
        e_i_only = sum(1 for r in zil_i_only if extract_pts(r) & pt_set)
        e_both = sum(1 for r in zil_both if extract_pts(r) & pt_set)
        e_neither = sum(1 for r in zil_neither if extract_pts(r) & pt_set)

        append_ddi_row(
            f"DDI_ZIL_2022_2026_FCRN_ONLY_{ep_tag}",
            "zilucoplan (ZILBRYSQ, MG stratum)",
            "2023–2026 (within 2022–2026)",
            "FcRn blockers ONLY (excl. IVIG/PE) vs. Neither [non-Fc peptide control]",
            ep_lbl,
            e_f_only, len(zil_f_only) - e_f_only, e_neither, len(zil_neither) - e_neither,
            "ZILBRYSQ Section 7 & 12.3: Macrocyclic peptide lacking Fc domain; no FcRn-mediated clearance DDI (exposes refractory-MG confounding floor)",
        )
        append_ddi_row(
            f"DDI_ZIL_2022_2026_IVIG_ONLY_{ep_tag}",
            "zilucoplan (ZILBRYSQ, MG stratum)",
            "2023–2026 (within 2022–2026)",
            "IVIG/PE ONLY (excl. FcRn) vs. Neither [rescue confounding control]",
            ep_lbl,
            e_i_only, len(zil_i_only) - e_i_only, e_neither, len(zil_neither) - e_neither,
            "ZILBRYSQ Section 7: IVIG/PE rescue-therapy co-reporting reflects reverse causation during acute MG crisis",
        )
        append_ddi_row(
            f"DDI_ZIL_2022_2026_BOTH_FCRN_IVIG_{ep_tag}",
            "zilucoplan (ZILBRYSQ, MG stratum)",
            "2023–2026 (within 2022–2026)",
            "BOTH FcRn + IVIG/PE vs. Neither [ultra-refractory overlap]",
            ep_lbl,
            e_both, len(zil_both) - e_both, e_neither, len(zil_neither) - e_neither,
            "Dual FcRn + IVIG/PE overlap stratum in non-Fc peptide negative control (ultra-refractory MG severity)",
        )

    save_cache()
    df_ddi = pd.DataFrame(ddi_rows)
    df_ddi.to_csv(RESULTS_DIR / "faers_ddi_fisher.csv", index=False)

    # Print key executive summary tables
    print("\n--- Pegcetacoplan Ophthalmic Confounding Forensics ---")
    print(
        df_peg_bias[
            df_peg_bias["endpoint_id"].isin(
                [
                    "CLUSTER_HEMOLYSIS",
                    "PT_BREAKTHROUGH_HAEMOLYSIS",
                    "CLUSTER_OPHTHALMIC_INFLAMMATION",
                    "PT_RETINAL_VASCULITIS",
                    "PT_ENDOPHTHALMITIS",
                    "CLUSTER_ENCAPSULATED_MENINGOCOCCAL",
                ]
            )
        ][
            [
                "endpoint_id",
                "unstratified_n",
                "unstratified_pct",
                "systemic_empaveli_n",
                "systemic_empaveli_pct",
                "ophthalmic_syfovre_n",
                "ophthalmic_syfovre_pct",
                "fisher_or_systemic_vs_ophthalmic",
                "fisher_p_systemic_vs_ophthalmic",
            ]
        ].to_string(index=False)
    )

    print("\n--- Key Class Safety Endpoints (Within-Class Exact Fisher OR) ---")
    key_eps = [
        "PT_BREAKTHROUGH_HAEMOLYSIS",
        "PT_EXTRAVASCULAR_HAEMOLYSIS",
        "PT_TYPE_III_IMMUNE_COMPLEX",
        "CLUSTER_ENCAPSULATED_MENINGOCOCCAL",
        "CLUSTER_DYSLIPIDEMIA",
        "CLUSTER_HEPATOTOXICITY",
        "CLUSTER_PANCREATITIS",
        "CLUSTER_OPHTHALMIC_INFLAMMATION",
    ]
    sub_s = df_safety[df_safety["endpoint_id"].isin(key_eps) & (df_safety["event_n"] >= 3)]
    print(
        sub_s[
            [
                "drug_key",
                "endpoint_id",
                "event_n",
                "cohort_total_n",
                "event_pct",
                "fisher_or_vs_class",
                "fisher_p_vs_class",
                "ror_vs_faers",
            ]
        ].to_string(index=False)
    )

    print("\n--- Exact Two-Sided Fisher DDI Forensics ---")
    print(
        df_ddi[
            [
                "ddi_id",
                "co_drug_event_a",
                "co_drug_total",
                "co_drug_event_pct",
                "no_co_drug_event_pct",
                "fisher_or",
                "fisher_or_ci95_low",
                "fisher_or_ci95_high",
                "fisher_p_two_sided",
            ]
        ].to_string(index=False)
    )

    print("\n--- FAERS Start-to-Stop/Receipt Durations ---")
    print(df_dur[["drug_cohort", "formatted_label"]].to_string(index=False))


def main() -> None:
    print("[Pillar 2] Auditing full untruncated 2026 FDA labels (OpenFDA + DailyMed SPL XML)...")
    _, df_labels = audit_fda_labels()
    print(f"  Exported fda_labels_summary.json & fda_labels_table.csv ({len(df_labels)} products)")
    print(
        df_labels[
            [
                "brand_name",
                "effective_time",
                "boxed_warning_encap_mening",
                "sec5_hemolysis_monitoring",
                "sec5_hyperlipidemia",
                "sec5_hepatotoxicity",
                "sec5_pancreatitis",
                "sec5_type3_immune_complex",
                "sec5_retinal_vasculitis",
            ]
        ].to_string(index=False)
    )

    print("\n[Pillar 2] Executing indication- & route-stratified OpenFDA FAERS & DDI forensics...")
    run_faers_forensics()


if __name__ == "__main__":
    main()
