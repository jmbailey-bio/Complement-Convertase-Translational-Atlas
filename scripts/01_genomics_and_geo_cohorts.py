#!/usr/bin/env python3
"""
Pillar 1: Complement Convertase Target Genomics, Clinical Variants & Multi-Cohort Autoimmune GEO Validation.

Live data sources:
  1. Open Targets Platform GraphQL API v4 (target-disease associations, genetic constraint, tractability).
  2. NCBI ClinVar E-utilities + UniProtKB REST API (clinical C5 p.Arg885His/Cys, CFB, and C3 pathogenic variants).
  3. NCBI GEO FTP primary expression matrices across 4 human autoimmune/glomerular GEO series (5 compartment contrasts; N=195 biospecimens):
     - GSE93798 (IgA Nephropathy glomeruli, n=20 IgAN vs n=22 controls; GPL22945)
     - GSE32591 (Lupus Nephritis glomeruli n=32 vs n=14 controls; tubulointerstitium n=32 vs n=15 controls; GPL14663)
     - GSE104948 (ANCA-Associated Vasculitis glomeruli n=22 AAV vs n=18 living donors; GPL22945; note GEO ERCB sample-reuse disclosure)
     - GSE327102 (2026 paired generalized Myasthenia Gravis peripheral blood RNA-seq pre/post efgartigimod, n=10 pairs = 20 biospecimens)

Outputs (all tracked in results/):
  - results/genomics_opentargets.csv
  - results/genomics_target_tractability.csv
  - results/genomics_clinical_variants.csv
  - results/geo_cohort_summary.csv
  - results/geo_complement_validation.csv
"""

from __future__ import annotations

import gzip
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache" / "pillar1"
RESULTS_DIR = ROOT / "results"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "ComplementConvertaseAtlas/1.0 (academic translational study)"})

OPENTARGETS_URL = "https://api.platform.opentargets.org/api/v4/graphql"

TARGETS: Dict[str, str] = {
    "CFB": "ENSG00000243649",
    "CFD": "ENSG00000197766",
    "C3": "ENSG00000125730",
    "C5": "ENSG00000106804",
    "CFH": "ENSG00000000971",
    "C5AR1": "ENSG00000197405",
}

DISEASES: Dict[str, str] = {
    "MONDO_0005342": "IgA nephropathy",
    "MONDO_0005556": "Lupus nephritis",
    "MONDO_0018013": "C3 glomerulopathy",
    "MONDO_0016244": "Atypical hemolytic uremic syndrome",
    "MONDO_0009688": "Myasthenia gravis",
    "MONDO_0100244": "Paroxysmal nocturnal hemoglobinuria",
    "MONDO_0007915": "Systemic lupus erythematosus",
}

# Official NCBI Gene (Entrez) and Ensembl IDs for the 10-gene complement cascade panel
COMPLEMENT_PANEL: List[Dict[str, str]] = [
    {"symbol": "CFB", "entrez": "629", "ensembl": "ENSG00000243649", "role": "Proximal AP convertase protease"},
    {"symbol": "CFD", "entrez": "1675", "ensembl": "ENSG00000197766", "role": "Proximal AP initiator protease"},
    {"symbol": "C3", "entrez": "718", "ensembl": "ENSG00000125730", "role": "Central C3 convertase hub"},
    {"symbol": "C5", "entrez": "727", "ensembl": "ENSG00000106804", "role": "Terminal pathway initiator"},
    {"symbol": "CFH", "entrez": "3075", "ensembl": "ENSG00000000971", "role": "Soluble AP negative regulator"},
    {"symbol": "CFI", "entrez": "3426", "ensembl": "ENSG00000205403", "role": "C3b/C4b inactivator protease"},
    {"symbol": "C5AR1", "entrez": "728", "ensembl": "ENSG00000197405", "role": "Terminal C5a anaphylatoxin receptor"},
    {"symbol": "CR1", "entrez": "1378", "ensembl": "ENSG00000203710", "role": "Membrane C3b/C4b regulator"},
    {"symbol": "CD55", "entrez": "1604", "ensembl": "ENSG00000196352", "role": "Decay-accelerating factor (DAF)"},
    {"symbol": "CD59", "entrez": "966", "ensembl": "ENSG00000085063", "role": "Terminal MAC inhibitor"},
]


def download_cached(url: str, dest: Path, timeout: int = 60) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    for attempt in range(4):
        try:
            resp = SESSION.get(url, timeout=timeout)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            return dest
        except Exception as exc:
            if attempt == 3:
                raise RuntimeError(f"Failed downloading {url}: {exc}") from exc
            time.sleep(1.5 * (attempt + 1))
    return dest


def fetch_opentargets() -> Tuple[pd.DataFrame, pd.DataFrame]:
    cache_path = CACHE_DIR / "opentargets_complement.json"
    if cache_path.exists():
        raw_targets = json.loads(cache_path.read_text())
    else:
        query_meta = """
        query($id: String!) {
          target(ensemblId: $id) {
            id
            approvedSymbol
            approvedName
            geneticConstraint {
              constraintType
              exp
              obs
              oe
              oeLower
              oeUpper
              score
            }
            tractability {
              label
              modality
              value
            }
          }
        }
        """
        query_assoc = """
        query($id: String!, $index: Int!, $size: Int!) {
          target(ensemblId: $id) {
            associatedDiseases(page: {index: $index, size: $size}) {
              count
              rows {
                score
                disease { id name }
                datatypeScores { id score }
              }
            }
          }
        }
        """
        raw_targets = {}
        for sym, ens in TARGETS.items():
            r_meta = SESSION.post(OPENTARGETS_URL, json={"query": query_meta, "variables": {"id": ens}}, timeout=40)
            r_meta.raise_for_status()
            j_meta = r_meta.json()
            if "errors" in j_meta:
                raise RuntimeError(f"Open Targets error for {sym}: {j_meta['errors']}")
            t_data = j_meta["data"]["target"]

            # Paginate all associated diseases
            all_rows = []
            idx = 0
            page_size = 500
            while True:
                r_a = SESSION.post(
                    OPENTARGETS_URL,
                    json={"query": query_assoc, "variables": {"id": ens, "index": idx, "size": page_size}},
                    timeout=40,
                )
                r_a.raise_for_status()
                ja = r_a.json()
                if "errors" in ja:
                    raise RuntimeError(f"Open Targets assoc error for {sym}: {ja['errors']}")
                ad = ja["data"]["target"]["associatedDiseases"]
                rows = ad["rows"]
                all_rows.extend(rows)
                if len(all_rows) >= ad["count"] or not rows:
                    break
                idx += 1
            t_data["associatedDiseasesRows"] = all_rows
            t_data["associatedDiseasesTotal"] = len(all_rows)
            raw_targets[sym] = t_data
        cache_path.write_text(json.dumps(raw_targets, indent=2))

    assoc_records = []
    tract_records = []
    for sym, ens in TARGETS.items():
        td = raw_targets[sym]
        row_map = {r["disease"]["id"]: r for r in td["associatedDiseasesRows"]}
        for d_id, d_label in DISEASES.items():
            r = row_map.get(d_id)
            dt_map = {d["id"]: d["score"] for d in r["datatypeScores"]} if r else {}
            assoc_records.append(
                {
                    "gene_symbol": sym,
                    "ensembl_id": ens,
                    "disease_id": d_id,
                    "disease_name": d_label,
                    "ot_disease_label": r["disease"]["name"] if r else d_label,
                    "overall_score": round(float(r["score"]), 4) if r else 0.0,
                    "genetic_association": round(float(dt_map.get("genetic_association", 0.0)), 4),
                    "genetic_literature": round(float(dt_map.get("genetic_literature", 0.0)), 4),
                    "clinical_score": round(float(dt_map.get("clinical", 0.0)), 4),
                    "known_drug": round(float(dt_map.get("known_drug", 0.0)), 4),
                    "literature": round(float(dt_map.get("literature", 0.0)), 4),
                    "rna_expression": round(float(dt_map.get("rna_expression", 0.0)), 4),
                    "animal_model": round(float(dt_map.get("animal_model", 0.0)), 4),
                }
            )

        # Constraint & tractability summary
        c_map = {c["constraintType"]: c for c in (td.get("geneticConstraint") or [])}
        lof = c_map.get("lof", {})
        mis = c_map.get("mis", {})
        t_true = [t for t in (td.get("tractability") or []) if t.get("value")]
        sm_labels = [t["label"] for t in t_true if t["modality"] == "SM"]
        ab_labels = [t["label"] for t in t_true if t["modality"] == "AB"]
        oc_labels = [t["label"] for t in t_true if t["modality"] == "OC"]
        tract_records.append(
            {
                "gene_symbol": sym,
                "ensembl_id": ens,
                "approved_name": td["approvedName"],
                "total_associated_diseases": td["associatedDiseasesTotal"],
                "lof_oe": round(float(lof["oe"]), 4) if lof.get("oe") is not None else np.nan,
                "lof_oe_upper_loeuf": round(float(lof["oeUpper"]), 4) if lof.get("oeUpper") is not None else np.nan,
                "lof_pli": round(float(lof["score"]), 4) if lof.get("score") is not None else np.nan,
                "mis_oe": round(float(mis["oe"]), 4) if mis.get("oe") is not None else np.nan,
                "mis_z": round(float(mis["score"]), 4) if mis.get("score") is not None else np.nan,
                "sm_tractability": "; ".join(sm_labels),
                "ab_tractability": "; ".join(ab_labels),
                "other_clinical_modalities": "; ".join(oc_labels),
            }
        )

    df_assoc = pd.DataFrame(assoc_records)
    df_tract = pd.DataFrame(tract_records)
    df_assoc.to_csv(RESULTS_DIR / "genomics_opentargets.csv", index=False)
    df_tract.to_csv(RESULTS_DIR / "genomics_target_tractability.csv", index=False)
    return df_assoc, df_tract


def fetch_clinical_variants() -> pd.DataFrame:
    """Live verification of key clinical C5, CFB, and C3 variants from UniProtKB + ClinVar."""
    cache_path = CACHE_DIR / "clinical_variants_raw.json"
    uniprot_map = {
        "C5": ("P01031", [885]),
        "CFB": ("P00751", [32, 279, 286, 323]),
        "C3": ("P01024", [102, 155, 161, 616]),
    }
    if cache_path.exists():
        raw = json.loads(cache_path.read_text())
    else:
        raw = {"uniprot": {}, "clinvar": {}}
        for gene, (acc, positions) in uniprot_map.items():
            r = SESSION.get(f"https://rest.uniprot.org/uniprotkb/{acc}.json", timeout=30)
            r.raise_for_status()
            uj = r.json()
            feats = []
            for f in uj.get("features", []):
                if f.get("type") == "Natural variant":
                    pos = f.get("location", {}).get("start", {}).get("value")
                    if pos in positions:
                        feats.append(f)
            raw["uniprot"][gene] = {"accession": acc, "features": feats}

        # Live ClinVar queries for specific clinical complement variants
        clinvar_queries = [
            ("C5", "p.Arg885His", "C5[gene] AND Arg885His"),
            ("C5", "p.Arg885Cys", "C5[gene] AND Arg885Cys"),
            ("CFB", "p.Phe286Leu", "CFB[gene] AND Phe286Leu"),
            ("CFB", "p.Lys323Glu", "CFB[gene] AND Lys323Glu"),
            ("CFB", "p.Asp279Gly", "CFB[gene] AND Asp279Gly"),
            ("CFB", "p.Arg32Gln", "CFB[gene] AND Arg32Gln"),
            ("C3", "p.Arg161Trp", "C3[gene] AND Arg161Trp"),
            ("C3", "p.Lys155Gln", "C3[gene] AND Lys155Gln"),
            ("C3", "p.Arg102Gly", "C3[gene] AND Arg102Gly"),
        ]
        for gene, prot_change, term in clinvar_queries:
            time.sleep(0.35)
            es = SESSION.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                params={"db": "clinvar", "term": term, "retmax": 5, "retmode": "json"},
                timeout=20,
            )
            es.raise_for_status()
            ids = es.json().get("esearchresult", {}).get("idlist", [])
            summaries = []
            if ids:
                time.sleep(0.35)
                sm = SESSION.get(
                    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                    params={"db": "clinvar", "id": ",".join(ids[:3]), "retmode": "json"},
                    timeout=20,
                )
                sm.raise_for_status()
                sj = sm.json().get("result", {})
                for vid in ids[:3]:
                    if vid in sj:
                        summaries.append(sj[vid])
            raw["clinvar"][f"{gene}_{prot_change}"] = {"ids": ids, "summaries": summaries}
        cache_path.write_text(json.dumps(raw, indent=2))

    # Build clean variant table
    rows = []
    # Index UniProt variants by (gene, pos, alt)
    aa1_to_3 = {
        "A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys",
        "Q": "Gln", "E": "Glu", "G": "Gly", "H": "His", "I": "Ile",
        "L": "Leu", "K": "Lys", "M": "Met", "F": "Phe", "P": "Pro",
        "S": "Ser", "T": "Thr", "W": "Trp", "Y": "Tyr", "V": "Val",
    }
    up_index = {}
    for gene, payload in raw["uniprot"].items():
        acc = payload["accession"]
        for f in payload["features"]:
            pos = f["location"]["start"]["value"]
            orig = f.get("alternativeSequence", {}).get("originalSequence", "")
            alts = f.get("alternativeSequence", {}).get("alternativeSequences", [])
            alt = alts[0] if alts else ""
            p_str = f"p.{aa1_to_3.get(orig, orig)}{pos}{aa1_to_3.get(alt, alt)}"
            dbsnp = ""
            for xr in f.get("featureCrossReferences", []):
                if xr.get("database") == "dbSNP":
                    dbsnp = xr.get("id", "")
            pmids = [e["id"] for e in f.get("evidences", []) if e.get("source") == "PubMed"]
            up_index[(gene, p_str)] = {
                "uniprot_acc": acc,
                "uniprot_var_id": f.get("featureId", ""),
                "dbsnp_uniprot": dbsnp,
                "uniprot_desc": f.get("description", ""),
                "uniprot_pmids": ";".join(pmids),
            }

    def _extract_clinvar_rsids(sm: Dict[str, Any]) -> List[str]:
        out: List[str] = []
        for vs in sm.get("variation_set", []):
            for xr in vs.get("variation_xrefs", []):
                if xr.get("db_source") == "dbSNP" and xr.get("db_id"):
                    rs = "rs" + str(xr["db_id"]).lstrip("rs")
                    if rs not in out:
                        out.append(rs)
        return out

    def _extract_hgvs_c(title: str) -> str:
        m = re.search(r":(c\.[^\s()]+)", title or "")
        return m.group(1) if m else ""

    for key, cv in raw["clinvar"].items():
        gene, p_str = key.split("_", 1)
        up = up_index.get((gene, p_str), {})
        up_rsid = up.get("dbsnp_uniprot", "")

        # Filter ClinVar summaries matching the exact protein change
        matching_summaries = [
            sm for sm in cv["summaries"]
            if (p_str in sm.get("title", "") or f"({p_str})" in sm.get("title", ""))
        ]
        if not matching_summaries and cv["summaries"]:
            matching_summaries = [cv["summaries"][0]]

        # Strictly match exact DNA allele / dbSNP rsID!
        # Never pair a UniProt rsID with a ClinVar VCV carrying a DIFFERENT nucleotide change / rsID.
        selected_summaries: List[Dict[str, Any]] = []
        if up_rsid:
            rs_matches = [sm for sm in matching_summaries if up_rsid in _extract_clinvar_rsids(sm)]
            if rs_matches:
                selected_summaries.append(rs_matches[0])
            # For CFB p.Phe286Leu, also retain the second pathogenic nucleotide allele (c.856T>C, rs2482685692)
            # as its own distinct allele row with its OWN exact ClinVar rsID (never cross-joined to rs117905900!)
            if gene == "CFB" and p_str == "p.Phe286Leu":
                for sm in matching_summaries:
                    if sm not in selected_summaries:
                        selected_summaries.append(sm)
        if not selected_summaries and matching_summaries:
            selected_summaries.append(matching_summaries[0])

        for best in selected_summaries:
            cv_id = str(best.get("uid", ""))
            cv_acc = best.get("accession", "")
            cv_title = best.get("title", "")
            hgvs_c = _extract_hgvs_c(cv_title)
            cv_rsids = _extract_clinvar_rsids(best)
            cv_rsid = up_rsid if (up_rsid and up_rsid in cv_rsids) else (cv_rsids[0] if cv_rsids else "")
            if up_rsid and cv_rsids and up_rsid not in cv_rsids:
                # Distinct nucleotide allele encoding the same amino-acid change: do NOT attach UniProt's other rsID
                matched_up_rsid = ""
                exact_match = False
                up_annot_clean = re.sub(r";\s*dbSNP:rs\d+", "", up.get("uniprot_desc", ""))
                up_annot_clean = f"{up_annot_clean} [protein-level match; distinct DNA allele {hgvs_c}]".strip()
            else:
                matched_up_rsid = up_rsid
                exact_match = bool(cv_rsid and up_rsid and cv_rsid == up_rsid)
                up_annot_clean = up.get("uniprot_desc", "")

            # Enforce invariant: never export a mismatched (rsid, clinvar_accession) pair
            if cv_rsids:
                assert cv_rsid in cv_rsids, f"ClinVar rsID mismatch for {gene} {p_str} {cv_acc}: {cv_rsid} not in {cv_rsids}"

            g_class = best.get("germline_classification", {})
            clin_sig = g_class.get("description", "") if isinstance(g_class, dict) else ""
            review_status = g_class.get("review_status", "") if isinstance(g_class, dict) else ""
            traits = []
            if isinstance(g_class, dict):
                for ts in g_class.get("trait_set", []):
                    if ts.get("trait_name"):
                        traits.append(ts["trait_name"])
            rows.append(
                {
                    "gene": gene,
                    "protein_change": p_str,
                    "hgvs_c": hgvs_c,
                    "rsid": cv_rsid,
                    "uniprot_rsid": matched_up_rsid,
                    "hgvs_clinvar_verified": bool(
                        hgvs_c
                        and cv_acc
                        and (hgvs_c.lower() in cv_title.lower())
                        and (p_str.lower() in cv_title.lower())
                    ),
                    "rsid_allele_verified": bool(cv_rsid) and (exact_match or not matched_up_rsid),
                    "uniprot_accession": up.get("uniprot_acc", uniprot_map[gene][0]),
                    "uniprot_variant_id": up.get("uniprot_var_id", ""),
                    "clinvar_uid": cv_id,
                    "clinvar_accession": cv_acc,
                    "clinvar_significance": clin_sig,
                    "clinvar_review_status": review_status,
                    "clinvar_conditions": "; ".join(dict.fromkeys(traits))[:180],
                    "clinvar_title": cv_title,
                    "uniprot_annotation": up_annot_clean,
                    "uniprot_pmids": up.get("uniprot_pmids", ""),
                }
            )

    df_var = pd.DataFrame(rows)
    df_var.to_csv(RESULTS_DIR / "genomics_clinical_variants.csv", index=False)
    return df_var


def hedges_g(x_case: np.ndarray, x_ctrl: np.ndarray) -> float:
    n1, n2 = len(x_case), len(x_ctrl)
    if n1 < 2 or n2 < 2:
        return float("nan")
    s1 = np.var(x_case, ddof=1)
    s2 = np.var(x_ctrl, ddof=1)
    sp = math.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
    if sp == 0:
        return 0.0
    d = (float(np.mean(x_case)) - float(np.mean(x_ctrl))) / sp
    j = 1.0 - (3.0 / (4.0 * (n1 + n2 - 2) - 1.0))
    return d * j


def parse_series_matrix(gz_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Parse GEO series_matrix.txt.gz into (sample_metadata_df, expr_df indexed by ID_REF)."""
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()

    meta_rows: Dict[str, List[str]] = {}
    char_idx = 0
    table_start = None
    table_end = None
    for idx, line in enumerate(lines):
        if line.startswith("!series_matrix_table_begin"):
            table_start = idx + 1
        elif line.startswith("!series_matrix_table_end"):
            table_end = idx
            break
        elif line.startswith("!Sample_"):
            parts = [p.strip().strip('"') for p in line.rstrip("\n").split("\t")]
            key = parts[0].replace("!Sample_", "")
            if key == "characteristics_ch1":
                key = f"char_{char_idx}"
                char_idx += 1
            meta_rows[key] = parts[1:]

    meta_df = pd.DataFrame(meta_rows)
    if table_start is None or table_end is None or table_end <= table_start + 1:
        return meta_df, pd.DataFrame()

    header = [c.strip().strip('"') for c in lines[table_start].rstrip("\n").split("\t")]
    data_rows = []
    for line in lines[table_start + 1 : table_end]:
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 2:
            continue
        id_ref = parts[0].strip().strip('"')
        vals = [float(x) if x not in ("", "null", "NA", "NaN") else np.nan for x in parts[1:]]
        data_rows.append((id_ref, vals))

    expr = pd.DataFrame(
        [v for _, v in data_rows],
        index=[k for k, _ in data_rows],
        columns=header[1:],
    )
    return meta_df, expr


def extract_entrez_row(expr: pd.DataFrame, entrez: str) -> pd.Series | None:
    """Match either '629' (GPL14663) or '629_at' (GPL22945 Brainarray Entrez CDF)."""
    for key in (entrez, f"{entrez}_at"):
        if key in expr.index:
            s = expr.loc[key]
            if isinstance(s, pd.DataFrame):
                s = s.iloc[0]
            return s
    return None


def analyze_geo_cohorts() -> Tuple[pd.DataFrame, pd.DataFrame]:
    cohort_files = {
        "GSE93798": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE93nnn/GSE93798/matrix/GSE93798_series_matrix.txt.gz",
        "GSE32591": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE32nnn/GSE32591/matrix/GSE32591_series_matrix.txt.gz",
        "GSE104948_GPL22945": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE104nnn/GSE104948/matrix/GSE104948-GPL22945_series_matrix.txt.gz",
        "GSE327102_matrix": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE327nnn/GSE327102/matrix/GSE327102_series_matrix.txt.gz",
        "GSE327102_counts": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE327nnn/GSE327102/suppl/GSE327102_gene_counts_GEOv2.txt.gz",
    }
    paths = {k: download_cached(url, CACHE_DIR / f"{k}.gz") for k, url in cohort_files.items()}

    cohort_summaries: List[Dict[str, Any]] = []
    de_rows: List[Dict[str, Any]] = []

    def run_unpaired_contrast(
        cohort_id: str,
        pmid: str,
        disease: str,
        tissue: str,
        platform: str,
        expr: pd.DataFrame,
        case_gsms: List[str],
        ctrl_gsms: List[str],
        expr_scale: str,
    ) -> None:
        cohort_summaries.append(
            {
                "cohort_id": cohort_id,
                "pmid": pmid,
                "disease": disease,
                "tissue_compartment": tissue,
                "platform": platform,
                "design": "Unpaired case vs healthy living-donor control",
                "n_case": len(case_gsms),
                "n_control": len(ctrl_gsms),
                "n_total": len(case_gsms) + len(ctrl_gsms),
                "expression_scale": expr_scale,
            }
        )
        local_rows = []
        for g in COMPLEMENT_PANEL:
            s = extract_entrez_row(expr, g["entrez"])
            if s is None:
                continue
            x_case = s[case_gsms].dropna().to_numpy(dtype=float)
            x_ctrl = s[ctrl_gsms].dropna().to_numpy(dtype=float)
            # Check if matrix is already log2-transformed (Affymetrix RMA values ~2-15)
            mean_case = float(np.mean(x_case))
            mean_ctrl = float(np.mean(x_ctrl))
            med_case = float(np.median(x_case))
            med_ctrl = float(np.median(x_ctrl))
            log2fc = mean_case - mean_ctrl
            u_stat, mw_p = stats.mannwhitneyu(x_case, x_ctrl, alternative="two-sided")
            t_stat, t_p = stats.ttest_ind(x_case, x_ctrl, equal_var=False)
            hg = hedges_g(x_case, x_ctrl)
            local_rows.append(
                {
                    "cohort_id": cohort_id,
                    "disease": disease,
                    "tissue_compartment": tissue,
                    "platform": platform,
                    "gene_symbol": g["symbol"],
                    "entrez_id": g["entrez"],
                    "ensembl_id": g["ensembl"],
                    "pathway_role": g["role"],
                    "test_type": "Mann-Whitney U (two-sided)",
                    "n_case": len(x_case),
                    "n_control": len(x_ctrl),
                    "mean_case": round(mean_case, 4),
                    "mean_control": round(mean_ctrl, 4),
                    "median_case": round(med_case, 4),
                    "median_control": round(med_ctrl, 4),
                    "log2fc": round(log2fc, 4),
                    "effect_size": round(hg, 4),
                    "effect_size_metric": "Hedges' g (unpaired)",
                    "hedges_g": round(hg, 4),
                    "cohens_dz": np.nan,
                    "nonparam_stat": round(float(u_stat), 4),
                    "p_value": float(mw_p),
                    "parametric_t_p": float(t_p),
                }
            )
        pvals = [r["p_value"] for r in local_rows]
        _, qvals, _, _ = multipletests(pvals, method="fdr_bh")
        for r, q in zip(local_rows, qvals):
            r["fdr_bh_cohort"] = float(q)
        de_rows.extend(local_rows)

    # 1. GSE93798: IgA Nephropathy glomeruli (20 IgAN vs 22 healthy controls)
    m93, e93 = parse_series_matrix(paths["GSE93798"])
    case93 = m93.loc[m93["source_name_ch1"].str.contains("IgAN", case=False, na=False), "geo_accession"].tolist()
    ctrl93 = m93.loc[m93["source_name_ch1"].str.contains("control", case=False, na=False), "geo_accession"].tolist()
    assert len(case93) == 20 and len(ctrl93) == 22, f"Unexpected GSE93798 split: {len(case93)} vs {len(ctrl93)}"
    run_unpaired_contrast(
        cohort_id="GSE93798_IgAN_Glom",
        pmid="28646076",
        disease="IgA Nephropathy",
        tissue="Glomeruli",
        platform="GPL22945 (Affymetrix HGU133Plus2 Brainarray)",
        expr=e93,
        case_gsms=case93,
        ctrl_gsms=ctrl93,
        expr_scale="log2 RMA intensity",
    )

    # 2. GSE32591: Lupus Nephritis glomeruli (32 vs 14) and tubulointerstitium (32 vs 15)
    m32, e32 = parse_series_matrix(paths["GSE32591"])
    is_ln = m32["char_1"].str.contains("LN patient", case=False, na=False)
    is_ctrl = m32["char_1"].str.contains("control", case=False, na=False)
    is_glom = m32["char_2"].str.contains("Glomeruli", case=False, na=False)
    is_tub = m32["char_2"].str.contains("Tubulointerstitium", case=False, na=False)
    ln_glom_case = m32.loc[is_ln & is_glom, "geo_accession"].tolist()
    ln_glom_ctrl = m32.loc[is_ctrl & is_glom, "geo_accession"].tolist()
    ln_tub_case = m32.loc[is_ln & is_tub, "geo_accession"].tolist()
    ln_tub_ctrl = m32.loc[is_ctrl & is_tub, "geo_accession"].tolist()
    assert len(ln_glom_case) == 32 and len(ln_glom_ctrl) == 14
    assert len(ln_tub_case) == 32 and len(ln_tub_ctrl) == 15
    run_unpaired_contrast(
        cohort_id="GSE32591_LN_Glom",
        pmid="22723521",
        disease="Lupus Nephritis",
        tissue="Glomeruli",
        platform="GPL14663 (Affymetrix HGU133A Entrez CDF)",
        expr=e32,
        case_gsms=ln_glom_case,
        ctrl_gsms=ln_glom_ctrl,
        expr_scale="log2 RMA intensity",
    )
    run_unpaired_contrast(
        cohort_id="GSE32591_LN_Tub",
        pmid="22723521",
        disease="Lupus Nephritis",
        tissue="Tubulointerstitium",
        platform="GPL14663 (Affymetrix HGU133A Entrez CDF)",
        expr=e32,
        case_gsms=ln_tub_case,
        ctrl_gsms=ln_tub_ctrl,
        expr_scale="log2 RMA intensity",
    )

    # 3. GSE104948 (GPL22945): ANCA-Associated Vasculitis glomeruli (22 AAV vs 18 living donors)
    m104, e104 = parse_series_matrix(paths["GSE104948_GPL22945"])
    aav_case = m104.loc[m104["char_1"].str.contains("ANCA Associated Vasculitis", case=False, na=False), "geo_accession"].tolist()
    aav_ctrl = m104.loc[m104["title"].str.contains("Glom-LD_", case=False, na=False), "geo_accession"].tolist()
    assert len(aav_case) == 22 and len(aav_ctrl) == 18, f"Unexpected GSE104948 split: {len(aav_case)} vs {len(aav_ctrl)}"
    run_unpaired_contrast(
        cohort_id="GSE104948_AAV_Glom",
        pmid="29724730",
        disease="ANCA-Associated Vasculitis",
        tissue="Glomeruli",
        platform="GPL22945 (Affymetrix HGU133Plus2 Brainarray)",
        expr=e104,
        case_gsms=aav_case,
        ctrl_gsms=aav_ctrl,
        expr_scale="log2 RMA intensity",
    )

    # 4. GSE327102 (2026): Paired gMG peripheral blood RNA-seq pre vs post efgartigimod (n=10 pairs)
    counts_df = pd.read_csv(paths["GSE327102_counts"], sep="\t", compression="gzip")
    counts_df["ensembl_base"] = counts_df["Geneid"].astype(str).str.split(".").str[0]
    sample_cols = [c for c in counts_df.columns if c.startswith("MG")]
    pre_cols = sorted([c for c in sample_cols if c.endswith("_Pre")])
    post_cols = sorted([c for c in sample_cols if c.endswith("_Post")])
    assert len(pre_cols) == 10 and len(post_cols) == 10
    # Verify exact patient pairing
    assert [c.replace("_Pre", "") for c in pre_cols] == [c.replace("_Post", "") for c in post_cols]

    # Compute library-size normalized log2(CPM + 1)
    lib_sizes = counts_df[sample_cols].sum(axis=0)
    cpm = counts_df[sample_cols].div(lib_sizes, axis=1) * 1e6
    log2_cpm = np.log2(cpm + 1.0)
    log2_cpm.index = counts_df["ensembl_base"]

    cohort_summaries.append(
        {
            "cohort_id": "GSE327102_gMG_Blood_PostVsPre_Efgartigimod",
            "pmid": "2026 GEO RNA-seq",
            "disease": "Generalized Myasthenia Gravis (Post vs Pre FcRn blockade)",
            "tissue_compartment": "Peripheral blood",
            "platform": "GPL24676 (Illumina NovaSeq 6000 RNA-seq)",
            "design": "Paired longitudinal Post- vs Pre-efgartigimod (10 patients)",
            "n_case": len(post_cols),
            "n_control": len(pre_cols),
            "n_total": len(sample_cols),
            "expression_scale": "log2(CPM + 1)",
        }
    )

    gmg_rows = []
    for g in COMPLEMENT_PANEL:
        if g["ensembl"] not in log2_cpm.index:
            continue
        s = log2_cpm.loc[g["ensembl"]]
        if isinstance(s, pd.DataFrame):
            s = s.iloc[0]
        x_post = s[post_cols].to_numpy(dtype=float)
        x_pre = s[pre_cols].to_numpy(dtype=float)
        diff = x_post - x_pre
        log2fc = float(np.mean(diff))
        sd_diff = float(np.std(diff, ddof=1))
        dz = log2fc / sd_diff if sd_diff > 0 else 0.0
        if np.allclose(diff, 0.0):
            w_stat, w_p = 0.0, 1.0
        else:
            w_stat, w_p = stats.wilcoxon(x_post, x_pre, alternative="two-sided", zero_method="wilcox")
        t_stat, t_p = stats.ttest_rel(x_post, x_pre)
        gmg_rows.append(
            {
                "cohort_id": "GSE327102_gMG_Blood_PostVsPre_Efgartigimod",
                "disease": "Generalized Myasthenia Gravis (Post vs Pre FcRn)",
                "tissue_compartment": "Peripheral blood",
                "platform": "GPL24676 (Illumina NovaSeq 6000 RNA-seq)",
                "gene_symbol": g["symbol"],
                "entrez_id": g["entrez"],
                "ensembl_id": g["ensembl"],
                "pathway_role": g["role"],
                "test_type": "Paired Wilcoxon signed-rank (two-sided)",
                "n_case": len(x_post),
                "n_control": len(x_pre),
                "mean_case": round(float(np.mean(x_post)), 4),
                "mean_control": round(float(np.mean(x_pre)), 4),
                "median_case": round(float(np.median(x_post)), 4),
                "median_control": round(float(np.median(x_pre)), 4),
                "log2fc": round(log2fc, 4),
                "effect_size": round(dz, 4),
                "effect_size_metric": "Cohen's dz (paired)",
                "hedges_g": np.nan,
                "cohens_dz": round(dz, 4),
                "nonparam_stat": round(float(w_stat), 4),
                "p_value": float(w_p),
                "parametric_t_p": float(t_p) if not math.isnan(float(t_p)) else 1.0,
            }
        )
    pvals = [r["p_value"] for r in gmg_rows]
    _, qvals, _, _ = multipletests(pvals, method="fdr_bh")
    for r, q in zip(gmg_rows, qvals):
        r["fdr_bh_cohort"] = float(q)
    de_rows.extend(gmg_rows)

    df_summary = pd.DataFrame(cohort_summaries)
    df_de = pd.DataFrame(de_rows)
    # Global BH FDR across all cohort x gene tests
    _, global_q, _, _ = multipletests(df_de["p_value"].to_numpy(), method="fdr_bh")
    df_de["fdr_bh_global"] = global_q

    df_summary.to_csv(RESULTS_DIR / "geo_cohort_summary.csv", index=False)
    df_de.to_csv(RESULTS_DIR / "geo_complement_validation.csv", index=False)
    return df_summary, df_de


def main() -> None:
    print("[Pillar 1] Fetching Open Targets GraphQL associations & tractability...")
    df_ot, df_tract = fetch_opentargets()
    print(f"  Exported genomics_opentargets.csv ({len(df_ot)} rows) and genomics_target_tractability.csv ({len(df_tract)} rows)")

    print("[Pillar 1] Verifying clinical complement variants (UniProtKB + ClinVar)...")
    df_var = fetch_clinical_variants()
    print(f"  Exported genomics_clinical_variants.csv ({len(df_var)} rows)")

    print("[Pillar 1] Running multi-cohort human GEO complement transcriptomics...")
    df_sum, df_de = analyze_geo_cohorts()
    print(f"  Exported geo_cohort_summary.csv ({len(df_sum)} contrasts) and geo_complement_validation.csv ({len(df_de)} rows)")

    print("\n--- Open Targets Top Associations (overall_score >= 0.40) ---")
    print(df_ot[df_ot["overall_score"] >= 0.40].sort_values(["disease_name", "overall_score"], ascending=[True, False])[
        ["disease_name", "gene_symbol", "overall_score", "genetic_association", "clinical_score"]
    ].to_string(index=False))

    print("\n--- Clinical Variants Summary ---")
    print(df_var[["gene", "protein_change", "hgvs_c", "rsid", "clinvar_accession", "clinvar_significance", "clinvar_conditions"]].to_string(index=False))

    print("\n--- GEO Complement DE Highlights (CFB, CFD, C3, C5, C5AR1, CFH) ---")
    sub = df_de[df_de["gene_symbol"].isin(["CFB", "CFD", "C3", "C5", "C5AR1", "CFH", "CD55", "CD59"])]
    print(sub[["cohort_id", "gene_symbol", "log2fc", "effect_size", "effect_size_metric", "p_value", "fdr_bh_cohort"]].to_string(index=False))


if __name__ == "__main__":
    main()
