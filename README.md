# Complement Convertase Translational Atlas

Not yet passed internal AI review.

**Proximal vs. Terminal Complement Convertase Therapeutics: 2026 Cryo-EM Structural Forensics (`9TE1`/`9TE7`/`11MG`/`9U62`), Multi-Cohort Autoimmune Genomics, Indication-Stratified FAERS/DDI Safety, and Oral Factor B Analog Design**

**Author:** Jacob M. Bailey (`Independent Researcher`, ORCID: [0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772))  
**DOI:** [10.5281/zenodo.24915213](https://doi.org/10.5281/zenodo.24915213)  
**Preprint:** [`Complement_Convertase_Translational_Atlas_Preprint.pdf`](Complement_Convertase_Translational_Atlas_Preprint.pdf) ([Markdown source](Complement_Convertase_Translational_Atlas_Preprint.md))  
**License:** [MIT License](LICENSE)

---

## Overview

This repository provides a live-verified, reproducible translational pipeline integrating four empirical pillars around the 2026 structural complement convertase trilogy (**PDB `9U62`** active `C3bBbP–C3`, **PDB `11MG`/`11MH`** `C3bB–Cp60` pro-convertase, **PDB `9TE1`–`9TE8`** `C5–CVFBb` convertase states including full-SP-domain `9TE7`/`9TE2`, and **PDB `9Y6C`** `C5 TED–Ra30303`) and seven major FDA-approved originator systemic alternative-pathway (proximal) and terminal-C5 complement inhibitors plus intravitreal `SYFOVRE` as route comparator (classical-pathway C1s inhibitor `ENJAYMO` [sutimlimab], CHAPLE terminal-C5 mAb `VEOPOZ` [pozelimab], ophthalmic C5 aptamer `IZERVAY` [avacincaptad pegol], and eculizumab biosimilars `BKEMV`/`EPYSQLI` fall outside this eight-label panel; note that active-moiety `eculizumab` FAERS counts include 37 reports naming `BKEMV`/`EPYSQLI`):

| Pillar | Script | Primary Live Sources | Tracked Outputs |
|---|---|---|---|
| **1. Genomics & Autoimmune GEO** | `scripts/01_genomics_and_geo_cohorts.py` | Open Targets v4 GraphQL, UniProtKB, exact-allele ClinVar, NCBI GEO (`GSE93798`, `GSE32591`, `GSE104948`, `GSE327102`) | `results/genomics_*.csv`, `results/geo_*.csv` |
| **2. FAERS, DDI & 2026 FDA Labels** | `scripts/02_openfda_faers_ddi_and_labels.py` + `tests/test_openfda_fetch.py` | OpenFDA `drug/event.json` (21,053,772 reports), OpenFDA `drug/label.json`, DailyMed SPL XML v2 (`ZILBRYSQ`, eff. `20260203`) | `results/faers_*.csv`, `results/fda_labels_*.json/.csv` |
| **3. 3D Cryo-EM SASA & Ablation** | `scripts/03_pdb_convertase_sasa_and_ablation.py` | RCSB PDB mmCIF (`9TE1`, `9TE4`, `9TE7`, `9TE2`, `11MG`, `9U62`, `9Y6C`, `6RAV`, `6QSW`, `6T8U`, `5I5K`), 160-pt Shrake–Rupley SASA | `results/pdb_*.csv` |
| **4. Oral Factor B Analog Design** | `scripts/04_rdkit_cfb_analog_design.py` | RCSB CCD (`JGQ`, `JGT`, `MVZ`), ChEMBL, PubChem, RDKit graph-verified attachment & `rdCoordGen` | `results/rdkit_*.csv` |
| **5. Figures & PDF Build** | `scripts/05_generate_figures.py`, `scripts/build_pdf.py` | `05_generate_figures.py` reads strictly tracked `results/*.csv` (never `.cache/`); `build_pdf.py` compiles Markdown + figure PNGs via Chrome headless | `figures/Figure1–4*.png`, `*_Preprint.pdf` |

## Key Verified Findings

1. **Intrarenal Proximal Amplification, `C5AR1` Induction & Circulating C5 Context:** Across IgA nephropathy (`GSE93798`), lupus nephritis (`GSE32591`), and ANCA-associated vasculitis (`GSE104948`), human glomeruli consistently up-regulate `CFB` and `CFD` (Hedges' *g* = +1.00 to +2.50, all *q* ≤ 0.006) alongside `C3` (IgAN *g* = +0.90, AAV *g* = +3.44, LN glomeruli borderline *q* = 0.0525), lose podocyte `CR1` (*g* = −1.15 to −1.65), induce `C5AR1` in AAV (*g* = +1.62) and LN (*g* = +1.33; noting *NEJM*'s June 29, 2026 retraction of ADVOCATE, `PMID:42377355`), and show modest local `C5` mRNA reduction (*g* = −0.97 to −1.32, reconciled with hepatic circulating C5 protein and `ULTOMIRIS`'s October 21, 2026 FDA accelerated approval in primary IgAN, Supplement 46). In paired 2026 gMG blood RNA-seq pre/post FcRn blockade (`GSE327102`, *n* = 10 pairs), 0/10 complement genes met FDR < 0.05 (all *q* = 1.00; nominal `C3` paired Cohen's *dz* = +0.41).
2. **Route/Indication-Stratified Disjoint FAERS & Mutually Exclusive Negative-Control DDI Forensics:** OpenFDA's `openfda.brand_name` cross-stamps 835 of 1,903 pegcetacoplan reports as both `EMPAVELI` and `SYFOVRE`; official FDA `drugevent.yaml` route/product disambiguation resolves systemic `EMPAVELI` (*n* = 977; breakthrough hemolysis 7.88% vs. 0.00%, OR<sub>HA</sub> = 138.13, *p* = 3.49 × 10⁻²¹) from intravitreal `SYFOVRE` (*n* = 802; retinal vasculitis 6.48% vs. 0.00%, *p* = 3.99 × 10⁻¹⁹). In harmonized disjoint PNH reporting vs. ravulizumab, iptacopan (*n* = 412 vs. 2,936) shows lower proportional reporting of pure-PT extravascular hemolysis (OR = 0.175, *q* = 7.49 × 10⁻⁴; Suspect-drug sensitivity OR = 0.060) and higher dyslipidemia reporting (OR = 36.94, *q* = 1.44 × 10⁻¹⁰). Crovalimab + anti-C5 mAb switching enriches Type III immune complex reactions (76.9% vs. 10.2%, OR = 29.39, *p* = 5.99 × 10⁻⁷), while mutually exclusive, 2022–2026 calendar-restricted MG DDI testing shows that non-Fc peptide control `zilucoplan + FcRn ONLY` (OR = 3.38, *p* = 0.0037) mirrors `zilucoplan + IVIG ONLY` (OR = 3.30), exposing refractory-severity confounding alongside a stronger, hypothesis-generating reporting-odds signal on `eculizumab + FcRn ONLY` (OR = 7.92, *p* = 3.45 × 10⁻⁹).
3. **Triple-Convertase Non-Occlusion & Epitope Ablation:** Direct 160-point SASA multi-chain ablation proves `C3b`/`Properdin` (`9U62`, `S699A` construct), `C3b`/`Cp60` (`11MG`), and `CVF`/`C5` (`9TE7`/`9TE2`, full-length Bb `260..764`, `D279G`/`S699A`) impart exactly 0.000 Å² occlusion onto Factor B `His526`, pos. 699, and all 67 heavy atoms of crystal inhibitors (`6RAV:JGQ` conserved β-barrel core RMSD = 0.847 Å on `9U62`, 0.859 Å on `9TE7` [12.01–20.14 Å from CVF/C5], and 0.895 Å on `9TE2` [21.77–28.11 Å from CVF/C5]). `Arg885` is buried 83.70–85.47% across both `5I5K` ASU copies vs. 40.08–42.44% in `9TE1`/`9TE4`, while the 30-residue C5 TED zilucoplan epitope (`9Y6C` incl. covalent `8VH`, 785.27 Å²) has 0.000 Å² overlap with both `5I5K` and `9TE1`.
4. **Zwitterion-Preserving Exit-Vector Factor B Analogs:** Independent RDKit chiral graph-verified assembly along unobstructed `6RAV:JGQ` exit vectors (`O26`, `C20`, `C30`, `C31`) yields seven zwitterion-preserving, Lipinski/Veber-compliant, 0-PAINS/0-Brenk oral leads (`CFB-01`, `CFB-04`–`CFB-09`, including a 1*H*-tetrazol-5-yl bioisostere and non-lactonizing `C20` *meta*-hydroxymethyl benzoate) reducing neutral cLogP from 4.93 to 3.90–4.42 across TPSA 84.0–103.9 Å² (six in the ≥90 Å² peripheral-restriction heuristic window at 92.0–103.9 Å²; strictly in-silico hypotheses requiring wet-lab validation).

## Reproduction

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -v tests/test_openfda_fetch.py
python3 scripts/01_genomics_and_geo_cohorts.py
python3 scripts/02_openfda_faers_ddi_and_labels.py
python3 scripts/03_pdb_convertase_sasa_and_ablation.py
python3 scripts/04_rdkit_cfb_analog_design.py
python3 scripts/05_generate_figures.py
python3 scripts/build_pdf.py
```
