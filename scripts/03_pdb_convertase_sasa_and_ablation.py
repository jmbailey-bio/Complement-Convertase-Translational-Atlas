#!/usr/bin/env python3
"""
Pillar 3: 2026 Cryo-EM & X-Ray Structural Forensics — Direct 160-Point Shrake-Rupley SASA,
Multi-Chain Coordinate Ablation, and Convertase Active-Site Steric Occlusion Analysis.

Analyzes 11 real RCSB PDB mmCIF structures (cached in .cache/pillar3/):
  - 9TE1 (2026-10-28, 2.97 A cryo-EM C5-CVFBb composite; Chain J vWA 260..470 only; Andersen & Almeida, PMID:43099034)
  - 9TE4 (2026-10-28, 3.48 A cryo-EM C5*-CVFBb state 2.1; Chain J vWA 260..474 only; Andersen & Almeida, PMID:43099034)
  - 9TE7 (2026-10-28, 3.48 A cryo-EM C5-CVFBb state 1.2; FULL Chain J 260..764 incl. SP domain, D279G/S699A; PMID:43099034)
  - 9TE2 (2026-10-28, 3.89 A cryo-EM C5*-CVFBb state 2.3; FULL Chain J 260..764 incl. SP domain, D279G/S699A; PMID:43099034)
  - 11MG (2026-06-17, 2.88 A cryo-EM human C3bB pro-convertase + compstatin Cp60; Ricklin, PMID:42063338)
  - 9U62 (2026-01-14, 2.70 A cryo-EM active C3bBbP-C3 convertase; Xiao, PMID:41719406)
      Verified chain assignments in 9U62:
        Chain E = convertase C3b (23..1663 with cleaved C3a gap 665..751; residues 664 & 752 modeled; contacts Bb vWA at 2.34 A)
        Chain B = Factor B Bb catalytic subunit (260..764; vWA + SP triad H526/D576/S699; catalytically inactive S699A construct—mmCIF labels B:699 SER with OG unobserved, backbone+CB atoms only)
        Chain P = Properdin (313..453; contacts Bb vWA at 3.28 A)
        Chains C + D = substrate C3 (beta 23..663 + intact alpha 672..1657 with scissile loop L744-R748|S749)
  - 9Y6C (2025-12-24, 2.00 A X-ray C5 TED + Ra30303/zilucoplan class incl. covalently linked 8VH; Ricardo, PMID:41379101)
  - 6RAV (2019-03-27, 1.70 A X-ray Factor B SP + iptacopan / JGQ; copies AAA & BBB; Schubart/Mainolfi, PMID:30926668)
  - 6QSW (2019-03-27, 1.64 A X-ray Factor B SP + JGT; Schubart, PMID:30926668)
  - 6T8U (2020-03-04, 2.84 A X-ray Factor B SP + MVZ; Mainolfi, PMID:32073845)
  - 5I5K (2016-03-16, 4.20 A X-ray C5 + eculizumab Fab; copies B+H+L & A+X+Y; Schatz-Jakobsen/Andersen, PMID:27194791)

Exports (all tracked in results/ so figure scripts never read .cache/):
  - results/pdb_structure_summary.csv
  - results/pdb_cfb_pocket_sasa.csv
  - results/pdb_ligand_heavy_atom_sasa.csv
  - results/pdb_convertase_alignment_qc.csv
  - results/pdb_c5_c3_interface_ablation.csv
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests
from Bio import Align
from Bio.PDB import MMCIFParser, Superimposer
from Bio.PDB.Atom import Atom
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.Residue import Residue
from Bio.PDB.SASA import ShrakeRupley
from Bio.PDB.Structure import Structure

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache" / "pillar3"
RESULTS_DIR = ROOT / "results"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "ComplementConvertaseAtlas/1.0 (academic translational study)"})

AA31 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

# Tien et al. (2013, PLoS ONE 8:e80635) theoretical MaxASA (A^2) for normalized relative ASA (rASA)
TIEN_MAX_ASA: Dict[str, float] = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}

PDB_IDS = ["9TE1", "9TE4", "9TE7", "9TE2", "11MG", "9U62", "9Y6C", "6RAV", "6QSW", "6T8U", "5I5K"]
# Note: 8VH is covalently linked to Ra30303 in 9Y6C Chain B and MUST NOT be stripped as buffer!
WATER_AND_BUFFER = {"HOH", "SO4", "PO4", "GOL", "EDO", "PEG", "DMS", "ACT", "CL", "NA", "ZN", "MG", "NI", "CA"}


def download_pdb_and_meta(pdb_id: str) -> Tuple[Path, Dict[str, Any]]:
    cif_path = CACHE_DIR / f"{pdb_id}.cif"
    meta_path = CACHE_DIR / f"{pdb_id}_meta.json"
    if not cif_path.exists():
        r = SESSION.get(f"https://files.rcsb.org/download/{pdb_id}.cif", timeout=60)
        r.raise_for_status()
        cif_path.write_bytes(r.content)
    if not meta_path.exists():
        r = SESSION.get(f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}", timeout=30)
        r.raise_for_status()
        meta_path.write_text(json.dumps(r.json(), indent=2))
    return cif_path, json.loads(meta_path.read_text())


def clone_residue_fresh(res: Residue, strip_hydrogens: bool = True) -> Residue:
    """Create a fresh Bio.PDB Residue with clean Atom instances (no stale cached full_id)."""
    new_res = Residue(res.id, res.resname, res.segid)
    seen_names: Set[str] = set()
    for atom in res.get_atoms():
        aname = atom.get_name()
        elem = (atom.element or "").strip().upper()
        if strip_hydrogens and (elem == "H" or aname.startswith("H")):
            continue
        if aname in seen_names:
            continue
        seen_names.add(aname)
        a_new = Atom(
            name=aname,
            coord=np.array(atom.get_coord(), dtype=np.float64),
            bfactor=float(atom.get_bfactor()),
            occupancy=float(atom.get_occupancy()),
            altloc=" ",
            fullname=atom.get_fullname(),
            serial_number=atom.get_serial_number() or 0,
            element=elem if elem else aname[0],
        )
        new_res.add(a_new)
    return new_res


def build_clean_model(
    src_model: Model,
    keep_chains: Optional[Iterable[str]] = None,
    keep_het_resnames: Optional[Set[str]] = None,
    extra_chains: Optional[List[Chain]] = None,
    strip_hydrogens: bool = True,
) -> Model:
    """
    Build a fresh Structure -> Model hierarchy with clean Atoms so Bio.PDB ShrakeRupley
    never encounters stale cached full_ids or disordered altloc collisions.
    """
    keep_set = set(keep_chains) if keep_chains is not None else None
    het_keep = set(keep_het_resnames) if keep_het_resnames is not None else set()
    st = Structure("clean")
    new_model = Model(0)
    st.add(new_model)
    for ch in src_model.get_chains():
        if keep_set is not None and ch.id not in keep_set:
            continue
        new_ch = Chain(ch.id)
        for res in ch.get_residues():
            resname = res.resname.strip()
            if resname in WATER_AND_BUFFER and resname not in het_keep:
                continue
            if res.id[0] != " " and resname not in het_keep:
                continue
            new_res = clone_residue_fresh(res, strip_hydrogens=strip_hydrogens)
            if len(new_res) > 0:
                new_ch.add(new_res)
        if len(new_ch) > 0:
            new_model.add(new_ch)
    if extra_chains:
        for ech in extra_chains:
            new_ch = Chain(ech.id)
            for res in ech.get_residues():
                new_res = clone_residue_fresh(res, strip_hydrogens=strip_hydrogens)
                if len(new_res) > 0:
                    new_ch.add(new_res)
            if len(new_ch) > 0:
                new_model.add(new_ch)
    return new_model


def compute_sasa_160_residue(model: Model) -> Dict[Tuple[str, Tuple[Any, ...]], float]:
    """
    Exact 160-point Shrake-Rupley SASA at atom level summed directly over each residue's atoms
    (avoids Bio.PDB level='R' full_id dictionary lookup edge cases).
    """
    sr = ShrakeRupley(n_points=160)
    sr.compute(model, level="A")
    out: Dict[Tuple[str, Tuple[Any, ...]], float] = {}
    for ch in model.get_chains():
        for res in ch.get_residues():
            out[(ch.id, res.id)] = float(sum(float(a.sasa) for a in res.get_atoms()))
    return out


def compute_sasa_160_atom(model: Model) -> Dict[Tuple[str, Tuple[Any, ...], str], float]:
    sr = ShrakeRupley(n_points=160)
    sr.compute(model, level="A")
    out: Dict[Tuple[str, Tuple[Any, ...], str], float] = {}
    for ch in model.get_chains():
        for res in ch.get_residues():
            for atom in res.get_atoms():
                out[(ch.id, res.id, atom.get_name())] = float(atom.sasa)
    return out


def chain_sequence_and_residues(chain: Chain) -> Tuple[str, List[Residue]]:
    std = [r for r in chain.get_residues() if r.id[0] == " " and r.resname in AA31]
    seq = "".join(AA31[r.resname] for r in std)
    return seq, std


def align_chains_residue_map(ref_chain: Chain, target_chain: Chain) -> Dict[Tuple[Any, ...], Residue]:
    seq_ref, res_ref = chain_sequence_and_residues(ref_chain)
    seq_tgt, res_tgt = chain_sequence_and_residues(target_chain)

    aligner = Align.PairwiseAligner()
    aligner.mode = "local"
    aligner.match_score = 3.0
    aligner.mismatch_score = -2.0
    aligner.open_gap_score = -8.0
    aligner.extend_gap_score = -1.0
    aln = aligner.align(seq_ref, seq_tgt)[0]

    mapping: Dict[Tuple[Any, ...], Residue] = {}
    for (r_s, r_e), (t_s, t_e) in zip(aln.aligned[0], aln.aligned[1]):
        for ri, ti in zip(range(r_s, r_e), range(t_s, t_e)):
            mapping[res_ref[ri].id] = res_tgt[ti]
    return mapping


def min_dist_atom_to_residues(atom_coord: np.ndarray, residues: Iterable[Residue]) -> Tuple[float, str]:
    best_d = 999.0
    best_lbl = ""
    for res in residues:
        for a in res.get_atoms():
            if (a.element or "").upper() == "H":
                continue
            d = float(np.linalg.norm(atom_coord - a.get_coord()))
            if d < best_d:
                best_d = d
                ic = res.id[2].strip()
                best_lbl = f"{res.get_parent().id}:{res.resname}{res.id[1]}{ic}:{a.get_name()}"
    return best_d, best_lbl


def min_dist_residue_to_residues(res: Residue, other_residues: Iterable[Residue]) -> float:
    coords1 = np.array([a.get_coord() for a in res.get_atoms() if (a.element or "").upper() != "H"])
    coords2 = np.array([a.get_coord() for r in other_residues for a in r.get_atoms() if (a.element or "").upper() != "H"])
    if len(coords1) == 0 or len(coords2) == 0:
        return 999.0
    diff = coords1[:, None, :] - coords2[None, :, :]
    return float(np.min(np.sqrt(np.sum(diff * diff, axis=-1))))


def main() -> None:
    parser = MMCIFParser(QUIET=True)
    structures: Dict[str, Structure] = {}
    summary_rows = []

    print(f"[Pillar 3] Loading {len(PDB_IDS)} mmCIF structures and metadata...")
    for pid in PDB_IDS:
        cif_path, meta = download_pdb_and_meta(pid)
        structures[pid] = parser.get_structure(pid, str(cif_path))
        model = next(structures[pid].get_models())
        chain_desc = []
        for ch in model.get_chains():
            std = [r for r in ch.get_residues() if r.id[0] == " "]
            if std:
                chain_desc.append(f"{ch.id}({len(std)}:{std[0].id[1]}..{std[-1].id[1]})")
        res_list = meta.get("rcsb_entry_info", {}).get("resolution_combined", [])
        res_val = float(res_list[0]) if res_list else np.nan
        rel_date = str(meta.get("rcsb_accession_info", {}).get("initial_release_date", ""))[:10]
        method = meta.get("exptl", [{}])[0].get("method", "")
        summary_rows.append(
            {
                "pdb_id": pid,
                "release_date": rel_date,
                "method": method,
                "resolution_angstrom": round(res_val, 2) if not math.isnan(res_val) else np.nan,
                "title": meta.get("struct", {}).get("title", ""),
                "polymer_chains": "; ".join(chain_desc),
            }
        )
    df_struct = pd.DataFrame(summary_rows)
    df_struct.to_csv(RESULTS_DIR / "pdb_structure_summary.csv", index=False)
    print(f"  Exported pdb_structure_summary.csv ({len(df_struct)} structures)")

    # -----------------------------------------------------------------------
    # PART A: Factor B Catalytic Triad, Iptacopan Pocket, & aHUS vWA Variants
    #         Direct 160-pt Shrake-Rupley SASA & Multi-Chain Coordinate Ablation
    # -----------------------------------------------------------------------
    print("[Pillar 3] Running Factor B catalytic triad, iptacopan pocket, and aHUS vWA SASA ablation...")

    m_6rav = next(structures["6RAV"].get_models())
    m_6qsw = next(structures["6QSW"].get_models())
    m_6t8u = next(structures["6T8U"].get_models())
    m_9u62 = next(structures["9U62"].get_models())
    m_11mg = next(structures["11MG"].get_models())
    m_9te1 = next(structures["9TE1"].get_models())
    m_9te4 = next(structures["9TE4"].get_models())
    m_9te7 = next(structures["9TE7"].get_models())
    m_9te2 = next(structures["9TE2"].get_models())

    ch_6rav = m_6rav["AAA"]
    lig_jgq = [r for r in ch_6rav.get_residues() if r.resname == "JGQ"][0]
    std_6rav = [r for r in ch_6rav.get_residues() if r.id[0] == " " and r.resname in AA31]
    pocket_6rav_ids: List[Tuple[Any, ...]] = []
    pocket_6rav_min_dist: Dict[Tuple[Any, ...], float] = {}
    for res in std_6rav:
        d = min_dist_residue_to_residues(res, [lig_jgq])
        if d <= 4.5:
            pocket_6rav_ids.append(res.id)
            pocket_6rav_min_dist[res.id] = d

    map_6rav_to_9u62 = align_chains_residue_map(m_6rav["AAA"], m_9u62["B"])
    map_6rav_to_11mg = align_chains_residue_map(m_6rav["AAA"], m_11mg["D"])
    map_6rav_to_9te7 = align_chains_residue_map(m_6rav["AAA"], m_9te7["J"])
    map_6rav_to_9te2 = align_chains_residue_map(m_6rav["AAA"], m_9te2["J"])
    map_6rav_to_6qsw = align_chains_residue_map(m_6rav["AAA"], m_6qsw["AAA"])
    map_6rav_to_6t8u = align_chains_residue_map(m_6rav["AAA"], m_6t8u["AAA"])

    triad_6rav_ids = [(" ", 57, " "), (" ", 102, " "), (" ", 195, " ")]
    for tid in triad_6rav_ids:
        r_9u = map_6rav_to_9u62.get(tid)
        r_11 = map_6rav_to_11mg.get(tid)
        r_t7 = map_6rav_to_9te7.get(tid)
        print(
            f"  Triad map verify: 6RAV {ch_6rav[tid].resname}{tid[1]} -> "
            f"9U62 {r_9u.resname}{r_9u.id[1]} (atoms={[a.get_name() for a in r_9u.get_atoms()]}) | "
            f"11MG {r_11.resname}{r_11.id[1]} | 9TE7 {r_t7.resname}{r_t7.id[1]}"
        )

    cp60_nonstd = {"DTY", "EXL", "SAR", "IML"}

    # Isolated vs Complex SASA calculations (strict monotonicity asserted on every single pair!)
    sasa_6rav_apo = compute_sasa_160_residue(build_clean_model(m_6rav, keep_chains=["AAA"]))
    sasa_6rav_holo = compute_sasa_160_residue(build_clean_model(m_6rav, keep_chains=["AAA"], keep_het_resnames={"JGQ"}))

    sasa_6qsw_apo = compute_sasa_160_residue(build_clean_model(m_6qsw, keep_chains=["AAA"]))
    sasa_6qsw_holo = compute_sasa_160_residue(build_clean_model(m_6qsw, keep_chains=["AAA"], keep_het_resnames={"JGT"}))

    sasa_6t8u_apo = compute_sasa_160_residue(build_clean_model(m_6t8u, keep_chains=["AAA"]))
    sasa_6t8u_holo = compute_sasa_160_residue(build_clean_model(m_6t8u, keep_chains=["AAA"], keep_het_resnames={"MVZ"}))

    sasa_11mg_iso_fb = compute_sasa_160_residue(build_clean_model(m_11mg, keep_chains=["D"]))
    sasa_11mg_complex = compute_sasa_160_residue(build_clean_model(m_11mg, keep_chains=["A", "B", "C", "D"], keep_het_resnames=cp60_nonstd))

    # 9U62 verified chains: B=Bb (S699A inactive mutant construct), E=convertase C3b, P=Properdin, C+D=substrate C3
    sasa_9u62_iso_bb = compute_sasa_160_residue(build_clean_model(m_9u62, keep_chains=["B"]))
    sasa_9u62_c3bbbp = compute_sasa_160_residue(build_clean_model(m_9u62, keep_chains=["E", "B", "P"]))
    sasa_9u62_full = compute_sasa_160_residue(build_clean_model(m_9u62, keep_chains=["E", "B", "P", "C", "D"]))

    sasa_9te1_iso_bb = compute_sasa_160_residue(build_clean_model(m_9te1, keep_chains=["J"]))
    sasa_9te1_full = compute_sasa_160_residue(build_clean_model(m_9te1, keep_chains=["A", "B", "C", "D", "E", "J"]))

    sasa_9te4_iso_bb = compute_sasa_160_residue(build_clean_model(m_9te4, keep_chains=["J"]))
    sasa_9te4_full = compute_sasa_160_residue(build_clean_model(m_9te4, keep_chains=["A", "B", "C", "D", "E", "J"]))

    # 9TE7 (state 1.2, 3.48 A) & 9TE2 (state 2.3, 3.89 A): FULL Chain J (260..764, incl. SP domain, D279G/S699A)
    chs_9te7 = [c.id for c in m_9te7.get_chains()]
    sasa_9te7_iso_bb = compute_sasa_160_residue(build_clean_model(m_9te7, keep_chains=["J"]))
    sasa_9te7_full = compute_sasa_160_residue(build_clean_model(m_9te7, keep_chains=chs_9te7))

    chs_9te2 = [c.id for c in m_9te2.get_chains()]
    sasa_9te2_iso_bb = compute_sasa_160_residue(build_clean_model(m_9te2, keep_chains=["J"]))
    sasa_9te2_full = compute_sasa_160_residue(build_clean_model(m_9te2, keep_chains=chs_9te2))

    sp_target_ids = list(dict.fromkeys(triad_6rav_ids + pocket_6rav_ids))
    pocket_rows = []
    for rid in sp_target_ids:
        r_6rav = ch_6rav[rid]
        r_9u62 = map_6rav_to_9u62.get(rid)
        r_11mg = map_6rav_to_11mg.get(rid)
        r_9te7 = map_6rav_to_9te7.get(rid)
        r_9te2 = map_6rav_to_9te2.get(rid)
        r_6qsw = map_6rav_to_6qsw.get(rid)
        r_6t8u = map_6rav_to_6t8u.get(rid)
        uniprot_num = r_9u62.id[1] if r_9u62 else np.nan
        mature_num = r_11mg.id[1] if r_11mg else np.nan
        chymo_lbl = f"{r_6rav.resname}{rid[1]}{rid[2].strip()}"
        role = "Catalytic triad" if rid in triad_6rav_ids else "Iptacopan (JGQ) <=4.5 A pocket"

        entries = [
            ("6RAV", "AAA", rid, r_6rav.resname, "Apo vs +JGQ (iptacopan)", sasa_6rav_apo.get(("AAA", rid), np.nan), sasa_6rav_holo.get(("AAA", rid), np.nan), ""),
            ("6QSW", "AAA", r_6qsw.id if r_6qsw else None, r_6qsw.resname if r_6qsw else "", "Apo vs +JGT", sasa_6qsw_apo.get(("AAA", r_6qsw.id), np.nan) if r_6qsw else np.nan, sasa_6qsw_holo.get(("AAA", r_6qsw.id), np.nan) if r_6qsw else np.nan, ""),
            ("6T8U", "AAA", r_6t8u.id if r_6t8u else None, r_6t8u.resname if r_6t8u else "", "Apo vs +MVZ", sasa_6t8u_apo.get(("AAA", r_6t8u.id), np.nan) if r_6t8u else np.nan, sasa_6t8u_holo.get(("AAA", r_6t8u.id), np.nan) if r_6t8u else np.nan, ""),
            ("11MG", "D", r_11mg.id if r_11mg else None, r_11mg.resname if r_11mg else "", "Isolated FB vs C3bB+Cp60 pro-convertase", sasa_11mg_iso_fb.get(("D", r_11mg.id), np.nan) if r_11mg else np.nan, sasa_11mg_complex.get(("D", r_11mg.id), np.nan) if r_11mg else np.nan, ""),
            ("9U62_C3bBbP", "B", r_9u62.id if r_9u62 else None, r_9u62.resname if r_9u62 else "", "Isolated Bb vs active C3bBbP scaffold (E+B+P, no substrate C3)", sasa_9u62_iso_bb.get(("B", r_9u62.id), np.nan) if r_9u62 else np.nan, sasa_9u62_c3bbbp.get(("B", r_9u62.id), np.nan) if r_9u62 else np.nan, "S699A inactive construct (mmCIF labels SER; OG unobserved, backbone+CB only)" if rid == (" ", 195, " ") else ""),
            ("9U62_full", "B", r_9u62.id if r_9u62 else None, r_9u62.resname if r_9u62 else "", "Isolated Bb vs substrate-bound C3bBbP-C3 (E+B+P+C+D)", sasa_9u62_iso_bb.get(("B", r_9u62.id), np.nan) if r_9u62 else np.nan, sasa_9u62_full.get(("B", r_9u62.id), np.nan) if r_9u62 else np.nan, "S699A inactive construct (mmCIF labels SER; OG unobserved, backbone+CB only)" if rid == (" ", 195, " ") else ""),
            ("9TE7", "J", r_9te7.id if r_9te7 else None, r_9te7.resname if r_9te7 else "", "Isolated Bb (full 260..764) vs C5-CVFBb state 1.2", sasa_9te7_iso_bb.get(("J", r_9te7.id), np.nan) if r_9te7 else np.nan, sasa_9te7_full.get(("J", r_9te7.id), np.nan) if r_9te7 else np.nan, "S699A inactive construct (modeled ALA699)" if rid == (" ", 195, " ") else ""),
            ("9TE2", "J", r_9te2.id if r_9te2 else None, r_9te2.resname if r_9te2 else "", "Isolated Bb (full 260..764) vs C5*-CVFBb state 2.3", sasa_9te2_iso_bb.get(("J", r_9te2.id), np.nan) if r_9te2 else np.nan, sasa_9te2_full.get(("J", r_9te2.id), np.nan) if r_9te2 else np.nan, "S699A inactive construct (modeled ALA699)" if rid == (" ", 195, " ") else ""),
        ]
        for pdb_tag, ch_id, res_id, resn, contrast, s_iso, s_cpx, construct_note in entries:
            if res_id is None or math.isnan(s_iso):
                continue
            delta = s_iso - s_cpx
            assert delta >= -1e-6, f"Non-monotonic SASA in {pdb_tag} {ch_id}:{res_id}: iso={s_iso}, cpx={s_cpx}"
            delta = max(0.0, delta)
            pct_bur = (100.0 * delta / s_iso) if s_iso > 1e-6 else 0.0
            # For 9U62 B:699 (S699A construct with OG unobserved), normalize rASA by ALA MaxASA (129 A^2)
            max_asa = TIEN_MAX_ASA.get("ALA" if ("S699A" in construct_note) else resn, np.nan)
            rasa_iso = round(s_iso / max_asa, 4) if (max_asa and not math.isnan(max_asa)) else np.nan
            rasa_cpx = round(s_cpx / max_asa, 4) if (max_asa and not math.isnan(max_asa)) else np.nan
            pocket_rows.append(
                {
                    "domain": "Bb Serine Protease (SP)",
                    "residue_role": role,
                    "uniprot_pos": int(uniprot_num) if not math.isnan(uniprot_num) else "",
                    "mature_pos": int(mature_num) if not math.isnan(mature_num) else "",
                    "chymo_label": chymo_lbl,
                    "pdb_state": pdb_tag,
                    "chain_id": ch_id,
                    "pdb_resnum": f"{res_id[1]}{res_id[2].strip()}",
                    "resname": resn,
                    "construct_note": construct_note,
                    "ablation_contrast": contrast,
                    "sasa_isolated_A2": round(s_iso, 3),
                    "sasa_complex_A2": round(s_cpx, 3),
                    "delta_sasa_buried_A2": round(delta, 3),
                    "pct_buried": round(pct_bur, 2),
                    "rasa_isolated": rasa_iso,
                    "rasa_complex": rasa_cpx,
                    "dist_to_jgq_6rav_A": round(pocket_6rav_min_dist.get(rid, np.nan), 2) if rid in pocket_6rav_min_dist else np.nan,
                }
            )

    # 3 pathogenic aHUS gain-of-function CFB vWA variants across 11MG, 9U62, 9TE1, 9TE4, 9TE7, 9TE2
    vwa_variants = [
        (279, 254, "ASP", "CFB p.Asp279Gly (aHUS GoF, MIDAS-adjacent)"),
        (286, 261, "PHE", "CFB p.Phe286Leu (aHUS GoF, C3b/CVF interface)"),
        (323, 298, "LYS", "CFB p.Lys323Glu (aHUS GoF, C3b/CVF interface)"),
    ]
    for up_pos, mat_pos, exp_aa, role in vwa_variants:
        for pdb_tag, ch_id, pos, contrast, s_iso_map, s_cpx_map, model_ref in [
            ("11MG", "D", mat_pos, "Isolated FB vs C3bB+Cp60 pro-convertase", sasa_11mg_iso_fb, sasa_11mg_complex, m_11mg),
            ("9U62_C3bBbP", "B", up_pos, "Isolated Bb vs active C3bBbP scaffold (E+B+P)", sasa_9u62_iso_bb, sasa_9u62_c3bbbp, m_9u62),
            ("9U62_full", "B", up_pos, "Isolated Bb vs substrate-bound C3bBbP-C3 (E+B+P+C+D)", sasa_9u62_iso_bb, sasa_9u62_full, m_9u62),
            ("9TE1", "J", up_pos, "Isolated Bb vWA vs C5-CVFBb composite", sasa_9te1_iso_bb, sasa_9te1_full, m_9te1),
            ("9TE4", "J", up_pos, "Isolated Bb vWA vs C5*-CVFBb state 2.1", sasa_9te4_iso_bb, sasa_9te4_full, m_9te4),
            ("9TE7", "J", up_pos, "Isolated Bb (full 260..764) vs C5-CVFBb state 1.2", sasa_9te7_iso_bb, sasa_9te7_full, m_9te7),
            ("9TE2", "J", up_pos, "Isolated Bb (full 260..764) vs C5*-CVFBb state 2.3", sasa_9te2_iso_bb, sasa_9te2_full, m_9te2),
        ]:
            rid = (" ", pos, " ")
            if rid not in model_ref[ch_id]:
                continue
            resn = model_ref[ch_id][rid].resname
            construct_note = f"Engineered {exp_aa}->{resn} stabilizing construct (use rASA / % buried, not raw A^2 across different residue types)" if resn != exp_aa else ""
            s_iso = s_iso_map.get((ch_id, rid), np.nan)
            s_cpx = s_cpx_map.get((ch_id, rid), np.nan)
            delta = s_iso - s_cpx
            assert delta >= -1e-6, f"Non-monotonic vWA SASA in {pdb_tag} {ch_id}:{pos}: iso={s_iso}, cpx={s_cpx}"
            delta = max(0.0, delta)
            pct_bur = (100.0 * delta / s_iso) if s_iso > 1e-6 else 0.0
            max_asa = TIEN_MAX_ASA.get(resn, np.nan)
            rasa_iso = round(s_iso / max_asa, 4) if (max_asa and not math.isnan(max_asa)) else np.nan
            rasa_cpx = round(s_cpx / max_asa, 4) if (max_asa and not math.isnan(max_asa)) else np.nan
            pocket_rows.append(
                {
                    "domain": "Bb vWA (MIDAS/C3b-CVF anchor)",
                    "residue_role": role,
                    "uniprot_pos": up_pos,
                    "mature_pos": mat_pos,
                    "chymo_label": f"{exp_aa}{up_pos}",
                    "pdb_state": pdb_tag,
                    "chain_id": ch_id,
                    "pdb_resnum": str(pos),
                    "resname": resn,
                    "construct_note": construct_note,
                    "ablation_contrast": contrast,
                    "sasa_isolated_A2": round(s_iso, 3),
                    "sasa_complex_A2": round(s_cpx, 3),
                    "delta_sasa_buried_A2": round(delta, 3),
                    "pct_buried": round(pct_bur, 2),
                    "rasa_isolated": rasa_iso,
                    "rasa_complex": rasa_cpx,
                    "dist_to_jgq_6rav_A": np.nan,
                }
            )

    df_cfb_pocket = pd.DataFrame(pocket_rows)
    df_cfb_pocket.to_csv(RESULTS_DIR / "pdb_cfb_pocket_sasa.csv", index=False)
    print(f"  Exported pdb_cfb_pocket_sasa.csv ({len(df_cfb_pocket)} rows, 100% monotonic SASA verified)")

    # -----------------------------------------------------------------------
    # PART B: Per-Heavy-Atom Ligand SASA (6RAV:JGQ, 6QSW:JGT, 6T8U:MVZ) +
    #         Direct Structural Superposition into 9U62 (active C3bBbP scaffold vs
    #         substrate-bound C3bBbP-C3) & 11MG (C3bB+Cp60 pro-convertase)!
    # -----------------------------------------------------------------------
    print("[Pillar 3] Computing per-heavy-atom ligand SASA & convertase superposition occlusion...")

    def align_and_transform_ligand(
        src_model: Model,
        src_chain_id: str,
        lig_resname: str,
        tgt_model: Model,
        tgt_chain_id: str,
    ) -> Tuple[Residue, Dict[str, Any]]:
        """
        Compute BOTH global C-alpha superposition AND conserved beta-barrel / active-site
        trimmed-core superposition (iterative <=2.0 A C-alpha core excluding flexible induced-fit
        loops such as the 218/220-loop and 60-loop in 6RAV). Uses the trimmed core transform
        for active-site ligand placement and reports both global and core RMSDs in alignment QC.
        """
        res_map = align_chains_residue_map(src_model[src_chain_id], tgt_model[tgt_chain_id])
        pairs = []
        for src_rid, tgt_res in res_map.items():
            src_res = src_model[src_chain_id][src_rid]
            if "CA" in src_res and "CA" in tgt_res:
                pairs.append((src_rid, src_res, tgt_res))

        sup_global = Superimposer()
        sup_global.set_atoms([t["CA"] for _, _, t in pairs], [s["CA"] for _, s, _ in pairs])
        rmsd_global = float(sup_global.rms)

        # Iterative <=2.0 A trimmed conserved beta-barrel core (excludes ligand-induced flexible loops)
        cur = list(pairs)
        for _ in range(6):
            sup_core = Superimposer()
            sup_core.set_atoms([t["CA"] for _, _, t in cur], [s["CA"] for _, s, _ in cur])
            nxt = [
                p for p in pairs
                if float(np.linalg.norm(np.dot(p[1]["CA"].get_coord(), sup_core.rotran[0]) + sup_core.rotran[1] - p[2]["CA"].get_coord())) <= 2.0
            ]
            if len(nxt) == len(cur) or len(nxt) < 80:
                break
            cur = nxt
        sup_core = Superimposer()
        sup_core.set_atoms([t["CA"] for _, _, t in cur], [s["CA"] for _, s, _ in cur])
        rmsd_core = float(sup_core.rms)

        orig_lig = [r for r in src_model[src_chain_id].get_residues() if r.resname == lig_resname][0]
        lig_copy = Residue(("H_" + lig_resname, 999, " "), lig_resname, "")
        for atom in orig_lig.get_atoms():
            if (atom.element or "").upper() == "H":
                continue
            coord_new = np.dot(atom.get_coord(), sup_core.rotran[0]) + sup_core.rotran[1]
            a_new = Atom(
                name=atom.get_name(),
                coord=np.array(coord_new, dtype=np.float64),
                bfactor=float(atom.get_bfactor()),
                occupancy=float(atom.get_occupancy()),
                altloc=" ",
                fullname=atom.get_fullname(),
                serial_number=0,
                element=(atom.element or atom.get_name()[0]).upper(),
            )
            lig_copy.add(a_new)
        qc_info = {
            "n_ca_global": len(pairs),
            "ca_rmsd_global_A": round(rmsd_global, 3),
            "n_ca_core_trimmed": len(cur),
            "ca_rmsd_core_trimmed_A": round(rmsd_core, 3),
        }
        return lig_copy, qc_info

    align_qc_rows = []
    lig_atom_rows = []

    lig_specs = [
        ("6RAV", "AAA", "JGQ", "Iptacopan (LNP023)"),
        ("6QSW", "AAA", "JGT", "Factor B reversible lead (Schubart 2019)"),
        ("6T8U", "AAA", "MVZ", "Indole-imidazoline Factor B inhibitor (Mainolfi 2020)"),
    ]

    # Second ASU copy (BBB) crystal SASA sensitivity check for 6RAV:JGQ
    sasa_6rav_bbb = compute_sasa_160_atom(build_clean_model(m_6rav, keep_chains=["BBB"], keep_het_resnames={"JGQ"}))
    jgq_bbb_res = [r for r in m_6rav["BBB"].get_residues() if r.resname == "JGQ"][0]

    m_9u62_clean = build_clean_model(m_9u62, keep_chains=["E", "B", "P", "C", "D"])
    res_9u62_scaffold = [r for cid in ("E", "P") for r in m_9u62_clean[cid].get_residues()]
    res_9u62_subC3 = [r for cid in ("C", "D") for r in m_9u62_clean[cid].get_residues()]

    m_11mg_clean = build_clean_model(m_11mg, keep_chains=["A", "B", "C", "D"], keep_het_resnames=cp60_nonstd)
    res_11mg_partners = [r for cid in ("A", "B", "C") for r in m_11mg_clean[cid].get_residues()]

    m_9te7_clean = build_clean_model(m_9te7, keep_chains=chs_9te7)
    res_9te7_partners = [r for ch in m_9te7_clean.get_chains() if ch.id != "J" for r in ch.get_residues()]

    m_9te2_clean = build_clean_model(m_9te2, keep_chains=chs_9te2)
    res_9te2_partners = [r for ch in m_9te2_clean.get_chains() if ch.id != "J" for r in ch.get_residues()]

    for pdb_id, ch_id, lig_ccd, lig_desc in lig_specs:
        src_m = next(structures[pdb_id].get_models())
        m_cryst = build_clean_model(src_m, keep_chains=[ch_id], keep_het_resnames={lig_ccd})
        atom_sasa_cryst = compute_sasa_160_atom(m_cryst)
        prot_res_cryst = [r for r in m_cryst[ch_id].get_residues() if r.id[0] == " "]
        lig_res_cryst = [r for r in m_cryst[ch_id].get_residues() if r.resname == lig_ccd][0]

        # Superpose onto 9U62 Chain B (Bb) using conserved beta-barrel core
        lig_in_9u62, qc_9u62 = align_and_transform_ligand(src_m, ch_id, lig_ccd, m_9u62, "B")
        align_qc_rows.append(
            {"source_pdb": pdb_id, "ligand_ccd": lig_ccd, "target_pdb": "9U62", "target_chain": "B", **qc_9u62}
        )
        ch_l9 = Chain("L")
        ch_l9.add(lig_in_9u62)
        sasa_9u_iso = compute_sasa_160_atom(build_clean_model(m_9u62, keep_chains=["B"], extra_chains=[ch_l9]))
        sasa_9u_holo = compute_sasa_160_atom(build_clean_model(m_9u62, keep_chains=["E", "B", "P"], extra_chains=[ch_l9]))
        sasa_9u_subc3 = compute_sasa_160_atom(build_clean_model(m_9u62, keep_chains=["E", "B", "P", "C", "D"], extra_chains=[ch_l9]))

        # Superpose onto 11MG Chain D (Factor B in pro-convertase)
        lig_in_11mg, qc_11mg = align_and_transform_ligand(src_m, ch_id, lig_ccd, m_11mg, "D")
        align_qc_rows.append(
            {"source_pdb": pdb_id, "ligand_ccd": lig_ccd, "target_pdb": "11MG", "target_chain": "D", **qc_11mg}
        )
        ch_l11 = Chain("L")
        ch_l11.add(lig_in_11mg)
        sasa_11_iso = compute_sasa_160_atom(build_clean_model(m_11mg, keep_chains=["D"], extra_chains=[ch_l11]))
        sasa_11_full = compute_sasa_160_atom(build_clean_model(m_11mg, keep_chains=["A", "B", "C", "D"], keep_het_resnames=cp60_nonstd, extra_chains=[ch_l11]))

        # Superpose directly onto 2026 C5-CVFBb full-SP convertases (9TE7 3.48 A & 9TE2 3.89 A, Chain J)
        lig_in_9te7, qc_9te7 = align_and_transform_ligand(src_m, ch_id, lig_ccd, m_9te7, "J")
        align_qc_rows.append(
            {"source_pdb": pdb_id, "ligand_ccd": lig_ccd, "target_pdb": "9TE7", "target_chain": "J", **qc_9te7}
        )
        lig_in_9te2, qc_9te2 = align_and_transform_ligand(src_m, ch_id, lig_ccd, m_9te2, "J")
        align_qc_rows.append(
            {"source_pdb": pdb_id, "ligand_ccd": lig_ccd, "target_pdb": "9TE2", "target_chain": "J", **qc_9te2}
        )
        ch_lt7 = Chain("L")
        ch_lt7.add(lig_in_9te7)
        sasa_t7_iso = compute_sasa_160_atom(build_clean_model(m_9te7, keep_chains=["J"], extra_chains=[ch_lt7]))
        sasa_t7_full = compute_sasa_160_atom(build_clean_model(m_9te7, keep_chains=chs_9te7, extra_chains=[ch_lt7]))

        ch_lt2 = Chain("L")
        ch_lt2.add(lig_in_9te2)
        sasa_t2_iso = compute_sasa_160_atom(build_clean_model(m_9te2, keep_chains=["J"], extra_chains=[ch_lt2]))
        sasa_t2_full = compute_sasa_160_atom(build_clean_model(m_9te2, keep_chains=chs_9te2, extra_chains=[ch_lt2]))

        lig_9u_atoms = {a.get_name(): a for a in lig_in_9u62.get_atoms()}
        lig_11_atoms = {a.get_name(): a for a in lig_in_11mg.get_atoms()}
        lig_t7_atoms = {a.get_name(): a for a in lig_in_9te7.get_atoms()}
        lig_t2_atoms = {a.get_name(): a for a in lig_in_9te2.get_atoms()}
        for atom in lig_res_cryst.get_atoms():
            aname = atom.get_name()
            s_cryst = atom_sasa_cryst.get((ch_id, lig_res_cryst.id, aname), 0.0)
            s_bbb = sasa_6rav_bbb.get(("BBB", jgq_bbb_res.id, aname), np.nan) if pdb_id == "6RAV" else np.nan
            d_pkt, nearest_pkt = min_dist_atom_to_residues(atom.get_coord(), prot_res_cryst)

            s9_iso = sasa_9u_iso.get(("L", lig_in_9u62.id, aname), 0.0)
            s9_holo = sasa_9u_holo.get(("L", lig_in_9u62.id, aname), 0.0)
            s9_sub = sasa_9u_subc3.get(("L", lig_in_9u62.id, aname), 0.0)
            assert s9_holo <= s9_iso + 1e-6 and s9_sub <= s9_holo + 1e-6

            d9_scaf, near9_scaf = min_dist_atom_to_residues(lig_9u_atoms[aname].get_coord(), res_9u62_scaffold)
            d9_sub, near9_sub = min_dist_atom_to_residues(lig_9u_atoms[aname].get_coord(), res_9u62_subC3)

            s11_iso = sasa_11_iso.get(("L", lig_in_11mg.id, aname), 0.0)
            s11_full = sasa_11_full.get(("L", lig_in_11mg.id, aname), 0.0)
            assert s11_full <= s11_iso + 1e-6
            d11_part, near11_part = min_dist_atom_to_residues(lig_11_atoms[aname].get_coord(), res_11mg_partners)

            st7_iso = sasa_t7_iso.get(("L", lig_in_9te7.id, aname), 0.0)
            st7_full = sasa_t7_full.get(("L", lig_in_9te7.id, aname), 0.0)
            assert st7_full <= st7_iso + 1e-6
            dt7_part, neart7_part = min_dist_atom_to_residues(lig_t7_atoms[aname].get_coord(), res_9te7_partners)

            st2_iso = sasa_t2_iso.get(("L", lig_in_9te2.id, aname), 0.0)
            st2_full = sasa_t2_full.get(("L", lig_in_9te2.id, aname), 0.0)
            assert st2_full <= st2_iso + 1e-6
            dt2_part, neart2_part = min_dist_atom_to_residues(lig_t2_atoms[aname].get_coord(), res_9te2_partners)

            lig_atom_rows.append(
                {
                    "pdb_id": pdb_id,
                    "ligand_ccd": lig_ccd,
                    "ligand_name": lig_desc,
                    "ccd_atom_id": aname,
                    "element": atom.element,
                    "crystal_sasa_A2": round(s_cryst, 3),
                    "crystal_sasa_asu_copy2_A2": round(s_bbb, 3) if not math.isnan(s_bbb) else np.nan,
                    "crystal_min_pocket_dist_A": round(d_pkt, 2),
                    "crystal_nearest_fb_atom": nearest_pkt,
                    "sasa_9u62_isolated_Bb_A2": round(s9_iso, 3),
                    "sasa_9u62_holo_C3bBbP_A2": round(s9_holo, 3),
                    "delta_sasa_9u62_scaffold_occlusion_A2": round(max(0.0, s9_iso - s9_holo), 3),
                    "sasa_9u62_with_substrateC3_A2": round(s9_sub, 3),
                    "delta_sasa_9u62_substrateC3_competition_A2": round(max(0.0, s9_holo - s9_sub), 3),
                    "min_dist_9u62_C3bP_scaffold_A": round(d9_scaf, 2),
                    "nearest_9u62_scaffold_atom": near9_scaf,
                    "min_dist_9u62_substrateC3_A": round(d9_sub, 2),
                    "nearest_9u62_substrateC3_atom": near9_sub,
                    "sasa_11mg_isolated_FB_A2": round(s11_iso, 3),
                    "sasa_11mg_full_C3bBCp60_A2": round(s11_full, 3),
                    "delta_sasa_11mg_partner_occlusion_A2": round(max(0.0, s11_iso - s11_full), 3),
                    "min_dist_11mg_partner_A": round(d11_part, 2),
                    "nearest_11mg_partner_atom": near11_part,
                    "sasa_9te7_isolated_Bb_A2": round(st7_iso, 3),
                    "sasa_9te7_full_C5CVFBb_A2": round(st7_full, 3),
                    "delta_sasa_9te7_partner_occlusion_A2": round(max(0.0, st7_iso - st7_full), 3),
                    "min_dist_9te7_partner_A": round(dt7_part, 2),
                    "nearest_9te7_partner_atom": neart7_part,
                    "sasa_9te2_isolated_Bb_A2": round(st2_iso, 3),
                    "sasa_9te2_full_C5CVFBb_A2": round(st2_full, 3),
                    "delta_sasa_9te2_partner_occlusion_A2": round(max(0.0, st2_iso - st2_full), 3),
                    "min_dist_9te2_partner_A": round(dt2_part, 2),
                    "nearest_9te2_partner_atom": neart2_part,
                }
            )

    df_qc = pd.DataFrame(align_qc_rows)
    df_qc.to_csv(RESULTS_DIR / "pdb_convertase_alignment_qc.csv", index=False)
    df_lig_sasa = pd.DataFrame(lig_atom_rows).sort_values(["pdb_id", "crystal_sasa_A2"], ascending=[True, False])
    df_lig_sasa.to_csv(RESULTS_DIR / "pdb_ligand_heavy_atom_sasa.csv", index=False)
    print(f"  Exported pdb_ligand_heavy_atom_sasa.csv ({len(df_lig_sasa)} heavy atoms) & pdb_convertase_alignment_qc.csv")

    # -----------------------------------------------------------------------
    # PART C: Multi-Chain Coordinate Ablation across C5 Arg885 (5I5K / 9TE1 / 9TE4),
    #         C5 TED Zilucoplan/Ra30303 Epitope (9Y6C / 9TE1 / 5I5K), and
    #         C3b-Cp60 Compstatin Interface (11MG vs 9U62 Convertase C3b-Substrate C3 Docking)!
    # -----------------------------------------------------------------------
    print("[Pillar 3] Running C5 Arg885, C5 TED Ra30303, and C3b-Cp60 multi-chain coordinate ablation...")

    m_5i5k = next(structures["5I5K"].get_models())
    m_9y6c = next(structures["9Y6C"].get_models())
    # Include covalently linked 8VH as part of Ra30303 macrocyclic peptide ligand in 9Y6C!
    ra30303_nonstd = {"ACE", "TBG", "TRN", "A1CTT", "NVA", "NH2", "8VH"}

    sasa_5i5k_iso = compute_sasa_160_residue(build_clean_model(m_5i5k, keep_chains=["B"]))
    sasa_5i5k_fab = compute_sasa_160_residue(build_clean_model(m_5i5k, keep_chains=["B", "H", "L"]))
    # Second ASU copy in 5I5K (4.20 A X-ray): C5 Chain A + Eculizumab Fab Chains X+Y
    sasa_5i5k_iso_copy2 = compute_sasa_160_residue(build_clean_model(m_5i5k, keep_chains=["A"]))
    sasa_5i5k_fab_copy2 = compute_sasa_160_residue(build_clean_model(m_5i5k, keep_chains=["A", "X", "Y"]))

    sasa_9te1_c5_iso = compute_sasa_160_residue(build_clean_model(m_9te1, keep_chains=["A", "C"]))
    sasa_9te1_c5_full = compute_sasa_160_residue(build_clean_model(m_9te1, keep_chains=["A", "C", "B", "D", "E", "J"]))

    sasa_9te4_c5_iso = compute_sasa_160_residue(build_clean_model(m_9te4, keep_chains=["A", "B"]))
    sasa_9te4_c5_full = compute_sasa_160_residue(build_clean_model(m_9te4, keep_chains=["A", "B", "C", "D", "E", "J"]))

    sasa_9y6c_iso = compute_sasa_160_residue(build_clean_model(m_9y6c, keep_chains=["A"]))
    sasa_9y6c_pep = compute_sasa_160_residue(build_clean_model(m_9y6c, keep_chains=["A", "B"], keep_het_resnames=ra30303_nonstd))

    sasa_11mg_c3b_iso = compute_sasa_160_residue(build_clean_model(m_11mg, keep_chains=["A", "B"]))
    sasa_11mg_c3b_cp60 = compute_sasa_160_residue(build_clean_model(m_11mg, keep_chains=["A", "B", "C"], keep_het_resnames=cp60_nonstd))

    # 9U62 verified: convertase C3b = Chain E; substrate C3 = Chains C + D
    sasa_9u62_c3bE_iso = compute_sasa_160_residue(build_clean_model(m_9u62, keep_chains=["E"]))
    sasa_9u62_c3bE_vs_subC3 = compute_sasa_160_residue(build_clean_model(m_9u62, keep_chains=["E", "C", "D"]))
    sasa_9u62_subC3_iso = compute_sasa_160_residue(build_clean_model(m_9u62, keep_chains=["C", "D"]))
    sasa_9u62_subC3_vs_c3bE = compute_sasa_160_residue(build_clean_model(m_9u62, keep_chains=["C", "D", "E"]))

    ablation_rows = []

    def add_ablation_row(
        interface_group: str,
        pdb_id: str,
        contrast: str,
        chain_id: str,
        res_id: Tuple[Any, ...],
        resname: str,
        s_iso: float,
        s_cpx: float,
        note: str = "",
    ) -> None:
        delta = s_iso - s_cpx
        assert delta >= -1e-6, f"Non-monotonic interface SASA in {pdb_id} {chain_id}:{res_id}: iso={s_iso}, cpx={s_cpx}"
        delta = max(0.0, delta)
        pct = (100.0 * delta / s_iso) if s_iso > 1e-6 else 0.0
        ablation_rows.append(
            {
                "interface_group": interface_group,
                "pdb_id": pdb_id,
                "ablation_contrast": contrast,
                "chain_id": chain_id,
                "resnum": res_id[1],
                "resname": resname,
                "sasa_isolated_A2": round(s_iso, 3),
                "sasa_complex_A2": round(s_cpx, 3),
                "delta_sasa_buried_A2": round(delta, 3),
                "pct_buried": round(pct, 2),
                "annotation": note,
            }
        )

    # C1. C5 MG7 Arg885 eculizumab epitope (residues 880..893) across 5I5K, 9TE1, 9TE4
    for pos in range(880, 894):
        rid = (" ", pos, " ")
        note = "R885H/R885C eculizumab resistance locus" if pos == 885 else "C5 MG7 eculizumab-loop flanking residue"
        if rid in m_5i5k["B"]:
            add_ablation_row(
                "C5_MG7_Eculizumab_R885_Locus", "5I5K", "C5 isolated vs C5+Eculizumab Fab (H+L)",
                "B", rid, m_5i5k["B"][rid].resname,
                sasa_5i5k_iso.get(("B", rid), 0.0), sasa_5i5k_fab.get(("B", rid), 0.0), note,
            )
        if rid in m_5i5k["A"]:
            add_ablation_row(
                "C5_MG7_Eculizumab_R885_Locus", "5I5K_Copy2", "C5 copy 2 (A) isolated vs C5+Eculizumab Fab (X+Y)",
                "A", rid, m_5i5k["A"][rid].resname,
                sasa_5i5k_iso_copy2.get(("A", rid), 0.0), sasa_5i5k_fab_copy2.get(("A", rid), 0.0), f"{note} [ASU copy 2 sensitivity]",
            )
        if rid in m_9te1["C"]:
            add_ablation_row(
                "C5_MG7_Eculizumab_R885_Locus", "9TE1", "C5 (A+C) isolated vs C5-CVFBb (A+C+B+D+E+J)",
                "C", rid, m_9te1["C"][rid].resname,
                sasa_9te1_c5_iso.get(("C", rid), 0.0), sasa_9te1_c5_full.get(("C", rid), 0.0), note,
            )
        if rid in m_9te4["B"]:
            add_ablation_row(
                "C5_MG7_Eculizumab_R885_Locus", "9TE4", "C5* (A+B) isolated vs C5*-CVFBb state 2.1",
                "B", rid, m_9te4["B"][rid].resname,
                sasa_9te4_c5_iso.get(("B", rid), 0.0), sasa_9te4_c5_full.get(("B", rid), 0.0), note,
            )

    # C2. C5 TED Ra30303/zilucoplan binding epitope across 9Y6C, 9TE1, and 5I5K
    m_9y6c_clean = build_clean_model(m_9y6c, keep_chains=["A", "B"], keep_het_resnames=ra30303_nonstd)
    ra_residues = list(m_9y6c_clean["B"].get_residues())
    ted_epitope_rids = [
        res.id for res in m_9y6c_clean["A"].get_residues()
        if res.id[0] == " " and min_dist_residue_to_residues(res, ra_residues) <= 4.5
    ]

    for rid in ted_epitope_rids:
        resn = m_9y6c_clean["A"][rid].resname
        add_ablation_row(
            "C5_TED_Zilucoplan_Ra30303_Epitope", "9Y6C", "C5 TED isolated vs C5 TED+Ra30303 peptide",
            "A", rid, resn,
            sasa_9y6c_iso.get(("A", rid), 0.0), sasa_9y6c_pep.get(("A", rid), 0.0),
            "Zilucoplan-class Ra30303 TED contact (<=4.5 A)",
        )
        if rid in m_9te1["C"]:
            add_ablation_row(
                "C5_TED_Zilucoplan_Ra30303_Epitope", "9TE1", "C5 (A+C) isolated vs C5-CVFBb (A+C+B+D+E+J)",
                "C", rid, m_9te1["C"][rid].resname,
                sasa_9te1_c5_iso.get(("C", rid), 0.0), sasa_9te1_c5_full.get(("C", rid), 0.0),
                "Same TED epitope in 2026 C5-CVFBb convertase",
            )
        if rid in m_5i5k["B"]:
            add_ablation_row(
                "C5_TED_Zilucoplan_Ra30303_Epitope", "5I5K", "C5 isolated vs C5+Eculizumab Fab (H+L)",
                "B", rid, m_5i5k["B"][rid].resname,
                sasa_5i5k_iso.get(("B", rid), 0.0), sasa_5i5k_fab.get(("B", rid), 0.0),
                "Same TED epitope in C5-Eculizumab (orthogonality test)",
            )

    # C3. C3b-Cp60 Compstatin Interface (11MG) vs BOTH Convertase C3b (Chain E) & Substrate C3 (Chain C) in 9U62!
    cp60_res = list(m_11mg_clean["C"].get_residues())
    map_11mgA_to_9u62E = align_chains_residue_map(m_11mg["A"], m_9u62["E"])
    map_11mgA_to_9u62C = align_chains_residue_map(m_11mg["A"], m_9u62["C"])
    cp60_contact_rids = [
        res.id for res in m_11mg_clean["A"].get_residues()
        if res.id[0] == " " and min_dist_residue_to_residues(res, cp60_res) <= 4.5
    ]

    for rid in cp60_contact_rids:
        resn = m_11mg_clean["A"][rid].resname
        add_ablation_row(
            "C3b_MG4_MG5_Compstatin_Cp60_Interface", "11MG", "C3b (A+B) isolated vs C3b+Cp60 compstatin",
            "A", rid, resn,
            sasa_11mg_c3b_iso.get(("A", rid), 0.0), sasa_11mg_c3b_cp60.get(("A", rid), 0.0),
            "Cp60 compstatin contact (<=4.5 A, mature C3b numbering)",
        )
        r_e = map_11mgA_to_9u62E.get(rid)
        if r_e is not None:
            add_ablation_row(
                "C3b_MG4_MG5_Compstatin_Cp60_Interface", "9U62_C3b_E", "Convertase C3b (E) isolated vs C3b+substrate C3 (C+D)",
                "E", r_e.id, r_e.resname,
                sasa_9u62_c3bE_iso.get(("E", r_e.id), 0.0), sasa_9u62_c3bE_vs_subC3.get(("E", r_e.id), 0.0),
                f"Convertase C3b MG4/MG5 face (11MG A:{rid[1]} -> 9U62 E:{r_e.id[1]})",
            )
        r_c = map_11mgA_to_9u62C.get(rid)
        if r_c is not None:
            add_ablation_row(
                "C3b_MG4_MG5_Compstatin_Cp60_Interface", "9U62_SubC3_C", "Substrate C3 (C+D) isolated vs substrate C3+convertase C3b (E)",
                "C", r_c.id, r_c.resname,
                sasa_9u62_subC3_iso.get(("C", r_c.id), 0.0), sasa_9u62_subC3_vs_c3bE.get(("C", r_c.id), 0.0),
                f"Substrate C3 MG4/MG5 face (11MG A:{rid[1]} -> 9U62 C:{r_c.id[1]})",
            )

    df_ablation = pd.DataFrame(ablation_rows)
    df_ablation.to_csv(RESULTS_DIR / "pdb_c5_c3_interface_ablation.csv", index=False)
    print(f"  Exported pdb_c5_c3_interface_ablation.csv ({len(df_ablation)} rows, 100% monotonic SASA verified)")

    # Print executive summaries
    print("\n--- Alignment QC ---")
    print(df_qc.to_string(index=False))

    print("\n--- Catalytic Triad & aHUS vWA SASA Summary ---")
    sub_t = df_cfb_pocket[df_cfb_pocket["residue_role"].str.contains("Catalytic triad|aHUS", case=False)]
    print(
        sub_t[
            ["domain", "chymo_label", "uniprot_pos", "pdb_state", "resname", "sasa_isolated_A2", "sasa_complex_A2", "delta_sasa_buried_A2", "pct_buried"]
        ].to_string(index=False)
    )

    print("\n--- Top 6 Solvent-Exposed Heavy-Atom Exit Vectors per Crystal Ligand (6RAV:JGQ, 6QSW:JGT, 6T8U:MVZ) ---")
    for pid in ("6RAV", "6QSW", "6T8U"):
        top = df_lig_sasa[df_lig_sasa["pdb_id"] == pid].head(6)
        print(f"\n  [{pid}]")
        print(
            top[
                [
                    "ligand_ccd", "ccd_atom_id", "element", "crystal_sasa_A2", "crystal_min_pocket_dist_A",
                    "sasa_9u62_isolated_Bb_A2", "sasa_9u62_holo_C3bBbP_A2", "delta_sasa_9u62_scaffold_occlusion_A2",
                    "sasa_9u62_with_substrateC3_A2", "delta_sasa_9u62_substrateC3_competition_A2",
                    "min_dist_9u62_C3bP_scaffold_A", "min_dist_9u62_substrateC3_A", "min_dist_11mg_partner_A",
                ]
            ].to_string(index=False)
        )

    print("\n--- C5 Arg885 & Interface Ablation Totals ---")
    print(
        df_ablation[df_ablation["resnum"] == 885][
            ["pdb_id", "ablation_contrast", "resname", "resnum", "sasa_isolated_A2", "sasa_complex_A2", "delta_sasa_buried_A2", "pct_buried"]
        ].to_string(index=False)
    )
    grp = df_ablation.groupby(["interface_group", "pdb_id", "ablation_contrast"], as_index=False).agg(
        n_residues=("resnum", "count"),
        total_iso_sasa_A2=("sasa_isolated_A2", "sum"),
        total_cpx_sasa_A2=("sasa_complex_A2", "sum"),
        total_buried_delta_A2=("delta_sasa_buried_A2", "sum"),
    )
    grp["pct_epitope_buried"] = (100.0 * grp["total_buried_delta_A2"] / grp["total_iso_sasa_A2"].replace(0, np.nan)).round(2)
    print("\n" + grp.to_string(index=False))


if __name__ == "__main__":
    main()
