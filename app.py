
import io
import math
import zipfile
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import parmed as pmd

APP_NAME = "DNAChargeMod"
APP_VERSION = "1.0.0"

# Canonical DNA base atom names (standard AMBER atom naming).
BASE_ATOMS = {
    "DA": {"N1","C2","N3","C4","C5","C6","N6","N7","C8","N9"},
    "A":  {"N1","C2","N3","C4","C5","C6","N6","N7","C8","N9"},
    "ADE":{"N1","C2","N3","C4","C5","C6","N6","N7","C8","N9"},
    "DT": {"N1","C2","O2","N3","C4","O4","C5","C6","C7"},
    "T":  {"N1","C2","O2","N3","C4","O4","C5","C6","C7"},
    "THY":{"N1","C2","O2","N3","C4","O4","C5","C6","C7"},
    "DG": {"N1","C2","N2","N3","C4","C5","C6","O6","N7","C8","N9"},
    "G":  {"N1","C2","N2","N3","C4","C5","C6","O6","N7","C8","N9"},
    "GUA":{"N1","C2","N2","N3","C4","C5","C6","O6","N7","C8","N9"},
    "DC": {"N1","C2","O2","N3","C4","N4","C5","C6"},
    "C":  {"N1","C2","O2","N3","C4","N4","C5","C6"},
    "CYT":{"N1","C2","O2","N3","C4","N4","C5","C6"},
}
BASE_CLASS = {
    "DA":"A","A":"A","ADE":"A", "DT":"T","T":"T","THY":"T",
    "DG":"G","G":"G","GUA":"G", "DC":"C","C":"C","CYT":"C"
}
# donor heavy atom -> acceptor heavy atom patterns, expressed as base-class pairs
WC_PATTERNS = {
    ("A","T"): [("N6","O4"), ("N3","N1")],  # donor A:N6 -> T:O4; donor T:N3 -> A:N1
    ("G","C"): [("O6","N4"), ("N1","N3"), ("N2","O2")],
}
# Correct atom pairs for the complementary residue order are handled symmetrically.

def atom_xyz(atom):
    return np.array([atom.xx, atom.xy, atom.xz], dtype=float)

def residue_label(res, idx):
    chain = getattr(res, "chain", "") or ""
    number = getattr(res, "number", None)
    ins = getattr(res, "insertion_code", "") or ""
    return f"{chain}:{res.name}:{number if number is not None else idx+1}{ins} [res {idx+1}]"

def get_residue_atom_map(res):
    return {a.name.strip().upper(): a for a in res.atoms}

def base_class(resname):
    return BASE_CLASS.get(str(resname).strip().upper())

def base_atom_names(resname):
    return BASE_ATOMS.get(str(resname).strip().upper(), set())

def distance(a, b):
    return float(np.linalg.norm(atom_xyz(a)-atom_xyz(b)))

def find_bonded_hydrogens(atom):
    out = []
    for bond in atom.bonds:
        other = bond.atom1 if bond.atom2 is atom else bond.atom2
        el = (getattr(other, "element_name", "") or "").upper()
        if el == "H" or other.name.upper().startswith("H"):
            out.append(other)
    return out

def donor_acceptor_geometry(donor, acceptor, min_d=2.35, max_d=3.65):
    d = distance(donor, acceptor)
    if not (min_d <= d <= max_d):
        return False, d, None
    hydrogens = find_bonded_hydrogens(donor)
    if not hydrogens:
        return True, d, None
    # Use the best donor-H-acceptor angle; angle is at hydrogen.
    best = 0.0
    for h in hydrogens:
        v1 = atom_xyz(donor)-atom_xyz(h)
        v2 = atom_xyz(acceptor)-atom_xyz(h)
        denom = np.linalg.norm(v1)*np.linalg.norm(v2)
        if denom < 1e-8:
            continue
        ang = math.degrees(math.acos(np.clip(np.dot(v1,v2)/denom, -1, 1)))
        best = max(best, ang)
    return best >= 110.0, d, best

def candidate_hbonds(res1, res2):
    c1, c2 = base_class(res1.name), base_class(res2.name)
    if not c1 or not c2:
        return []
    m1, m2 = get_residue_atom_map(res1), get_residue_atom_map(res2)
    found = []
    # Define actual donor -> acceptor pairs for each complementary orientation.
    if (c1,c2) == ("A","T"):
        patterns = [("N6","O4"), ("N3","N1")]
        # A:N6 donor -> T:O4 acceptor; T:N3 donor -> A:N1 acceptor
        directional = [(m1.get("N6"),m2.get("O4")), (m2.get("N3"),m1.get("N1"))]
    elif (c1,c2) == ("T","A"):
        directional = [(m2.get("N6"),m1.get("O4")), (m1.get("N3"),m2.get("N1"))]
    elif (c1,c2) == ("G","C"):
        directional = [(m2.get("N4"),m1.get("O6")), (m1.get("N1"),m2.get("N3")), (m1.get("N2"),m2.get("O2"))]
    elif (c1,c2) == ("C","G"):
        directional = [(m1.get("N4"),m2.get("O6")), (m2.get("N1"),m1.get("N3")), (m2.get("N2"),m1.get("O2"))]
    else:
        return []
    for donor, acceptor in directional:
        if donor is None or acceptor is None:
            continue
        ok, d, ang = donor_acceptor_geometry(donor, acceptor)
        if ok:
            found.append({
                "donor_res": res1 if donor in res1.atoms else res2,
                "acceptor_res": res2 if acceptor in res2.atoms else res1,
                "donor": donor, "acceptor": acceptor,
                "distance": d, "angle": ang
            })
    return found

def detect_base_pairs(structure, min_hbonds=2):
    residues = list(structure.residues)
    pairs = []
    for i in range(len(residues)):
        r1 = residues[i]
        if not base_class(r1.name):
            continue
        for j in range(i+1, len(residues)):
            r2 = residues[j]
            if not base_class(r2.name):
                continue
            if (base_class(r1.name), base_class(r2.name)) not in {
                ("A","T"),("T","A"),("G","C"),("C","G")
            }:
                continue
            # Avoid adjacent residues being mistaken for inter-strand pairs.
            if j == i+1:
                continue
            hb = candidate_hbonds(r1, r2)
            required = 2 if {base_class(r1.name),base_class(r2.name)} == {"A","T"} else min_hbonds
            if len(hb) >= required:
                pairs.append({
                    "id": f"BP{len(pairs)+1}",
                    "res1_idx": i, "res2_idx": j,
                    "res1": r1, "res2": r2,
                    "type": f"{base_class(r1.name)}-{base_class(r2.name)}",
                    "hbonds": hb
                })
    return pairs

def build_residue_graph(residue):
    graph = defaultdict(set)
    atomset = set(residue.atoms)
    for atom in residue.atoms:
        for bond in atom.bonds:
            other = bond.atom1 if bond.atom2 is atom else bond.atom2
            if other in atomset:
                graph[atom].add(other)
    return graph

def graph_distances_from_sources(graph, sources):
    dist = {}
    q = deque()
    for a in sources:
        dist[a] = 0
        q.append(a)
    while q:
        cur = q.popleft()
        for nxt in graph[cur]:
            if nxt not in dist:
                dist[nxt] = dist[cur] + 1
                q.append(nxt)
    return dist

def atom_element(atom):
    e = getattr(atom, "element_name", None)
    if e:
        return str(e).upper()
    name = atom.name.strip().upper()
    return name[0] if name else ""

def redistribute_nucleotide(residue, wc_atoms, mode="graph"):
    """
    Neutralize WC heavy atoms in one nucleotide and redistribute their net
    charge to non-WC base-ring heavy atoms in that same residue.
    Returns a detailed per-atom audit. Total residue charge is conserved.
    """
    resname = str(residue.name).strip().upper()
    allowed_names = base_atom_names(resname)
    if not allowed_names:
        raise ValueError(f"Unsupported DNA residue name {resname}")
    atommap = get_residue_atom_map(residue)
    base_atoms = [atommap[n] for n in allowed_names if n in atommap]
    wc_atoms = list(dict.fromkeys(wc_atoms))
    if not wc_atoms:
        return []
    invalid = [a.name for a in wc_atoms if a not in base_atoms]
    if invalid:
        raise ValueError(f"WC atoms {invalid} are not recognized base atoms in {resname}")
    recipients = [
        a for a in base_atoms
        if a not in wc_atoms and atom_element(a) in {"C","N","O","S"}
    ]
    if not recipients:
        raise ValueError(f"No eligible base-ring recipient atoms in {resname} after excluding WC atoms")
    before_res = sum(float(a.charge) for a in residue.atoms)
    before_base = sum(float(a.charge) for a in base_atoms)
    removed = sum(float(a.charge) for a in wc_atoms)
    old = {a: float(a.charge) for a in wc_atoms + recipients}
    graph = build_residue_graph(residue)
    gd = graph_distances_from_sources(graph, wc_atoms)
    raw = []
    for a in recipients:
        d = gd.get(a, 99)
        # Graph-distance weighting, with a modest preference for atoms closer to WC sites.
        # The same-residue restriction prevents charge leaking into the backbone.
        raw.append(1.0 / (max(d,1) ** 2))
    weights = np.asarray(raw, dtype=float)
    weights /= weights.sum()
    for a in wc_atoms:
        a.charge = 0.0
    for a, w in zip(recipients, weights):
        a.charge = float(a.charge) + removed * float(w)
    after_res = sum(float(a.charge) for a in residue.atoms)
    after_base = sum(float(a.charge) for a in base_atoms)
    if abs(after_res-before_res) > 1e-6 or abs(after_base-before_base) > 1e-6:
        raise ValueError(f"Charge conservation failed for residue {resname}")
    audit = []
    for a in wc_atoms:
        audit.append({
            "residue": resname, "atom": a.name, "role": "WC atom neutralized",
            "old_charge": old[a], "new_charge": float(a.charge), "delta": float(a.charge)-old[a],
            "weight": 0.0
        })
    for a, w in zip(recipients, weights):
        audit.append({
            "residue": resname, "atom": a.name, "role": "charge recipient",
            "old_charge": old[a], "new_charge": float(a.charge), "delta": float(a.charge)-old[a],
            "weight": float(w)
        })
    return audit

def structure_total_charge(structure):
    return float(sum(float(a.charge) for a in structure.atoms))

def validate_structure(structure, original_charge, modified_residue_charges, tolerance=1e-5):
    errors, warnings = [], []
    total = structure_total_charge(structure)
    if abs(total-original_charge) > tolerance:
        errors.append(f"Total system charge changed by {total-original_charge:.8f} e")
    for idx, oldq in modified_residue_charges.items():
        newq = sum(float(a.charge) for a in structure.residues[idx].atoms)
        if abs(newq-oldq) > tolerance:
            errors.append(f"Residue {idx+1} charge changed by {newq-oldq:.8f} e")
    for atom in structure.atoms:
        if not np.isfinite(float(atom.charge)):
            errors.append(f"Non-finite charge on atom {atom.idx+1} ({atom.name})")
        if abs(float(atom.charge)) > 2.5:
            warnings.append(f"Large partial charge: atom {atom.idx+1} {atom.name} = {atom.charge:.3f} e")
    return errors, warnings, total

def make_pdb_bytes(structure):
    buf = io.StringIO()
    structure.write_pdb(buf, renumber=False)
    return buf.getvalue().encode("utf-8")

def make_mol2_bytes(structure, molecule_name="DNAChargeMod_modified_DNA"):
    # Full-system MOL2 writer. Uses the topology's bond list and atom coordinates.
    atoms = list(structure.atoms)
    bonds = list(structure.bonds)
    out = ["@<TRIPOS>MOLECULE", molecule_name, f"{len(atoms)} {len(bonds)} 0 0 0",
           "SMALL", "USER_CHARGES", "", "@<TRIPOS>ATOM"]
    for i, a in enumerate(atoms, start=1):
        x,y,z = atom_xyz(a)
        element = atom_element(a)
        atype = getattr(a, "type", None) or element
        resid = getattr(a.residue, "idx", 0) + 1
        resname = str(a.residue.name)[:8]
        out.append(f"{i:7d} {a.name:<8s} {x:10.4f} {y:10.4f} {z:10.4f} {str(atype):<8s} {resid:4d} {resname:<8s} {float(a.charge): .8f}")
    out.append("@<TRIPOS>BOND")
    for i, b in enumerate(bonds, start=1):
        a1 = b.atom1.idx + 1
        a2 = b.atom2.idx + 1
        order = getattr(b, "order", 1)
        if order in (1, 1.0, None):
            order = "1"
        elif order in (2, 2.0):
            order = "2"
        elif order in (3, 3.0):
            order = "3"
        elif str(order).lower() in ("ar","aromatic"):
            order = "ar"
        else:
            order = "1"
        out.append(f"{i:6d} {a1:6d} {a2:6d} {order}")
    out.append("")
    return ("\n".join(out)).encode("utf-8")

def save_amber_files(structure, prefix="DNAChargeMod_modified"):
    top = io.BytesIO()
    crd = io.BytesIO()
    # ParmEd supports writing AMBER topology and restart/coordinate files to file-like objects
    structure.save(top, format="amber", overwrite=True)
    structure.save(crd, format="rst7", overwrite=True)
    return top.getvalue(), crd.getvalue()

def read_structure(top_file, crd_file):
    top_bytes = top_file.getvalue()
    crd_bytes = crd_file.getvalue()
    # ParmEd load_file expects paths or file handles; use temporary files.
    import tempfile, os
    with tempfile.TemporaryDirectory() as td:
        top_path = os.path.join(td, "input.prmtop")
        crd_path = os.path.join(td, "input.inpcrd")
        Path(top_path).write_bytes(top_bytes)
        Path(crd_path).write_bytes(crd_bytes)
        struct = pmd.load_file(top_path, xyz=crd_path)
    return struct

def export_pdb(structure):
    import tempfile, os
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "modified.pdb")
        structure.save(path, format="pdb", overwrite=True)
        return Path(path).read_bytes()

def export_amber(structure):
    import tempfile, os
    with tempfile.TemporaryDirectory() as td:
        top_path = os.path.join(td, "modified.top")
        crd_path = os.path.join(td, "modified.crd")
        structure.save(top_path, format="amber", overwrite=True)
        structure.save(crd_path, format="rst7", overwrite=True)
        return Path(top_path).read_bytes(), Path(crd_path).read_bytes()

def build_zip(files):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    b.seek(0)
    return b.getvalue()

def main():
    st.set_page_config(page_title=APP_NAME, page_icon="🧬", layout="wide")
    st.title("🧬 DNAChargeMod")
    st.caption("Structure-aware Watson–Crick charge modulation for AMBER DNA systems")
    st.warning(
        "Research-use prototype. Charge redistribution is an artificial electrostatic perturbation, "
        "not a validated force-field reparameterization. Validate the modified model before production MD."
    )
    with st.expander("Input requirements and scientific assumptions", expanded=False):
        st.markdown("""
        - Upload an AMBER topology (`.prmtop`/`.parm7`) and matching coordinates (`.inpcrd`/`.rst7`).
        - The topology must contain partial charges, bonds, atom names and residue assignments.
        - Coordinates must correspond exactly to the topology atom order.
        - Standard DNA residue names supported: DA, DT, DG, DC (also A/T/G/C and ADE/THY/GUA/CYT).
        - Watson–Crick recognition uses canonical donor–acceptor heavy-atom distances and, where donor
          hydrogens are present, a donor–H–acceptor angle filter.
        - The PDB is generated from the topology/coordinate pair. The uploaded PDB is not used to
          infer charges because PDB files do not reliably store AMBER partial charges.
        """)
    c1,c2 = st.columns(2)
    with c1:
        top_file = st.file_uploader("AMBER topology (.top / .prmtop / .parm7)", type=["prmtop","parm7","top"])
    with c2:
        crd_file = st.file_uploader("Matching coordinates (.crd / .inpcrd / .rst7)", type=["inpcrd","rst7","crd"])
    if not (top_file and crd_file):
        st.info("Upload both an AMBER topology and its matching coordinate file to begin.")
        st.stop()
    try:
        structure = read_structure(top_file, crd_file)
    except Exception as e:
        st.error(f"Could not read the AMBER system: {e}")
        st.stop()
    if structure.coordinates is None:
        st.error("No coordinates found in the supplied AMBER coordinate file.")
        st.stop()
    st.success(f"Loaded {len(structure.atoms):,} atoms in {len(structure.residues):,} residues.")
    original = structure.copy()
    initial_total = structure_total_charge(structure)
    st.metric("Original system charge", f"{initial_total:.6f} e")
    dna_res = [r for r in structure.residues if base_class(r.name)]
    st.write(f"Recognized standard DNA residues: **{len(dna_res)}**")
    if not dna_res:
        st.error("No supported canonical DNA residues found. Check residue names in the topology.")
        st.stop()
    with st.spinner("Detecting canonical Watson–Crick base pairs..."):
        pairs = detect_base_pairs(structure)
    if not pairs:
        st.warning("No canonical Watson–Crick pairs were detected using the current geometry criteria.")
        st.caption("Check residue naming, coordinates, hydrogen placement, and whether the DNA is in a canonical duplex conformation.")
        st.stop()
    rows = []
    for p in pairs:
        rows.append({
            "Select": False, "Pair ID": p["id"], "Pair type": p["type"],
            "Residue 1": residue_label(p["res1"],p["res1_idx"]),
            "Residue 2": residue_label(p["res2"],p["res2_idx"]),
            "Detected H-bonds": len(p["hbonds"]),
            "Distances (Å)": ", ".join(f'{h["distance"]:.2f}' for h in p["hbonds"])
        })
    st.subheader("Detected Watson–Crick base pairs")
    df = pd.DataFrame(rows)
    edited = st.data_editor(df, hide_index=True, use_container_width=True,
                            column_config={"Select": st.column_config.CheckboxColumn("Select", default=False)},
                            disabled=[c for c in df.columns if c != "Select"], key="pair_editor")
    selected_ids = edited.loc[edited["Select"], "Pair ID"].tolist()
    st.caption(f"{len(pairs)} candidate pairs detected; {len(selected_ids)} selected.")
    with st.expander("Charge redistribution settings", expanded=True):
        st.markdown("**Automatic recipient selection:** non-Watson–Crick heavy atoms in the same nucleobase ring, weighted by inverse-square shortest bond-graph distance from the neutralized atoms. Sugar and phosphate atoms are excluded.")
        st.markdown("Each nucleotide is charge-conserved independently. No charge is transferred between the two bases or between nucleotides.")
        st.number_input("Charge conservation tolerance (e)", min_value=1e-8, max_value=1e-3, value=1e-5, format="%.1e", key="tol")
    if st.button("Apply charge modification", type="primary", disabled=(len(selected_ids)==0)):
        work = original.copy()
        selected = [p for p in pairs if p["id"] in selected_ids]
        # Build the WC atom set for each residue index from the detected H-bonds.
        residue_wc = defaultdict(set)
        selected_pair_report = []
        for p in selected:
            for h in p["hbonds"]:
                residue_wc[h["donor_res"].idx].add(h["donor"])
                residue_wc[h["acceptor_res"].idx].add(h["acceptor"])
            selected_pair_report.append({
                "pair_id": p["id"], "pair_type": p["type"],
                "residue_1": residue_label(p["res1"],p["res1_idx"]),
                "residue_2": residue_label(p["res2"],p["res2_idx"]),
                "detected_hbonds": len(p["hbonds"])
            })
        old_res_charges = {idx: sum(float(a.charge) for a in work.residues[idx].atoms) for idx in residue_wc}
        audit = []
        failures = []
        for ridx, atoms in residue_wc.items():
            try:
                audit.extend(redistribute_nucleotide(work.residues[ridx], list(atoms)))
            except Exception as e:
                failures.append(f"Residue {ridx+1}: {e}")
        if failures:
            st.error("Modification stopped; no output generated.")
            for f in failures:
                st.write("- " + f)
            st.stop()
        errors, warnings, new_total = validate_structure(work, initial_total, old_res_charges, float(st.session_state["tol"]))
        if errors:
            st.error("Validation failed; output files were not generated.")
            for e in errors: st.write("- " + e)
            st.stop()
        st.session_state["modified_structure"] = work
        st.session_state["audit"] = audit
        st.session_state["selected_pair_report"] = selected_pair_report
        st.session_state["warnings"] = warnings
        st.session_state["initial_total"] = initial_total
        st.session_state["new_total"] = new_total
        st.session_state["old_res_charges"] = old_res_charges
        st.success("Charge modification completed and charge-conservation checks passed.")
    if "modified_structure" in st.session_state:
        modified = st.session_state["modified_structure"]
        audit_df = pd.DataFrame(st.session_state["audit"])
        st.subheader("Modification summary")
        a,b,c = st.columns(3)
        a.metric("Selected base pairs", len(st.session_state["selected_pair_report"]))
        b.metric("Modified nucleotides", len(st.session_state["old_res_charges"]))
        c.metric("Net system charge after", f'{st.session_state["new_total"]:.6f} e')
        st.dataframe(audit_df, use_container_width=True, hide_index=True)
        if st.session_state["warnings"]:
            st.warning("Validation warnings")
            for w in st.session_state["warnings"]:
                st.write("- " + w)
        # Residue charge summary
        charge_rows=[]
        for ridx, oldq in st.session_state["old_res_charges"].items():
            newq=sum(float(a.charge) for a in modified.residues[ridx].atoms)
            charge_rows.append({"Residue index":ridx+1,"Residue":modified.residues[ridx].name,
                                "Original charge (e)":oldq,"Modified charge (e)":newq,
                                "Difference (e)":newq-oldq})
        st.subheader("Per-nucleotide charge conservation")
        st.dataframe(pd.DataFrame(charge_rows), use_container_width=True, hide_index=True)
        st.subheader("Download outputs")
        try:
            pdb_data = export_pdb(modified)
            mol2_data = make_mol2_bytes(modified)
            top_data, crd_data = export_amber(modified)
            audit_csv = audit_df.to_csv(index=False).encode()
            pair_csv = pd.DataFrame(st.session_state["selected_pair_report"]).to_csv(index=False).encode()
            residue_csv = pd.DataFrame(charge_rows).to_csv(index=False).encode()
            report = [
                f"{APP_NAME} {APP_VERSION} modification report",
                f"Original total charge: {st.session_state['initial_total']:.8f} e",
                f"Modified total charge: {st.session_state['new_total']:.8f} e",
                f"Selected base pairs: {len(st.session_state['selected_pair_report'])}",
                f"Modified nucleotides: {len(st.session_state['old_res_charges'])}",
                "Redistribution: inverse-square shortest bond-graph distance to eligible atoms in the same nucleobase.",
                "Backbone atoms excluded. Each modified nucleotide conserved independently.",
                "This is a custom electrostatic perturbation, not a validated AMBER force-field reparameterization.",
            ]
            report_txt = ("\n".join(report)+"\n").encode()
            outputs = {
                "DNAChargeMod_modified.pdb": pdb_data,
                "DNAChargeMod_modified.mol2": mol2_data,
                "DNAChargeMod_modified.top": top_data,
                "DNAChargeMod_modified.crd": crd_data,
                "charge_atom_audit.csv": audit_csv,
                "selected_base_pairs.csv": pair_csv,
                "residue_charge_validation.csv": residue_csv,
                "modification_report.txt": report_txt,
            }
            st.download_button("Download all outputs (.zip)", build_zip(outputs),
                               file_name="DNAChargeMod_outputs.zip", mime="application/zip",
                               type="primary")
            d1,d2,d3 = st.columns(3)
            d1.download_button("Modified PDB", pdb_data, "DNAChargeMod_modified.pdb")
            d2.download_button("Modified MOL2", mol2_data, "DNAChargeMod_modified.mol2")
            d3.download_button("Modified AMBER topology", top_data, "DNAChargeMod_modified.top")
            st.download_button("Modified AMBER coordinates", crd_data, "DNAChargeMod_modified.crd")
            st.download_button("Charge audit CSV", audit_csv, "charge_atom_audit.csv")
        except Exception as e:
            st.error(f"Export failed: {e}")
            st.exception(e)

    st.divider()
    st.caption("DNAChargeMod is a research prototype. Always inspect exported topology/coordinates and validate energy, geometry, electrostatics and stability before production AMBER simulations.")

if __name__ == "__main__":
    main()
