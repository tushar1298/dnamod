
import io, math, tempfile, zipfile
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import openmm
from openmm import app, unit
import parmed as pmd

APP_VERSION = "2.0.0"
DNA_NAMES = {"DA":"A","A":"A","ADE":"A","DT":"T","T":"T","THY":"T",
             "DG":"G","G":"G","GUA":"G","DC":"C","C":"C","CYT":"C"}
BASE_ATOMS = {
    "A":{"N1","C2","N3","C4","C5","C6","N6","N7","C8","N9"},
    "T":{"N1","C2","O2","N3","C4","O4","C5","C6","C7"},
    "G":{"N1","C2","N2","N3","C4","C5","C6","O6","N7","C8","N9"},
    "C":{"N1","C2","O2","N3","C4","N4","C5","C6"},
}

def xyz(atom):
    return np.array([atom.xx, atom.xy, atom.xz], dtype=float)

def element(atom):
    e = getattr(atom, "element_name", None)
    if e:
        return str(e).strip().upper()
    return atom.name.strip().upper()[:1]

def base_class(res):
    return DNA_NAMES.get(str(res.name).strip().upper())

def atom_map(res):
    return {a.name.strip().upper(): a for a in res.atoms}

def parse_dna_chains(pdb_text):
    chains, seen = defaultdict(list), set()
    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM  ", "HETATM")) or len(line) < 27:
            continue
        rn = line[17:20].strip().upper()
        if rn not in DNA_NAMES:
            continue
        ch = line[21].strip() or "(blank)"
        seq, ins = line[22:26].strip(), line[26].strip()
        key = (ch, seq, ins, rn)
        if key not in seen:
            seen.add(key)
            chains[ch].append({
                "chain": ch, "resseq": seq, "icode": ins, "resname": rn,
                "base": DNA_NAMES[rn], "label": f"{ch}:{rn}:{seq}{ins}"
            })
    return chains

def filter_pdb_to_chains(pdb_text, selected_chains):
    lines = []
    for line in pdb_text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 22:
            ch = line[21].strip() or "(blank)"
            if ch in selected_chains:
                lines.append(line)
        elif line.startswith("CRYST1"):
            lines.append(line)
    lines.append("END")
    return "\n".join(lines) + "\n"

def parameterize_with_openmm(pdb_text):
    """Assign Amber14 DNA.OL15 parameters using OpenMM; no tleap executable."""
    pdb_handle = io.StringIO(pdb_text)
    pdb = app.PDBFile(pdb_handle)
    forcefield = app.ForceField("amber14/DNA.OL15.xml")
    modeller = app.Modeller(pdb.topology, pdb.positions)
    modeller.addHydrogens(forcefield)
    system = forcefield.createSystem(
        modeller.topology,
        nonbondedMethod=app.NoCutoff,
        constraints=None,
        rigidWater=False,
    )
    structure = pmd.openmm.load_topology(
        modeller.topology, system, xyz=modeller.positions
    )
    return structure, modeller, forcefield

def distance(a, b):
    return float(np.linalg.norm(xyz(a) - xyz(b)))

def bonded_hydrogens(atom):
    hs = []
    for bond in atom.bonds:
        other = bond.atom1 if bond.atom2 is atom else bond.atom2
        if element(other) == "H":
            hs.append(other)
    return hs

def hbond_test(donor, acceptor, dmin=2.35, dmax=3.65, amin=110.0):
    d = distance(donor, acceptor)
    if not dmin <= d <= dmax:
        return False, d, None
    angles = []
    for h in bonded_hydrogens(donor):
        v1 = xyz(donor) - xyz(h)
        v2 = xyz(acceptor) - xyz(h)
        den = np.linalg.norm(v1) * np.linalg.norm(v2)
        if den > 1e-10:
            angles.append(math.degrees(math.acos(np.clip(np.dot(v1, v2)/den, -1, 1))))
    if angles and max(angles) < amin:
        return False, d, max(angles)
    return True, d, max(angles) if angles else None

def detect_pair_hbonds(r1, r2):
    b1, b2 = base_class(r1), base_class(r2)
    m1, m2 = atom_map(r1), atom_map(r2)
    if (b1, b2) == ("A", "T"):
        specs = [(m1.get("N6"), m2.get("O4")), (m2.get("N3"), m1.get("N1"))]
    elif (b1, b2) == ("T", "A"):
        specs = [(m2.get("N6"), m1.get("O4")), (m1.get("N3"), m2.get("N1"))]
    elif (b1, b2) == ("G", "C"):
        specs = [(m2.get("N4"), m1.get("O6")), (m1.get("N1"), m2.get("N3")), (m1.get("N2"), m2.get("O2"))]
    elif (b1, b2) == ("C", "G"):
        specs = [(m1.get("N4"), m2.get("O6")), (m2.get("N1"), m1.get("N3")), (m2.get("N2"), m1.get("O2"))]
    else:
        return []
    found = []
    for donor, acceptor in specs:
        if donor is None or acceptor is None:
            continue
        ok, d, angle = hbond_test(donor, acceptor)
        if ok:
            found.append({"donor": donor, "acceptor": acceptor, "distance": d, "angle": angle})
    return found

def detect_pairs(structure):
    residues = list(structure.residues)
    pairs = []
    for i, r1 in enumerate(residues):
        if base_class(r1) is None:
            continue
        for j in range(i+1, len(residues)):
            r2 = residues[j]
            if base_class(r2) is None:
                continue
            if (base_class(r1), base_class(r2)) not in {
                ("A","T"), ("T","A"), ("G","C"), ("C","G")
            }:
                continue
            # Skip adjacent residues to avoid same-strand neighbours being called a pair.
            if j == i + 1:
                continue
            hb = detect_pair_hbonds(r1, r2)
            if len(hb) >= 2:
                pairs.append({
                    "id": f"BP{len(pairs)+1}", "i": i, "j": j,
                    "r1": r1, "r2": r2,
                    "type": f"{base_class(r1)}-{base_class(r2)}", "hb": hb
                })
    return pairs

def residue_graph(residue):
    graph = defaultdict(set)
    aset = set(residue.atoms)
    for atom in residue.atoms:
        for bond in atom.bonds:
            other = bond.atom1 if bond.atom2 is atom else bond.atom2
            if other in aset:
                graph[atom].add(other)
    return graph

def graph_distances(graph, sources):
    distmap = {a: 0 for a in sources}
    q = deque(sources)
    while q:
        cur = q.popleft()
        for nxt in graph[cur]:
            if nxt not in distmap:
                distmap[nxt] = distmap[cur] + 1
                q.append(nxt)
    return distmap

def modify_nucleotide(residue, wc_atoms):
    b = base_class(residue)
    if b not in BASE_ATOMS:
        raise ValueError(f"Unsupported DNA residue {residue.name}")
    amap = atom_map(residue)
    base_atoms = [amap[n] for n in BASE_ATOMS[b] if n in amap]
    wc_atoms = list(dict.fromkeys(wc_atoms))
    if not wc_atoms:
        return []
    if any(a not in base_atoms for a in wc_atoms):
        raise ValueError("A selected WC atom is not part of the recognized nucleobase.")
    recipients = [
        a for a in base_atoms
        if a not in wc_atoms and element(a) in {"C", "N", "O", "S"}
    ]
    if not recipients:
        raise ValueError(f"No eligible base-ring recipient atoms in residue {residue.idx+1}.")
    q_res_before = sum(float(a.charge) for a in residue.atoms)
    q_base_before = sum(float(a.charge) for a in base_atoms)
    removed = sum(float(a.charge) for a in wc_atoms)
    old = {a: float(a.charge) for a in wc_atoms + recipients}
    graph = residue_graph(residue)
    gd = graph_distances(graph, wc_atoms)
    raw = np.array([1.0 / (max(gd.get(a, 99), 1) ** 2) for a in recipients], dtype=float)
    weights = raw / raw.sum()
    for a in wc_atoms:
        a.charge = 0.0
    for a, w in zip(recipients, weights):
        a.charge = float(a.charge) + removed * float(w)
    q_res_after = sum(float(a.charge) for a in residue.atoms)
    q_base_after = sum(float(a.charge) for a in base_atoms)
    if abs(q_res_after-q_res_before) > 1e-6 or abs(q_base_after-q_base_before) > 1e-6:
        raise ValueError(f"Charge conservation failed for residue {residue.idx+1}")
    audit = []
    for a in wc_atoms:
        audit.append({
            "residue_index": residue.idx+1, "residue": residue.name, "atom": a.name,
            "role": "WC atom neutralized", "old_charge": old[a],
            "new_charge": float(a.charge), "delta": float(a.charge)-old[a], "weight": 0.0
        })
    for a, w in zip(recipients, weights):
        audit.append({
            "residue_index": residue.idx+1, "residue": residue.name, "atom": a.name,
            "role": "same-base charge recipient", "old_charge": old[a],
            "new_charge": float(a.charge), "delta": float(a.charge)-old[a], "weight": float(w)
        })
    return audit

def total_charge(structure):
    return float(sum(float(a.charge) for a in structure.atoms))

def write_outputs(structure):
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        top = td / "DNAChargeMod_modified.top"
        crd = td / "DNAChargeMod_modified.crd"
        pdb = td / "DNAChargeMod_modified.pdb"
        structure.save(str(top), format="amber", overwrite=True)
        structure.save(str(crd), format="rst7", overwrite=True)
        structure.save(str(pdb), format="pdb", overwrite=True)
        return top.read_bytes(), crd.read_bytes(), pdb.read_bytes()

def write_mol2(structure):
    # Generic whole-structure MOL2 export; inspect atom types/bond orders before using externally.
    atoms, bonds = list(structure.atoms), list(structure.bonds)
    lines = ["@<TRIPOS>MOLECULE", "DNAChargeMod_modified_DNA",
             f"{len(atoms)} {len(bonds)} 0 0 0", "BIOPOLYMER", "USER_CHARGES", "", "@<TRIPOS>ATOM"]
    for i, a in enumerate(atoms, 1):
        x, y, z = xyz(a)
        typ = str(getattr(a, "type", "") or element(a))
        lines.append(f"{i:7d} {a.name:<8s} {x:10.4f} {y:10.4f} {z:10.4f} {typ:<8s} {a.residue.idx+1:4d} {a.residue.name:<8s} {float(a.charge): .8f}")
    lines.append("@<TRIPOS>BOND")
    for i, b in enumerate(bonds, 1):
        order = getattr(b, "order", 1)
        order = "1" if order in (None, 1, 1.0) else ("2" if order in (2, 2.0) else ("3" if order in (3, 3.0) else "1"))
        lines.append(f"{i:6d} {b.atom1.idx+1:6d} {b.atom2.idx+1:6d} {order}")
    return ("\n".join(lines) + "\n").encode()

def zip_files(files):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    b.seek(0)
    return b.getvalue()

def main():
    st.set_page_config(page_title="DNAChargeMod", page_icon="🧬", layout="wide")
    st.title("🧬 DNAChargeMod")
    st.caption("Online PDB-to-AMBER DNA preparation and Watson–Crick charge modulation")
    st.warning(
        "Calculations run on the server hosting this Streamlit app using OpenMM and ParmEd. "
        "No AMBER/tleap executable is required. The bundled OpenMM DNA.OL15 parameters are "
        "an AMBER-family force-field implementation, not a guarantee of byte-for-byte identity "
        "with a locally installed AMBER 24 parameter set. Charge redistribution is an artificial "
        "electrostatic perturbation, not a validated force-field reparameterization."
    )
    pdb_file = st.file_uploader("1. Upload DNA structure (.pdb)", type=["pdb"])
    if not pdb_file:
        st.info("Upload a PDB file to begin.")
        st.stop()
    pdb_text = pdb_file.getvalue().decode("utf-8", errors="replace")
    chain_inventory = parse_dna_chains(pdb_text)
    if not chain_inventory:
        st.error("No supported standard DNA residues detected (DA/DT/DG/DC or A/T/G/C aliases).")
        st.stop()
    st.subheader("2. Select DNA chain(s)")
    chains = list(chain_inventory.keys())
    selected_chains = st.multiselect("DNA chains to include", chains, default=chains)
    if not selected_chains:
        st.warning("Select at least one DNA chain.")
        st.stop()
    selected_inventory = []
    for ch in selected_chains:
        selected_inventory.extend(chain_inventory[ch])
    st.caption(f"{len(selected_chains)} chain(s), {len(selected_inventory)} DNA residues selected.")
    if st.button("Prepare DNA using online OpenMM calculation", type="primary"):
        filtered = filter_pdb_to_chains(pdb_text, set(selected_chains))
        try:
            with st.spinner("Assigning AMBER DNA.OL15 parameters and adding hydrogens..."):
                structure, modeller, forcefield = parameterize_with_openmm(filtered)
            if len(structure.residues) != len(selected_inventory):
                raise ValueError(
                    f"Residue mapping mismatch: PDB selection has {len(selected_inventory)} residues, "
                    f"OpenMM topology has {len(structure.residues)}. Check unsupported residues or PDB formatting."
                )
            st.session_state["prepared_structure"] = structure
            st.session_state["prepared_inventory"] = selected_inventory
            st.session_state["prepared_chains"] = selected_chains
            st.success(f"Parameterization complete: {len(structure.residues)} residues, {len(structure.atoms)} atoms.")
        except Exception as e:
            st.error(f"OpenMM parameterization failed: {e}")
            st.exception(e)
            st.stop()
    if "prepared_structure" not in st.session_state:
        st.info("Run the online OpenMM preparation step to continue.")
        st.stop()
    if st.session_state["prepared_chains"] != selected_chains:
        st.warning("Chain selection changed. Run DNA preparation again.")
        st.stop()
    original = st.session_state["prepared_structure"]
    selected_inventory = st.session_state["prepared_inventory"]
    st.metric("Original DNA net charge", f"{total_charge(original):.6f} e")
    st.subheader("3. Select DNA residue(s) to modify")
    labels = [x["label"] for x in selected_inventory]
    selected_labels = st.multiselect("Select one or more residues; their Watson–Crick partners will be identified",
                                     labels)
    selected_indices = {i for i, x in enumerate(selected_inventory) if x["label"] in selected_labels}
    if not selected_indices:
        st.info("Select at least one DNA residue.")
        st.stop()
    pairs = detect_pairs(original)
    relevant = [p for p in pairs if p["i"] in selected_indices or p["j"] in selected_indices]
    if not relevant:
        st.warning("No canonical Watson–Crick partner was detected. Include both strands and check the DNA geometry.")
        st.stop()
    rows = []
    for p in relevant:
        rows.append({
            "Modify pair": True, "Pair ID": p["id"], "Pair": p["type"],
            "Residue 1": selected_inventory[p["i"]]["label"],
            "Residue 2": selected_inventory[p["j"]]["label"],
            "H-bonds": len(p["hb"]),
            "Distances (Å)": ", ".join(f'{h["distance"]:.2f}' for h in p["hb"])
        })
    st.subheader("4. Confirm Watson–Crick base pairs")
    pair_df = st.data_editor(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                             disabled=[c for c in rows[0] if c != "Modify pair"], key="pair_select")
    chosen_ids = pair_df.loc[pair_df["Modify pair"], "Pair ID"].tolist()
    st.caption("Only non-WC heavy atoms in the same nucleobase receive redistributed charge. Sugar and phosphate atoms are excluded.")
    if st.button("Apply charge modification and validate", type="primary", disabled=not chosen_ids):
        modified = original.copy()
        chosen = [p for p in relevant if p["id"] in chosen_ids]
        wc_by_res = defaultdict(set)
        for p in chosen:
            for h in p["hb"]:
                if h["donor"] in p["r1"].atoms: wc_by_res[p["i"]].add(h["donor"])
                else: wc_by_res[p["j"]].add(h["donor"])
                if h["acceptor"] in p["r1"].atoms: wc_by_res[p["i"]].add(h["acceptor"])
                else: wc_by_res[p["j"]].add(h["acceptor"])
        old_total = total_charge(modified)
        old_res = {i: sum(float(a.charge) for a in modified.residues[i].atoms) for i in wc_by_res}
        audit, errors = [], []
        for i, atoms in wc_by_res.items():
            try:
                audit.extend(modify_nucleotide(modified.residues[i], list(atoms)))
            except Exception as e:
                errors.append(f"{selected_inventory[i]['label']}: {e}")
        new_total = total_charge(modified)
        if abs(new_total-old_total) > 1e-5:
            errors.append(f"Total system charge changed by {new_total-old_total:.8f} e")
        for i, q0 in old_res.items():
            q1 = sum(float(a.charge) for a in modified.residues[i].atoms)
            if abs(q1-q0) > 1e-5:
                errors.append(f"Per-nucleotide charge conservation failed for {selected_inventory[i]['label']}")
        if errors:
            st.error("Validation failed; no files generated.")
            for e in errors: st.write("- " + e)
            st.stop()
        st.session_state["modified"] = modified
        st.session_state["audit"] = audit
        st.session_state["old_total"] = old_total
        st.session_state["new_total"] = new_total
        st.session_state["old_res"] = old_res
        st.session_state["chosen_pairs"] = chosen
        st.success("Charge modification completed. Per-nucleotide and total charge checks passed.")
    if "modified" in st.session_state:
        modified = st.session_state["modified"]
        audit_df = pd.DataFrame(st.session_state["audit"])
        st.subheader("5. Charge modification and validation")
        c1, c2, c3 = st.columns(3)
        c1.metric("Modified base pairs", len(st.session_state["chosen_pairs"]))
        c2.metric("Modified nucleotides", len(st.session_state["old_res"]))
        c3.metric("Modified net charge", f'{st.session_state["new_total"]:.6f} e')
        st.dataframe(audit_df, use_container_width=True, hide_index=True)
        qrows = []
        for i, q0 in st.session_state["old_res"].items():
            q1 = sum(float(a.charge) for a in modified.residues[i].atoms)
            qrows.append({"Residue": selected_inventory[i]["label"], "Original charge (e)": q0,
                          "Modified charge (e)": q1, "Difference (e)": q1-q0})
        st.subheader("Per-nucleotide charge conservation")
        st.dataframe(pd.DataFrame(qrows), use_container_width=True, hide_index=True)
        try:
            top, crd, pdb = write_outputs(modified)
            mol2 = write_mol2(modified)
            audit_csv = audit_df.to_csv(index=False).encode()
            q_csv = pd.DataFrame(qrows).to_csv(index=False).encode()
            pair_rows = [{
                "Pair ID": p["id"], "Pair": p["type"],
                "Residue 1": selected_inventory[p["i"]]["label"],
                "Residue 2": selected_inventory[p["j"]]["label"],
                "Detected H-bonds": len(p["hb"])
            } for p in st.session_state["chosen_pairs"]]
            pair_csv = pd.DataFrame(pair_rows).to_csv(index=False).encode()
            report = (
                f"DNAChargeMod {APP_VERSION}\n"
                "Parameterization: OpenMM bundled amber14/DNA.OL15.xml\n"
                f"Original system charge: {st.session_state['old_total']:.8f} e\n"
                f"Modified system charge: {st.session_state['new_total']:.8f} e\n"
                f"Modified base pairs: {len(pair_rows)}\n"
                f"Modified nucleotides: {len(qrows)}\n"
                "Redistribution: same-base non-WC heavy atoms; sugar/phosphate excluded.\n"
                "Weights: normalized inverse-square shortest bond-graph distance.\n"
                "Interpretation: artificial electrostatic perturbation; not a validated RESP reparameterization.\n"
            ).encode()
            files = {
                "DNAChargeMod_modified.top": top,
                "DNAChargeMod_modified.crd": crd,
                "DNAChargeMod_modified.pdb": pdb,
                "DNAChargeMod_modified.mol2": mol2,
                "charge_atom_audit.csv": audit_csv,
                "per_nucleotide_validation.csv": q_csv,
                "selected_base_pairs.csv": pair_csv,
                "modification_report.txt": report,
            }
            st.subheader("6. Download outputs")
            st.download_button("Download complete output package (.zip)", zip_files(files),
                               "DNAChargeMod_outputs.zip", "application/zip", type="primary")
            a, b, c = st.columns(3)
            a.download_button("AMBER topology (.top)", top, "DNAChargeMod_modified.top")
            b.download_button("AMBER coordinates (.crd)", crd, "DNAChargeMod_modified.crd")
            c.download_button("Modified PDB", pdb, "DNAChargeMod_modified.pdb")
            st.download_button("Modified MOL2", mol2, "DNAChargeMod_modified.mol2")
            st.download_button("Charge audit (.csv)", audit_csv, "DNAChargeMod_charge_audit.csv")
        except Exception as e:
            st.error(f"Output generation failed: {e}")
            st.exception(e)
    st.caption("Calculations execute on the deployed Streamlit server. The .crd is a restart-style coordinate file, not a trajectory. Inspect and minimize the modified system before production MD.")

if __name__ == "__main__":
    main()
