
import io, math, os, shutil, subprocess, tempfile, zipfile
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
import parmed as pmd
import streamlit as st

APP_VERSION = "1.1.0"
DNA_NAMES = {"DA":"A","A":"A","ADE":"A","DT":"T","T":"T","THY":"T",
             "DG":"G","G":"G","GUA":"G","DC":"C","C":"C","CYT":"C"}
BASE_ATOMS = {
 "A":{"N1","C2","N3","C4","C5","C6","N6","N7","C8","N9"},
 "T":{"N1","C2","O2","N3","C4","O4","C5","C6","C7"},
 "G":{"N1","C2","N2","N3","C4","C5","C6","O6","N7","C8","N9"},
 "C":{"N1","C2","O2","N3","C4","N4","C5","C6"}}

def parse_pdb(pdb_text):
    inventory, records = defaultdict(list), []
    seen = set()
    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM  ","HETATM")) or len(line) < 27: continue
        rn = line[17:20].strip().upper()
        if rn not in DNA_NAMES: continue
        ch = line[21].strip() or "(blank)"
        seq, ins = line[22:26].strip(), line[26].strip()
        key = (ch,seq,ins,rn)
        if key not in seen:
            seen.add(key)
            inventory[ch].append({"chain":ch,"resseq":seq,"icode":ins,"resname":rn,
                                  "base":DNA_NAMES[rn],"label":f"{ch}:{rn}:{seq}{ins}"})
        records.append((ch,line))
    return inventory, records

def extract_dna(records, chains):
    lines, last = [], None
    for ch,line in records:
        if ch in chains:
            if last is not None and ch != last: lines.append("TER")
            lines.append(line); last = ch
    lines += ["TER","END"]
    return "\n".join(lines)+"\n"

def parameterize_with_tleap(pdb_text):
    exe = shutil.which("tleap")
    if not exe:
        raise RuntimeError("AmberTools tleap was not found on PATH. Activate your AMBER 24 environment. "
                           "PDB files do not contain AMBER partial charges; tleap assigns DNA.OL15 charges.")
    with tempfile.TemporaryDirectory() as td:
        td=Path(td); pdb=td/"dna.pdb"; script=td/"build.leap"
        top=td/"built.top"; crd=td/"built.crd"
        pdb.write_text(pdb_text,encoding="utf-8")
        script.write_text(
            f"source leaprc.DNA.OL15\n"
            f"dna = loadpdb {pdb.as_posix()}\n"
            f"check dna\n"
            f"addH dna\n"
            f"check dna\n"
            f"saveamberparm dna {top.as_posix()} {crd.as_posix()}\n"
            f"quit\n",encoding="utf-8")
        proc=subprocess.run([exe,"-f",str(script)],cwd=td,capture_output=True,text=True,timeout=240)
        log=(proc.stdout or "")+"\n"+(proc.stderr or "")
        if proc.returncode or not top.exists() or not crd.exists():
            raise RuntimeError("tleap failed. Inspect this log:\n"+log[-12000:])
        return pmd.load_file(str(top),xyz=str(crd)),log

def xyz(a): return np.array([a.xx,a.xy,a.xz],dtype=float)
def elem(a):
    e=getattr(a,"element_name",None)
    return str(e).strip().upper() if e else a.name.strip().upper()[:1]
def base(res): return DNA_NAMES.get(str(res.name).strip().upper())
def amap(res): return {a.name.strip().upper():a for a in res.atoms}
def dist(a,b): return float(np.linalg.norm(xyz(a)-xyz(b)))

def bonded_hydrogens(atom):
    out=[]
    for b in atom.bonds:
        other=b.atom1 if b.atom2 is atom else b.atom2
        if elem(other)=="H": out.append(other)
    return out

def hbond_ok(donor,acceptor):
    d=dist(donor,acceptor)
    if not 2.35 <= d <= 3.65: return False,d,None
    angles=[]
    for h in bonded_hydrogens(donor):
        v1=xyz(donor)-xyz(h); v2=xyz(acceptor)-xyz(h)
        den=np.linalg.norm(v1)*np.linalg.norm(v2)
        if den>1e-10: angles.append(math.degrees(math.acos(np.clip(np.dot(v1,v2)/den,-1,1))))
    if angles and max(angles)<110: return False,d,max(angles)
    return True,d,max(angles) if angles else None

def pair_hbonds(r1,r2):
    b1,b2=base(r1),base(r2); m1,m2=amap(r1),amap(r2)
    if (b1,b2)==("A","T"): specs=[(m1.get("N6"),m2.get("O4")),(m2.get("N3"),m1.get("N1"))]
    elif (b1,b2)==("T","A"): specs=[(m2.get("N6"),m1.get("O4")),(m1.get("N3"),m2.get("N1"))]
    elif (b1,b2)==("G","C"): specs=[(m2.get("N4"),m1.get("O6")),(m1.get("N1"),m2.get("N3")),(m1.get("N2"),m2.get("O2"))]
    elif (b1,b2)==("C","G"): specs=[(m1.get("N4"),m2.get("O6")),(m2.get("N1"),m1.get("N3")),(m2.get("N2"),m1.get("O2"))]
    else: return []
    found=[]
    for donor,acceptor in specs:
        if donor is None or acceptor is None: continue
        ok,d,ang=hbond_ok(donor,acceptor)
        if ok: found.append({"donor":donor,"acceptor":acceptor,"distance":d,"angle":ang})
    return found

def detect_pairs(struct):
    residues=list(struct.residues); pairs=[]
    for i,r1 in enumerate(residues):
        if base(r1) is None: continue
        for j in range(i+1,len(residues)):
            r2=residues[j]
            if base(r2) is None or (base(r1),base(r2)) not in {("A","T"),("T","A"),("G","C"),("C","G")}: continue
            if j==i+1: continue
            hb=pair_hbonds(r1,r2)
            if len(hb)>=2:
                pairs.append({"id":f"BP{len(pairs)+1}","i":i,"j":j,"r1":r1,"r2":r2,
                              "type":f"{base(r1)}-{base(r2)}","hb":hb})
    return pairs

def graph_for(res):
    g=defaultdict(set); aset=set(res.atoms)
    for a in res.atoms:
        for bnd in a.bonds:
            b=bnd.atom1 if bnd.atom2 is a else bnd.atom2
            if b in aset: g[a].add(b)
    return g

def graph_distances(g,sources):
    d={s:0 for s in sources}; q=deque(sources)
    while q:
        a=q.popleft()
        for b in g[a]:
            if b not in d: d[b]=d[a]+1; q.append(b)
    return d

def modify_residue(res,wc_atoms):
    b=base(res)
    if b not in BASE_ATOMS: raise ValueError(f"Unsupported DNA residue {res.name}")
    m=amap(res); base_atoms=[m[n] for n in BASE_ATOMS[b] if n in m]
    wc_atoms=list(dict.fromkeys(wc_atoms))
    if not wc_atoms: return []
    if any(a not in base_atoms for a in wc_atoms): raise ValueError("Detected WC atom is not a recognized base atom.")
    recipients=[a for a in base_atoms if a not in wc_atoms and elem(a) in {"C","N","O","S"}]
    if not recipients: raise ValueError(f"No eligible base-ring recipients for residue {res.idx+1}.")
    q0=sum(float(a.charge) for a in res.atoms); bq0=sum(float(a.charge) for a in base_atoms)
    removed=sum(float(a.charge) for a in wc_atoms)
    old={a:float(a.charge) for a in wc_atoms+recipients}
    gd=graph_distances(graph_for(res),wc_atoms)
    raw=np.array([1.0/max(gd.get(a,99),1)**2 for a in recipients],dtype=float); weights=raw/raw.sum()
    for a in wc_atoms: a.charge=0.0
    for a,w in zip(recipients,weights): a.charge=float(a.charge)+removed*float(w)
    if abs(sum(float(a.charge) for a in res.atoms)-q0)>1e-6: raise ValueError("Residue charge conservation failed.")
    if abs(sum(float(a.charge) for a in base_atoms)-bq0)>1e-6: raise ValueError("Base charge conservation failed.")
    audit=[]
    for a in wc_atoms:
        audit.append({"residue_index":res.idx+1,"residue":res.name,"atom":a.name,"role":"WC atom neutralized",
                      "old_charge":old[a],"new_charge":float(a.charge),"delta":float(a.charge)-old[a],"weight":0.0})
    for a,w in zip(recipients,weights):
        audit.append({"residue_index":res.idx+1,"residue":res.name,"atom":a.name,"role":"same-base recipient",
                      "old_charge":old[a],"new_charge":float(a.charge),"delta":float(a.charge)-old[a],"weight":float(w)})
    return audit

def total_charge(s): return float(sum(float(a.charge) for a in s.atoms))

def write_pdb(s):
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/"modified.pdb"; s.save(str(p),format="pdb",overwrite=True); return p.read_bytes()

def write_amber(s):
    with tempfile.TemporaryDirectory() as td:
        top=Path(td)/"DNAChargeMod_modified.top"; crd=Path(td)/"DNAChargeMod_modified.crd"
        s.save(str(top),format="amber",overwrite=True); s.save(str(crd),format="rst7",overwrite=True)
        return top.read_bytes(),crd.read_bytes()

def write_mol2(s):
    atoms=list(s.atoms); bonds=list(s.bonds)
    lines=["@<TRIPOS>MOLECULE","DNAChargeMod_modified_DNA",f"{len(atoms)} {len(bonds)} 0 0 0",
           "BIOPOLYMER","USER_CHARGES","","@<TRIPOS>ATOM"]
    for i,a in enumerate(atoms,1):
        x,y,z=xyz(a); typ=str(getattr(a,"type","") or elem(a)); rid=a.residue.idx+1
        lines.append(f"{i:7d} {a.name:<8s} {x:10.4f} {y:10.4f} {z:10.4f} {typ:<8s} {rid:4d} {str(a.residue.name):<8s} {float(a.charge): .8f}")
    lines.append("@<TRIPOS>BOND")
    for i,b in enumerate(bonds,1):
        order=getattr(b,"order",1)
        order="1" if order in (None,1,1.0) else ("2" if order in (2,2.0) else ("3" if order in (3,3.0) else "1"))
        lines.append(f"{i:6d} {b.atom1.idx+1:6d} {b.atom2.idx+1:6d} {order}")
    return ("\n".join(lines)+"\n").encode()

def zip_outputs(files):
    b=io.BytesIO()
    with zipfile.ZipFile(b,"w",zipfile.ZIP_DEFLATED) as z:
        for n,d in files.items(): z.writestr(n,d)
    b.seek(0); return b.getvalue()

def main():
    st.set_page_config(page_title="DNAChargeMod",page_icon="🧬",layout="wide")
    st.title("🧬 DNAChargeMod")
    st.caption("PDB-driven Watson–Crick charge modulation · AMBER 24 / DNA.OL15")
    st.warning("PDB files do not contain reliable AMBER partial charges. DNAChargeMod uses AmberTools tleap "
               "and DNA.OL15 to generate the starting charges. Charge redistribution is a custom electrostatic "
               "perturbation, not a validated force-field reparameterization.")
    pdb_file=st.file_uploader("1. Upload DNA-containing structure (.pdb)",type=["pdb"])
    if not pdb_file: st.info("Upload a PDB structure to begin."); st.stop()
    inventory,records=parse_pdb(pdb_file.getvalue().decode("utf-8",errors="replace"))
    if not inventory: st.error("No standard DNA residues found (DA/DT/DG/DC or A/T/G/C aliases)."); st.stop()
    st.subheader("2. Select DNA chain(s)")
    chains=list(inventory)
    selected_chains=st.multiselect("DNA chain(s) to include",chains,default=chains)
    if not selected_chains: st.warning("Select at least one DNA chain."); st.stop()
    selected_inventory=[]
    for ch in selected_chains: selected_inventory.extend(inventory[ch])
    st.caption(f"{len(selected_chains)} chain(s), {len(selected_inventory)} DNA residues selected.")
    if st.button("Prepare selected DNA using AMBER 24 / AmberTools",type="primary"):
        try:
            with st.spinner("Running tleap with leaprc.DNA.OL15..."):
                dna_text=extract_dna(records,set(selected_chains))
                structure,log=parameterize_with_tleap(dna_text)
            st.session_state["prepared_structure"]=structure
            st.session_state["prepared_inventory"]=selected_inventory
            st.session_state["prepared_chains"]=selected_chains
            st.session_state["tleap_log"]=log
            st.success(f"Prepared {len(structure.residues)} residues and {len(structure.atoms)} atoms.")
        except Exception as e: st.error(str(e)); st.stop()
    if "prepared_structure" not in st.session_state: st.info("Run AMBER preparation to continue."); st.stop()
    if st.session_state["prepared_chains"]!=selected_chains:
        st.warning("Chain selection changed. Run AMBER preparation again."); st.stop()
    with st.expander("tleap log"): st.code(st.session_state["tleap_log"][-10000:])
    original=st.session_state["prepared_structure"]
    selected_inventory=st.session_state["prepared_inventory"]
    if len(selected_inventory)!=len(original.residues):
        st.error(f"Residue mapping mismatch: {len(selected_inventory)} PDB residues versus {len(original.residues)} tleap residues. "
                 "No modification is allowed because mapping cannot be guaranteed."); st.stop()
    st.metric("Original DNA net charge",f"{total_charge(original):.6f} e")
    st.subheader("3. Select DNA residue(s) to modify")
    labels=[x["label"] for x in selected_inventory]
    selected_labels=st.multiselect("Choose residue(s); their detected Watson–Crick partners will be included",labels)
    selected_indices={i for i,x in enumerate(selected_inventory) if x["label"] in selected_labels}
    if not selected_indices: st.info("Select at least one residue."); st.stop()
    pairs=detect_pairs(original)
    relevant=[p for p in pairs if p["i"] in selected_indices or p["j"] in selected_indices]
    if not relevant:
        st.warning("No canonical Watson–Crick partner detected. Include both DNA strands and check the PDB base geometry."); st.stop()
    rows=[]
    for p in relevant:
        rows.append({"Modify pair":True,"Pair ID":p["id"],"Pair":p["type"],
                     "Residue 1":selected_inventory[p["i"]]["label"],
                     "Residue 2":selected_inventory[p["j"]]["label"],
                     "H-bonds":len(p["hb"]),
                     "Distances (Å)":", ".join(f'{h["distance"]:.2f}' for h in p["hb"])})
    st.subheader("4. Confirm Watson–Crick pairs")
    st.caption("Only pairs involving selected residues are listed. Uncheck pairs you do not want to modify.")
    pair_df=st.data_editor(pd.DataFrame(rows),hide_index=True,use_container_width=True,
                           disabled=[c for c in rows[0] if c!="Modify pair"],key="pair_choice")
    chosen_ids=pair_df.loc[pair_df["Modify pair"],"Pair ID"].tolist()
    st.info("Automatic recipients: non-WC C/N/O/S heavy atoms in the same nucleobase. Sugar and phosphate atoms are excluded. "
            "Charge weights are based on inverse-square shortest bond-graph distance.")
    if st.button("Apply charge modification and validate",type="primary",disabled=not chosen_ids):
        modified=original.copy(); wc_by_res=defaultdict(set)
        chosen=[p for p in relevant if p["id"] in chosen_ids]
        for p in chosen:
            for h in p["hb"]:
                if h["donor"] in p["r1"].atoms: wc_by_res[p["i"]].add(h["donor"])
                else: wc_by_res[p["j"]].add(h["donor"])
                if h["acceptor"] in p["r1"].atoms: wc_by_res[p["i"]].add(h["acceptor"])
                else: wc_by_res[p["j"]].add(h["acceptor"])
        old_total=total_charge(modified)
        old_res={i:sum(float(a.charge) for a in modified.residues[i].atoms) for i in wc_by_res}
        audit=[]; errors=[]
        for i,atoms in wc_by_res.items():
            try: audit.extend(modify_residue(modified.residues[i],list(atoms)))
            except Exception as e: errors.append(f"{selected_inventory[i]['label']}: {e}")
        new_total=total_charge(modified)
        if abs(new_total-old_total)>1e-5: errors.append(f"System charge changed by {new_total-old_total:.8f} e")
        for i,q0 in old_res.items():
            q1=sum(float(a.charge) for a in modified.residues[i].atoms)
            if abs(q1-q0)>1e-5: errors.append(f"Residue charge conservation failed for {selected_inventory[i]['label']}")
        if errors:
            st.error("Validation failed; no files generated.")
            for e in errors: st.write("- "+e)
            st.stop()
        st.session_state["modified"]=modified; st.session_state["audit"]=audit
        st.session_state["old_total"]=old_total; st.session_state["new_total"]=new_total
        st.session_state["old_res"]=old_res; st.session_state["chosen_pairs"]=chosen
        st.success("Charge modification completed. Per-nucleotide and total charge checks passed.")
    if "modified" in st.session_state:
        mod=st.session_state["modified"]; audit_df=pd.DataFrame(st.session_state["audit"])
        st.subheader("5. Results and validation")
        c1,c2,c3=st.columns(3)
        c1.metric("Modified base pairs",len(st.session_state["chosen_pairs"]))
        c2.metric("Modified nucleotides",len(st.session_state["old_res"]))
        c3.metric("Modified system charge",f'{st.session_state["new_total"]:.6f} e')
        st.dataframe(audit_df,use_container_width=True,hide_index=True)
        qrows=[]
        for i,q0 in st.session_state["old_res"].items():
            q1=sum(float(a.charge) for a in mod.residues[i].atoms)
            qrows.append({"Residue":selected_inventory[i]["label"],"Original charge (e)":q0,
                          "Modified charge (e)":q1,"Difference (e)":q1-q0})
        st.subheader("Per-nucleotide charge conservation")
        st.dataframe(pd.DataFrame(qrows),use_container_width=True,hide_index=True)
        try:
            pdb_out=write_pdb(mod); mol2_out=write_mol2(mod); top_out,crd_out=write_amber(mod)
            audit_csv=audit_df.to_csv(index=False).encode()
            residue_csv=pd.DataFrame(qrows).to_csv(index=False).encode()
            pair_rows=[{"Pair":p["id"],"Type":p["type"],"Residue 1":selected_inventory[p["i"]]["label"],
                        "Residue 2":selected_inventory[p["j"]]["label"],"H-bonds":len(p["hb"])}
                       for p in st.session_state["chosen_pairs"]]
            pair_csv=pd.DataFrame(pair_rows).to_csv(index=False).encode()
            report=(f"DNAChargeMod {APP_VERSION}\nForce field: AMBER DNA.OL15\n"
                    f"Original net charge: {st.session_state['old_total']:.8f} e\n"
                    f"Modified net charge: {st.session_state['new_total']:.8f} e\n"
                    f"Modified base pairs: {len(pair_rows)}\nModified nucleotides: {len(qrows)}\n"
                    "Recipients: same-base non-WC heavy atoms; backbone excluded.\n"
                    "Weights: inverse-square shortest bond-graph distance.\n"
                    "This is an artificial electrostatic perturbation, not a validated force-field reparameterization.\n").encode()
            outputs={"DNAChargeMod_modified.pdb":pdb_out,"DNAChargeMod_modified.mol2":mol2_out,
                     "DNAChargeMod_modified.top":top_out,"DNAChargeMod_modified.crd":crd_out,
                     "charge_atom_audit.csv":audit_csv,"per_nucleotide_validation.csv":residue_csv,
                     "modified_base_pairs.csv":pair_csv,"modification_report.txt":report}
            st.subheader("6. Download files")
            st.download_button("Download complete output package (.zip)",zip_outputs(outputs),
                               "DNAChargeMod_outputs.zip","application/zip",type="primary")
            a,b,c=st.columns(3)
            a.download_button("Modified PDB",pdb_out,"DNAChargeMod_modified.pdb")
            b.download_button("Modified MOL2",mol2_out,"DNAChargeMod_modified.mol2")
            c.download_button("AMBER topology (.top)",top_out,"DNAChargeMod_modified.top")
            st.download_button("AMBER coordinates (.crd)",crd_out,"DNAChargeMod_modified.crd")
            st.download_button("Charge audit (.csv)",audit_csv,"DNAChargeMod_charge_audit.csv")
        except Exception as e:
            st.error(f"Export failed: {e}"); st.exception(e)
    st.caption("The .crd is an AMBER restart-style coordinate file, not a trajectory. "
               "Inspect outputs and perform minimization/validation before production MD.")

if __name__=="__main__": main()
