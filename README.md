# DNAChargeMod

A Streamlit research prototype for detecting canonical Watson–Crick DNA base pairs,
neutralizing their donor/acceptor heavy-atom partial charges, and redistributing the
removed charge to eligible atoms in the same nucleotide while preserving each
modified nucleotide's net charge.

## Important scientific scope

This program performs an **artificial electrostatic perturbation**. It does not create
a validated AMBER force-field reparameterization. Net-charge conservation alone does
not preserve the molecular electrostatic potential, hydrogen-bond energetics, or
physical realism. Use the results for controlled perturbation studies only after
additional validation.

## Input files

- AMBER topology: `.top`, `.prmtop`, or `.parm7`
- Matching AMBER coordinates: `.crd`, `.inpcrd`, or `.rst7`

The topology must contain atom names, residue names, bonds, and partial charges.
The coordinate file must match the topology atom order exactly.

A PDB by itself is insufficient to recover AMBER partial charges. The application
writes a modified PDB from the topology/coordinate pair.

## Install

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

## Detection assumptions

- Standard DNA residue names: DA, DT, DG, DC; aliases A, T, G, C, ADE, THY, GUA, CYT.
- Canonical A–T and G–C donor/acceptor atom naming follows common AMBER naming.
- Donor–acceptor heavy-atom distance window: 2.35–3.65 Å.
- If donor hydrogens are present, donor–H–acceptor angle must be at least 110 degrees.
- Adjacent topology residues are excluded as candidate inter-strand pairs to reduce false positives.
- This initial version does not claim support for RNA, modified bases, Hoogsteen pairs,
  wobble pairs, mismatches, protonation variants, or unusual atom naming.

## Charge redistribution

For each selected nucleotide independently:
1. Set detected Watson–Crick donor/acceptor heavy-atom charges to zero.
2. Select non-WC heavy atoms belonging to the canonical nucleobase ring.
3. Exclude sugar and phosphate atoms.
4. Redistribute the removed charge using normalized inverse-square shortest-path
   distances in the residue bond graph.
5. Verify the net charge of the entire residue, base ring, and complete system.

This algorithm is a transparent, deterministic redistribution heuristic, not a
quantum-chemistry-derived charge model.

## AMBER 24 usage

The app writes a modified AMBER topology as `DNAChargeMod_modified.top` and matching restart-style coordinates as `DNAChargeMod_modified.crd`. The `.crd` output is an AMBER coordinate/restart file, not an MD trajectory. Before MD:
- Inspect atom charges and residue templates.
- Run `parmed`/`cpptraj` checks on the output.
- Minimize the modified system carefully.
- Compare original and modified electrostatic potentials if making mechanistic claims.
- Assess sensitivity to redistribution choices and validate with QM/RESP if a physical
  parameterization is required.

## Known limitations of this prototype

- Base-pair detection relies on topology residue ordering and simple geometry.
- Chain identifiers are not consistently available in AMBER topology files.
- Pairing detection can be ambiguous for multi-chain, branched, or unusual DNA systems.
- The MOL2 writer exports the full topology as one molecule and maps bond orders
  conservatively; inspect the result before using it in external software.
- ParmEd format support can vary by version; test exports on a copy of the system.
- The app currently requires a topology and matching coordinate file rather than
  deriving charges from a PDB.

## Suggested next development steps

- Add a PDB-to-topology atom mapping and visual structure viewer.
- Add donor–hydrogen–acceptor geometry diagnostics and user-adjustable cutoffs.
- Add explicit chain-aware base-pair assignment.
- Add alternate redistribution models and charge caps.
- Add independent electrostatic-potential validation against QM reference data.
