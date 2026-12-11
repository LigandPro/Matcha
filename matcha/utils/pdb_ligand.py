"""PDB ligand parsing that restores CCD bond orders and formal charges."""

from functools import cache
from pathlib import Path

import biotite.structure as struc
import biotite.structure.info as info
import numpy as np
from biotite.structure import BondType
from biotite.structure.io.pdb import PDBFile
from rdkit import Chem
from rdkit.Chem import GetPeriodicTable

_SKIP_CCD = frozenset({"HOH", "DOD", "UNL"})
_HYDROGENS = frozenset({"H", "D"})
_PERIODIC_TABLE = GetPeriodicTable()
# Keep CCD kekulized orders; SanitizeMol can perceive aromaticity later
_BOND_TO_RDKIT = {
    BondType.ANY: Chem.BondType.SINGLE,
    BondType.SINGLE: Chem.BondType.SINGLE,
    BondType.DOUBLE: Chem.BondType.DOUBLE,
    BondType.TRIPLE: Chem.BondType.TRIPLE,
    BondType.QUADRUPLE: Chem.BondType.QUADRUPLE,
    BondType.COORDINATION: Chem.BondType.DATIVE,
    BondType.AROMATIC_SINGLE: Chem.BondType.SINGLE,
    BondType.AROMATIC_DOUBLE: Chem.BondType.DOUBLE,
    BondType.AROMATIC_TRIPLE: Chem.BondType.TRIPLE,
    BondType.AROMATIC: Chem.BondType.AROMATIC,
}


def _element_symbol(element: str) -> str:
    element = str(element).strip()
    if len(element) <= 1:
        return element.upper()
    return element[0].upper() + element[1:].lower()


def _disambiguate_duplicate_residue_copies(atoms: struc.AtomArray) -> struc.AtomArray:
    """Assign distinct residue IDs when multiple copies share (chain, res_id)."""
    if len(atoms) == 0:
        return atoms

    new_res_ids = atoms.res_id.copy()
    next_res_id_by_chain: dict[str, int] = {}
    for chain_id, res_id in zip(atoms.chain_id, atoms.res_id, strict=True):
        chain_key = str(chain_id)
        next_res_id_by_chain[chain_key] = max(
            next_res_id_by_chain.get(chain_key, 0), int(res_id) + 1
        )

    seen_atom_names: dict[tuple[str, int, str, str], set[str]] = {}
    active_res_id: dict[tuple[str, int, str, str], int] = {}
    changed = False
    for idx in range(len(atoms)):
        chain_key = str(atoms.chain_id[idx])
        orig_key = (
            chain_key,
            int(atoms.res_id[idx]),
            str(atoms.ins_code[idx]),
            str(atoms.res_name[idx]),
        )
        atom_name = str(atoms.atom_name[idx]).strip()
        if orig_key not in active_res_id:
            active_res_id[orig_key] = int(atoms.res_id[idx])
            seen_atom_names[orig_key] = {atom_name}
        elif atom_name in seen_atom_names[orig_key]:
            bumped = next_res_id_by_chain[chain_key]
            next_res_id_by_chain[chain_key] = bumped + 1
            active_res_id[orig_key] = bumped
            seen_atom_names[orig_key] = {atom_name}
            changed = True
        else:
            seen_atom_names[orig_key].add(atom_name)
        new_res_ids[idx] = active_res_id[orig_key]

    if not changed:
        return atoms
    updated = atoms.copy()
    updated.res_id = new_res_ids
    return updated


@cache
def _ccd_template(res_name: str) -> tuple[struc.AtomArray, dict[str, int]] | None:
    """Heavy-atom CCD residue with bonds/charges, plus canonical/alt name map."""
    try:
        component = info.residue(res_name, allow_missing_coord=True)
    except Exception:
        return None

    heavy = component[~np.isin(component.element, list(_HYDROGENS))]
    if len(heavy) == 0:
        return None
    # Preserve charge through later indexing
    heavy.set_annotation("charge", np.asarray(heavy.charge, dtype=np.int32))
    heavy.element = np.array([_element_symbol(element) for element in heavy.element])

    name_to_index = {str(name).strip(): index for index, name in enumerate(heavy.atom_name)}
    atom_ids = info.get_from_ccd("chem_comp_atom", res_name, "atom_id")
    alt_ids = info.get_from_ccd("chem_comp_atom", res_name, "alt_atom_id")
    if atom_ids is not None and alt_ids is not None:
        for atom_id, alt_id in zip(atom_ids.as_array(str), alt_ids.as_array(str), strict=True):
            atom_id = str(atom_id).strip()
            alt_id = str(alt_id).strip()
            if atom_id in name_to_index and alt_id not in {"", "?", "."}:
                name_to_index.setdefault(alt_id, name_to_index[atom_id])
    return heavy, name_to_index


def _distance_bonded(segment: struc.AtomArray) -> struc.AtomArray:
    segment = segment.copy()
    segment.bonds = struc.connect_via_distances(
        segment, inter_residue=False, default_bond_type=BondType.SINGLE
    )
    segment.set_annotation("charge", np.zeros(len(segment), dtype=np.int32))
    return segment


def _match_residue_to_ccd(segment: struc.AtomArray) -> struc.AtomArray:
    res_name = str(segment.res_name[0]).strip()
    if res_name in _SKIP_CCD:
        return _distance_bonded(segment)

    template_and_names = _ccd_template(res_name)
    if template_and_names is None:
        return _distance_bonded(segment)
    component, name_to_index = template_and_names
    pdb_names = [str(name).strip() for name in segment.atom_name]
    if any(name not in name_to_index for name in pdb_names):
        raise ValueError(f"Cannot match {res_name} atoms to a CCD template")
    atom_indices = [name_to_index[name] for name in pdb_names]
    if len(set(atom_indices)) != len(atom_indices):
        raise ValueError(f"Cannot match {res_name} atoms to a CCD template")

    matched_charges = np.asarray(component.charge)[atom_indices]
    template = component[atom_indices].copy()
    template.set_annotation("charge", matched_charges)
    template.coord = segment.coord.copy()
    template.chain_id[:] = segment.chain_id[0]
    template.res_id[:] = segment.res_id[0]
    template.ins_code[:] = segment.ins_code[0]
    template.res_name[:] = segment.res_name[0]
    return template


def _with_ccd_topology(atoms: struc.AtomArray) -> struc.AtomArray:
    starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)
    residues = [
        _match_residue_to_ccd(atoms[start:stop])
        for start, stop in zip(starts[:-1], starts[1:], strict=True)
    ]
    merged = residues[0]
    for residue in residues[1:]:
        merged += residue
    return merged


def _add_inter_residue_bonds(atoms: struc.AtomArray) -> struc.AtomArray:
    geometry = atoms.copy()
    geometry.chain_id[:] = ""
    geometry.res_id[:] = 0
    geometry.ins_code[:] = ""
    geometry.res_name[:] = "LIG"
    inferred = struc.connect_via_distances(geometry, default_bond_type=BondType.SINGLE)
    residue_index = struc.get_residue_positions(atoms, np.arange(len(atoms)))
    if atoms.bonds is None:
        atoms.bonds = struc.BondList(len(atoms))
    for atom_i, atom_j, bond_type in inferred.as_array():
        if residue_index[int(atom_i)] != residue_index[int(atom_j)]:
            atoms.bonds.add_bond(int(atom_i), int(atom_j), int(bond_type))
    return atoms


def _atom_array_to_rdkit(atoms: struc.AtomArray) -> Chem.Mol:
    mol = Chem.RWMol()
    charges = getattr(atoms, "charge", np.zeros(len(atoms), dtype=int))
    for index, element in enumerate(atoms.element):
        rd_atom = Chem.Atom(_PERIODIC_TABLE.GetAtomicNumber(_element_symbol(element)))
        rd_atom.SetFormalCharge(int(charges[index]))
        mol.AddAtom(rd_atom)

    conformer = Chem.Conformer(len(atoms))
    for index, coord in enumerate(atoms.coord):
        conformer.SetAtomPosition(index, [float(value) for value in coord])
    mol.AddConformer(conformer, assignId=True)

    if atoms.bonds is not None:
        for atom_i, atom_j, bond_type in atoms.bonds.as_array():
            mol.AddBond(int(atom_i), int(atom_j), _BOND_TO_RDKIT[BondType(int(bond_type))])
    return mol.GetMol()


def load_pdb_rdkit_mol(
    ligand_path: str | Path,
    *,
    disambiguate_duplicate_residues: bool = True,
) -> Chem.Mol:
    """Parse a PDB ligand and restore CCD bond orders and formal charges."""
    ligand_file = PDBFile.read(str(ligand_path))
    atoms: struc.AtomArray = ligand_file.get_structure(
        model=1, altloc="occupancy", include_bonds=False
    )
    elements = np.array([str(element).strip() for element in atoms.element])
    atoms = atoms[~np.isin(elements, list(_HYDROGENS))]
    if len(atoms) == 0:
        raise ValueError(f"No heavy atoms found in {ligand_path}")
    if not np.isfinite(atoms.coord).all():
        raise ValueError(f"Non-finite coordinates in {ligand_path}")
    if disambiguate_duplicate_residues:
        atoms = _disambiguate_duplicate_residue_copies(atoms)

    atoms = _with_ccd_topology(atoms)
    atoms = _add_inter_residue_bonds(atoms)
    return _atom_array_to_rdkit(atoms)
