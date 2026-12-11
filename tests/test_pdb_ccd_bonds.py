"""CCD bond-order restoration for PDB ligands."""

from pathlib import Path

from rdkit import Chem

from matcha.utils.pdb_ligand import load_pdb_rdkit_mol
from matcha.utils.preprocessing import read_molecule


def _pdb_atom(
    serial: int,
    atom_name: str,
    residue_name: str,
    residue_id: int,
    x: float,
    *,
    y: float = 0.0,
    element: str | None = None,
) -> str:
    element = element or atom_name[0]
    return (
        f"HETATM{serial:5d} {atom_name:^4s} {residue_name:>3s} L{residue_id:4d}    "
        f"{x:8.3f}{y:8.3f}{0:8.3f}{1:6.2f}{20:6.2f}          {element:>2s}"
    )


def test_read_molecule_pdb_restores_ccd_bond_orders(tmp_path: Path) -> None:
    ligand_path = tmp_path / "act.pdb"
    ligand_path.write_text(
        "\n".join(
            [
                _pdb_atom(1, "C", "ACT", 1, 10.0),
                _pdb_atom(2, "O", "ACT", 1, 11.25),
                _pdb_atom(3, "OXT", "ACT", 1, 9.35, y=1.126, element="O"),
                _pdb_atom(4, "CH3", "ACT", 1, 9.25, y=-1.299, element="C"),
                "END",
            ]
        )
        + "\n"
    )

    mol = read_molecule(str(ligand_path), sanitize=True, remove_hs=False)

    assert mol is not None
    assert sorted(str(bond.GetBondType()) for bond in mol.GetBonds()) == [
        "DOUBLE",
        "SINGLE",
        "SINGLE",
    ]


def test_fum_alt_atom_names_restore_ccd_bond(tmp_path: Path) -> None:
    ligand_path = tmp_path / "fum.pdb"
    ligand_path.write_text(
        "\n".join(
            [
                _pdb_atom(1, "C2", "FUM", 1, 1.0, element="C"),
                _pdb_atom(2, "O3", "FUM", 1, 2.0, element="O"),
                "END",
            ]
        )
        + "\n"
    )

    mol = load_pdb_rdkit_mol(ligand_path)

    assert mol.GetNumAtoms() == 2
    assert mol.GetBondWithIdx(0).GetBondType() == Chem.BondType.DOUBLE


def test_quaternary_nitrogen_keeps_ccd_charge(tmp_path: Path) -> None:
    ligand_path = tmp_path / "cht.pdb"
    ligand_path.write_text(
        "\n".join(
            [
                _pdb_atom(1, "N1", "CHT", 1, 0.0, element="N"),
                _pdb_atom(2, "C5", "CHT", 1, 1.5, element="C"),
                _pdb_atom(3, "C6", "CHT", 1, -0.5, y=1.4, element="C"),
                _pdb_atom(4, "C7", "CHT", 1, -0.5, y=-1.4, element="C"),
                _pdb_atom(5, "C8", "CHT", 1, 0.5, element="C"),
                "END",
            ]
        )
        + "\n"
    )

    mol = load_pdb_rdkit_mol(ligand_path)

    nitrogen = next(atom for atom in mol.GetAtoms() if atom.GetSymbol() == "N")
    assert nitrogen.GetFormalCharge() == 1
    assert nitrogen.GetDegree() == 4


def test_duplicate_ccd_copies_are_split(tmp_path: Path) -> None:
    ligand_path = tmp_path / "superlig.pdb"
    ligand_path.write_text(
        "\n".join(
            [
                _pdb_atom(1, "C", "ACT", 1, 0.0),
                _pdb_atom(2, "O", "ACT", 1, 1.25),
                _pdb_atom(3, "OXT", "ACT", 1, -0.65, y=1.126, element="O"),
                _pdb_atom(4, "CH3", "ACT", 1, -0.75, y=-1.299, element="C"),
                _pdb_atom(5, "C", "ACT", 1, 10.0),
                _pdb_atom(6, "O", "ACT", 1, 11.25),
                _pdb_atom(7, "OXT", "ACT", 1, 9.35, y=1.126, element="O"),
                _pdb_atom(8, "CH3", "ACT", 1, 9.25, y=-1.299, element="C"),
                "END",
            ]
        )
        + "\n"
    )

    mol = load_pdb_rdkit_mol(ligand_path)
    fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    assert len(fragments) == 2
