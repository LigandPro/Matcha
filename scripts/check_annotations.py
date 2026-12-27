#!/usr/bin/env python3
"""Flag annotation problems in the entries named by data/pdbbind_test.txt and
data/posebusters_v2.txt, and regenerate data/annotation_flags.csv.

Three checks, all read from the current mmCIF of each entry:

  undeclared_substitution   _struct_ref_seq_dif carries a residue-for-residue
                            difference from the sequence-database reference that
                            _entity.pdbx_mutation does not declare.
  pocket_undeclared         that residue has a heavy atom within 5 A of a heavy
                            atom of the scored ligand.
  unrecorded_covalent       the scored ligand has a carbon at covalent bond
                            distance from a protein nucleophile and the entry has
                            no _struct_conn covale or disulf row for that pair.
  obsolete                  the PDB has withdrawn the entry.

Usage:  python3 check_annotations.py [--data-dir data] [--out data/annotation_flags.csv]

Needs gemmi (pip install gemmi). Files come from the wwPDB archive, so no
account or API key is required. Entry files are cached in a scratch directory.
"""
import argparse, csv, gzip, io, os, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

import gemmi

WWPDB = "https://files.wwpdb.org/pub/pdb/data/structures/divided/mmCIF/{mid}/{low}.cif.gz"
OBSOLETE_CIF = "https://files.wwpdb.org/pub/pdb/data/structures/obsolete/mmCIF/{mid}/{low}.cif.gz"
OBSOLETE_DAT = "https://files.wwpdb.org/pub/pdb/data/status/obsolete.dat"

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}
NUCLEOPHILES = {
    ("CYS", "SG"), ("SER", "OG"), ("THR", "OG1"), ("TYR", "OH"), ("LYS", "NZ"),
    ("HIS", "NE2"), ("HIS", "ND1"), ("ASP", "OD1"), ("ASP", "OD2"),
    ("GLU", "OE1"), ("GLU", "OE2"), ("MET", "SD"),
}
# components that are not the scored ligand
NOT_LIGAND = {
    "HOH", "DOD", "GOL", "EDO", "SO4", "PO4", "ACT", "DMS", "MES", "TRS", "PEG",
    "MPD", "BME", "IMD", "CIT", "EPE", "FMT", "ACY", "PGE", "1PE", "P6G", "SCN",
    "AZI", "NO3", "UNX", "DTT", "CAC", "TAR", "MLI", "NH4", "IPA", "TLA", "MRD",
    "BU3", "NHE", "SIN", "OXL", "FLC", "BCT",
    "NAG", "NDG", "FUC", "FUL", "BMA", "MAN", "GAL", "GLA", "BGC", "GLC", "XYS",
    "SIA", "NGA", "A2G", "RAM",
    "HEM", "HEC", "PLP", "RET", "FAD", "FMN", "SF4", "FES", "LLP", "COA", "TPP",
    "HEA", "SAM", "SAH", "NAP", "NAD", "NDP", "ATP", "ADP", "GDP", "GTP", "AMP",
    "ANP",
}
MUT_TOKEN = re.compile(r)\b([A-Z])(\d+)([A-Z])\b")
BOND_MAX = {"S": 2.05, "O": 1.70, "N": 1.75}   # ligand carbon to that element
BOND_MIN = 1.40                                # below this is modelling overlap


def fetch(entry, cache):
    path = os.path.join(cache, entry + ".cif.gz")
    if os.path.exists(path) and os.path.getsize(path) > 500:
        return path
    mid, low = entry[1:3].lower(), entry.lower()
    for url in (WWPDB, OBSOLETE_CIF):
        try:
            with urllib.request.urlopen(url.format(mid=mid, low=low), timeout=120) as r:
                data = r.read()
            if data[:2] == b"\x1f\x8b":
                with open(path, "wb") as fh:
                    fh.write(data)
                return path
        except Exception:
            continue
    return None


def read_lists(data_dir):
    pdbbind, posebusters = [], {}
    with open(os.path.join(data_dir, "pdbbind_test.txt")) as fh:
        pdbbind = [l.strip().upper() for l in fh if l.strip()]
    with open(os.path.join(data_dir, "posebusters_v2.txt")) as fh:
        for l in fh:
            l = l.strip()
            if not l:
                continue
            parts = l.split("_")
            posebusters[parts[0].upper()] = parts[1] if len(parts) > 1 else None
    return pdbbind, posebusters


def obsolete_index():
    out = {}
    try:
        with urllib.request.urlopen(OBSOLETE_DAT, timeout=120) as r:
            text = r.read().decode("utf-8", "replace")
    except Exception:
        return out
    for line in text.splitlines():
        if not line.startswith("OBSLTE"):
            continue
        parts = line.split()
        if len(parts) >= 3:
            out[parts[2].upper()] = (parts[1], [p.upper() for p in parts[3:]])
    return out


def declared(field, pos, db_res, model_res):
    """True when the mutation field accounts for this change."""
    if not field:
        return False
    if pos and pos in field.upper():
        return True
    a, b = THREE_TO_ONE.get(db_res), THREE_TO_ONE.get(model_res)
    if a and b:
        for m in MUT_TOKEN.findall(field.upper()):
            if m[0] == a and m[2] == b:
                return True       # same substitution, numbered differently
    return False


def scored_ligand(entry, st, posebusters):
    named = posebusters.get(entry)
    if named:
        return named
    heavy = {}
    for chain in st[0]:
        for res in chain:
            if res.het_flag != "H" or res.name in ("HOH", "DOD"):
                continue
            n = len([a for a in res if a.element.name != "H"])
            heavy[res.name] = max(heavy.get(res.name, 0), n)
    candidates = [n for n, h in heavy.items() if h >= 10 and n not in NOT_LIGAND]
    return candidates[0] if len(candidates) == 1 else None


def audit(entry, cache, posebusters, obsolete):
    path = fetch(entry, cache)
    if path is None:
        return {"entry": entry, "error": "file not retrieved"}
    block = gemmi.cif.read(path).sole_block()
    st = gemmi.make_structure_from_block(block)
    st.setup_entities()
    st.remove_hydrogens()

    field = " ; ".join(sorted({
        r.str(1).strip() for r in block.find("_entity.", ["id", "?pdbx_mutation"])
        if r.has(1) and r.str(1).strip() not in ("", "?", ".")
    }))

    modified = set()
    for r in block.find("_pdbx_struct_mod_residue.",
                        ["label_comp_id", "?auth_asym_id", "?auth_seq_id"]):
        modified.add(((r.str(1) if r.has(1) else ""), (r.str(2) if r.has(2) else "")))

    undeclared = []
    for r in block.find("_struct_ref_seq_dif.",
                        ["mon_id", "?db_mon_id", "?details",
                         "?pdbx_auth_seq_num", "?pdbx_pdb_strand_id"]):
        mon = r.str(0)
        db = r.str(1) if r.has(1) else ""
        det = ((r.str(2) if r.has(2) else "") or "").strip().lower()
        pos = r.str(3) if r.has(3) else ""
        ch = r.str(4) if r.has(4) else ""
        if not mon or not db or mon in ("?", ".") or db in ("?", "."):
            continue
        if mon == db or "UNK" in (mon, db):
            continue
        if {mon, db} & {"MSE", "MET"} or (ch, pos) in modified:
            continue
        if "modified residue" in det or "microheterogeneity" in det:
            continue
        if declared(field, pos, db, mon):
            continue
        undeclared.append({"chain": ch, "pos": pos, "db": db, "mon": mon, "details": det})

    ligand = scored_ligand(entry, st, posebusters)
    lig_atoms = []
    if ligand:
        for chain in st[0]:
            for res in chain:
                if res.name == ligand and res.het_flag == "H":
                    lig_atoms += [(a.pos, a.element.name) for a in res]

    pocket = []
    if lig_atoms and undeclared:
        for chain in st[0]:
            for res in chain:
                for u in undeclared:
                    if u["chain"] and chain.name != u["chain"]:
                        continue
                    if str(res.seqid.num) != str(u["pos"]):
                        continue
                    d = min((a.pos.dist(p) for a in res for p, _ in lig_atoms), default=1e9)
                    if d <= 5.0:
                        pocket.append(dict(u, dist=round(d, 2)))

    recorded = set()
    for r in block.find("_struct_conn.",
                        ["conn_type_id",
                         "?ptnr1_auth_asym_id", "?ptnr1_auth_comp_id", "?ptnr1_auth_seq_id",
                         "?ptnr2_auth_asym_id", "?ptnr2_auth_comp_id", "?ptnr2_auth_seq_id"]):
        if r.str(0) not in ("covale", "disulf"):
            continue
        a = tuple(r.str(i) if r.has(i) else "" for i in (1, 2, 3))
        b = tuple(r.str(i) if r.has(i) else "" for i in (4, 5, 6))
        recorded.add((a, b))
        recorded.add((b, a))

    covalent = []
    if lig_atoms:
        ns = gemmi.NeighborSearch(st, 5.0).populate()
        for chain in st[0]:
            for res in chain:
                if res.name != ligand or res.het_flag != "H":
                    continue
                for atom in res:
                    if atom.element.name != "C" or atom.occ == 0:
                        continue
                    for mark in ns.find_atoms(atom.pos, "\0", radius=2.1):
                        cra = mark.to_cra(st[0])
                        if cra.residue.het_flag == "H":
                            continue
                        key = (cra.residue.name, cra.atom.name)
                        if key not in NUCLEOPHILES or cra.atom.occ == 0:
                            continue
                        d = atom.pos.dist(cra.atom.pos)
                        if not BOND_MIN <= d <= BOND_MAX.get(cra.atom.element.name, 0):
                            continue
                        pair = ((cra.chain.name, cra.residue.name, str(cra.residue.seqid.num)),
                                (chain.name, res.name, str(res.seqid.num)))
                        if pair in recorded:
                            continue
                        covalent.append({
                            "protein": f"{cra.chain.name}/{cra.residue.name}{cra.residue.seqid.num} {cra.atom.name}",
                            "ligand": f"{ligand} {atom.name}", "dist": round(d, 3)})

    obs = obsolete.get(entry)
    return {
        "entry": entry,
        "scored_ligand": ligand or "",
        "undeclared": undeclared,
        "pocket": pocket,
        "covalent": covalent,
        "obsolete": obs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default=os.path.join("data", "annotation_flags.csv"))
    ap.add_argument("--cache", default=".mmcif_cache")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--all", action="store_true",
                    help="write a row for every entry, not only the flagged ones")
    args = ap.parse_args()

    os.makedirs(args.cache, exist_ok=True)
    pdbbind, posebusters = read_lists(args.data_dir)
    entries = sorted(set(pdbbind) | set(posebusters))
    print(f"{len(entries)} unique entries "
          f"({len(pdbbind)} pdbbind_test, {len(posebusters)} posebusters_v2)", file=sys.stderr)

    obsolete = obsolete_index()
    results, failed = [], []
    with ThreadPoolExecutor(args.threads) as pool:
        for res in pool.map(lambda e: audit(e, args.cache, posebusters, obsolete), entries):
            if res.get("error"):
                failed.append(res)
            else:
                results.append(res)

    rows = []
    for r in sorted(results, key=lambda x: x["entry"]):
        flagged = bool(r["pocket"] or r["covalent"] or r["obsolete"])
        if not flagged and not args.all:
            continue
        note = []
        for p in r["pocket"]:
            note.append(f"{p['chain']}{p['pos']} {p['db']}->{p['mon']} ({p['details']}) "
                        f"{p['dist']} A from {r['scored_ligand']}")
        for c in r["covalent"]:
            note.append(f"{c['protein']} to {c['ligand']} {c['dist']} A, no bond record")
        if r["obsolete"]:
            date, new = r["obsolete"]
            note.append(f"withdrawn {date}" + (f", see {','.join(new)}" if new else ", no replacement"))
        rows.append({
            "entry": r["entry"],
            "list": "posebusters_v2" if r["entry"] in posebusters else "pdbbind_test",
            "scored_ligand": r["scored_ligand"],
            "undeclared_substitution": "yes" if r["undeclared"] else "no",
            "pocket_undeclared": "yes" if r["pocket"] else "no",
            "unrecorded_covalent": "yes" if r["covalent"] else "no",
            "obsolete": "yes" if r["obsolete"] else "no",
            "note": "; ".join(note),
        })

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, lineterminator="\n", fieldnames=["entry", "list", "scored_ligand",
                                           "undeclared_substitution", "pocket_undeclared",
                                           "unrecorded_covalent", "obsolete", "note"])
        w.writeheader()
        w.writerows(rows)

    print(f"{len(results)} read, {len(failed)} failed, {len(rows)} rows written to {args.out}",
          file=sys.stderr)
    for f in failed:
        print(f"  not retrieved: {f['entry']}", file=sys.stderr)


if __name__ == "__main__":
    main()
