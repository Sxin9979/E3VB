"""Explicit, label-free atom reference for inference on NAE > NAO inputs."""

from collections import Counter
import numpy as np


def build_inactive_reference(parsed, lone_pair_atoms, charge):
    """Use one electron per active orbital plus one per selected lone pair.

    Atom IDs are one-based and may be repeated for multiple active orbitals.
    RDKit checks a plausible local Lewis electron count, not active-space choice.
    """
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    nao, nae = int(parsed.nao), int(parsed.nae)
    if nae <= nao or nae > 2 * nao:
        raise ValueError('This reference requires NAO < NAE <= 2*NAO')
    selected = Counter(int(i) for i in lone_pair_atoms)
    if sum(selected.values()) != nae - nao:
        raise ValueError(f'Provide exactly {nae - nao} lone-pair atom entries (1-based)')
    atom_count = len(parsed.atom_numbers)
    if any(i < 1 or i > atom_count for i in selected):
        raise ValueError('Lone-pair atom index outside the molecule')
    owners = np.asarray(parsed.atom_from_orb)[-nao:, 2].astype(int)
    if np.any(owners < 1) or np.any(owners > atom_count):
        raise ValueError('Invalid active-orbital atom mapping')
    counts = np.bincount(owners, minlength=atom_count + 1)[1:]
    for atom, n in selected.items():
        if n > counts[atom - 1]:
            raise ValueError(f'Atom {atom} has fewer active orbitals than selected lone pairs')

    xyz = [str(atom_count), 'E3VB inference reference']
    for symbol, pos in zip(parsed.atom_symbols, parsed.atom_positions):
        xyz.append(f'{symbol} {pos[0]:.10f} {pos[1]:.10f} {pos[2]:.10f}')
    mol = Chem.MolFromXYZBlock('\n'.join(xyz))
    if mol is None:
        raise ValueError('RDKit could not read molecular coordinates')
    try:
        rdDetermineBonds.DetermineBonds(mol, charge=int(charge))
    except Exception as exc:
        raise ValueError('RDKit could not infer bonds; check coordinates and total charge') from exc
    periodic = Chem.GetPeriodicTable()
    for atom_id, n in selected.items():
        atom = mol.GetAtomWithIdx(atom_id - 1)
        if atom.GetSymbol() not in {'N', 'O', 'S', 'P', 'F'}:
            raise ValueError(f'Atom {atom_id}: unsupported lone-pair element {atom.GetSymbol()}')
        bond_sum = sum(bond.GetBondTypeAsDouble() for bond in atom.GetBonds())
        nonbonding = periodic.GetNOuterElecs(atom.GetAtomicNum()) - atom.GetFormalCharge() - bond_sum
        if nonbonding + 1e-6 < 2 * n:
            raise ValueError(f'Atom {atom_id}: RDKit Lewis structure does not support {n} lone pair(s)')
    reference = counts.astype(np.float32)
    for atom, n in selected.items():
        reference[atom - 1] += n
    if int(reference.sum()) != nae:
        raise ValueError('Reference electron count does not match NAE')
    return np.asarray(parsed.atom_numbers, dtype=np.float32) - reference, mol
