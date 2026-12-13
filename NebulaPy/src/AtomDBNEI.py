"""Line emissivities from AtomDB's non-equilibrium (NEI) line file, split by the driving ion.

AtomDB (Foster et al. 2012; https://www.atomdb.org) tabulates in its NEI line
file ``apec_nei_line.fits`` the emissivity of every line of an ion X for each
ion that drives it: inner-shell ionisation of X-1, excitation of X and
recombination of X+1.  With the ion densities of a non-equilibrium simulation
(e.g. NEMO), the emissivity of a line in a cell is

    4 pi j = n_e sum_drv n_drv eps_drv(T_e)          (erg cm^-3 s^-1),

eps_drv = Epsilon E_photon / A_el, where Epsilon (ph cm^3 s^-1) is AtomDB's
value per n_e n_H for driving-ion fraction 1, with the Anders & Grevesse (1989)
abundance A_el of the element (AtomDB's default, divided out here).  The
tables are for the low-density limit and 51 temperatures from 1e4 to 1e9 K;
temperatures are interpolated log-log, using only lines present at both
neighbouring temperatures (as pyatomdb does).

This is an independent cross-check of ``ChiantiNEI`` (CHIANTI with ChiantiPy),
with the same inputs and the same kind of output.  AtomDB also has inner-shell
ionisation (e.g. a quarter of the Fe XXV z line in the ionising plasma behind
a shock), which ChiantiPy does not.

The NEI line file (about 500 MB) is part of ``atomdb_v3.1.3_nei.tar.bz2`` from
https://hea-www.cfa.harvard.edu/AtomDB/releases/ ; set ``ATOMDB`` to the
directory that contains ``apec_nei_line.fits`` (as for pyatomdb), or pass the
file name.  pyatomdb is not needed.
"""

import os

import numpy as np
from astropy.io import fits

from NebulaPy.src.LoggingConfig import NebulaError, get_logger
from NebulaPy.src.Progress import update_progress

logger = get_logger(__name__)

HC_KEV_A = 12.398419843320026  # keV Angstrom
KEV_ERG = 1.602176634e-9
K_KEV = 8.617333262e-8  # Boltzmann constant, keV/K
PROCESSES = ("ionis", "exc", "rec")  # driving ion: X-1, X, X+1

# Anders & Grevesse (1989) abundances, log10(n_el/n_H) + 12, as in AtomDB's
# APED/misc/Abundances_v3.0.8a.fits (row AG89), which AtomDB's emissivities include.
AG89_LOG = {"H": 12.00, "He": 10.99, "Li": 1.16, "Be": 1.15, "B": 2.60, "C": 8.56, "N": 8.05, "O": 8.93,
            "F": 4.56, "Ne": 8.09, "Na": 6.33, "Mg": 7.58, "Al": 6.47, "Si": 7.55, "P": 5.45, "S": 7.21,
            "Cl": 5.50, "Ar": 6.56, "K": 5.12, "Ca": 6.36, "Sc": 3.10, "Ti": 4.99, "V": 4.00, "Cr": 5.67,
            "Mn": 5.39, "Fe": 7.67, "Co": 4.92, "Ni": 6.25, "Cu": 4.21, "Zn": 4.60}
ATOMIC_NUMBER = {el: z for z, el in enumerate(AG89_LOG, start=1)}  # H..Zn, AtomDB's elements


def nei_line_file(filename=None):
    """The AtomDB NEI line file: ``filename``, or ``$ATOMDB/apec_nei_line.fits``."""
    if filename is None:
        atomdb = os.environ.get("ATOMDB", "")
        filename = os.path.join(atomdb, "apec_nei_line.fits")
    if not os.path.isfile(filename):
        raise NebulaError(
            f"AtomDB NEI line file not found: {filename}\n"
            "Download atomdb_v3.1.3_nei.tar.bz2 from https://hea-www.cfa.harvard.edu/AtomDB/releases/, "
            "and set ATOMDB to the directory with apec_nei_line.fits.")
    return filename


def pion_ion_name(element, charge):
    """PION/NEMO name of an ion: ('Fe', 24) -> 'Fe24+', ('Fe', 0) -> 'Fe'."""
    return element if charge == 0 else f"{element}{charge}+"


class nei_lines:
    """The lines of one element in a wavelength range, from AtomDB's NEI line file.

    Attributes
    ----------
    kT : array [n_T]
        Temperatures of the tables (keV).
    wvl, charge, upper, lower : arrays [n_line]
        Wavelength (Angstrom), charge of the emitting ion (PION's numbering:
        Fe XXV has charge 24), AtomDB's upper and lower level of each line.
    eps : array [n_line, 3, n_T]
        4 pi j / (n_e n_drv) in erg cm^3 s^-1 for the driving ion of each process
        (``PROCESSES``: inner-shell ionisation of charge-1, excitation of charge,
        recombination of charge+1).  Duplicate entries of a line are summed.
    """

    def __init__(self, element, wvl_min, wvl_max, filename=None):
        if element not in ATOMIC_NUMBER:
            raise NebulaError(f"element {element} is not in AtomDB (H to Zn)")
        self.element = element
        self.Z = ATOMIC_NUMBER[element]
        self.filename = nei_line_file(filename)
        abundance = 10.0 ** (AG89_LOG[element] - 12.0)
        with fits.open(self.filename) as f:
            self.kT = np.array(f[1].data["kT"], np.float64)
            index, wvl, rows = {}, {}, []
            for it in range(len(self.kT)):
                d = f[it + 2].data
                sel = (d["Element"] == self.Z) & (d["Lambda"] >= wvl_min) & (d["Lambda"] <= wvl_max)
                d = d[sel]
                ion = np.asarray(d["Ion"], int)
                proc = np.asarray(d["Ion_drv"], int) - ion + 1  # 0 ionisation, 1 excitation, 2 recombination
                if np.any((proc < 0) | (proc > 2)):
                    raise NebulaError("AtomDB line driven by an ion other than X-1, X, X+1")
                for i, (key, p) in enumerate(zip(zip(ion, d["UpperLev"], d["LowerLev"]), proc)):
                    key = tuple(int(k) for k in key)
                    if key not in index:
                        index[key] = len(index)
                        wvl[key] = float(d["Lambda"][i])
                    rows.append((index[key], p, it, float(d["Epsilon"][i])))
        if not index:
            raise NebulaError(f"no {element} lines between {wvl_min} and {wvl_max} A in {self.filename}")
        keys = sorted(index, key=lambda k: wvl[k])
        order = np.array([index[k] for k in keys])
        eps = np.zeros((len(index), 3, len(self.kT)))
        r = np.array(rows)
        np.add.at(eps, (r[:, 0].astype(int), r[:, 1].astype(int), r[:, 2].astype(int)), r[:, 3])
        self.wvl = np.array([wvl[k] for k in keys])
        self.charge = np.array([k[0] - 1 for k in keys])
        self.upper = np.array([k[1] for k in keys])
        self.lower = np.array([k[2] for k in keys])
        e_photon = HC_KEV_A / self.wvl * KEV_ERG
        self.eps = eps[order] * (e_photon / abundance)[:, None, None]
        logger.debug(f"AtomDB NEI: {len(keys)} {element} lines between {wvl_min} and {wvl_max} A")

    def driving_ions(self):
        """PION names of the ions that drive some line, per process: {process: [names per line]}."""
        return {p: [pion_ion_name(self.element, q + dq) if 0 <= q + dq <= self.Z else None
                    for q in self.charge] for p, dq in zip(PROCESSES, (-1, 0, 1))}

    def coefficients(self, temperature):
        """4 pi j / (n_e n_drv) [line, process, cell] (erg cm^3 s^-1) at electron temperatures (K).

        Log-log interpolation between the tabulated temperatures (clipped to
        their range); zero unless the line is listed at both neighbours.
        """
        lk = np.log(self.kT)
        x = np.clip(np.log(K_KEV * np.asarray(temperature, np.float64)), lk[0], lk[-1])
        i = np.clip(np.searchsorted(lk, x) - 1, 0, len(lk) - 2)
        f = (x - lk[i]) / (lk[i + 1] - lk[i])
        lo, hi = self.eps[..., i], self.eps[..., i + 1]
        both = (lo > 0) & (hi > 0)
        out = np.zeros_like(lo)
        out[both] = np.exp(((1 - f) * np.log(np.where(both, lo, 1.0))
                            + f * np.log(np.where(both, hi, 1.0)))[both])
        return out


def nei_line_emissivity_2D(element, temperature, ne, ion_density, wvl_min, wvl_max, charge=None,
                           tmin=1.0e6, sum_lines=False, chunk=4096, filename=None, progress=True):
    """Emissivity maps of the lines of one element, split by the driving ion, from AtomDB.

    Parameters
    ----------
    element : str
        Element symbol, e.g. 'Fe'.
    temperature, ne : list of 2D arrays, one per grid level
        Electron temperature (K) and density (cm^-3).
    ion_density : dict
        Number densities (cm^-3) of the element's ions, PION names to lists of
        2D arrays per level (e.g. from ``NEMO.get_ion_number_density``).  Only
        the ions that drive a selected line are needed; others may be missing.
    wvl_min, wvl_max : float
        Wavelength range (Angstrom).
    charge : int or None
        Only lines of the ion with this charge (PION numbering, e.g. 24 for
        Fe XXV, as ChiantiNEI's 'fe_25'), or all ions of the element.
    tmin : float
        Cells with a lower electron temperature are skipped (zero emissivity).
    sum_lines : bool
        Return the sum over the lines instead of each line.
    chunk : int
        Cells per interpolation (memory: lines x 3 x chunk).
    filename : str or None
        AtomDB NEI line file (default ``$ATOMDB/apec_nei_line.fits``).

    Returns
    -------
    dict with ``wvl``, ``charge``, ``upper``, ``lower`` (the lines) and
    ``ionis``, ``exc``, ``rec``: lists, one per level, of arrays [line, rows,
    cols] (or [rows, cols] with ``sum_lines``) in erg cm^-3 s^-1, the parts
    driven by inner-shell ionisation, excitation and recombination.  The
    emissivity of a line is their sum; ``exc`` and ``rec`` compare with
    ChiantiNEI's (which has no inner-shell ionisation).
    """
    lines = nei_lines(element, wvl_min, wvl_max, filename)
    keep = np.ones(len(lines.wvl), bool) if charge is None else lines.charge == charge
    if not keep.any():
        raise NebulaError(f"no lines of {pion_ion_name(element, charge)} between {wvl_min} and {wvl_max} A")
    drivers = lines.driving_ions()
    needed = {}
    for p in PROCESSES:
        for k in np.flatnonzero(keep):
            name = drivers[p][k]
            if name is not None and lines.eps[k, PROCESSES.index(p)].any():
                needed.setdefault(name, []).append((k, p))
    missing = sorted(set(needed) - set(ion_density))
    if missing:
        raise NebulaError(f"ion densities needed for the AtomDB lines: {', '.join(missing)}")
    sel = np.flatnonzero(keep)
    out = {"wvl": lines.wvl[sel], "charge": lines.charge[sel], "upper": lines.upper[sel],
           "lower": lines.lower[sel], "ionis": [], "exc": [], "rec": []}
    # driving-ion density per (line, process): index into the list of needed ions (-1: none)
    names = sorted(needed)
    drv = np.full((len(sel), 3), -1)
    for n, name in enumerate(names):
        for k, p in needed[name]:
            drv[np.searchsorted(sel, k), PROCESSES.index(p)] = n
    for level in range(len(temperature)):
        shape = np.shape(temperature[level])
        te = np.ravel(temperature[level]).astype(np.float64)
        ne_l = np.ravel(ne[level]).astype(np.float64)
        dens = np.array([np.ravel(ion_density[name][level]).astype(np.float64) for name in names] +
                        [np.zeros(te.size)])  # last row: no driving ion
        cells = np.flatnonzero(te >= tmin)
        em = np.zeros((3, te.size)) if sum_lines else np.zeros((3, len(sel), te.size))
        for start in range(0, len(cells), chunk):
            idx = cells[start:start + chunk]
            coef = lines.coefficients(te[idx])[sel]  # [line, process, cell]
            nd = dens[drv][..., idx]  # [line, process, cell]
            j = coef * nd * ne_l[idx]
            if sum_lines:
                em[:, idx] = j.sum(axis=0)
            else:
                em[..., idx] = np.moveaxis(j, 1, 0)
            if progress:
                update_progress(key=f"atomdb nei {element} level {level}",
                                description=f"AtomDB NEI: {element} lines at grid-level {level}",
                                completed=min(start + chunk, len(cells)), total=len(cells), unit="cells")
        for p, name in enumerate(PROCESSES):
            out[name].append(em[p].reshape(shape if sum_lines else (len(sel),) + shape))
    return out
