"""Line emissivities split by the ion that drives them (non-equilibrium ionisation).

ChiantiPy's ``ion.populate()`` includes recombination from the next ion up
(level-resolved radiative recombination from ``.rrlvl`` files, dielectronic
capture into the autoionising levels of ``.auto`` files), but it takes the
population of that parent ion from the balance of the two ions alone, which
is in effect collisional ionisation equilibrium.  In a non-equilibrium plasma
(e.g. NEMO) the parent population is known and differs from that.

Here the excited levels of an ion X are in steady state for given populations
of X and of its parent X+1.  The level populations are linear in the parent
population, so

    p = p_exc + (n_parent / n_X) p_rec,

with p_exc the populations without recombination (collisional and radiative
processes within X, ionisation and autoionisation as losses) and p_rec the
change per unit n_parent / n_X (normalised so that it adds no population to
X).  The emissivity of a line is then

    4 pi j = 4 pi [n_X e_exc + n_parent e_rec]   (erg cm^-3 s^-1),

with e_exc and e_rec in erg s^-1 sr^-1 per ion, as ChiantiPy's ``emiss``.

Differences from ChiantiPy 0.15/0.16 ``populate``:

- Autoionisation of a level of X goes to the parent ion.  ChiantiPy adds it to
  row ``l1 + ci + rec`` of its matrix, which is level 2 of X (e.g. the upper
  level of the z line of He-like ions), not the parent.  ``chianti_auto_bug``
  reproduces ChiantiPy's matrix, for tests.
- Ions without an ``.rrlvl`` file use their ``.reclvl`` file (level-resolved
  recombination rates in an older format, e.g. ``fe_26``, H-like Fe), which
  ChiantiPy ignores, so it has no recombination into H-like Fe at all.  For
  ``fe_26`` these are Mewe et al. (1982) rates: compared with AtomDB 3.1.3 the
  recombination part of Lyman alpha is within 30% at 2-5e7 K but 2-5 times
  too large at 1-4e8 K, and the file gives 2p 1/2 and 2p 3/2 the same rate
  (not 1:2 as their statistical weights), so recombination makes Lyman
  alpha 2 as strong as alpha 1 (AtomDB: half as strong).
- The parent population is an input, not the two-ion balance.

As in ChiantiPy: ionisation into excited levels (inner-shell ionisation of the
ion below) is not included, which in an ionising plasma misses much of the
z line of He-like ions (1s2s 3S1 from K-shell ionisation of the Li-like
ion: per Fe XXIV ion 4 times the excitation of z per Fe XXV ion at 1e8 K,
AtomDB 3.1.3); recombination not resolved by level goes to the
ground level (the total rate of the parent minus the level-resolved
radiative rates); proton collisions use ChiantiPy's proton density.
"""

import os

import numpy as np

from NebulaPy.src import Constants as const_nebula
from NebulaPy.src.Chianti import ch, chianti_util, io  # sets up ChiantiPy quietly
from ChiantiPy.tools import constants as const
from NebulaPy.src.LoggingConfig import NebulaError, get_logger
from NebulaPy.src.Progress import update_progress
from NebulaPy.src.Utils import get_element_symbol

logger = get_logger(__name__)


def _recombination_levels(ion):
    """Level-resolved recombination data of ``ion`` from the parent's ground.

    Returns the ``.rrlvl`` data read by ChiantiPy, or else the ``.reclvl``
    file's, or None.
    """
    if getattr(ion, "Nrrlvl", 0):
        lvl = ion.Rrlvl
    else:
        reclvl = chianti_util.ion2filename(ion.IonStr) + ".reclvl"
        if not os.path.isfile(reclvl):
            return None
        lvl = io.cireclvlRead("", filename=reclvl[:-len(".reclvl")], filetype="reclvl")
    ground = [i for i, l1 in enumerate(lvl["lvl1"]) if l1 == 1]
    if not ground:
        return None
    return {key: np.asarray(lvl[key])[ground] for key in ("lvl2", "ntemp", "temperature", "rate")}


def _interpolate_rates(lvl, temperature):
    """Rates of level-resolved data at ``temperature`` (log-log spline, as ChiantiPy)."""
    from scipy.interpolate import splev, splrep

    rates = []
    for i in range(len(lvl["lvl2"])):
        n = int(lvl["ntemp"][i])
        spline = splrep(np.log(lvl["temperature"][i, :n - 1]), np.log(lvl["rate"][i, :n - 1]))
        rates.append(np.exp(splev(np.log(temperature), spline)))
    return np.asarray(rates, np.float64)


class level_populations:
    """Level populations of one CHIANTI ion, split into excitation and recombination.

    Parameters
    ----------
    ion_name : str
        CHIANTI ion name, e.g. ``'fe_25'`` (Fe XXV, PION's Fe24+).
    temperature, ne : array_like
        Electron temperature (K) and density (cm^-3), same length.
    chianti_auto_bug : bool
        Build the matrix as ChiantiPy does (autoionisation into level 2), for
        comparison with ``ion.populate``.
    """

    def __init__(self, ion_name, temperature, ne, chianti_auto_bug=False):
        temperature = np.atleast_1d(np.asarray(temperature, np.float64))
        ne = np.atleast_1d(np.asarray(ne, np.float64))
        if temperature.shape != ne.shape:
            raise NebulaError("temperature and ne must have the same shape")
        self.ion_name = ion_name
        self.ntemp = temperature.size
        if self.ntemp == 1:  # ChiantiPy's upsilonDescale fails for one temperature in an array
            temperature, ne = np.repeat(temperature, 2), np.repeat(ne, 2)
        self.ion = ch.ion(ion_name, temperature=temperature, eDensity=ne,
                          pDensity="default", setup=True, verbose=False)
        self.temperature = temperature
        self.ne = ne
        self.chianti_auto_bug = chianti_auto_bug
        self._solve()
        self.pop_exc, self.pop_rec = self.pop_exc[:self.ntemp], self.pop_rec[:self.ntemp]

    def _solve(self):
        ion = self.ion
        nlvls = ion.Nlvls
        ntemp = len(self.temperature)
        ne = self.ne
        npr = np.atleast_1d(ion.PDensity) * np.ones(ntemp)

        # radiative decays; autoionisation is a loss to the parent ion
        rad = np.zeros((nlvls, nlvls), np.float64)
        for l1, l2, a in zip(ion.Wgfa["lvl1"], ion.Wgfa["lvl2"], ion.Wgfa["avalue"]):
            rad[l1 - 1, l2 - 1] += a
            rad[l2 - 1, l2 - 1] -= a
        if ion.Nauto:
            for l1, l2, a in zip(ion.Auto["lvl1"], ion.Auto["lvl2"], ion.Auto["avalue"]):
                rad[l2 - 1, l2 - 1] -= a
                if self.chianti_auto_bug:
                    rad[l1, l2 - 1] += a

        if ion.Nscups:
            ion.upsilonDescale()
            ex, dex = ion.Upsilon["exRate"], ion.Upsilon["dexRate"]
            sl1 = np.asarray(ion.Scups["lvl1"]) - 1
            sl2 = np.asarray(ion.Scups["lvl2"]) - 1
        if ion.Npsplups:
            ion.upsilonDescale(prot=1)
            pex, pdex = ion.PUpsilon["exRate"], ion.PUpsilon["dexRate"]
            pl1 = np.asarray(ion.Psplups["lvl1"]) - 1
            pl2 = np.asarray(ion.Psplups["lvl2"]) - 1

        # ionisation of the ground levels (loss)
        ion.ionizRate()
        ioniz = ion.IonizRate["rate"]
        ngrnd = ion.GrndLevels

        # recombination from the parent's ground level, per unit n_parent
        rec_lvl = _recombination_levels(ion)
        self.recombination_source = "rrlvl" if getattr(ion, "Nrrlvl", 0) else (
            "reclvl" if rec_lvl is not None else "none")
        if rec_lvl is not None:
            rr_rate = _interpolate_rates(rec_lvl, self.temperature)
            rr_l2 = np.asarray(rec_lvl["lvl2"], int) - 1
            keep = rr_l2 < nlvls
            rr_rate, rr_l2 = rr_rate[keep], rr_l2[keep]
        parent = ch.ion(chianti_util.zion2name(ion.Z, ion.Ion + 1), self.temperature, setup=False)
        parent.setupIonrec()
        parent.recombRate()
        alpha_total = parent.RecombRate["rate"]
        coef2 = const.planck ** 3 / (2.0 * const.pi * const.emass * const.boltzmann
                                    * self.temperature) ** 1.5

        # recombination source per unit n_parent/n_X, [level, temperature]:
        # level-resolved radiative recombination, dielectronic capture into
        # autoionising levels, the rest of the parent's total rate to the ground
        src = np.zeros((nlvls, ntemp))
        rr_total = np.zeros(ntemp)
        if rec_lvl is not None:
            np.add.at(src, rr_l2, ne * rr_rate)
            rr_total = rr_rate.sum(axis=0)
        if ion.Nauto:
            kT = const.boltzmann * self.temperature
            for l1, l2, a in zip(ion.Auto["lvl1"], ion.Auto["lvl2"], ion.Auto["avalue"]):
                if l1 != 1:
                    continue
                g_upper = float(parent.Elvlc["mult"][l1 - 1])
                g_lower = float(ion.Elvlc["mult"][l2 - 1])
                ecm = ion.Elvlc["ecm"][l2 - 1]
                if ecm < 0.0:
                    ecm = ion.Elvlc["ecmth"][l2 - 1]
                de = ecm * const.invCm2Erg - ion.Ip * const.ev2Erg
                src[l2 - 1] += ne * coef2 * g_lower * np.exp(-de / kT) * a / (2.0 * g_upper)
        src[0] += ne * np.maximum(alpha_total - rr_total, 0.0)

        self.pop_exc = np.zeros((ntemp, nlvls))
        self.pop_rec = np.zeros((ntemp, nlvls))
        for it in range(ntemp):
            mat = rad.copy()
            if ion.Nscups:
                np.add.at(mat, (sl1, sl2), ne[it] * dex[:, it])
                np.add.at(mat, (sl2, sl1), ne[it] * ex[:, it])
                np.add.at(mat, (sl1, sl1), -ne[it] * ex[:, it])
                np.add.at(mat, (sl2, sl2), -ne[it] * dex[:, it])
            if ion.Npsplups:
                np.add.at(mat, (pl1, pl2), npr[it] * pdex[:, it])
                np.add.at(mat, (pl2, pl1), npr[it] * pex[:, it])
                np.add.at(mat, (pl1, pl1), -npr[it] * pex[:, it])
                np.add.at(mat, (pl2, pl2), -npr[it] * pdex[:, it])
            for g in range(ngrnd):
                mat[g, g] -= ne[it] * ioniz[it]

            # steady state of the excited levels, total population of X = 1
            norm = mat.copy()
            norm[0, :] = 1.0
            rhs = np.zeros((nlvls, 2))
            rhs[0, 0] = 1.0
            rhs[1:, 1] = -src[1:, it]
            sol = np.linalg.solve(norm, rhs)
            self.pop_exc[it] = sol[:, 0]
            self.pop_rec[it] = sol[:, 1]


    def populations(self, parent_ratio):
        """Level populations of X for n_parent/n_X = ``parent_ratio`` (scalar or per temperature)."""
        r = np.asarray(parent_ratio, np.float64)
        if r.ndim:
            r = r[:, None]
        return self.pop_exc + r * self.pop_rec

    def _emiss(self, pop, allLines):
        ion = self.ion
        if len(pop) < len(self.temperature):  # padded single temperature
            pop = np.repeat(pop, len(self.temperature), axis=0)
        # the recombination part is negative only in the ground level (no lines)
        ion.Population = {"population": np.where(pop > 0.0, pop, 0.0),
                          "temperature": self.temperature, "eDensity": self.ne}
        ion.emiss(allLines=allLines)
        return ion.Emiss

    def emissivities(self, wvl_min=None, wvl_max=None, allLines=False):
        """Lines between ``wvl_min`` and ``wvl_max`` (Angstrom).

        Returns a dict: ``wvl``, ``pretty1``, ``pretty2``, ``lvl1``, ``lvl2``
        (lower and upper level, CHIANTI's numbers), ``exc`` and ``rec``
        (arrays [line, temperature], erg s^-1 sr^-1 per ion of X and per ion of
        the parent).
        """
        out = {}
        for key, pop in (("exc", self.pop_exc), ("rec", self.pop_rec)):
            em = self._emiss(pop, allLines)
            wvl = np.asarray(em["wvl"], np.float64)
            sel = np.ones(len(wvl), bool)
            if wvl_min is not None:
                sel &= wvl >= wvl_min
            if wvl_max is not None:
                sel &= wvl <= wvl_max
            out[key] = np.atleast_2d(np.asarray(em["emiss"], np.float64)[sel])
            if key == "exc":
                out["wvl"] = wvl[sel]
                out["pretty1"] = np.asarray(em["pretty1"])[sel]
                out["pretty2"] = np.asarray(em["pretty2"])[sel]
                out["lvl1"] = np.asarray(em["lvl1"])[sel]
                out["lvl2"] = np.asarray(em["lvl2"])[sel]
        for key in ("exc", "rec"):
            out[key] = out[key].reshape(len(out["wvl"]), len(self.temperature))[:, :self.ntemp]
        return out


def pion_to_chianti(ion):
    """PION ion name to CHIANTI name and the PION name of its parent: 'Fe24+' -> ('fe_25', 'Fe25+')."""
    element = get_element_symbol(ion)
    digits = "".join(filter(str.isdigit, ion))
    charge = int(digits) if digits else ion.count("+")
    return f"{element.lower()}_{charge + 1}", f"{element}{charge + 1}+"


def nei_line_emissivity_2D(chianti_ion, temperature, ne, n_ion, n_parent, wvl_min, wvl_max,
                           tmin=1.0e6, chunk=128, sum_lines=False, all_lines=True, progress=True):
    """Emissivity maps of the lines of one ion, split by the driving ion.

    Parameters
    ----------
    chianti_ion : str
        CHIANTI ion, e.g. 'fe_25' (PION's Fe24+, see ``pion_to_chianti``).
    temperature, ne, n_ion, n_parent : list of 2D arrays, one per grid level
        Electron temperature (K), electron density, number densities of the ion
        and of its parent (cm^-3).
    wvl_min, wvl_max : float
        Wavelength range (Angstrom) of the lines.
    tmin : float
        Cells with a lower electron temperature are skipped (zero emissivity).
    chunk : int
        Cells per CHIANTI calculation (memory: lines of the ion x chunk).
    sum_lines : bool
        Return the sum over the lines instead of each line.
    all_lines : bool
        Include lines with theoretical wavelengths only (ChiantiPy's
        ``allLines``).  Most dielectronic satellites (e.g. Fe XXIV near Fe XXV
        w-z, Fe XXV near Fe XXVI Lyman alpha) are such lines: without them the
        recombination-driven emission of a band is 30-50% too low.  Per-line
        output then has thousands of lines (memory: lines x cells).

    Returns
    -------
    dict with ``wvl``, ``pretty1``, ``pretty2`` (the lines) and ``exc``,
    ``rec``: lists, one per level, of arrays [line, rows, cols] (or [rows, cols]
    with ``sum_lines``) in erg cm^-3 s^-1: 4 pi n_ion e_exc and
    4 pi n_parent e_rec.  The emissivity of a line is exc + rec.
    """
    out = {"exc": [], "rec": []}
    nlevels = len(temperature)
    for level in range(nlevels):
        shape = np.shape(temperature[level])
        te = np.ravel(temperature[level]).astype(np.float64)
        ne_l = np.maximum(np.ravel(ne[level]).astype(np.float64), const_nebula.ELECTRON_DENSITY_FLOOR)
        ni = np.ravel(n_ion[level]).astype(np.float64)
        npar = np.ravel(n_parent[level]).astype(np.float64)
        cells = np.flatnonzero((te >= tmin) & ((ni > 0.0) | (npar > 0.0)))
        exc = rec = None
        for start in range(0, len(cells), chunk):
            idx = cells[start:start + chunk]
            em = level_populations(chianti_ion, te[idx], ne_l[idx]).emissivities(wvl_min, wvl_max, all_lines)
            if exc is None:
                nline = len(em["wvl"])
                exc = np.zeros((nline, te.size))
                rec = np.zeros((nline, te.size))
                for key in ("wvl", "pretty1", "pretty2"):
                    out.setdefault(key, em[key])
            exc[:, idx] = 4.0 * np.pi * em["exc"] * ni[idx]
            rec[:, idx] = 4.0 * np.pi * em["rec"] * npar[idx]
            if progress:
                update_progress(key=f"nei {chianti_ion} level {level}",
                                description=f"chianti NEI: {chianti_ion} lines at grid-level {level}",
                                completed=min(start + chunk, len(cells)), total=len(cells), unit="cells")
        if exc is None:  # no cell above tmin on this level
            exc = rec = np.zeros((0, te.size))
        if sum_lines:
            exc, rec = exc.sum(axis=0), rec.sum(axis=0)
            out["exc"].append(exc.reshape(shape))
            out["rec"].append(rec.reshape(shape))
        else:
            out["exc"].append(exc.reshape((-1,) + shape))
            out["rec"].append(rec.reshape((-1,) + shape))
    if "wvl" not in out:
        raise NebulaError(f"no cell with T_e >= {tmin:g} K: no lines of {chianti_ion} computed")
    if not sum_lines:  # levels without cells above tmin get zero arrays with all lines
        nline = len(out["wvl"])
        for key in ("exc", "rec"):
            out[key] = [a if a.shape[0] == nline else np.zeros((nline,) + a.shape[1:]) for a in out[key]]
    return out


def cell_luminosity(emissivity, cell_volume, grid_mask=None):
    """Luminosity per cell (erg s^-1): emissivity maps (erg cm^-3 s^-1) times cell volumes.

    ``emissivity`` and ``cell_volume`` (``pion.get_grid_volumes_2D()``, in cm^3
    only after ``pion.load_geometry(scale='cm')``) are lists with one array
    per level; ``grid_mask`` (e.g. NG_Mask, 0 where a
    finer level covers the cell) avoids counting covered cells twice.
    """
    lum = []
    for level, em in enumerate(emissivity):
        vol = cell_volume[level] if grid_mask is None else cell_volume[level] * grid_mask[level]
        lum.append(em * vol)
    return lum
