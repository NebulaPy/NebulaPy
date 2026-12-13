#!/usr/bin/env python3
"""Fe K line emissivities per driving ion: CHIANTI (ChiantiNEI) against AtomDB (AtomDBNEI).

Prints, for the Fe XXV He-alpha lines w, x, y, z and the Fe XXVI Lyman-alpha
doublet, the coefficients 4 pi j / (n_e n_drv) (erg cm^3 s^-1) of excitation
(driven by the ion itself) and recombination (driven by the next ion up) from
both databases, and their ratio, at a few electron temperatures; and AtomDB's
inner-shell ionisation part (driven by the next ion down), which CHIANTI does
not have.  See README.md.
"""
import numpy as np

from NebulaPy.src.AtomDBNEI import PROCESSES, nei_lines
from NebulaPy.src.ChiantiNEI import level_populations

TEMPERATURES = np.array([1.0e7, 2.0e7, 3.0e7, 5.0e7, 1.0e8])  # K
NE = 1.0e9  # cm^-3: the Fe K lines do not depend on n_e below ~1e14 cm^-3
# name, PION charge of the emitting ion, CHIANTI (upper, lower), AtomDB (upper, lower)
LINES = [("w", 24, (7, 1), (7, 1)), ("x", 24, (6, 1), (6, 1)), ("y", 24, (4, 1), (5, 1)),
         ("z", 24, (2, 1), (2, 1)), ("Ly-alpha1", 25, (4, 1), (4, 1)), ("Ly-alpha2", 25, (3, 1), (3, 1))]
WVL_MIN, WVL_MAX = 1.77, 1.88  # Angstrom


def chianti_coefficients():
    """{line: [exc, rec] per temperature} in erg cm^3 s^-1 (CHIANTI gives erg s^-1 sr^-1 per ion)."""
    out = {}
    for charge in sorted({q for _, q, _, _ in LINES}):
        em = level_populations(f"fe_{charge + 1}", TEMPERATURES, np.full(TEMPERATURES.size, NE)).emissivities(
            WVL_MIN, WVL_MAX)
        for name, q, (up, lo), _ in LINES:
            if q == charge:
                k = np.flatnonzero((em["lvl2"] == up) & (em["lvl1"] == lo))
                out[name] = 4.0 * np.pi / NE * np.array([em["exc"][k].sum(axis=0), em["rec"][k].sum(axis=0)])
    return out


def main():
    atomdb = nei_lines("Fe", WVL_MIN, WVL_MAX)
    c_atomdb = atomdb.coefficients(TEMPERATURES)  # [line, process, temperature]
    c_chianti = chianti_coefficients()
    print("Fe K line coefficients 4 pi j/(n_e n_drv) in erg cm^3 s^-1; driving ion: "
          "ionis = X-1 (AtomDB only), exc = X, rec = X+1\n")
    print(f"{'line':10s} {'T (K)':>8s} {'AtomDB ionis':>13s} {'AtomDB exc':>11s} {'CHIANTI exc':>12s} {'ratio':>6s}"
          f" {'AtomDB rec':>11s} {'CHIANTI rec':>12s} {'ratio':>6s}")
    for name, q, _, (up, lo) in LINES:
        k = np.flatnonzero((atomdb.charge == q) & (atomdb.upper == up) & (atomdb.lower == lo))
        a = c_atomdb[k].sum(axis=0)
        for it, t in enumerate(TEMPERATURES):
            ionis, exc, rec = (a[PROCESSES.index(p), it] for p in PROCESSES)
            cexc, crec = c_chianti[name][:, it]
            ratio = lambda c, x: f"{c / x:6.2f}" if x > 0 else f"{'-':>6s}"
            print(f"{name:10s} {t:8.1e} {ionis:13.3e} {exc:11.3e} {cexc:12.3e} {ratio(cexc, exc)}"
                  f" {rec:11.3e} {crec:12.3e} {ratio(crec, rec)}")
        print()


if __name__ == "__main__":
    main()
