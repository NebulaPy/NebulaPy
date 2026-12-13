# Fe K lines out of ionisation equilibrium: CHIANTI and AtomDB

In a non-equilibrium plasma (e.g. NEMO's ion fractions behind a shock) each
line has to be split by the ion that drives it, because the ion densities
are not those of equilibrium:

    4 pi j = n_e (n_{X-1} eps_ionis + n_X eps_exc + n_{X+1} eps_rec)

for inner-shell ionisation, excitation and recombination (radiative and
dielectronic).  NebulaPy has two independent sources of the coefficients eps:

- `NebulaPy.src.ChiantiNEI`: level populations from CHIANTI (ChiantiPy),
  split into the parts driven by X and by X+1.  No inner-shell ionisation.
- `NebulaPy.src.AtomDBNEI`: AtomDB's NEI line file (`apec_nei_line.fits`),
  which lists every line per driving ion.

Both have a function `nei_line_emissivity_2D()` that makes emissivity maps
(erg cm^-3 s^-1, per grid level) from the electron temperature, electron
density and ion densities of a PION snapshot.

`fe_k_chianti_atomdb.py` prints the coefficients of the Fe XXV He-alpha lines
(w, x, y, z) and the Fe XXVI Lyman-alpha doublet from both, at 1e7-1e8 K.

## Usage

    export XUVTOP=/path/to/CHIANTI        # CHIANTI database
    export ATOMDB=/path/to/atomdb_v3.1.3  # directory with apec_nei_line.fits
    python fe_k_chianti_atomdb.py

AtomDB's NEI files are in `atomdb_v3.1.3_nei.tar.bz2` from
<https://hea-www.cfa.harvard.edu/AtomDB/releases/> (the line file is about
500 MB); pyatomdb is not needed.

## What it shows (CHIANTI 11.0.2, AtomDB 3.1.3)

- Excitation agrees within a few per cent for all six lines, except z at
  2-5e7 K (CHIANTI 6-16% higher).
- Recombination (radiative and dielectronic, with cascades) into the Fe XXV
  lines: CHIANTI is 3-13% lower.
- Recombination into Fe XXVI: CHIANTI's `fe_26.reclvl` (Mewe et al. 1982)
  gives 2p 1/2 and 2p 3/2 the same rate, so Lyman alpha 2 is as strong as
  alpha 1 (AtomDB: half, the ratio of the statistical weights), and the sum
  is 1.7 times AtomDB's at 1e8 K.
- Inner-shell ionisation of Fe XXIV (AtomDB only) feeds z (and a little x);
  per driving ion it exceeds the excitation of z above 4e7 K.  In ionising plasma
  (behind shocks) it matters; in CHIANTI it is missing.
