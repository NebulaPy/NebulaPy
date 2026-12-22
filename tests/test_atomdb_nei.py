"""Line emissivities from AtomDB's NEI line file (AtomDBNEI).

A small synthetic file in AtomDB's layout checks the reading, the units, the
split by driving ion and the interpolation; the real file (ATOMDB set) checks
the Fe XXV w line.
"""

import os

import numpy as np
import pytest
from astropy.io import fits

from NebulaPy.src.AtomDBNEI import AG89_LOG, HC_KEV_A, KEV_ERG, K_KEV, nei_line_emissivity_2D, nei_lines
from NebulaPy.src.LoggingConfig import NebulaError

KT = np.array([0.5, 1.0, 2.0, 4.0])  # keV
A_FE = 10.0 ** (AG89_LOG["Fe"] - 12.0)


def line_rows(it):
    """Rows (Lambda, Epsilon, Element, Ion, UpperLev, LowerLev, Ion_drv) at temperature index it."""
    w = 1.0e-17 * 2.0 ** it  # doubles per kT step: eps ~ kT
    rows = [(1.8504, w, 26, 25, 7, 1, 24),  # Fe XXV w, inner-shell ionisation of Fe XXIV
            (1.8504, 3 * w, 26, 25, 7, 1, 25),  # excitation
            (1.8504, 2 * w, 26, 25, 7, 1, 25),  # duplicate entry: summed
            (1.8504, 0.5 * w, 26, 25, 7, 1, 26),  # recombination of Fe XXVI
            (1.7780, w, 26, 26, 4, 1, 26),  # Fe XXVI Ly alpha 1
            (1.8600, w, 14, 13, 2, 1, 13),  # other element
            (2.5000, w, 26, 25, 3, 1, 25)]  # outside the range
    if it == 2:
        rows.append((1.8682, w, 26, 25, 2, 1, 25))  # Fe XXV z at one temperature only
    return rows


@pytest.fixture(scope="module")
def nei_file(tmp_path_factory):
    names = ("Lambda", "Epsilon", "Element", "Ion", "UpperLev", "LowerLev", "Ion_drv")
    formats = ("E", "E", "J", "J", "J", "J", "J")
    hdus = [fits.PrimaryHDU(),
            fits.BinTableHDU.from_columns([fits.Column(name="kT", format="E", array=KT)])]
    for it in range(len(KT)):
        rows = list(zip(*line_rows(it)))
        hdus.append(fits.BinTableHDU.from_columns(
            [fits.Column(name=n, format=f, array=np.array(c)) for n, f, c in zip(names, formats, rows)]))
    path = tmp_path_factory.mktemp("atomdb") / "apec_nei_line.fits"
    fits.HDUList(hdus).writeto(path)
    return str(path)


def test_lines(nei_file):
    lines = nei_lines("Fe", 1.77, 1.88, nei_file)
    np.testing.assert_allclose(lines.wvl, [1.7780, 1.8504, 1.8682], rtol=1e-6)
    assert list(lines.charge) == [25, 24, 24]
    w = 1
    e_photon = HC_KEV_A / lines.wvl[w] * KEV_ERG
    np.testing.assert_allclose(lines.eps[w, :, 0], np.array([1.0, 5.0, 0.5]) * 1e-17 * e_photon / A_FE, rtol=1e-6)
    drv = lines.driving_ions()
    assert (drv["ionis"][w], drv["exc"][w], drv["rec"][w]) == ("Fe23+", "Fe24+", "Fe25+")
    assert drv["rec"][0] == "Fe26+"  # Fe XXVI Ly alpha: recombination of bare Fe


def test_interpolation(nei_file):
    lines = nei_lines("Fe", 1.77, 1.88, nei_file)
    t = np.array([0.5, 1.4142135623730951, 3.0, 8.0]) / K_KEV  # table, log midpoint, between, above
    c = lines.coefficients(t)
    on = lines.eps[:2, :, 0] > 0  # Ly alpha and w: eps ~ kT at every temperature, so log-log is exact
    np.testing.assert_allclose(c[:2, :, 1][on], 2 * np.sqrt(2) * c[:2, :, 0][on], rtol=1e-6)
    np.testing.assert_allclose(c[:2, :, 2][on], 6.0 * c[:2, :, 0][on], rtol=1e-6)
    np.testing.assert_allclose(c[:, :, 3], lines.eps[:, :, -1])  # clipped to the last temperature
    assert np.all(c[2] == 0)  # z: listed at one temperature only


def test_emissivity_2d(nei_file):
    te = [np.full((2, 3), 1.0 / K_KEV), np.array([[2.0 / K_KEV, 1.0e5]])]
    ne = [np.full((2, 3), 10.0), np.full((1, 2), 20.0)]
    dens = {name: [np.full((2, 3), v), np.full((1, 2), v)] for name, v in
            (("Fe23+", 1.0), ("Fe24+", 2.0), ("Fe25+", 4.0))}
    out = nei_line_emissivity_2D("Fe", te, ne, dens, 1.84, 1.88, charge=24, progress=False, filename=nei_file)
    lines = nei_lines("Fe", 1.84, 1.88, nei_file)
    assert out["exc"][0].shape == (2, 2, 3) and out["exc"][1].shape == (2, 1, 2)
    for p, n in (("ionis", 1.0), ("exc", 2.0), ("rec", 4.0)):
        k = ("ionis", "exc", "rec").index(p)
        np.testing.assert_allclose(out[p][0][0], 10.0 * n * lines.eps[0, k, 1], rtol=1e-12)
        np.testing.assert_allclose(out[p][1][0, 0, 0], 20.0 * n * lines.eps[0, k, 2], rtol=1e-12)
        assert out[p][1][0, 0, 1] == 0.0  # below tmin
    s = nei_line_emissivity_2D("Fe", te, ne, dens, 1.84, 1.88, sum_lines=True, progress=False, filename=nei_file)
    np.testing.assert_allclose(s["exc"][0], out["exc"][0].sum(axis=0))


def test_missing_ion(nei_file):
    te, ne = [np.full((1, 1), 1.0e7)], [np.ones((1, 1))]
    with pytest.raises(NebulaError, match="Fe23"):
        nei_line_emissivity_2D("Fe", te, ne, {"Fe24+": ne, "Fe25+": ne}, 1.84, 1.88, progress=False,
                               filename=nei_file)


def test_missing_file(tmp_path):
    with pytest.raises(NebulaError, match="AtomDB"):
        nei_lines("Fe", 1.8, 1.9, str(tmp_path / "none.fits"))


@pytest.mark.skipif(not os.path.isfile(os.path.join(os.environ.get("ATOMDB", ""), "apec_nei_line.fits")),
                    reason="AtomDB NEI line file ($ATOMDB/apec_nei_line.fits) not found")
def test_fe25_atomdb():
    """Fe XXV at 3e7 K: w (1.8504 A) from excitation and recombination; z (1.8682 A) also
    from inner-shell ionisation of Fe XXIV."""
    lines = nei_lines("Fe", 1.85, 1.87)
    c = lines.coefficients([3.0e7])[..., 0]
    w = np.flatnonzero((lines.charge == 24) & (lines.upper == 7) & (lines.lower == 1))
    z = np.flatnonzero((lines.charge == 24) & (lines.upper == 2) & (lines.lower == 1))
    assert len(w) == 1 and len(z) == 1
    np.testing.assert_allclose(lines.wvl[w], 1.8504, atol=1e-3)
    np.testing.assert_allclose(lines.wvl[z], 1.8682, atol=1e-3)
    assert c[w[0], 0] == 0 and c[w[0], 1] > c[w[0], 2] > 0
    assert 1e-22 < c[w[0], 1] < 1e-20  # erg cm^3 s^-1
    assert np.all(c[z[0]] > 0)
