"""Level populations split by the driving ion (ChiantiNEI).

With ChiantiPy's matrix (autoionisation into level 2) and n_parent/n_X
from ChiantiPy's two-ion balance, the split must give ChiantiPy's
populations.  Needs the CHIANTI database (XUVTOP).
"""

import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not os.path.isdir(os.environ.get("XUVTOP", "")), reason="CHIANTI database (XUVTOP) not set")


def test_pion_to_chianti():
    from NebulaPy.src.ChiantiNEI import pion_to_chianti
    assert pion_to_chianti("Fe24+") == ("fe_25", "Fe25+")
    assert pion_to_chianti("O") == ("o_1", "O1+")


@pytest.mark.parametrize("name", ["fe_25", "o_7"])
def test_split_reproduces_chiantipy(name):
    from NebulaPy.src.Chianti import ch
    from NebulaPy.src.ChiantiNEI import level_populations
    temperature = np.array([3.0e6, 3.0e7, 1.0e8])
    ne = np.full(3, 1.0e9)
    ref = ch.ion(name, temperature=temperature, eDensity=ne, pDensity="default", setup=True, verbose=False)
    ref.populate()
    ratio = np.asarray(ref.Population["higherPop"])
    pop = level_populations(name, temperature, ne, chianti_auto_bug=True).populations(ratio)
    expected = ref.Population["population"]
    big = expected > 1e-10
    np.testing.assert_allclose(pop[big], expected[big], rtol=1e-8)


def test_recombination_scales_with_parent():
    from NebulaPy.src.ChiantiNEI import level_populations
    lp = level_populations("fe_26", [1.0e8], [1.0e9])
    assert lp.recombination_source == "reclvl"
    em = lp.emissivities(1.77, 1.79)
    assert np.all(em["exc"] > 0) and np.all(em["rec"] > 0)
    # no population added to the ion by the recombination part
    assert abs(lp.pop_rec.sum()) < 1e-12 * np.abs(lp.pop_rec).max()
