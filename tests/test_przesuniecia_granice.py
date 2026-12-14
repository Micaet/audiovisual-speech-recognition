import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from avsr.trening import wspolne as tw
from avsr.trening import wideo_v3 as tv


@pytest.mark.parametrize("d", [-6, -1, 0, 1, 6])
@pytest.mark.parametrize("ksztalt", [(18560,), (29, 96, 96)])
def test_przesun_zachowuje_ksztalt(d, ksztalt):
    x = np.random.default_rng(0).normal(size=ksztalt)
    assert tw.przesun(x, d).shape == x.shape


def test_przesun_o_zero_bez_zmian():
    x = np.arange(10.0)
    assert tw.przesun(x, 0) is x


@pytest.mark.parametrize("d", [-3, 3])
def test_przesun_kierunek(d):
    x = np.zeros(30)
    x[10] = 1.0
    assert np.argmax(tw.przesun(x, d)) == 10 + d       # dodatnie d = później


@pytest.mark.parametrize("d, oczekiwane", [
    (2, [2, 1, 0, 1, 2, 3, 4, 5, 6, 7]),               # brzeg uzupełniony odbiciem lustrzanym
    (-2, [2, 3, 4, 5, 6, 7, 8, 9, 8, 7]),
])
def test_przesun_odbicie_lustrzane(d, oczekiwane):
    assert tw.przesun(np.arange(10), d).tolist() == oczekiwane


def test_przesun_wideo_wzdluz_czasu():
    x = np.arange(29)[:, None, None] * np.ones((29, 4, 4))
    y = tw.przesun(x, 2)
    assert np.all(y[5] == 3) and np.all(y[5] == y[5, 0, 0])


granice = st.tuples(st.floats(0, 28), st.floats(0.5, 15)).map(lambda g: (g[0], min(29.0, g[0] + g[1])))


@settings(max_examples=200, deadline=None)
@given(g=granice, maks=st.integers(0, 8), ziarno=st.integers(0, 10**6))
def test_losowe_przesuniecie_nie_wypycha_slowa(g, maks, ziarno):
    d = tw.losuj_przesuniecie(g, maks, 29, np.random.default_rng(ziarno))
    assert abs(d) <= maks + 1e-9
    assert g[0] + d >= -1e-9 and g[1] + d <= 29 + 1e-9


@settings(max_examples=200, deadline=None)
@given(g=granice, odch=st.floats(0, 5), ziarno=st.integers(0, 10**6))
def test_zaburzone_granice_w_klipie_i_uporzadkowane(g, odch, ziarno):
    a, b = tw.zaburz_granice(g, odch, 29, np.random.default_rng(ziarno))
    assert 0 <= a <= 28 and 1 <= b <= 29 and a <= b


def test_zaburzenie_zerowe_nie_zmienia_granic():
    assert tw.zaburz_granice((10.0, 18.0), 0.0, 29, np.random.default_rng(0)) == (10.0, 18.0)


@pytest.mark.parametrize("p, k, klatki", [
    (10.0, 12.0, [10, 11]),                            # granice na początkach klatek
    (9.5, 12.0, [9, 10, 11]),                          # klatka 9 częściowo w słowie
    (10.0, 12.5, [10, 11, 12]),
    (10.0, 10.0, []),                                  # słowo zerowej długości
    (0.0, 29.0, list(range(29))),
    (28.5, 29.0, [28]),
])
def test_maska_slowa_wartosci_brzegowe(p, k, klatki):
    m = tv.maska_slowa(29, p, k)
    assert m.dtype == np.float32 and m.shape == (29,)
    assert np.flatnonzero(m).tolist() == klatki
