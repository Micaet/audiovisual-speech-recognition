import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from avsr import zaszumianie as zs
from conftest import SPF, SR, snr_db


def mowa_testowa(n=SR, amp=0.05, f=440.0):
    t = np.arange(n) / SR
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def test_ziarno_powtarzalne_i_rozne():
    assert zs.ziarno("ABOUT_00001.npz", "babble", 0) == zs.ziarno("ABOUT_00001.npz", "babble", 0)
    assert zs.ziarno("ABOUT_00001.npz", "babble", 0) != zs.ziarno("ABOUT_00001.npz", "babble", 5)
    assert zs.ziarno("ABOUT_00001.npz", "babble", 0) != zs.ziarno("ABOUT_00002.npz", "babble", 0)


@pytest.mark.parametrize("snr", [20, 10, 5, 0, -5])
@pytest.mark.parametrize("rodzaj", ["bialy", "rozowy", "brazowy", "babble"])
def test_snr_rowny_zadanemu(rodzaj, snr):
    mowa = mowa_testowa()
    rng = np.random.default_rng(zs.ziarno("x", rodzaj, snr))
    glosy = np.random.default_rng(1).normal(0, 1, (20, SR)).astype(np.float32)
    y = zs.zaszum(mowa, rodzaj, snr, rng, granice=None, glosy=glosy)
    assert np.abs(y).max() < 0.99                      # bez ściszania: szum = y - mowa
    assert snr_db(mowa, y - mowa) == pytest.approx(snr, abs=0.01)


def test_snr_liczony_na_fragmencie_ze_slowem():
    mowa = mowa_testowa(29 * SPF)
    a, b = 10 * SPF, 18 * SPF
    mowa[:a] = 0
    mowa[b:] = 0
    y = zs.zaszum(mowa, "bialy", 0, np.random.default_rng(3), granice=(10.0, 18.0))
    szum = y - mowa
    assert snr_db(mowa[a:b], szum[a:b]) == pytest.approx(0, abs=0.01)
    assert snr_db(mowa, szum) < -3                      # na całym nagraniu SNR byłby zaniżony przez ciszę


def test_przesterowanie_sciszone_a_snr_bez_zmian():
    mowa = mowa_testowa(amp=0.98)
    szum = np.random.default_rng(4).normal(0, 1, len(mowa)).astype(np.float32)
    y = zs.dodaj_szum(mowa, szum, -5)
    assert np.abs(y).max() <= 0.99 + 1e-6
    (c_m, c_s), *_ = np.linalg.lstsq(np.stack([mowa, szum], 1).astype(np.float64), y.astype(np.float64), rcond=None)
    assert snr_db(c_m * mowa, c_s * szum) == pytest.approx(-5, abs=0.01)


@pytest.mark.parametrize("granice, oczekiwany", [
    ((10.0, 18.0), (10 * SPF, 18 * SPF)),              # w środku klipu
    ((-3.0, 18.0), (0, 18 * SPF)),                      # początek przed klipem
    ((10.0, 40.0), (10 * SPF, 29 * SPF)),               # koniec za klipem
    ((0.0, 29.0), (0, 29 * SPF)),                       # cały klip
])
def test_region_mowy_z_granic(granice, oczekiwany):
    assert zs.region_mowy(np.zeros(29 * SPF, np.float32), granice) == oczekiwany


@pytest.mark.parametrize("granice", [None, (10.0, 11.0)])  # brak granic albo słowo krótsze niż 50 ms
def test_region_mowy_z_energii(granice):
    x = np.zeros(29 * SPF, np.float32)
    x[5 * SPF:20 * SPF] = mowa_testowa(15 * SPF, amp=0.5)
    a, b = zs.region_mowy(x, granice)
    assert abs(a - 5 * SPF) <= SR // 50 and abs(b - 20 * SPF) <= SR // 50


def moc_pasma(x, f1, f2):
    widmo = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return widmo[(f >= f1) & (f < f2)].mean()


@pytest.mark.parametrize("rodzaj, stosunek", [("bialy", 1.0), ("rozowy", 8.0), ("brazowy", 64.0)])
def test_szum_kolorowy_widmo(rodzaj, stosunek):
    s = zs.szum_kolorowy(10 * SR, rodzaj, np.random.default_rng(5))
    assert s.std() == pytest.approx(1.0, rel=1e-3)
    # gęstość mocy: biały stała, różowy ~1/f, brązowy ~1/f^2 (pasma 500 Hz i 4 kHz: f różni się 8 razy)
    assert moc_pasma(s, 450, 550) / moc_pasma(s, 3600, 4400) == pytest.approx(stosunek, rel=0.35)
    if rodzaj != "brazowy":                         # brązowy rośnie ku niskim f szybciej, niż tłumi filtr
        assert moc_pasma(s, 5, 30) < 0.25 * moc_pasma(s, 300, 400)   # filtr 80 Hz


def test_babble_pomija_wykluczone_nagranie():
    t = np.arange(SR) / SR
    glosy = np.stack([np.sin(2 * np.pi * (200 + 100 * i) * t) for i in range(10)]).astype(np.float32)
    widac = []
    for z in range(40):
        widmo = np.abs(np.fft.rfft(zs.babble(glosy, SR, np.random.default_rng(z), k=6, wyklucz=3)))
        obecne = {i for i in range(10) if widmo[200 + 100 * i] > 0.1 * widmo.max()}
        assert len(obecne) == 6 and 3 not in obecne
        widmo = np.abs(np.fft.rfft(zs.babble(glosy, SR, np.random.default_rng(z), k=6)))
        widac.append(widmo[500] > 0.1 * widmo.max())
    assert any(widac)                                   # bez wykluczenia nagranie 3 bywa wybierane


@pytest.mark.parametrize("f, tlumienie_db", [(30, (-18.5, -15.5)), (1000, (-0.5, 0.5)), (4000, (-0.5, 0.5))])
def test_gornoprzepustowy_80hz(f, tlumienie_db):
    # filtr Butterwortha 2. rzędu: |H| = r^2 / sqrt(1 + r^4), r = f / 80 Hz; dla 30 Hz ok. -17 dB
    x = np.sin(2 * np.pi * f * np.arange(2 * SR) / SR)
    y = zs.gornoprzepustowy(x)[SR:]
    zysk = 20 * np.log10(y.std() / x[SR:].std())
    assert tlumienie_db[0] <= zysk <= tlumienie_db[1]


def test_ten_sam_szum_dla_tego_samego_ziarna():
    mowa = mowa_testowa()
    glosy = np.random.default_rng(1).normal(0, 1, (20, SR)).astype(np.float32)
    a = zs.zaszum(mowa, "babble", 0, np.random.default_rng(zs.ziarno("A", "babble", 0)), glosy=glosy)
    b = zs.zaszum(mowa, "babble", 0, np.random.default_rng(zs.ziarno("A", "babble", 0)), glosy=glosy)
    c = zs.zaszum(mowa, "babble", 0, np.random.default_rng(zs.ziarno("B", "babble", 0)), glosy=glosy)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


@settings(max_examples=60, deadline=None)
@given(snr=st.floats(-10, 30), amp=st.floats(0.001, 0.05), n=st.integers(2000, 20000), ziarno=st.integers(0, 10**6))
def test_snr_wlasnosc_dla_dowolnych_danych(snr, amp, n, ziarno):
    rng = np.random.default_rng(ziarno)
    mowa = (amp * rng.normal(0, 1, n)).astype(np.float32)
    szum = rng.normal(0, 1, n).astype(np.float32)
    y = zs.dodaj_szum(mowa, szum, snr)
    if np.abs(y).max() < 0.99:
        assert snr_db(mowa, y - mowa) == pytest.approx(snr, abs=0.02)
