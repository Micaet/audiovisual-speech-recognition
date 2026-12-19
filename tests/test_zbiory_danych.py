import numpy as np
import pytest
import torch

from avsr.trening import fuzja as tf
from avsr.trening import wideo_v3 as tv
from avsr.trening import wspolne as tw
from conftest import SLOWA, SPF, T


def test_wczytaj_audio_skala_i_granice(lrw):
    plik = next((lrw / "ALPHA" / "test").glob("*.npz"))
    x, g = tw.wczytaj_audio(plik)
    surowe = np.load(plik)["audio"]
    assert x.dtype == np.float32 and np.array_equal(x, surowe.astype(np.float32) / 32768.0)
    assert isinstance(g[0], float) and g[0] < g[1]


def test_lista_slow_z_pliku_i_z_folderow(lrw):
    assert tw.wczytaj_slowa(lrw, "slowa_100.txt") == SLOWA
    assert tw.wczytaj_slowa(lrw, None) == SLOWA


def test_brak_folderu_danych_czytelny_blad(tmp_path, monkeypatch):
    monkeypatch.delenv("AVSR_DANE", raising=False)
    with pytest.raises(SystemExit, match="Nie znaleziono"):
        tw.folder_lrw(tmp_path, "lrw_npz")


def test_lrw_audio_ksztalt_klasy_i_powtarzalny_szum(lrw, opcje_audio):
    ds = tw.LRWAudio(lrw, SLOWA, "test", **opcje_audio)
    assert len(ds) == 9 and [k for _, k in ds.pliki] == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    x, k = ds[0]
    assert x.shape == (T * SPF,) and x.dtype == torch.float32 and k == 0
    a, _ = ds.probka(4, ("babble", 0))
    b, _ = ds.probka(4, ("babble", 0))
    c, _ = ds.probka(4, ("babble", 5))
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_lrw_wideo_ewaluacja_wycinek_normalizacja_maska(lrw):
    ds = tv.LRWDataset(lrw, SLOWA, "test")
    x, granice, k = ds[0]
    d = np.load(ds.pliki[0][0])
    assert x.shape == (1, T, 88, 88) and x.dtype == torch.float32
    oczekiwane = (d["video"][:, 4:92, 4:92] / 255.0 - tv.SREDNIA) / tv.ODCHYLENIE
    assert np.allclose(x[0].numpy(), oczekiwane, atol=1e-6)
    assert np.array_equal(granice.numpy(), tv.maska_slowa(T, float(d["poczatek_slowa"]), float(d["koniec_slowa"])))
    _, bez, _ = ds.probka(0, ("bez_granic", 0))
    assert torch.all(bez == 1)


def test_lrw_wideo_augmentacja_ksztalt_i_maskowanie(lrw_kodowane):
    np.random.seed(0)
    ds = tv.LRWDataset(lrw_kodowane, SLOWA, "train", augmentacja=True)
    znormalizowane = (10 + 5 * np.arange(T)) / 255.0
    dozwolone = np.r_[(znormalizowane - tv.SREDNIA) / tv.ODCHYLENIE, 0.0]
    for i in range(len(ds)):
        x, granice, _ = ds[i]
        assert x.shape == (1, T, 88, 88) and granice.shape == (T,)
        wartosci = np.unique(x.numpy())
        assert np.all(np.abs(wartosci[:, None] - dozwolone[None]).min(1) < 1e-4)


def zrodlo_klatki(x):
    """Numer oryginalnej klatki z jasności (klatka t ma 10 + 5t), -1 dla klatek zamaskowanych."""
    jasnosc = x[0, :, 0, 0].numpy() * tv.ODCHYLENIE + tv.SREDNIA
    t = (jasnosc * 255 - 10) / 5
    return np.where(np.abs(t - np.round(t)) < 0.01, np.round(t), -1).astype(int)


def zrodlo_bloku(audio):
    return np.round(audio.numpy().reshape(T, SPF)[:, SPF // 2] * 32768 / 500 - 1).astype(int)


@pytest.mark.parametrize("d", [-4, -1, 2, 5])
def test_fuzja_dzwiek_i_obraz_przesuniete_razem(lrw_kodowane, opcje_audio, d):
    ds = tf.LRWAudioWideo(lrw_kodowane, SLOWA, "test", **opcje_audio)
    audio, x, _, _ = ds.probka(0, ("przesuniecie", d))
    srodek = slice(6, T - 6)                            # bez brzegów uzupełnionych odbiciem
    assert np.array_equal(zrodlo_klatki(x)[srodek], np.arange(T)[srodek] - d)
    assert np.array_equal(zrodlo_bloku(audio)[srodek], np.arange(T)[srodek] - d)


def test_fuzja_synchronizacja_w_treningu(lrw_kodowane, opcje_audio):
    np.random.seed(1)
    ds = tf.LRWAudioWideo(lrw_kodowane, SLOWA, "train", p_szum=0.0, augmentacja=True, **opcje_audio)
    for i in range(len(ds)):
        audio, x, _, _ = ds[i]
        klatki, bloki = zrodlo_klatki(x), zrodlo_bloku(audio)
        srodek = np.arange(6, T - 6)
        widoczne = srodek[klatki[srodek] >= 0]
        assert np.array_equal(klatki[widoczne], bloki[widoczne])


@pytest.mark.parametrize("warunek", [None, ("babble", 0), ("bialy", -5), ("rozowy", 5), ("przesuniecie", 2),
                                     ("przesuniecie", -6), ("granice", 1.5), ("granice", 3.0), ("bez_granic", 0)])
def test_fuzja_te_same_dane_testowe_co_modele_jednomodalne(lrw, opcje_audio, warunek):
    av = tf.LRWAudioWideo(lrw, SLOWA, "test", **opcje_audio)
    au = tw.LRWAudio(lrw, SLOWA, "test", **opcje_audio)
    wi = tv.LRWDataset(lrw, SLOWA, "test")
    dla_audio = None if warunek and warunek[0] in ("granice", "bez_granic") else warunek
    dla_wideo = warunek if warunek and warunek[0] in ("przesuniecie", "granice", "bez_granic") else None
    for i in range(len(av)):
        a, x, g, k = av.probka(i, warunek)
        a2, k2 = au.probka(i, dla_audio)
        x2, g2, k3 = wi.probka(i, dla_wideo)
        assert torch.equal(a, a2) and torch.equal(x, x2) and torch.equal(g, g2) and k == k2 == k3


def test_fuzja_walidacja_ta_sama_co_jednomodalne(lrw, opcje_audio):
    av = tf.LRWAudioWideo(lrw, SLOWA, "val", **opcje_audio)
    au = tw.LRWAudio(lrw, SLOWA, "val", **opcje_audio)
    wi = tv.LRWDataset(lrw, SLOWA, "val")
    for i in range(len(av)):
        assert torch.equal(av.probka(i, "losowy_staly")[0], au.probka(i, "losowy_staly")[0])
        _, x, g, _ = av.probka(i, "losowe")
        x2, g2, _ = wi.probka(i, "losowe")
        assert torch.equal(x, x2) and torch.equal(g, g2)


class ZbiorZastepczy:
    """Atrapa (stub) zbioru danych: zwraca numer nagrania i warunek zamiast prawdziwych danych."""
    def __len__(self):
        return 4

    def probka(self, i, warunek):
        return i, str(warunek)


def test_warunki_testu_numeracja():
    warunki = [None, ("bialy", 0), ("przesuniecie", 2)]
    ds = tw.WarunkiTestu(ZbiorZastepczy(), warunki)
    assert len(ds) == 12
    for j in range(12):
        i, w, k = ds[j]
        assert (i, k) == (j % 4, j // 4) and w == str(warunki[k])
