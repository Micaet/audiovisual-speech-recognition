import json

import numpy as np
import pytest
from scipy.io import wavfile

from avsr.dane import wspolne as cf
from conftest import SR, SPF


def test_interpolacja_brakujacych_klatek():
    x = np.array([[0.0, 0.0], [np.nan, np.nan], [np.nan, np.nan], [3.0, 6.0]])
    assert np.allclose(cf.interp_nan(x), [[0, 0], [1, 2], [2, 4], [3, 6]])


def test_interpolacja_brak_na_brzegach():
    x = np.array([[np.nan], [2.0], [np.nan]])
    assert np.allclose(cf.interp_nan(x), [[2], [2], [2]])


def test_interpolacja_brak_twarzy_wszedzie():
    assert cf.interp_nan(np.full((5, 468, 2), np.nan)) is None


def test_wygladzanie():
    stala = np.full((10, 2), 3.0)
    assert np.allclose(cf.smooth(stala), stala)
    skok = np.r_[np.zeros(5), np.ones(5)][:, None]
    y = cf.smooth(skok)
    assert y.shape == skok.shape and y[4, 0] == pytest.approx(0.4) and y[5, 0] == pytest.approx(0.6)


def twarz(T, cx, cy, szer):
    """Punkty twarzy: 234 i 454 to boki twarzy (odległość = szerokość), 40 punktów ust wokół (cx, cy)."""
    pts = np.zeros((T, 468, 2), np.float32)
    pts[:, :, 0], pts[:, :, 1] = cx, cy
    pts[:, 234, 0], pts[:, 454, 0] = cx - szer / 2, cx + szer / 2
    usta = list(range(40))
    kat = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    pts[:, usta, 0] = cx + 20 * np.cos(kat)
    pts[:, usta, 1] = cy + 10 * np.sin(kat)
    return pts, usta


def test_wycinek_ust_srodek_i_rozmiar():
    T, H, W = 3, 240, 320
    klatki = np.zeros((T, H, W, 3), np.uint8)
    klatki[:, 110:130, 150:170] = 255                   # jasny kwadrat w miejscu ust
    pts, usta = twarz(T, 160, 120, 200)
    video, usta_norm, bok, srodki = cf.crop_mouth(list(klatki), pts, usta, 0.6)
    assert video.shape == (T, 96, 96) and video.dtype == np.uint8
    assert bok == 120                                   # 0,6 × szerokość twarzy
    assert np.allclose(srodki, [160, 120])
    jasne = np.argwhere(video[0] > 128)
    assert np.allclose(jasne.mean(0), [47.5, 47.5], atol=1.5)
    assert usta_norm.shape == (T, 40, 2) and np.allclose(usta_norm.mean(1), 0, atol=1e-6)
    assert np.abs(usta_norm[..., 0]).max() == pytest.approx(20 / 200, rel=1e-5)


def test_wycinek_ust_przy_krawedzi_obrazu():
    klatki = np.full((2, 100, 100, 3), 50, np.uint8)
    pts, usta = twarz(2, 2, 98, 80)
    video, *_ = cf.crop_mouth(list(klatki), pts, usta, 0.6)
    assert video.shape == (2, 96, 96) and np.all(video == 50)


@pytest.mark.parametrize("dlugosc", [100, 640, 1000])
def test_dopasowanie_dzwieku_do_klatek(dlugosc):
    a = cf.dopasuj(np.arange(1, dlugosc + 1, dtype=np.int16), 640, np.int16)
    assert len(a) == 640 and a.dtype == np.int16
    n = min(dlugosc, 640)
    assert np.array_equal(a[:n], np.arange(1, n + 1)) and not a[n:].any()


def test_zapis_npz_odczyt_bez_pliku_tymczasowego(tmp_path):
    plik = tmp_path / "SLOWO" / "test" / "SLOWO_00001.npz"
    video = np.random.default_rng(0).integers(0, 255, (29, 96, 96), dtype=np.uint8)
    cf.zapisz(plik, {"plik": "SLOWO_00001.mp4", "klatki": 29}, video=video, slowo="SLOWO")
    d = np.load(plik)
    assert np.array_equal(d["video"], video) and str(d["slowo"]) == "SLOWO"
    assert json.loads(str(d["meta"]))["klatki"] == 29
    assert [p.name for p in plik.parent.iterdir()] == ["SLOWO_00001.npz"]


def test_czas_slowa_z_pliku_txt(tmp_path):
    przetworz_lrw = pytest.importorskip("avsr.dane.lrw")
    txt = tmp_path / "ABOUT_00001.txt"
    txt.write_text("Text:  ABOUT\nConf:  9\n\nDuration: 0.42 seconds\n", encoding="utf-8")
    assert przetworz_lrw.read_duration(txt) == pytest.approx(0.42)
    txt.write_text("Text:  ABOUT\n", encoding="utf-8")
    assert przetworz_lrw.read_duration(txt) is None


def test_odczyt_dzwieku_mono_16khz_z_filtrem(tmp_path):
    przetworz_lrw = pytest.importorskip("avsr.dane.lrw")
    sr_wej, czas = 48000, 1.0
    t = np.arange(int(sr_wej * czas)) / sr_wej
    ton = 0.3 * np.sin(2 * np.pi * 1000 * t) + 0.3 * np.sin(2 * np.pi * 30 * t)
    wavfile.write(tmp_path / "nagranie.wav", sr_wej, (np.stack([ton, ton], 1) * 32767).astype(np.int16))
    a = przetworz_lrw.read_audio(tmp_path / "nagranie.wav")
    assert a.dtype == np.int16 and a.ndim == 1 and abs(len(a) - SR * czas) <= SPF
    widmo = np.abs(np.fft.rfft(a[SR // 4:SR // 4 + SR // 2].astype(np.float64)))
    f = np.fft.rfftfreq(SR // 2, 1 / SR)
    assert widmo[np.argmin(abs(f - 30))] < 0.2 * widmo[np.argmin(abs(f - 1000))]
