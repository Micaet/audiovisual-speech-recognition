import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

SR, FPS, SPF, T = 16000, 25, 640, 29
SLOWA = ["ALPHA", "BRAVO", "CHARLIE"]


def zapisz_nagranie(plik, rng, k, poczatek, koniec, kodowane=False):
    """Sztuczne nagranie w formacie lrw_npz. kodowane=True: klatka t ma jasność 10 + 5t,
    a blok dźwięku t (640 próbek) stałą wartość 500(t + 1) - po przesunięciu widać, skąd pochodzi każda klatka."""
    if kodowane:
        video = np.repeat((10 + 5 * np.arange(T, dtype=np.uint8))[:, None, None], 96, 1).repeat(96, 2)
        audio = np.repeat(500 * (np.arange(T) + 1), SPF).astype(np.int16)
    else:
        t = np.arange(T * SPF) / SR
        mowa = (t * FPS >= poczatek) & (t * FPS < koniec)
        audio = (6000 * np.sin(2 * np.pi * (300 + 150 * k) * t) * mowa + rng.normal(0, 30, T * SPF)).astype(np.int16)
        video = rng.integers(0, 256, (T, 96, 96), dtype=np.uint8)
    np.savez(plik, video=video, audio=audio, usta_pkt=rng.normal(0, 0.1, (T, 40, 2)).astype(np.float32),
             wykryto=np.ones(T, bool), poczatek_slowa=float(poczatek), koniec_slowa=float(koniec))


def zbuduj_lrw(folder, kodowane=False, liczby=(("train", 4), ("val", 3), ("test", 3))):
    rng = np.random.default_rng(0)
    for k, w in enumerate(SLOWA):
        for czesc, n in liczby:
            (folder / w / czesc).mkdir(parents=True, exist_ok=True)
            for j in range(n):
                p = float(np.round(rng.uniform(9, 12), 2))
                zapisz_nagranie(folder / w / czesc / f"{w}_{j:05d}.npz", rng, k, p, p + float(rng.uniform(5, 8)),
                                kodowane)
    (folder / "slowa_100.txt").write_text("\n".join(SLOWA) + "\n", encoding="utf-8")
    return folder


@pytest.fixture(scope="session")
def lrw(tmp_path_factory):
    return zbuduj_lrw(tmp_path_factory.mktemp("lrw_npz"))


@pytest.fixture(scope="session")
def lrw_kodowane(tmp_path_factory):
    return zbuduj_lrw(tmp_path_factory.mktemp("lrw_kodowane"), kodowane=True)


@pytest.fixture
def opcje_audio():
    return dict(typy=["bialy", "babble"], snr=(-5, 20), glosy_babble=6, ziarno=1664, przesuniecie=5)


def snr_db(mowa, szum):
    return 10 * np.log10(np.mean(np.asarray(mowa, np.float64) ** 2) / np.mean(np.asarray(szum, np.float64) ** 2))
