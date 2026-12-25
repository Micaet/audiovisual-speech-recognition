"""Testy metod przeciw przeuczeniu: każdy wariant wyłącza jedną z nich, reszta jak w wideo_v3 i audio_resnet1d.

Przebiegi idą po kolei, każdy w osobnym procesie. Gotowe są pomijane, a przerwany rusza od ostatniej epoki.
Baza dla ziarna 1664 to istniejące wideo_100_v3 i audio_resnet1d_100_v3.
"""
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch.nn as nn

TU = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TU))
from avsr.trening import audio_resnet1d as ar
from avsr.trening import wideo_v3 as tv
from avsr.trening import wspolne as tw

# ======================= USTAWIENIA =======================
ZIARNA = [1664, 1, 2]
WARIANTY = [("wideo_v3", "bez_augmentacji"), ("wideo_v3", "bez_wygladzania"), ("wideo_v3", "bez_dropoutu"),
            ("audio_resnet1d", "bez_szumu"), ("audio_resnet1d", "bez_dropoutu")]
BAZA = [("wideo_v3", "baza"), ("audio_resnet1d", "baza")]
LRW = r"D:\programy_studia\Inżynier\Dane\lrw_npz"
# ==========================================================

MODULY = {"wideo_v3": (tv, "ModelWideo"), "audio_resnet1d": (ar, "ModelAudioResNet1d")}


def nazwa_przebiegu(model, wariant, ziarno):
    return f"{model}_{wariant}_z{ziarno}_100"


def bez_dropoutu(klasa):
    def zbuduj(*args):
        model = klasa(*args)
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.p = 0.0
            elif isinstance(m, nn.GRU):
                m.dropout = 0.0
        return model
    return zbuduj


def uruchom(model, wariant, ziarno):
    m, klasa = MODULY[model]
    m.NAZWA, m.LRW, m.WZNOW = nazwa_przebiegu(model, wariant, ziarno), LRW, True
    if wariant == "bez_augmentacji":
        m.AUGMENTACJA = False
    elif wariant == "bez_wygladzania":
        m.WYGLADZANIE_ETYKIET = 0.0
    elif wariant == "bez_szumu":
        m.P_SZUM = 0.0
    elif wariant == "bez_dropoutu":
        setattr(m, klasa, bez_dropoutu(getattr(m, klasa)))
    elif wariant != "baza":
        raise ValueError(f"Nieznany wariant: {wariant}")
    ustaw, zapisz = tw.ustaw_ziarno, tw.zapisz_podsumowanie
    tw.ustaw_ziarno = lambda _: ustaw(ziarno)
    tw.zapisz_podsumowanie = lambda p, out: zapisz({**p, "wariant": wariant, "ziarno": ziarno}, out)
    m.main()


if __name__ == "__main__":
    if len(sys.argv) == 4:
        uruchom(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    else:
        for z in ZIARNA:
            for model, wariant in WARIANTY + (BAZA if z != 1664 else []):
                nazwa = nazwa_przebiegu(model, wariant, z)
                if (TU / "wyniki" / nazwa / "podsumowanie.json").exists():
                    continue
                print(f"\n========== {nazwa} ==========\n", flush=True)
                subprocess.run([sys.executable, str(Path(__file__).resolve()), model, wariant, str(z)])
