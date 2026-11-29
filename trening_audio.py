"""
Trening modelu audio 1 (spektrogram melowy + mała sieć CNN) i test w szumie.

Ustawienia są w bloku USTAWIENIA poniżej. Wyniki trafiają do wyniki\\<NAZWA>\\:
  - historia.csv          - po każdej epoce: strata, dokładność top-1/top-5 (trening i walidacja), lr, czas, pamięć
  - wykres_nauki.png      - odświeżany po każdej epoce (strata, dokładność, top-5, lr)
  - model_najlepszy.pt    - wagi z najlepszą średnią dokładnością walidacji (czyste, zaszumione, przesunięte)
  - model_ostatni.pt      - pełny stan treningu (do wznowienia po przerwaniu: WZNOW = True)
  - po treningu test najlepszego modelu na części test:
      czyste nagrania: podsumowanie.txt / .json, wyniki_slow.csv (czułość, precyzja, F1 dla każdego słowa),
          najczestsze_pomylki.csv, macierz_pomylek.png, czulosc_slow.png, pewnosc.png
      w szumie: wyniki_szum.csv (dokładność, top-5, WER, strata dla każdego rodzaju szumu i SNR), wykres_snr.png
      słowo poza środkiem klipu: wyniki_przesuniecia.csv, wykres_przesuniecia.png
Szum: biały albo "babble" (suma kilku innych nagrań z tej samej części LRW), dodawany przez zaszumianie.py
tak, żeby SNR na fragmencie ze słowem był równy zadanemu. W teście szum zależy tylko od nagrania,
rodzaju i SNR, więc każdy model dostaje identycznie zaszumione nagrania.
Wymagania: torch z CUDA, numpy, matplotlib; zaszumianie.py i trening_wspolne.py w tym samym folderze.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

TU = Path(__file__).resolve().parent
sys.path.insert(0, str(TU))
import trening_wspolne as tw  # noqa: E402

# ======================= USTAWIENIA =======================
NAZWA = "audio_100_v3"
EPOKI = 60
BATCH = 64
LR = 1e-3
WORKERS = 4
AUGMENTACJA = True
P_SZUM = 0.5
SNR_TRENING = (-5, 20)
SNR_TEST = [20, 10, 5, 0, -5]
TYPY_SZUMU = ["bialy", "babble"]
# rozowy nie występuje w treningu - sprawdza odporność na nowy rodzaj szumu.
TYPY_SZUMU_TEST = ["bialy", "babble", "rozowy"]
GLOSY_BABBLE = 6
# W klatkach (40 ms): losowe w treningu i stałe w teście.
MAKS_PRZESUNIECIE = 5
PRZESUNIECIA_TEST = [-6, -4, -2, -1, 1, 2, 4, 6]
ZIARNO = 1664
WZNOW = False
LRW = "lrw_npz"
LISTA_SLOW = "slowa_100.txt"
# ==========================================================

SR = 16000


class LogMel(nn.Module):
    """Spektrogram melowy w skali logarytmicznej: 80 pasm, okno 25 ms (400 próbek), krok 10 ms (160 próbek)."""

    def __init__(self, n_mel=80, n_fft=512, okno=400, krok=160, f_min=80.0):
        super().__init__()
        self.n_fft, self.okno, self.krok = n_fft, okno, krok
        hz_na_mel = lambda f: 2595 * np.log10(1 + f / 700)
        mel_na_hz = lambda m: 700 * (10 ** (m / 2595) - 1)
        # f_min = 80 Hz: dane przeszły filtr górnoprzepustowy 80 Hz, więc niższe pasma byłyby puste.
        f = mel_na_hz(np.linspace(hz_na_mel(f_min), hz_na_mel(SR / 2), n_mel + 2))
        f_fft = np.linspace(0, SR / 2, n_fft // 2 + 1)
        filtry = np.zeros((n_mel, len(f_fft)), np.float32)
        for k in range(n_mel):
            rosnie = (f_fft - f[k]) / (f[k + 1] - f[k])
            maleje = (f[k + 2] - f_fft) / (f[k + 2] - f[k + 1])
            filtry[k] = np.clip(np.minimum(rosnie, maleje), 0, None)
        self.register_buffer("filtry", torch.from_numpy(filtry))
        self.register_buffer("hann", torch.hann_window(okno))

    def forward(self, x):                                        # (B, N)
        with torch.autocast(x.device.type, enabled=False):
            S = torch.stft(x.float(), self.n_fft, self.krok, self.okno, self.hann, return_complex=True)
            mel = torch.log(self.filtry @ S.abs() ** 2 + 1e-6)   # (B, 80, ramki)
            sr = mel.mean((1, 2), keepdim=True)
            od = mel.std((1, 2), keepdim=True)
        return (mel - sr) / (od + 1e-5)


def blok(we, wy):
    return nn.Sequential(
        nn.Conv2d(we, wy, 3, padding=1, bias=False), nn.BatchNorm2d(wy), nn.ReLU(),
        nn.Conv2d(wy, wy, 3, padding=1, bias=False), nn.BatchNorm2d(wy), nn.ReLU(),
        nn.MaxPool2d(2))


class ModelAudio(nn.Module):
    def __init__(self, n_klas):
        super().__init__()
        self.mel = LogMel()
        self.cnn = nn.Sequential(blok(1, 32), blok(32, 64), blok(64, 128), blok(128, 256))
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(256, n_klas)

    def cechy(self, x):                         # (B, 18560)
        x = self.mel(x)[:, None]                # (B, 1, 80, 117)
        x = self.cnn(x)                         # (B, 256, 5, 7)
        return x.mean((2, 3))                   # (B, 256)

    def forward(self, x):
        return self.fc(self.dropout(self.cechy(x)))


# torch 2.x sam ustawia osobne ziarno NumPy w każdym procesie DataLoadera; funkcja zostaje dla starszych wersji.
def ziarno_procesu(_):
    np.random.seed(torch.initial_seed() % 2**32)


def main():
    tw.ustaw_ziarno(ZIARNO)
    dev, karta = tw.urzadzenie()
    lrw = tw.folder_lrw(TU, LRW)
    slowa = tw.wczytaj_slowa(lrw, LISTA_SLOW)
    out = TU / "wyniki" / NAZWA
    if (out / "model_ostatni.pt").exists() and not WZNOW:
        raise SystemExit(f"{out} zawiera już trening. Zmień NAZWA albo ustaw WZNOW = True.")
    out.mkdir(parents=True, exist_ok=True)
    tw.zapisz_slowa(slowa, out)

    print("Wczytywanie list nagrań i głosów do szumu babble...")
    opcje = dict(typy=TYPY_SZUMU, snr=SNR_TRENING, glosy_babble=GLOSY_BABBLE, ziarno=ZIARNO,
                 przesuniecie=MAKS_PRZESUNIECIE)
    ds = {c: tw.LRWAudio(lrw, slowa, c, p_szum=P_SZUM if AUGMENTACJA and c == "train" else 0.0,
                         augmentacja=AUGMENTACJA and c == "train", **opcje)
          for c in ("train", "val", "test")}
    # Ta sama walidacja, ale każde nagranie ze stałym losowym szumem - wybór epoki uwzględnia odporność na szum.
    ds["val_szum"] = ds["val"].z_szumem("losowy_staly")
    ds["val_przes"] = ds["val"].z_szumem("losowe_przesuniecie")
    dl = {c: torch.utils.data.DataLoader(ds[c], batch_size=BATCH, shuffle=c == "train",
                                         num_workers=WORKERS if c == "train" else 1,
                                         pin_memory=True, drop_last=c == "train", persistent_workers=WORKERS > 0,
                                         worker_init_fn=ziarno_procesu)
          for c in ("train", "val", "val_szum", "val_przes")}
    print(f"{len(slowa)} słów | nagrania: trening {len(ds['train'])}, walidacja {len(ds['val'])}, "
          f"test {len(ds['test'])}")

    model = ModelAudio(len(slowa)).to(dev)
    n_param = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOKI)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    strata = nn.CrossEntropyLoss()
    print(f"Parametry modelu: {n_param / 1e6:.2f} mln, epok: {EPOKI}, paczka: {BATCH}\n")

    hist = tw.trenuj(model, dl["train"], {c: dl[c] for c in dl if c != "train"}, out, EPOKI, opt, sched, scaler,
                     strata, strata, dev, WZNOW)
    tw.zwolnij_procesy(dl)
    czysty, wyniki, przes = tw.test_w_szumie(model, ds["test"], TYPY_SZUMU_TEST, SNR_TEST, PRZESUNIECIA_TEST, BATCH,
                                             WORKERS, dev, strata)

    info = dict(nazwa=NAZWA, karta=karta, slow=len(slowa), nagran_trening=len(ds["train"]),
                nagran_walidacja=len(ds["val"]), parametry_mln=round(n_param / 1e6, 3), paczka=BATCH, lr=LR,
                augmentacja=AUGMENTACJA, p_szum=P_SZUM, snr_trening=list(SNR_TRENING), maks_przesuniecie=MAKS_PRZESUNIECIE,
                ziarno=ZIARNO,
                **tw.info_treningu(hist))
    podsumowanie = tw.raport_testu(czysty, slowa, out, info)
    podsumowanie.update(tw.raport_szumu(wyniki, czysty, out, "Dokładność modelu audio w szumie (test)", TYPY_SZUMU))
    podsumowanie.update(tw.raport_przesuniec(czysty, przes, out, MAKS_PRZESUNIECIE))
    tw.zapisz_podsumowanie(podsumowanie, out)


if __name__ == "__main__":
    main()
