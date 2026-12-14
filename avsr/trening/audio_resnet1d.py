import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

TU = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TU))
from avsr.trening import wspolne as tw

NAZWA = "audio_resnet1d_100_v3"
EPOKI = 30
BATCH = 64
LR = 1e-3
WEIGHT_DECAY = 1e-2
WORKERS = 4
AUGMENTACJA = True
P_SZUM = 0.5
SNR_TRENING = (-5, 20)
SNR_TEST = [20, 10, 5, 0, -5]
TYPY_SZUMU = ["bialy", "babble"]
TYPY_SZUMU_TEST = ["bialy", "babble", "rozowy"]
GLOSY_BABBLE = 6
# W klatkach (40 ms): losowe w treningu i stałe w teście.
MAKS_PRZESUNIECIE = 5
PRZESUNIECIA_TEST = [-6, -4, -2, -1, 1, 2, 4, 6]
ZIARNO = 1664
WZNOW = False
LRW = "lrw_npz"
LISTA_SLOW = "slowa_100.txt"


class Blok1d(nn.Module):
    def __init__(self, we, wy, krok):
        super().__init__()
        self.splot = nn.Sequential(
            nn.Conv1d(we, wy, 3, stride=krok, padding=1, bias=False), nn.BatchNorm1d(wy), nn.ReLU(),
            nn.Conv1d(wy, wy, 3, padding=1, bias=False), nn.BatchNorm1d(wy))
        self.skrot = (nn.Identity() if krok == 1 and we == wy else
                      nn.Sequential(nn.Conv1d(we, wy, 1, stride=krok, bias=False), nn.BatchNorm1d(wy)))
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.splot(x) + self.skrot(x))


class ModelAudioResNet1d(nn.Module):
    def __init__(self, n_klas, probki_na_klatke=640):
        super().__init__()
        # Splot 80 próbek (5 ms), krok 4; padding=38 daje długość wyjścia dokładnie N/4 (18 560 -> 4 640).
        self.front = nn.Sequential(nn.Conv1d(1, 64, 80, stride=4, padding=38, bias=False), nn.BatchNorm1d(64),
                                   nn.ReLU())
        warstwy, we = [], 64
        for wy, krok in ((64, 1), (128, 2), (256, 2), (512, 2)):
            warstwy += [Blok1d(we, wy, krok), Blok1d(wy, wy, 1)]
            we = wy
        self.resnet = nn.Sequential(*warstwy)
        # Łączny krok sieci 4*2*2*2 = 32 próbki; 640/32 = 20 -> jeden wektor na klatkę wideo (29 dla LRW).
        self.pool = nn.AvgPool1d(probki_na_klatke // 32)
        self.gru = nn.GRU(512, 256, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(512, n_klas)

    # Sekwencja (B, T, 512) osobno od cechy() - przyda się przy fuzji z cross-attention.
    def sekwencja(self, x):
        # Normalizacja każdego nagrania (już po dodaniu szumu) - model nie zależy od głośności.
        x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-5)
        x = self.resnet(self.front(x[:, None]))
        return self.pool(x).transpose(1, 2)

    def cechy(self, x):
        x, _ = self.gru(self.sekwencja(x))
        return x.mean(1)

    def forward(self, x):
        return self.fc(self.dropout(self.cechy(x)))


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
    ds["val_szum"] = ds["val"].z_szumem("losowy_staly")
    ds["val_przes"] = ds["val"].z_szumem("losowe_przesuniecie")
    dl = {c: torch.utils.data.DataLoader(ds[c], batch_size=BATCH, shuffle=c == "train",
                                         num_workers=WORKERS if c == "train" else 1,
                                         pin_memory=True, drop_last=c == "train", persistent_workers=WORKERS > 0)
          for c in ("train", "val", "val_szum", "val_przes")}
    print(f"{len(slowa)} słów | nagrania: trening {len(ds['train'])}, walidacja {len(ds['val'])}, "
          f"test {len(ds['test'])}")

    model = ModelAudioResNet1d(len(slowa)).to(dev)
    n_param = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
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
                weight_decay=WEIGHT_DECAY, augmentacja=AUGMENTACJA, p_szum=P_SZUM, snr_trening=list(SNR_TRENING),
                maks_przesuniecie=MAKS_PRZESUNIECIE, ziarno=ZIARNO, **tw.info_treningu(hist))
    podsumowanie = tw.raport_testu(czysty, slowa, out, info)
    podsumowanie.update(tw.raport_szumu(wyniki, czysty, out, "Dokładność modelu 1D ResNet w szumie (test)",
                                        TYPY_SZUMU))
    podsumowanie.update(tw.raport_przesuniec(czysty, przes, out, MAKS_PRZESUNIECIE))
    tw.zapisz_podsumowanie(podsumowanie, out)


if __name__ == "__main__":
    main()
