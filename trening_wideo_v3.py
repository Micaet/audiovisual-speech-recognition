"""
Trening modelu wideo 1 (splot 3D + ResNet-18 + BiGRU).

Ustawienia są w bloku USTAWIENIA poniżej. Wyniki trafiają do wyniki\\<NAZWA>\\:
  - historia.csv          - po każdej epoce: strata, dokładność top-1/top-5 (trening i walidacja), lr, czas, pamięć
  - wykres_nauki.png      - odświeżany po każdej epoce (strata, dokładność, top-5, lr)
  - model_najlepszy.pt    - wagi z najlepszą dokładnością walidacji
  - model_ostatni.pt      - pełny stan treningu (do wznowienia po przerwaniu: WZNOW = True)
  - po treningu test najlepszego modelu na części test:
      podsumowanie.txt / .json, wyniki_slow.csv (czułość, precyzja, F1 dla każdego słowa),
      najczestsze_pomylki.csv, macierz_pomylek.png, czulosc_slow.png, pewnosc.png
Wymagania: torch i torchvision z CUDA, numpy, matplotlib; trening_wspolne.py w tym samym folderze.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision

TU = Path(__file__).resolve().parent
sys.path.insert(0, str(TU))
import trening_wspolne as tw
import zaszumianie as zs

# ======================= USTAWIENIA =======================
NAZWA = "wideo_100_v3"
EPOKI = 30
BATCH = 32
LR = 3e-4
WEIGHT_DECAY = 1e-2
WORKERS = 4
AUGMENTACJA = True
MAKS_MASKA_KLATEK = 8
WYGLADZANIE_ETYKIET = 0.1
GRANICE_SLOWA = True
# Klatki (40 ms). Granice w LRW są idealne, a w GUI niedokładne - dlatego w treningu są zaburzane, a czasem pomijane.
MAKS_PRZESUNIECIE = 5
ZABURZENIE_GRANIC = 1.5
P_BEZ_GRANIC = 0.1
PRZESUNIECIA_TEST = [-6, -4, -2, -1, 1, 2, 4, 6]
ZIARNO = 1664
WZNOW = False
LRW = "lrw_npz"
LISTA_SLOW = "slowa_100.txt"
# ==========================================================

# Stałe z poprzedniej wersji; nie zostały wyliczone z naszych danych.
SREDNIA, ODCHYLENIE = 0.42, 0.17


# Klatka t to przedział [t, t+1); należy do słowa, jeśli zachodzi na [poczatek, koniec).
def maska_slowa(T, poczatek, koniec):
    t = np.arange(T, dtype=np.float32)
    return ((t + 1 > poczatek) & (t < koniec)).astype(np.float32)


class LRWDataset(torch.utils.data.Dataset):
    def __init__(self, folder, slowa, czesc, augmentacja=False, warunek=None):
        self.augmentacja, self.warunek = augmentacja, warunek
        self.pliki = [(str(p), i) for i, w in enumerate(slowa) for p in sorted((folder / w / czesc).glob("*.npz"))]

    def __len__(self):
        return len(self.pliki)

    def __getitem__(self, i):
        return self.probka(i, self.warunek)

    # warunek: None, "losowe" (stałe dla pliku przesunięcie i zaburzenie granic), ("przesuniecie", klatki),
    # ("granice", odchylenie w klatkach) albo ("bez_granic", 0).
    def probka(self, i, warunek):
        plik, klasa = self.pliki[i]
        d = np.load(plik)
        x, g = d["video"], (float(d["poczatek_slowa"]), float(d["koniec_slowa"]))      # (29, 96, 96)
        T, przes, odch, bez_granic = len(x), 0, 0.0, not GRANICE_SLOWA
        rng = np.random.default_rng(zs.ziarno(Path(plik).name, warunek)) if warunek else np.random
        if self.augmentacja or warunek == "losowe":
            przes, odch = round(tw.losuj_przesuniecie(g, MAKS_PRZESUNIECIE, T, rng)), ZABURZENIE_GRANIC
            bez_granic = bez_granic or (self.augmentacja and rng.uniform() < P_BEZ_GRANIC)
        elif warunek:
            rodzaj, ile = warunek
            przes = ile if rodzaj == "przesuniecie" else 0
            odch = ile if rodzaj == "granice" else 0.0
            bez_granic = bez_granic or rodzaj == "bez_granic"
        x = tw.przesun(x, przes).astype(np.float32) / 255.0
        g = (g[0] + przes, g[1] + przes)
        if odch:
            g = tw.zaburz_granice(g, odch, T, rng)
        granice = np.ones(T, np.float32) if bez_granic else maska_slowa(T, *g)
        if self.augmentacja:
            dy, dx = np.random.randint(0, 9, 2)
            x = x[:, dy:dy + 88, dx:dx + 88]
            if np.random.rand() < 0.5:
                x = x[:, :, ::-1]
        else:
            x = x[:, 4:92, 4:92]
        x = (x - SREDNIA) / ODCHYLENIE
        # Maskowanie w czasie: po normalizacji 0 to średnia jasność.
        if self.augmentacja and MAKS_MASKA_KLATEK > 0:
            dl = np.random.randint(0, MAKS_MASKA_KLATEK + 1)
            s = np.random.randint(0, len(x) - dl + 1)
            x = x.copy()
            x[s:s + dl] = 0.0
        return torch.from_numpy(x.copy())[None], torch.from_numpy(granice), klasa


class ModelWideo(nn.Module):
    def __init__(self, n_klas):
        super().__init__()
        self.front3d = nn.Sequential(
            nn.Conv3d(1, 64, (5, 7, 7), stride=(1, 2, 2), padding=(2, 3, 3), bias=False),
            nn.BatchNorm3d(64), nn.ReLU(),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)))
        resnet = torchvision.models.resnet18()
        self.resnet = nn.Sequential(*list(resnet.children())[4:-1])
        # 512 cech obrazu + 1 znacznik granicy słowa na klatkę.
        self.gru = nn.GRU(512 + 1, 256, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(512, n_klas)

    def sekwencja(self, x, granice):           # (B, 1, T, 88, 88)
        B, T = x.shape[0], x.shape[2]
        x = self.front3d(x)                     # (B, 64, T, 22, 22)
        x = x.transpose(1, 2).reshape(B * T, 64, x.shape[3], x.shape[4])
        x = self.resnet(x).reshape(B, T, 512)
        return torch.cat([x, granice[..., None].to(x.dtype)], 2)

    def cechy(self, x, granice):
        x, _ = self.gru(self.sekwencja(x, granice))
        return x.mean(1)

    def forward(self, x, granice):
        return self.fc(self.dropout(self.cechy(x, granice)))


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

    ds = {c: LRWDataset(lrw, slowa, c, augmentacja=AUGMENTACJA and c == "train") for c in ("train", "val", "test")}
    ds["val_przes"] = LRWDataset(lrw, slowa, "val", warunek="losowe")
    dl = {c: torch.utils.data.DataLoader(ds[c], batch_size=BATCH, shuffle=c == "train",
                                         num_workers=WORKERS if c == "train" else 1,
                                         pin_memory=True, drop_last=c == "train", persistent_workers=WORKERS > 0)
          for c in ("train", "val", "val_przes")}
    print(f"{len(slowa)} słów | nagrania: trening {len(ds['train'])}, walidacja {len(ds['val'])}, "
          f"test {len(ds['test'])}")

    model = ModelWideo(len(slowa)).to(dev)
    n_param = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOKI)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    # Wygładzanie etykiet tylko w treningu; walidacja i test na zwykłej stracie (porównywalność ze starym przebiegiem).
    strata_tr = nn.CrossEntropyLoss(label_smoothing=WYGLADZANIE_ETYKIET)
    strata = nn.CrossEntropyLoss()
    print(f"Parametry modelu: {n_param / 1e6:.1f} mln, epok: {EPOKI}, paczka: {BATCH}\n")

    hist = tw.trenuj(model, dl["train"], {c: dl[c] for c in dl if c != "train"}, out, EPOKI, opt, sched, scaler,
                     strata_tr, strata, dev, WZNOW)
    tw.zwolnij_procesy(dl)
    w_granice = {"granice_1.5": ("granice", 1.5), "granice_3": ("granice", 3.0), "bez_granic": ("bez_granic", 0)}
    w_przes = {d: ("przesuniecie", d) for d in PRZESUNIECIA_TEST}
    wyniki = tw.test_warunkow(model, ds["test"], [None, *w_przes.values(), *w_granice.values()], BATCH, WORKERS, dev,
                              strata)
    test = wyniki[None]
    info = dict(nazwa=NAZWA, karta=karta, slow=len(slowa), nagran_trening=len(ds["train"]),
                nagran_walidacja=len(ds["val"]), parametry_mln=round(n_param / 1e6, 2), paczka=BATCH, lr=LR,
                weight_decay=WEIGHT_DECAY, augmentacja=AUGMENTACJA, maks_maska_klatek=MAKS_MASKA_KLATEK,
                wygladzanie_etykiet=WYGLADZANIE_ETYKIET, granice_slowa=GRANICE_SLOWA,
                maks_przesuniecie=MAKS_PRZESUNIECIE, zaburzenie_granic=ZABURZENIE_GRANIC, ziarno=ZIARNO,
                **tw.info_treningu(hist))
    podsumowanie = tw.raport_testu(test, slowa, out, info)
    podsumowanie.update({f"test_top1_{k}": round(wyniki[w]["top1"], 4) for k, w in w_granice.items()})
    podsumowanie.update(tw.raport_przesuniec(test, {d: wyniki[w] for d, w in w_przes.items()}, out, MAKS_PRZESUNIECIE))
    tw.zapisz_podsumowanie(podsumowanie, out)


if __name__ == "__main__":
    main()
