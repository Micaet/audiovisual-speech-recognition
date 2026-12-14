import math
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
import torch.nn as nn
import torchvision

TU = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TU))
from avsr.trening import wspolne as tw
from avsr.trening import wideo_v3 as tv

# ======================= USTAWIENIA =======================
NAZWA = "wideo_transformer_100"
EPOKI = 30
BATCH = 32
LR = 3e-4
WEIGHT_DECAY = 1e-2
ROZGRZEWKA_EPOK = 2
WARSTWY = 2
GLOWY = 8
D_FF = 1024
DROPOUT_TRANSFORMERA = 0.1
WORKERS = 4
AUGMENTACJA = True
WYGLADZANIE_ETYKIET = 0.1
PRZESUNIECIA_TEST = [-6, -4, -2, -1, 1, 2, 4, 6]
ZIARNO = 1664
WZNOW = False
LRW = r"D:\programy_studia\Inżynier\Dane\lrw_npz"
LISTA_SLOW = "slowa_100.txt"
# ==========================================================


class ModelWideoTransformer(nn.Module):
    def __init__(self, n_klas, warstwy=WARSTWY, glowy=GLOWY, d_ff=D_FF, dropout=DROPOUT_TRANSFORMERA, maks_t=29):
        super().__init__()
        self.front2d = nn.Sequential(
            nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(3, 2, 1))
        resnet = torchvision.models.resnet18()
        self.resnet = nn.Sequential(*list(resnet.children())[4:-1])
        self.pozycja = nn.Parameter(torch.randn(1, maks_t, 512) * 0.02)
        # Znacznik granicy słowa dodawany do klatek należących do słowa (w v3: 513. cecha wejścia GRU).
        self.granica = nn.Parameter(torch.zeros(512))
        warstwa = nn.TransformerEncoderLayer(512, glowy, d_ff, dropout, activation="gelu", batch_first=True,
                                             norm_first=True)
        self.transformer = nn.TransformerEncoder(warstwa, warstwy, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(512)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(512, n_klas)

    def obraz(self, x):                         # (B, 1, T, 88, 88) -> (B, T, 512)
        B, T = x.shape[0], x.shape[2]
        x = self.front2d(x.transpose(1, 2).reshape(B * T, 1, x.shape[3], x.shape[4]))
        return self.resnet(x).reshape(B, T, 512)

    def sekwencja(self, x, granice):
        x = self.obraz(x)
        x = x + self.pozycja[:, :x.shape[1]] + granice[..., None].to(x.dtype) * self.granica
        return self.norm(self.transformer(x))

    def cechy(self, x, granice):
        return self.sekwencja(x, granice).mean(1)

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

    ds = {c: tv.LRWDataset(lrw, slowa, c, augmentacja=AUGMENTACJA and c == "train") for c in ("train", "val", "test")}
    ds["val_przes"] = tv.LRWDataset(lrw, slowa, "val", warunek="losowe")
    dl = {c: torch.utils.data.DataLoader(ds[c], batch_size=BATCH, shuffle=c == "train",
                                         num_workers=WORKERS if c == "train" else 1,
                                         pin_memory=True, drop_last=c == "train", persistent_workers=WORKERS > 0)
          for c in ("train", "val", "val_przes")}
    print(f"{len(slowa)} słów | nagrania: trening {len(ds['train'])}, walidacja {len(ds['val'])}, "
          f"test {len(ds['test'])}")

    model = ModelWideoTransformer(len(slowa)).to(dev)
    n_param = sum(p.numel() for p in model.parameters())
    n_transformer = sum(p.numel() for p in model.transformer.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    # lr zmieniany po każdym kroku: liniowa rozgrzewka, potem cosinus do zera.
    kroki, rozgrzewka = EPOKI * len(dl["train"]), ROZGRZEWKA_EPOK * len(dl["train"])

    def mnoznik(k):
        if k < rozgrzewka:
            return (k + 1) / rozgrzewka
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (k - rozgrzewka) / max(1, kroki - rozgrzewka))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, mnoznik)
    opt.register_step_post_hook(lambda *_: sched.step())
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    strata_tr = nn.CrossEntropyLoss(label_smoothing=WYGLADZANIE_ETYKIET)
    strata = nn.CrossEntropyLoss()
    print(f"Parametry modelu: {n_param / 1e6:.1f} mln (Transformer {n_transformer / 1e6:.2f} mln), epok: {EPOKI}, "
          f"paczka: {BATCH}\n")

    hist = tw.trenuj(model, dl["train"], {c: dl[c] for c in dl if c != "train"}, out, EPOKI, opt, sched, scaler,
                     strata_tr, strata, dev, WZNOW)
    tw.zwolnij_procesy(dl)
    w_granice = {"granice_1.5": ("granice", 1.5), "granice_3": ("granice", 3.0), "bez_granic": ("bez_granic", 0)}
    w_przes = {d: ("przesuniecie", d) for d in PRZESUNIECIA_TEST}
    wyniki = tw.test_warunkow(model, ds["test"], [None, *w_przes.values(), *w_granice.values()], BATCH, WORKERS, dev,
                              strata)
    test = wyniki[None]
    info = dict(nazwa=NAZWA, karta=karta, slow=len(slowa), nagran_trening=len(ds["train"]),
                nagran_walidacja=len(ds["val"]), parametry_mln=round(n_param / 1e6, 2),
                parametry_transformera_mln=round(n_transformer / 1e6, 2), warstwy=WARSTWY, glowy=GLOWY, d_ff=D_FF,
                paczka=BATCH, lr=LR, rozgrzewka_epok=ROZGRZEWKA_EPOK, weight_decay=WEIGHT_DECAY,
                augmentacja=AUGMENTACJA, maks_maska_klatek=tv.MAKS_MASKA_KLATEK,
                wygladzanie_etykiet=WYGLADZANIE_ETYKIET, granice_slowa=tv.GRANICE_SLOWA,
                maks_przesuniecie=tv.MAKS_PRZESUNIECIE, zaburzenie_granic=tv.ZABURZENIE_GRANIC, ziarno=ZIARNO,
                **tw.info_treningu(hist))
    podsumowanie = tw.raport_testu(test, slowa, out, info)
    podsumowanie.update({f"test_top1_{k}": round(wyniki[w]["top1"], 4) for k, w in w_granice.items()})
    podsumowanie.update(tw.raport_przesuniec(test, {d: wyniki[w] for d, w in w_przes.items()}, out,
                                             tv.MAKS_PRZESUNIECIE))
    tw.zapisz_podsumowanie(podsumowanie, out)


if __name__ == "__main__":
    main()
