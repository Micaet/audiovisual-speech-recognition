import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

TU = Path(__file__).resolve().parent
sys.path.insert(0, str(TU))
import trening_wspolne as tw
import trening_wideo_v3 as tv
import zaszumianie as zs
from trening_audio import ModelAudio
from trening_audio_resnet1d import ModelAudioResNet1d

# ======================= USTAWIENIA =======================
FUZJA = "cross"                 # "cross" albo "konkatenacja"
BRAMKA = True
AUDIO = "resnet1d"              # klucz z ENKODERY_AUDIO
WIDEO = "v3"                    # klucz z ENKODERY_WIDEO
NAZWA = f"fuzja_{FUZJA}_{AUDIO}_{WIDEO}_100"
EPOKI = 15
BATCH = 64
LR = 3e-4
WEIGHT_DECAY = 1e-2
WORKERS = 4
AUGMENTACJA = True
P_SZUM = 0.5
SNR_TRENING = (-5, 20)
SNR_TEST = [20, 10, 5, 0, -5]
TYPY_SZUMU = ["bialy", "babble"]
TYPY_SZUMU_TEST = ["bialy", "babble", "rozowy"]
GLOSY_BABBLE = 6
P_BEZ_MODALNOSCI = 0.2
MAKS_PRZESUNIECIE = 5
PRZESUNIECIA_TEST = [-6, -4, -2, -1, 1, 2, 4, 6]
ZIARNO = 1664
WZNOW = False
LRW = r"D:\programy_studia\Inżynier\Dane\lrw_npz"
LISTA_SLOW = "slowa_100.txt"
# ==========================================================


def sekwencja_resnet1d(m, x):
    return m.gru(m.sekwencja(x))[0]                             


def sekwencja_spektrogram(m, x):
    return m.cnn(m.mel(x)[:, None]).mean(2).transpose(1, 2)      


def sekwencja_wideo_v3(m, x, granice):
    return m.gru(m.sekwencja(x, granice))[0]                 

ENKODERY_AUDIO = {"resnet1d": (ModelAudioResNet1d, "audio_resnet1d_100_v3", 512, sekwencja_resnet1d),
                  "spektrogram": (ModelAudio, "audio_100_v3", 256, sekwencja_spektrogram)}
ENKODERY_WIDEO = {"v3": (tv.ModelWideo, "wideo_100_v3", 512, sekwencja_wideo_v3)}


class LRWAudioWideo(tw.LRWAudio):
    # Szum, przesunięcia i granice w teście i walidacji są takie same jak w modelach audio i wideo v3.
    def probka(self, i, warunek):
        plik, klasa = self.pliki[i]
        nazwa = Path(plik).name
        d = np.load(plik)
        audio, x = d["audio"].astype(np.float32) / 32768.0, d["video"]
        g = (float(d["poczatek_slowa"]), float(d["koniec_slowa"]))
        T, aug = len(x), self.augmentacja and warunek is None
        rng = np.random.default_rng(zs.ziarno(nazwa, warunek)) if warunek else np.random
        przes, odch, bez_granic, szum = 0, 0.0, False, None
        if aug or warunek == "losowe":
            przes, odch = round(tw.losuj_przesuniecie(g, self.przesuniecie, T, rng)), tv.ZABURZENIE_GRANIC
            bez_granic = aug and rng.uniform() < tv.P_BEZ_GRANIC
            if aug and rng.uniform() < self.p_szum:
                szum = "losowy"
        elif warunek == "losowy_staly":
            szum = warunek
        elif warunek:
            rodzaj, ile = warunek
            if rodzaj == "przesuniecie":
                przes = ile
            elif rodzaj == "granice":
                odch = ile
            elif rodzaj == "bez_granic":
                bez_granic = True
            else:
                szum = warunek

        audio, x = tw.przesun(audio, przes * tw.SPF), tw.przesun(x, przes)
        g = (g[0] + przes, g[1] + przes)
        if szum:
            if szum == "losowy":
                r = np.random.default_rng(np.random.randint(2**31))
                rodzaj, snr = r.choice(self.typy), r.uniform(*self.snr)
            elif szum == "losowy_staly":
                r = np.random.default_rng(zs.ziarno(nazwa, "walidacja"))
                rodzaj, snr = r.choice(self.typy), r.uniform(*self.snr)
            else:
                rodzaj, snr = szum
                r = np.random.default_rng(zs.ziarno(nazwa, rodzaj, snr))
            audio = zs.zaszum(audio, rodzaj, snr, r, g, self.glosy, self.glosy_babble,
                              wyklucz=self.pozycja_glosu.get(i))
        if odch:
            g = tw.zaburz_granice(g, odch, T, rng)
        granice = np.ones(T, np.float32) if bez_granic else tv.maska_slowa(T, *g)

        x = x.astype(np.float32) / 255.0
        if aug:
            dy, dx = np.random.randint(0, 9, 2)
            x = x[:, dy:dy + 88, dx:dx + 88]
            if np.random.rand() < 0.5:
                x = x[:, :, ::-1]
        else:
            x = x[:, 4:92, 4:92]
        x = (x - tv.SREDNIA) / tv.ODCHYLENIE
        if aug and tv.MAKS_MASKA_KLATEK > 0:
            n = np.random.randint(0, tv.MAKS_MASKA_KLATEK + 1)
            s = np.random.randint(0, T - n + 1)
            x[s:s + n] = 0.0
        return (torch.from_numpy(np.ascontiguousarray(audio, np.float32)),
                torch.from_numpy(np.ascontiguousarray(x, np.float32))[None], torch.from_numpy(granice), klasa)


class FuzjaKonkatenacja(nn.Module):
    def __init__(self, n_klas, d=512):
        super().__init__()
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(2 * d, n_klas)

    def forward(self, V, A):
        return self.fc(self.drop(torch.cat([V.mean(1), A.mean(1)], 1)))


class FuzjaCross(nn.Module):
    def __init__(self, n_klas, bramka=True, d=512, glowy=8):
        super().__init__()
        self.bramka = bramka
        self.v_pyta_a = nn.MultiheadAttention(d, glowy, dropout=0.1, batch_first=True)
        self.a_pyta_v = nn.MultiheadAttention(d, glowy, dropout=0.1, batch_first=True)
        self.norm_v = nn.LayerNorm(d)
        self.norm_a = nn.LayerNorm(d)
        if bramka:
            # Na starcie g = sigmoid(-3) ~ 0,05: model zaczyna prawie jak konkatenacja.
            self.g = nn.Linear(2 * d, 2)
            nn.init.zeros_(self.g.weight)
            nn.init.constant_(self.g.bias, -3.0)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(2 * d, n_klas)

    def forward(self, V, A):                     # V, A: (B, 29, 512)
        v_z_a, _ = self.v_pyta_a(V, A, A, need_weights=False)
        a_z_v, _ = self.a_pyta_v(A, V, V, need_weights=False)
        if self.bramka:
            g = torch.sigmoid(self.g(torch.cat([V.mean(1), A.mean(1)], 1)))
            v_z_a, a_z_v = g[:, 0, None, None] * v_z_a, g[:, 1, None, None] * a_z_v
        V = self.norm_v(V + v_z_a)
        A = self.norm_a(A + a_z_v)
        return self.fc(self.drop(torch.cat([V.mean(1), A.mean(1)], 1)))


class ModelAV(nn.Module):
    def __init__(self, n_klas, audio, wideo, fuzja, p_bez_modalnosci=0.0, d=512):
        super().__init__()
        klasa_a, _, d_a, self.sekwencja_a = ENKODERY_AUDIO[audio]
        klasa_v, _, d_v, self.sekwencja_v = ENKODERY_WIDEO[wideo]
        self.audio, self.wideo = klasa_a(n_klas), klasa_v(n_klas)
        for p in [*self.audio.parameters(), *self.wideo.parameters()]:
            p.requires_grad_(False)
        # Fuzja działa na wektorach długości d; enkoder o innym wymiarze dostaje warstwę liniową.
        self.rzut_a = nn.Linear(d_a, d) if d_a != d else nn.Identity()
        self.rzut_v = nn.Linear(d_v, d) if d_v != d else nn.Identity()
        self.fuzja = fuzja
        self.p_bez = p_bez_modalnosci

    # Enkodery zawsze w trybie eval (BatchNorm i dropout jak po ich treningu).
    def train(self, tryb=True):
        super().train(tryb)
        self.audio.eval()
        self.wideo.eval()
        return self

    def forward(self, audio, video, granice):
        with torch.no_grad():
            A = self.sekwencja_a(self.audio, audio)
            V = self.sekwencja_v(self.wideo, video, granice)
        A, V = self.rzut_a(A), self.rzut_v(V)
        if self.training and self.p_bez:
            los = torch.rand(len(A), device=A.device)
            A = A * (los >= self.p_bez / 2)[:, None, None]
            V = V * ((los < self.p_bez / 2) | (los >= self.p_bez))[:, None, None]
        return self.fuzja(V, A)


def nowa_fuzja(n_klas):
    if FUZJA == "cross":
        return FuzjaCross(n_klas, BRAMKA)
    if FUZJA == "konkatenacja":
        return FuzjaKonkatenacja(n_klas)
    raise ValueError(f"Nieznana fuzja: {FUZJA}")


def main():
    tw.ustaw_ziarno(ZIARNO)
    dev, karta = tw.urzadzenie()
    lrw = tw.folder_lrw(TU, LRW)
    slowa = tw.wczytaj_slowa(lrw, LISTA_SLOW)
    out = TU / "wyniki" / NAZWA
    if (out / "model_ostatni.pt").exists() and not WZNOW:
        raise SystemExit(f"{out} zawiera już trening. Zmień NAZWA albo ustaw WZNOW = True.")
    folder_a, folder_v = ENKODERY_AUDIO[AUDIO][1], ENKODERY_WIDEO[WIDEO][1]
    wagi = {"audio": TU / "wyniki" / folder_a / "model_najlepszy.pt",
            "wideo": TU / "wyniki" / folder_v / "model_najlepszy.pt"}
    for p in wagi.values():
        if not p.exists():
            raise SystemExit(f"Brak wag enkodera: {p}")
    out.mkdir(parents=True, exist_ok=True)
    tw.zapisz_slowa(slowa, out)

    print("Wczytywanie list nagrań i głosów do szumu babble...")
    opcje = dict(typy=TYPY_SZUMU, snr=SNR_TRENING, glosy_babble=GLOSY_BABBLE, ziarno=ZIARNO,
                 przesuniecie=MAKS_PRZESUNIECIE)
    ds = {c: LRWAudioWideo(lrw, slowa, c, p_szum=P_SZUM if AUGMENTACJA and c == "train" else 0.0,
                           augmentacja=AUGMENTACJA and c == "train", **opcje)
          for c in ("train", "val", "test")}
    ds["val_szum"] = ds["val"].z_szumem("losowy_staly")
    ds["val_przes"] = ds["val"].z_szumem("losowe")
    dl = {c: torch.utils.data.DataLoader(ds[c], batch_size=BATCH, shuffle=c == "train",
                                         num_workers=WORKERS if c == "train" else 1,
                                         pin_memory=True, drop_last=c == "train", persistent_workers=WORKERS > 0)
          for c in ("train", "val", "val_szum", "val_przes")}
    print(f"{len(slowa)} słów | nagrania: trening {len(ds['train'])}, walidacja {len(ds['val'])}, "
          f"test {len(ds['test'])}")

    model = ModelAV(len(slowa), AUDIO, WIDEO, nowa_fuzja(len(slowa)), P_BEZ_MODALNOSCI)
    model.audio.load_state_dict(torch.load(wagi["audio"], map_location="cpu"))
    model.wideo.load_state_dict(torch.load(wagi["wideo"], map_location="cpu"))
    model.to(dev)
    uczone = [p for p in model.parameters() if p.requires_grad]
    n_param, n_uczone = sum(p.numel() for p in model.parameters()), sum(p.numel() for p in uczone)
    opt = torch.optim.AdamW(uczone, lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOKI)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    strata = nn.CrossEntropyLoss()
    print(f"Parametry: {n_param / 1e6:.1f} mln, uczone (fuzja): {n_uczone / 1e6:.2f} mln, epok: {EPOKI}, "
          f"paczka: {BATCH}\n")

    hist = tw.trenuj(model, dl["train"], {c: dl[c] for c in dl if c != "train"}, out, EPOKI, opt, sched, scaler,
                     strata, strata, dev, WZNOW)
    tw.zwolnij_procesy(dl)
    szumy = [(r, s) for r in TYPY_SZUMU_TEST for s in SNR_TEST]
    w_przes = {d: ("przesuniecie", d) for d in PRZESUNIECIA_TEST}
    w_granice = {"granice_1.5": ("granice", 1.5), "granice_3": ("granice", 3.0), "bez_granic": ("bez_granic", 0)}
    wyniki = tw.test_warunkow(model, ds["test"], [None, *szumy, *w_przes.values(), *w_granice.values()], BATCH,
                              WORKERS, dev, strata)
    test = wyniki[None]

    info = dict(nazwa=NAZWA, karta=karta, slow=len(slowa), nagran_trening=len(ds["train"]),
                nagran_walidacja=len(ds["val"]), fuzja=FUZJA, bramka=BRAMKA and FUZJA == "cross",
                audio=folder_a, wideo=folder_v, parametry_mln=round(n_param / 1e6, 2), parametry_uczone_mln=round(n_uczone / 1e6, 3),
                paczka=BATCH, lr=LR, weight_decay=WEIGHT_DECAY, augmentacja=AUGMENTACJA, p_szum=P_SZUM,
                snr_trening=list(SNR_TRENING), p_bez_modalnosci=P_BEZ_MODALNOSCI,
                maks_przesuniecie=MAKS_PRZESUNIECIE, ziarno=ZIARNO, **tw.info_treningu(hist))
    podsumowanie = tw.raport_testu(test, slowa, out, info)
    podsumowanie.update(tw.raport_szumu({w: wyniki[w] for w in szumy}, test, out,
                                        "Dokładność fuzji audio-wideo w szumie (test)", TYPY_SZUMU))
    podsumowanie.update(tw.raport_przesuniec(test, {d: wyniki[w] for d, w in w_przes.items()}, out,
                                             MAKS_PRZESUNIECIE))
    podsumowanie.update({f"test_top1_{k}": round(wyniki[w]["top1"], 4) for k, w in w_granice.items()})
    tw.zapisz_podsumowanie(podsumowanie, out)


if __name__ == "__main__":
    main()
