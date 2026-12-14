import csv
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import torch
import torch.nn as nn

TU = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TU))
from avsr.trening import wspolne as tw
from avsr.trening import wideo_v3 as tv
from avsr.trening import wideo_transformer as wt
from avsr import zaszumianie as zs
from avsr.trening.audio_spektrogram import ModelAudio
from avsr.trening.audio_resnet1d import ModelAudioResNet1d

# ======================= USTAWIENIA =======================
FUZJA = "cross"                 
BRAMKA = True
AUDIO = "resnet1d"              
WIDEO = "v3"                  
PRZEBIEGI = [("bramkowana", False, "resnet1d", "v3"), ("bramkowana", False, "spektrogram", "v3"),
             ("konkatenacja", False, "resnet1d", "v3"), ("konkatenacja", False, "spektrogram", "v3"),
             ("cross", True, "resnet1d", "transformer"), ("cross", True, "spektrogram", "transformer"),
             ("cross", False, "resnet1d", "transformer"), ("cross", False, "spektrogram", "transformer"),
             ("bramkowana", False, "resnet1d", "transformer"), ("bramkowana", False, "spektrogram", "transformer"),
             ("konkatenacja", False, "resnet1d", "transformer"), ("konkatenacja", False, "spektrogram", "transformer")]
EPOKI = 20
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


def sekwencja_wideo_transformer(m, x, granice):
    return m.sekwencja(x, granice)                 

ENKODERY_AUDIO = {"resnet1d": (ModelAudioResNet1d, "audio_resnet1d_100_v3", 512, sekwencja_resnet1d),
                  "spektrogram": (ModelAudio, "audio_100_v3", 256, sekwencja_spektrogram)}
ENKODERY_WIDEO = {"v3": (tv.ModelWideo, "wideo_100_v3", 512, sekwencja_wideo_v3),
                  "transformer": (wt.ModelWideoTransformer, "wideo_transformer_100", 512, sekwencja_wideo_transformer)}


class LRWAudioWideo(tw.LRWAudio):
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


class FuzjaBramkowana(nn.Module):
    def __init__(self, n_klas, d=512):
        super().__init__()
        self.w_v = nn.Linear(d, d)
        self.w_a = nn.Linear(d, d)
        self.g = nn.Linear(2 * d, 2)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(d, n_klas)

    def forward(self, V, A):                     
        if A.shape[1] != V.shape[1]:
            A = nn.functional.interpolate(A.transpose(1, 2), size=V.shape[1], mode="linear").transpose(1, 2)
        w = self.g(torch.cat([V, A], 2)).softmax(2)              # (B, 29, 2)
        if not self.training:
            self.zapis = dict(bramka=w.mean(1), bramka_klatki=w[..., 0])
        h = w[..., :1] * torch.tanh(self.w_v(V)) + w[..., 1:] * torch.tanh(self.w_a(A))
        return self.fc(self.drop(h.mean(1)))


class FuzjaCross(nn.Module):
    def __init__(self, n_klas, bramka=True, d=512, glowy=8):
        super().__init__()
        self.bramka = bramka
        self.v_pyta_a = nn.MultiheadAttention(d, glowy, dropout=0.1, batch_first=True)
        self.a_pyta_v = nn.MultiheadAttention(d, glowy, dropout=0.1, batch_first=True)
        self.norm_v = nn.LayerNorm(d)
        self.norm_a = nn.LayerNorm(d)
        if bramka:
            self.g = nn.Linear(2 * d, 2)
            nn.init.zeros_(self.g.weight)
            nn.init.constant_(self.g.bias, -3.0)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(2 * d, n_klas)

    def forward(self, V, A):                    
        v_z_a, wagi = self.v_pyta_a(V, A, A, need_weights=not self.training)
        a_z_v, _ = self.a_pyta_v(A, V, V, need_weights=False)
        g = None
        if self.bramka:
            g = torch.sigmoid(self.g(torch.cat([V.mean(1), A.mean(1)], 1)))
            v_z_a, a_z_v = g[:, 0, None, None] * v_z_a, g[:, 1, None, None] * a_z_v
        if not self.training:
            self.zapis = dict(uwaga=wagi, bramka=g)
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
        self.rzut_a = nn.Linear(d_a, d) if d_a != d else nn.Identity()
        self.rzut_v = nn.Linear(d_v, d) if d_v != d else nn.Identity()
        self.fuzja = fuzja
        self.p_bez = p_bez_modalnosci

    def train(self, tryb=True):
        super().train(tryb)
        self.audio.eval()
        self.wideo.eval()
        return self

    def forward(self, audio, video, granice):
        with torch.no_grad(), torch.autocast(audio.device.type, enabled=False):
            A = self.sekwencja_a(self.audio, audio.float())
        with torch.no_grad():
            V = self.sekwencja_v(self.wideo, video, granice)
            if not self.training:
                self.zapis = dict(audio=self.audio.fc(A.mean(1)), wideo=self.wideo.fc(V.mean(1)))
        A, V = self.rzut_a(A), self.rzut_v(V)
        if self.training and self.p_bez:
            los = torch.rand(len(A), device=A.device)
            A = A * (los >= self.p_bez / 2)[:, None, None]
            V = V * ((los < self.p_bez / 2) | (los >= self.p_bez))[:, None, None]
        return self.fuzja(V, A)


def nowa_fuzja(n_klas):
    if FUZJA == "cross":
        return FuzjaCross(n_klas, BRAMKA)
    if FUZJA == "bramkowana":
        return FuzjaBramkowana(n_klas)
    if FUZJA == "konkatenacja":
        return FuzjaKonkatenacja(n_klas)
    raise ValueError(f"Nieznana fuzja: {FUZJA}")


def nazwa_przebiegu():
    return f"fuzja_{FUZJA}{'_bramka' if FUZJA == 'cross' and BRAMKA else ''}_{AUDIO}_{WIDEO}_100"


def opis(w):
    if w is None:
        return "czysty"
    rodzaj, ile = w
    if rodzaj == "przesuniecie":
        return f"przes_{ile:+d}"
    if rodzaj == "granice":
        return f"granice_{ile}"
    if rodzaj == "bez_granic":
        return rodzaj
    return f"{rodzaj}_{ile}dB"



def test_z_zapisem(model, ds_test, warunki, out, dev, strata):
    dl = torch.utils.data.DataLoader(tw.WarunkiTestu(ds_test, warunki), batch_size=BATCH, num_workers=WORKERS,
                                     pin_memory=True)
    print(f"Test najlepszego modelu: {len(warunki)} wariantów...", flush=True)
    model.eval()
    z = {k: [] for k in ("fuzja", "audio", "wideo", "bramka", "praw", "war")}
    sumy = {}
    with torch.no_grad():
        for i, (*wej, y, k) in enumerate(dl, 1):
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                wy = model(*[t.to(dev, non_blocking=True) for t in wej])
            zf = getattr(model.fuzja, "zapis", {})
            for n, t in (("fuzja", wy), ("audio", model.zapis["audio"]), ("wideo", model.zapis["wideo"]),
                         ("bramka", zf.get("bramka"))):
                if t is not None:
                    z[n].append(t.float().cpu())
            z["praw"].append(y)
            z["war"].append(k)
            for n in ("uwaga", "bramka_klatki"):
                if zf.get(n) is not None:
                    w = zf[n].float().cpu()
                    sumy.setdefault(n, torch.zeros(len(warunki), *w.shape[1:])).index_add_(0, k, w)
            if i % 200 == 0:
                print(f"    [{i}/{len(dl)}]", flush=True)
    z = {n: torch.cat(v) for n, v in z.items() if v}
    praw, war = z["praw"], z["war"]
    pozna = z["audio"].log_softmax(1) + z["wideo"].log_softmax(1)
    wyniki = {w: tw.miary(z["fuzja"][war == k], praw[war == k], strata) for k, w in enumerate(warunki)}

    trafne = lambda L, m: float((L[m].argmax(1) == praw[m]).float().mean())
    pewnosc = lambda L, m: float(L[m].softmax(1).max(1).values.mean())
    modele = (z["fuzja"], z["audio"], z["wideo"], pozna)
    with open(out / "porownanie_warunkow.csv", "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f)
        c.writerow(["warunek", "fuzja", "audio", "wideo", "fuzja_pozna", "pewnosc_fuzja", "pewnosc_audio",
                    "pewnosc_wideo", "pewnosc_pozna", "bramka_v", "bramka_a"])
        for k, w in enumerate(warunki):
            m = war == k
            g = z["bramka"][m].mean(0).tolist() if "bramka" in z else ["", ""]
            c.writerow([opis(w), *(f"{trafne(L, m):.4f}" for L in modele), *(f"{pewnosc(L, m):.4f}" for L in modele),
                        *(f"{x:.4f}" if x != "" else "" for x in g)])
    zapis = dict(warunki=np.array([opis(w) for w in warunki]), etykiety=praw.numpy(), warunek=war.numpy(),
                 logity_fuzja=z["fuzja"].half().numpy(), logity_audio=z["audio"].half().numpy(),
                 logity_wideo=z["wideo"].half().numpy())
    if "bramka" in z:
        zapis["bramka"] = z["bramka"].numpy()
    for n, s in sumy.items():
        zapis[f"{n}_srednia"] = (s / len(ds_test)).numpy()
    np.savez_compressed(out / "predykcje_test.npz", **zapis)
    czyste = war == 0
    dodatki = {f"test_top1_{n}": round(trafne(L, czyste), 4)
               for n, L in (("audio", z["audio"]), ("wideo", z["wideo"]), ("pozna", pozna))}
    if "bramka" in z:
        dodatki.update(sr_bramka_v=round(float(z["bramka"][czyste, 0].mean()), 4),
                       sr_bramka_a=round(float(z["bramka"][czyste, 1].mean()), 4))
    return wyniki, dodatki


def main():
    NAZWA = nazwa_przebiegu()
    tw.ustaw_ziarno(ZIARNO)
    dev, karta = tw.urzadzenie()
    lrw = tw.folder_lrw(TU, LRW)
    slowa = tw.wczytaj_slowa(lrw, LISTA_SLOW)
    out = TU / "wyniki" / NAZWA
    if (out / "model_ostatni.pt").exists() and not WZNOW:
        raise SystemExit(f"{out} zawiera już trening. Usuń folder albo ustaw WZNOW = True.")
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
    wyniki, dodatki = test_z_zapisem(model, ds["test"], [None, *szumy, *w_przes.values(), *w_granice.values()],
                                     out, dev, strata)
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
    podsumowanie.update(dodatki)
    tw.zapisz_podsumowanie(podsumowanie, out)


if __name__ == "__main__":
    if len(sys.argv) == 5:
        FUZJA, BRAMKA, AUDIO, WIDEO = sys.argv[1], sys.argv[2] == "True", sys.argv[3], sys.argv[4]
        main()
    else:
        stany = []
        for p in PRZEBIEGI:
            FUZJA, BRAMKA, AUDIO, WIDEO = p
            nazwa = nazwa_przebiegu()
            if (TU / "wyniki" / nazwa / "podsumowanie.json").exists():
                stany.append((nazwa, "już był, pominięty"))
                continue
            print(f"\n========== {nazwa} ==========\n", flush=True)
            kod = subprocess.run([sys.executable, str(Path(__file__).resolve()), *map(str, p)]).returncode
            stany.append((nazwa, "OK" if kod == 0 else f"BŁĄD (kod {kod})"))
        for nazwa, stan in stany:
            print(f"{nazwa}: {stan}")
