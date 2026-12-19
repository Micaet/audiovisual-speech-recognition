import copy
import csv
import gc
import json
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import torch

from avsr import zaszumianie as zs

SPF = zs.SR // zs.FPS


# Dane leżą w repozytorium albo obok niego (Dane_Czarnecki_Syrkiewicz\lrw_npz). Inny folder z danymi
# podaje się w zmiennej środowiskowej AVSR_DANE, bez zmiany kodu.
def folder_lrw(tu, nazwa):
    kandydaci = [Path(tu) / nazwa, Path(tu).parent / nazwa]
    if os.environ.get("AVSR_DANE"):
        kandydaci.insert(0, Path(os.environ["AVSR_DANE"]) / nazwa)
    for kandydat in kandydaci:
        if kandydat.exists():
            return kandydat
    raise SystemExit(f"Nie znaleziono folderu {nazwa} w: {', '.join(str(k.parent) for k in kandydaci)}. "
                     "Folder z danymi można podać w zmiennej środowiskowej AVSR_DANE.")


def wczytaj_slowa(lrw, lista):
    if lista:
        return [l.strip() for l in open(Path(lrw) / lista, encoding="utf-8") if l.strip()]
    return sorted(p.name for p in Path(lrw).iterdir() if p.is_dir())


def ustaw_ziarno(ziarno):
    random.seed(ziarno)
    np.random.seed(ziarno)
    torch.manual_seed(ziarno)


def urzadzenie():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    karta = torch.cuda.get_device_name(0) if dev == "cuda" else "procesor"
    print("Urządzenie:", karta if dev == "cuda" else "procesor (brak CUDA - trening będzie bardzo wolny!)")
    return dev, karta


def wczytaj_audio(plik):
    d = np.load(plik)
    return d["audio"].astype(np.float32) / 32768.0, (float(d["poczatek_slowa"]), float(d["koniec_slowa"]))


# W LRW słowo zawsze leży na środku klipu, a w GUI środek wyznacza niedokładny detektor - stąd losowe przesunięcia.
# Dodatnie d = później; brzegi klipu są uzupełniane odbiciem lustrzanym. Oś 0: próbki albo klatki.
def przesun(x, d):
    if d == 0:
        return x
    p = abs(d)
    return np.pad(x, [(p, p)] + [(0, 0)] * (x.ndim - 1), mode="reflect")[p - d:p - d + len(x)]


# Przesunięcie w klatkach, ograniczone tak, żeby słowo nie wyszło poza klip.
def losuj_przesuniecie(granice, maks, T, rng):
    return rng.uniform(max(-maks, min(0.0, -granice[0])), min(maks, max(0.0, T - granice[1])))


def zaburz_granice(granice, odch, T, rng):
    a, b = sorted(np.asarray(granice, np.float64) + rng.normal(0, odch, 2))
    return float(np.clip(a, 0, T - 1)), float(np.clip(b, 1, T))


class LRWAudio(torch.utils.data.Dataset):
    def __init__(self, folder, slowa, czesc, p_szum=0.0, typy=("bialy", "babble"), snr=(-5, 20), glosy_babble=6,
                 ziarno=1664, n_glosow=1000, augmentacja=False, przesuniecie=0):
        self.p_szum, self.typy, self.snr, self.glosy_babble = p_szum, list(typy), tuple(snr), glosy_babble
        self.augmentacja, self.przesuniecie = augmentacja, przesuniecie
        self.szum = None
        self.pliki = [(str(p), i) for i, w in enumerate(slowa) for p in sorted((Path(folder) / w / czesc).glob("*.npz"))]
        rng = np.random.default_rng(ziarno)
        wybrane = rng.choice(len(self.pliki), min(n_glosow, len(self.pliki)), replace=False)
        self.glosy = np.stack([wczytaj_audio(self.pliki[k][0])[0] for k in wybrane])
        # numer nagrania -> wiersz w self.glosy, żeby wykluczyć nagranie z jego własnego babble.
        self.pozycja_glosu = {int(k): j for j, k in enumerate(wybrane)}

    def z_szumem(self, szum):
        kopia = copy.copy(self)
        kopia.szum = szum
        return kopia

    def __len__(self):
        return len(self.pliki)

    def __getitem__(self, i):
        return self.probka(i, self.szum)

    def probka(self, i, szum):
        plik, klasa = self.pliki[i]
        x, granice = wczytaj_audio(plik)
        T = len(x) // SPF
        if szum == "losowe_przesuniecie":
            rng = np.random.default_rng(zs.ziarno(Path(plik).name, "przesuniecie"))
            d = losuj_przesuniecie(granice, self.przesuniecie, T, rng)
            return torch.from_numpy(przesun(x, round(d * SPF)).copy()), klasa
        if isinstance(szum, tuple) and szum[0] == "przesuniecie":
            return torch.from_numpy(przesun(x, szum[1] * SPF).copy()), klasa
        if szum is None and self.augmentacja and self.przesuniecie:
            d = round(losuj_przesuniecie(granice, self.przesuniecie, T, np.random) * SPF)
            x = przesun(x, d).copy()
            granice = (granice[0] + d / SPF, granice[1] + d / SPF)
        # "losowy_staly": walidacja w szumie - losowy rodzaj i SNR, ale stały dla danego pliku we wszystkich epokach.
        if szum == "losowy_staly":
            rng = np.random.default_rng(zs.ziarno(Path(plik).name, "walidacja"))
            rodzaj, snr = rng.choice(self.typy), rng.uniform(*self.snr)
        elif szum is not None:
            rodzaj, snr = szum
            rng = np.random.default_rng(zs.ziarno(Path(plik).name, rodzaj, snr))
        elif self.p_szum and np.random.rand() < self.p_szum:
            rng = np.random.default_rng(np.random.randint(2**31))
            rodzaj, snr = rng.choice(self.typy), rng.uniform(*self.snr)
        else:
            return torch.from_numpy(x), klasa
        x = zs.zaszum(x, rodzaj, snr, rng, granice, self.glosy, self.glosy_babble, wyklucz=self.pozycja_glosu.get(i))
        return torch.from_numpy(x), klasa


def jedna_epoka(model, dl, dev, strata, opt=None, scaler=None):
    trening = opt is not None
    model.train(trening)
    suma, top1, top5, n = 0.0, 0, 0, 0
    pred, praw, pewn = [], [], []
    t0 = time.time()
    with torch.set_grad_enabled(trening):
        for i, paczka in enumerate(dl, 1):
            # Ostatni tensor paczki to etykiety, reszta to wejścia modelu (audio: dźwięk, wideo: obraz + maska granic).
            *wej, y = [t.to(dev, non_blocking=True) for t in paczka]
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                out = model(*wej)
                loss = strata(out, y)
            if trening:
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            suma += loss.item() * len(y)
            top = out.topk(min(5, out.shape[1]), 1).indices
            top1 += (top[:, 0] == y).sum().item()
            top5 += (top == y[:, None]).any(1).sum().item()
            n += len(y)
            if not trening:
                p = out.float().softmax(1)
                pred.append(top[:, 0].cpu())
                praw.append(y.cpu())
                pewn.append(p.max(1).values.cpu())
            elif i % 100 == 0:
                t = time.time() - t0
                print(f"    [{i}/{len(dl)}] strata {suma / n:.3f}, dokładność {top1 / n:.1%}, "
                      f"do końca epoki ~{t / i * (len(dl) - i) / 60:.1f} min", flush=True)
    wynik = dict(strata=suma / n, top1=top1 / n, top5=top5 / n)
    if not trening:
        wynik.update(pred=torch.cat(pred).numpy(), praw=torch.cat(praw).numpy(), pewn=torch.cat(pewn).numpy())
    return wynik


NAZWY_WALIDACJI = {"val": "walidacja", "val_szum": "walidacja (szum)", "val_przes": "walidacja (przesunięcie)"}


def wykres_nauki(hist, plik):
    ep = [h["epoka"] for h in hist]
    walidacje = [k[len("top1_"):] for k in hist[0] if k.startswith("top1_") and k != "top1_tr"]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for a, miara, tytul, skala in ((ax[0, 0], "strata", "Strata (entropia krzyżowa)", 1),
                                   (ax[0, 1], "top1", "Dokładność top-1 [%]", 100),
                                   (ax[1, 0], "top5", "Dokładność top-5 [%]", 100)):
        a.plot(ep, [skala * h[f"{miara}_tr"] for h in hist], "o-", label="trening")
        for w in walidacje:
            a.plot(ep, [skala * h[f"{miara}_{w}"] for h in hist], "o-", label=NAZWY_WALIDACJI.get(w, w))
        a.set(title=tytul, xlabel="epoka")
    ax[1, 1].plot(ep, [h["lr"] for h in hist], "o-", color="gray")
    ax[1, 1].set(title="Współczynnik uczenia", xlabel="epoka")
    for a in ax.flat:
        a.grid(alpha=0.3)
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        if a.get_legend_handles_labels()[0]:
            a.legend()
    fig.tight_layout()
    fig.savefig(plik, dpi=120)
    plt.close(fig)


def trenuj(model, dl_tr, walidacje, out, epoki, opt, sched, scaler, strata_tr, strata_ocena, dev, wznow):
    hist, start = [], 0
    if wznow and (out / "model_ostatni.pt").exists():
        st = torch.load(out / "model_ostatni.pt", map_location=dev, weights_only=False)
        for obj, k in ((model, "model"), (opt, "opt"), (sched, "sched"), (scaler, "scaler")):
            obj.load_state_dict(st[k])
        hist, start = st["hist"], st["epoka"] + 1
        print(f"Wznowiono po epoce {start}.")
    for ep in range(start, epoki):
        t0 = time.time()
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        lr = opt.param_groups[0]["lr"]
        print(f"Epoka {ep + 1}/{epoki} (lr {lr:.2e})")
        tr = jedna_epoka(model, dl_tr, dev, strata_tr, opt, scaler)
        t_tr = time.time() - t0
        val = {k: jedna_epoka(model, d, dev, strata_ocena) for k, d in walidacje.items()}
        sched.step()
        h = dict(epoka=ep + 1, lr=lr, strata_tr=tr["strata"], top1_tr=tr["top1"], top5_tr=tr["top5"])
        for k, v in val.items():
            h.update({f"strata_{k}": v["strata"], f"top1_{k}": v["top1"], f"top5_{k}": v["top5"]})
        # Kryterium wyboru najlepszej epoki = średnia top-1 ze wszystkich walidacji.
        h.update(kryterium=float(np.mean([v["top1"] for v in val.values()])), czas_min=(time.time() - t0) / 60,
                 klipy_na_s=len(dl_tr.dataset) / t_tr,
                 pamiec_gb=torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0)
        najlepsza = not hist or h["kryterium"] > max(x["kryterium"] for x in hist)
        hist.append(h)
        if najlepsza:
            torch.save(model.state_dict(), out / "model_najlepszy.pt")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), hist=hist, epoka=ep), out / "model_ostatni.pt")
        with open(out / "historia.csv", "w", newline="", encoding="utf-8") as f:
            c = csv.DictWriter(f, fieldnames=list(h))
            c.writeheader()
            c.writerows(hist)
        wykres_nauki(hist, out / "wykres_nauki.png")
        zostalo = (epoki - ep - 1) * h["czas_min"] / 60
        opis_val = " | ".join(f"{NAZWY_WALIDACJI.get(k, k)} {v['top1']:.1%}" for k, v in val.items())
        print(f"  => strata {h['strata_tr']:.3f} | top-1 trening {h['top1_tr']:.1%} | {opis_val} | "
              f"{h['czas_min']:.1f} min{' | NAJLEPSZY' if najlepsza else ''} | do końca ~{zostalo:.1f} h\n", flush=True)
    # Do testu wracają wagi z najlepszej epoki, nie z ostatniej.
    model.load_state_dict(torch.load(out / "model_najlepszy.pt", map_location=dev))
    return hist


def info_treningu(hist):
    best = max(hist, key=lambda x: x["kryterium"])
    info = dict(epok=len(hist), najlepsza_epoka=best["epoka"], walidacja_top1=round(best["top1_val"], 4),
                walidacja_top5=round(best["top5_val"], 4))
    if "top1_val_szum" in best:
        info["walidacja_szum_top1"] = round(best["top1_val_szum"], 4)
    if "top1_val_przes" in best:
        info["walidacja_przes_top1"] = round(best["top1_val_przes"], 4)
    info.update(trening_top1_ostatnia=round(hist[-1]["top1_tr"], 4),
                sr_czas_epoki_min=round(float(np.mean([x["czas_min"] for x in hist])), 2),
                laczny_czas_h=round(sum(x["czas_min"] for x in hist) / 60, 2),
                max_pamiec_gb=round(max(x["pamiec_gb"] for x in hist), 2))
    return info


def raport_testu(w, slowa, out, info):
    K = len(slowa)
    M = np.zeros((K, K), int)
    np.add.at(M, (w["praw"], w["pred"]), 1)
    tp = np.diag(M)
    czulosc = tp / np.maximum(M.sum(1), 1)
    precyzja = tp / np.maximum(M.sum(0), 1)
    f1 = 2 * precyzja * czulosc / np.maximum(precyzja + czulosc, 1e-9)
    with open(out / "wyniki_slow.csv", "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f)
        c.writerow(["slowo", "nagran", "trafien", "czulosc", "precyzja", "f1"])
        for k in np.argsort(-czulosc):
            c.writerow([slowa[k], M[k].sum(), tp[k], f"{czulosc[k]:.4f}", f"{precyzja[k]:.4f}", f"{f1[k]:.4f}"])
    pomylki = sorted(((M[a, b], slowa[a], slowa[b]) for a in range(K) for b in range(K) if a != b and M[a, b]),
                     reverse=True)
    with open(out / "najczestsze_pomylki.csv", "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f)
        c.writerow(["prawdziwe", "rozpoznane_jako", "ile_razy"])
        c.writerows([(a, b, n) for n, a, b in pomylki[:50]])

    fig, ax = plt.subplots(figsize=(12, 11))
    im = ax.imshow(M / np.maximum(M.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
    if K <= 40:
        ax.set_xticks(range(K), slowa, rotation=90, fontsize=7)
        ax.set_yticks(range(K), slowa, fontsize=7)
    ax.set(title="Macierz pomyłek (test, znormalizowana)", xlabel="rozpoznane słowo", ylabel="prawdziwe słowo")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "macierz_pomylek.png", dpi=150)
    plt.close(fig)

    kol = np.argsort(czulosc)
    n = max(1, min(15, K // 2))
    wyb = np.concatenate([kol[:n], kol[-n:]])
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(wyb) + 1.5))
    ax.barh(range(len(wyb)), 100 * czulosc[wyb], color=["#c0504d"] * n + ["#4f81bd"] * n)
    ax.set_yticks(range(len(wyb)), [slowa[k] for k in wyb], fontsize=8)
    ax.axvline(100 * czulosc.mean(), color="k", ls="--", lw=1, label=f"średnia czułość {czulosc.mean():.1%}")
    ax.set(title=f"{n} słów o najniższej i {n} o najwyższej czułości (test)", xlabel="czułość [%]", xlim=(0, 100))
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "czulosc_slow.png", dpi=150)
    plt.close(fig)

    ok = w["pred"] == w["praw"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(w["pewn"][ok], bins=20, range=(0, 1), alpha=0.7, label="trafienia")
    ax.hist(w["pewn"][~ok], bins=20, range=(0, 1), alpha=0.7, label="pomyłki")
    ax.set(title="Pewność modelu (największe prawdopodobieństwo)", xlabel="pewność", ylabel="liczba nagrań")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "pewnosc.png", dpi=150)
    plt.close(fig)

    return dict(info, test_nagran=len(ok), test_strata=round(w["strata"], 4), test_top1=round(w["top1"], 4),
                test_top5=round(w["top5"], 4), test_WER=round(1 - w["top1"], 4),
                test_czulosc_makro=round(float(czulosc.mean()), 4),
                test_precyzja_makro=round(float(precyzja.mean()), 4), test_F1_makro=round(float(f1.mean()), 4),
                sr_pewnosc_trafien=round(float(w["pewn"][ok].mean()), 4) if ok.any() else None,
                sr_pewnosc_pomylek=round(float(w["pewn"][~ok].mean()), 4) if (~ok).any() else None,
                slowo_najwyzsza_czulosc=slowa[kol[-1]], slowo_najnizsza_czulosc=slowa[kol[0]],
                najczestsza_pomylka=f"{pomylki[0][1]} -> {pomylki[0][2]} ({pomylki[0][0]}x)" if pomylki else None)


NAZWY_SZUMU = {"bialy": "szum biały", "babble": "szum babble", "rozowy": "szum różowy", "brazowy": "szum brązowy"}


# Wszystkie warianty testu (czysto + szumy x SNR) w jednym DataLoaderze. Osobny DataLoader na wariant
# to na Windowsie nowe procesy z ponownym importem torcha przy każdym wariancie. Indeks j -> (wariant k, nagranie i).
class WarunkiTestu(torch.utils.data.Dataset):
    def __init__(self, ds, warunki):
        self.ds, self.warunki = ds, warunki

    def __len__(self):
        return len(self.ds) * len(self.warunki)

    def __getitem__(self, j):
        k, i = divmod(j, len(self.ds))
        return (*self.ds.probka(i, self.warunki[k]), k)


def miary(logity, y, strata):
    top = logity.topk(min(5, logity.shape[1]), 1).indices
    p = logity.softmax(1)
    return dict(strata=strata(logity, y).item(), top1=(top[:, 0] == y).float().mean().item(),
                top5=(top == y[:, None]).any(1).float().mean().item(), pred=top[:, 0].numpy(), praw=y.numpy(),
                pewn=p.max(1).values.numpy())


def test_warunkow(model, ds_test, warunki, batch, workers, dev, strata):
    dl = torch.utils.data.DataLoader(WarunkiTestu(ds_test, warunki), batch_size=batch, num_workers=workers,
                                     pin_memory=True)
    print(f"Test najlepszego modelu: {len(warunki)} wariantów...", flush=True)
    model.eval()
    logity, praw, war = [], [], []
    with torch.no_grad():
        for i, (*wej, y, k) in enumerate(dl, 1):
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                out = model(*[t.to(dev, non_blocking=True) for t in wej])
            logity.append(out.float().cpu())
            praw.append(y)
            war.append(k)
            if i % 200 == 0:
                print(f"    [{i}/{len(dl)}]", flush=True)
    logity, praw, war = torch.cat(logity), torch.cat(praw), torch.cat(war)
    return {w: miary(logity[war == k], praw[war == k], strata) for k, w in enumerate(warunki)}


# Procesy DataLoaderów treningu i walidacji (na Windowsie ok. 1,3 GB pamięci każdy) nie są już potrzebne w teście.
def zwolnij_procesy(dl):
    dl.clear()
    gc.collect()


# Zwraca (czyste nagrania, {(szum, snr): miary}, {przesunięcie w klatkach: miary}).
def test_w_szumie(model, ds_test, typy, snr_lista, przesuniecia, batch, workers, dev, strata):
    szumy = [(r, s) for r in typy for s in snr_lista]
    wyniki = test_warunkow(model, ds_test, [None] + szumy + [("przesuniecie", d) for d in przesuniecia], batch,
                           workers, dev, strata)
    for r, s in szumy:
        print(f"  szum {r:7s} {s:3d} dB: dokładność {wyniki[(r, s)]['top1']:.1%}", flush=True)
    for d in przesuniecia:
        print(f"  przesunięcie {d:+d} klatek: dokładność {wyniki[('przesuniecie', d)]['top1']:.1%}", flush=True)
    print(f"  bez szumu: dokładność {wyniki[None]['top1']:.1%}", flush=True)
    return wyniki[None], {w: wyniki[w] for w in szumy}, {d: wyniki[("przesuniecie", d)] for d in przesuniecia}


def raport_przesuniec(czysty, wyniki, out, maks_w_treningu):
    w = dict(sorted({0: czysty, **wyniki}.items()))
    with open(out / "wyniki_przesuniecia.csv", "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f)
        c.writerow(["przesuniecie_klatki", "przesuniecie_ms", "dokladnosc", "top5", "strata"])
        c.writerows([d, d * 1000 // zs.FPS, f"{m['top1']:.4f}", f"{m['top5']:.4f}", f"{m['strata']:.4f}"]
                    for d, m in w.items())
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.axvspan(-maks_w_treningu, maks_w_treningu, color="gray", alpha=0.12, label="zakres z treningu")
    ax.plot(list(w), [100 * m["top1"] for m in w.values()], "o-")
    ax.set(title="Dokładność a położenie słowa w klipie (test)", xlabel="przesunięcie słowa [klatki po 40 ms]",
           ylabel="dokładność [%]", ylim=(0, 102))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "wykres_przesuniecia.png", dpi=150)
    plt.close(fig)
    return {f"test_top1_przes_{d:+d}": round(m["top1"], 4) for d, m in w.items() if d}


def raport_szumu(wyniki, czysty, out, tytul, typy_treningu=()):
    with open(out / "wyniki_szum.csv", "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f)
        c.writerow(["szum", "snr_db", "w_treningu", "dokladnosc", "top5", "WER", "strata"])
        c.writerow(["brak", "", "", f"{czysty['top1']:.4f}", f"{czysty['top5']:.4f}", f"{1 - czysty['top1']:.4f}",
                    f"{czysty['strata']:.4f}"])
        for (rodzaj, snr), w in wyniki.items():
            c.writerow([rodzaj, snr, "tak" if rodzaj in typy_treningu else "nie", f"{w['top1']:.4f}",
                        f"{w['top5']:.4f}", f"{1 - w['top1']:.4f}", f"{w['strata']:.4f}"])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for rodzaj in dict.fromkeys(r for r, _ in wyniki):
        snr = sorted(s for r, s in wyniki if r == rodzaj)
        nazwa = NAZWY_SZUMU.get(rodzaj, rodzaj) + ("" if rodzaj in typy_treningu else " (nowy)")
        ax.plot(snr, [100 * wyniki[(rodzaj, s)]["top1"] for s in snr], "o-" if rodzaj in typy_treningu else "s--",
                label=nazwa)
    ax.axhline(100 * czysty["top1"], color="k", ls="--", lw=1, label="bez szumu")
    ax.set(title=tytul, xlabel="SNR [dB]", ylabel="dokładność [%]", ylim=(0, 102))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "wykres_snr.png", dpi=150)
    plt.close(fig)
    return {f"test_top1_{r}_{s}dB": round(w["top1"], 4) for (r, s), w in wyniki.items()}


# Lista słów obok wag - GUI i ocena modelu działają wtedy także bez folderu z danymi LRW.
def zapisz_slowa(slowa, out):
    (out / "slowa.txt").write_text("\n".join(slowa) + "\n", encoding="utf-8")


def zapisz_podsumowanie(podsumowanie, out):
    (out / "podsumowanie.json").write_text(json.dumps(podsumowanie, indent=2, ensure_ascii=False), encoding="utf-8")
    tekst = "\n".join(f"{k:28s} {v}" for k, v in podsumowanie.items())
    (out / "podsumowanie.txt").write_text(tekst + "\n", encoding="utf-8")
    print("\n" + tekst)
    print(f"\nWszystko zapisane w {out}")
