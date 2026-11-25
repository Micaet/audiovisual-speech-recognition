import csv
import json
import time
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb

WEWN = [8, 21, 9, 10, 11, 1, 29, 28, 27, 39, 26,   
        34, 32, 36, 31, 2, 13, 18, 14, 16] 
pkty, etykieyty = [], []
TU = Path(__file__).resolve().parent
folder = TU/ "lrw_npz"
out = TU / "wyniki" / "punkty_xgb_100"
out.mkdir(parents=True, exist_ok=True)
slowa = [l.strip() for l in open(folder / "slowa_100.txt", encoding="utf-8") if l.strip()]
plik_cache = TU / "punkty_100.npz"
def raport_testu(w, slowa, out, info):
    """Statystyki i wykresy z testu najlepszego modelu."""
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

    # macierz pomyłek (znormalizowana wierszami)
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

    # słowa o najniższej i najwyższej czułości
    kol = np.argsort(czulosc)
    n = min(15, K // 2)
    wyb = np.concatenate([kol[:n], kol[-n:]])
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(wyb) + 1.5))
    ax.barh(range(len(wyb)), 100 * czulosc[wyb], color=["#c0504d"] * n + ["#4f81bd"] * n)
    ax.set_yticks(range(len(wyb)), [slowa[k] for k in wyb], fontsize=8)
    ax.axvline(100 * czulosc.mean(), color="k", ls="--", lw=1, label=f"średnia czułość {czulosc.mean():.1%}")
    ax.set(title=f"{n} słów o najniższej i {n} o najwyższej czułości (test)", xlabel="czułość", xlim=(0, 100))
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "czulosc_slow.png", dpi=150)
    plt.close(fig)

    # pewność modelu przy trafieniach i pomyłkach
    ok = w["pred"] == w["praw"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(w["pewn"][ok], bins=20, range=(0, 1), alpha=0.7, label="trafienia")
    ax.hist(w["pewn"][~ok], bins=20, range=(0, 1), alpha=0.7, label="pomyłki")
    ax.set(title="Pewność modelu (największe prawdopodobieństwo)", xlabel="pewność", ylabel="liczba nagrań")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "pewnosc.png", dpi=150)
    plt.close(fig)

    wyniki = dict(info, test_nagran=len(ok), test_strata=round(w["strata"], 4), test_top1=round(w["top1"], 4),
                  test_top5=round(w["top5"], 4), test_WER=round(1 - w["top1"], 4),
                  test_czulosc_makro=round(float(czulosc.mean()), 4),
                  test_precyzja_makro=round(float(precyzja.mean()), 4), test_F1_makro=round(float(f1.mean()), 4),
                  sr_pewnosc_trafien=round(float(w["pewn"][ok].mean()), 4) if ok.any() else None,
                  sr_pewnosc_pomylek=round(float(w["pewn"][~ok].mean()), 4) if (~ok).any() else None,
                  slowo_najwyzsza_czulosc=slowa[kol[-1]], slowo_najnizsza_czulosc=slowa[kol[0]],
                  najczestsza_pomylka=f"{pomylki[0][1]} -> {pomylki[0][2]} ({pomylki[0][0]}x)" if pomylki else None)
    (out / "podsumowanie.json").write_text(json.dumps(wyniki, indent=2, ensure_ascii=False), encoding="utf-8")
    tekst = "\n".join(f"{k:28s} {v}" for k, v in wyniki.items())
    (out / "podsumowanie.txt").write_text(tekst + "\n", encoding="utf-8")
    print("\n" + tekst)

def pole(X, kontur):
    """Pole wielokąta w każdej klatce: (N, 29)."""
    x, y = X[:, :, kontur, 0], X[:, :, kontur, 1]
    return 0.5 * np.abs((x * np.roll(y, -1, axis=2) - np.roll(x, -1, axis=2) * y).sum(axis=2))

def wczytaj_czesc(czesc):
    pkty, etykiety = [], []
    for i, w in enumerate(slowa):
        for plik in sorted((folder / w / czesc).glob("*.npz")):
            pkty.append(np.load(plik)["usta_pkt"])
            etykiety.append(i)
    return np.stack(pkty), np.array(etykiety)

if plik_cache.exists():
    d = np.load(plik_cache)
    X_tr, y_tr = d["X_tr"], d["y_tr"]
    X_val, y_val = d["X_val"], d["y_val"]
    X_te, y_te = d["X_te"], d["y_te"]
    print("Wczytano punkty z", plik_cache)
else:
    X_tr, y_tr = wczytaj_czesc("train")
    X_val, y_val = wczytaj_czesc("val")
    X_te, y_te = wczytaj_czesc("test")
    np.savez(plik_cache, X_tr=X_tr, y_tr=y_tr, X_val=X_val, y_val=y_val, X_te=X_te, y_te=y_te)
    print("Zapisano punkty do", plik_cache)

def cechy(X):
    """Z punktów (N, 29, 40, 2) robi tabelę cech: jeden wiersz na nagranie."""
    krzywe = {
        "otwarcie_zewn":  X[:, :, 3, 1] - X[:, :, 0, 1],    # dolna - górna warga, brzeg zewnętrzny
        "otwarcie_wewn":  X[:, :, 2, 1] - X[:, :, 1, 1],    # dolna - górna warga, brzeg wewnętrzny
        "szerokosc_zewn": X[:, :, 25, 0] - X[:, :, 7, 0],   # prawy - lewy kącik, zewnętrzny
        "szerokosc_wewn": X[:, :, 26, 0] - X[:, :, 8, 0],   # prawy - lewy kącik, wewnętrzny
        "pole_wewn" : pole(X,WEWN), #Pole otwarcia ust
        "proporcja_wewn": (X[:, :, 2, 1] - X[:, :, 1, 1]) / (X[:, :, 26, 0] - X[:, :, 8, 0] + 1e-6), # proporcja szerokosci
        "grubosc_gornej": X[:, :, 1, 1] - X[:, :, 0, 1],    # wewn. - zewn. brzeg górnej wargi
        "grubosc_dolnej": X[:, :, 3, 1] - X[:, :, 2, 1],    # zewn. - wewn. brzeg dolnej wargi
    }
    for nazwa in list(krzywe):
        krzywe[nazwa + "_predkosc"] = np.diff(krzywe[nazwa], axis=1, prepend=krzywe[nazwa][:, :1])
    kolumny = {}
    for nazwa, k in krzywe.items():                          
        for t in range(k.shape[1]):
            kolumny[f"{nazwa}_k{t:02d}"] = k[:, t]
        kolumny[f"{nazwa}_srednia"] = k.mean(axis=1)  
        kolumny[f"{nazwa}_min"] = k.min(axis=1)
        kolumny[f"{nazwa}_max"] = k.max(axis=1)
        kolumny[f"{nazwa}_odch"] = k.std(axis=1)
        kolumny[f"{nazwa}_klatka_max"] = k.argmax(axis=1) 
        kolumny[f"{nazwa}_klatka_min"] = k.argmin(axis=1)         
    return pd.DataFrame(kolumny)

F_tr, F_val, F_te = cechy(X_tr), cechy(X_val), cechy(X_te)
###F_tr, y_tr = F_tr[::10], y_tr[::10]
model = xgb.XGBClassifier(n_estimators=1000, max_depth=6, learning_rate=0.1,
                          tree_method="hist", device="cuda", early_stopping_rounds=30,random_state=1664, eval_metric=["mlogloss", "merror"])
t0 = time.time()

model.fit(F_tr, y_tr, eval_set=[(F_tr[::10], y_tr[::10]), (F_val, y_val)], verbose=50)
czas = time.time() - t0
model.save_model(out / "model.json")
h = model.evals_result()
p = model.predict_proba(F_te)                     
top = np.argsort(-p, axis=1)[:, :5]
w = dict(pred=top[:, 0], praw=y_te, pewn=p.max(axis=1),
         top1=(top[:, 0] == y_te).mean(),
         top5=(top == y_te[:, None]).any(axis=1).mean(),
         strata=float(-np.log(p[np.arange(len(y_te)), y_te] + 1e-12).mean()))
info = dict(nazwa="punkty_xgb_100", slow=len(slowa), nagran_trening=len(F_tr), liczba_cech=F_tr.shape[1],
            max_depth=6, learning_rate=0.1, najlepsza_runda=model.best_iteration,
            liczba_drzew=(model.best_iteration + 1) * len(slowa),
            walidacja_top1=round(1 - h["validation_1"]["merror"][model.best_iteration], 4),
            czas_treningu_min=round(czas / 60, 2))
podsumowanie = raport_testu(w, slowa, out, info)

