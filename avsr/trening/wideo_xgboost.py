import csv
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

TU = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TU))
from avsr.trening import wspolne as tw

plt = tw.plt

NAZWA = "punkty_xgb_100_v3"
LRW = "lrw_npz"
LISTA_SLOW = "slowa_100.txt"
# Po zmianie listy słów trzeba usunąć plik cache albo zmienić jego nazwę.
PLIK_CACHE = "punkty_100_v2.npz"
SKLADOWE_PCA = 10
N_DRZEW = 1500
MAX_DEPTH = 4
SUBSAMPLE = 0.6
COLSAMPLE = 0.2
# Przesunięte kopie treningu: słowo w GUI nie leży idealnie na środku, a granice są niedokładne (wartości w klatkach).
KOPIE = 2
MAKS_PRZESUNIECIE = 5
ZABURZENIE_GRANIC = 1.5
PRZESUNIECIA_TEST = [-6, -4, -2, -1, 1, 2, 4, 6]
LR = 0.1
CIERPLIWOSC = 30
CO_ILE_WYKRES = 10
ZIARNO = 1664

# Wewnętrzny kontur ust w kolejności obchodzenia (wymagane do liczenia pola); pozycje w usta_pkt (0..39).
WEWN = [8, 21, 9, 10, 11, 1, 29, 28, 27, 39, 26,
        34, 32, 36, 31, 2, 13, 18, 14, 16]
PACZKA = 10000


def wczytaj_czesc(folder, slowa, czesc):
    pkty, etykiety, granice = [], [], []
    t0 = t_wydruk = time.time()
    for i, w in enumerate(slowa):
        for plik in sorted((folder / w / czesc).glob("*.npz")):
            d = np.load(plik)
            pkty.append(d["usta_pkt"])
            etykiety.append(i)
            granice.append((float(d["poczatek_slowa"]), float(d["koniec_slowa"])))
        if time.time() - t_wydruk > 5 or i + 1 == len(slowa):
            t_wydruk = time.time()
            s = t_wydruk - t0
            print(f"    {czesc}: słowo [{i + 1}/{len(slowa)}], {len(pkty)} nagrań, {len(pkty) / s:.0f} nagrań/s, "
                  f"zostało ~{s / (i + 1) * (len(slowa) - i - 1) / 60:.1f} min", flush=True)
    return np.stack(pkty), np.array(etykiety), np.array(granice, np.float32)


def wczytaj_dane(folder, slowa, plik_cache):
    if plik_cache.exists():
        print("Wczytywanie punktów z", plik_cache, flush=True)
        d = np.load(plik_cache)
        return {c: (d[f"X_{c}"], d[f"y_{c}"], d[f"g_{c}"]) for c in ("train", "val", "test")}
    print("Brak pliku cache - wczytywanie punktów z plików .npz (tylko za pierwszym razem)", flush=True)
    dane = {c: wczytaj_czesc(folder, slowa, c) for c in ("train", "val", "test")}
    # Zapis pod nazwą tymczasową: przerwanie w trakcie nie zostawi uszkodzonego cache.
    tymczasowy = plik_cache.with_name(plik_cache.stem + "_tymczasowy.npz")
    np.savez(tymczasowy, **{f"{k}_{c}": v for c, (X, y, g) in dane.items() for k, v in zip("Xyg", (X, y, g))})
    tymczasowy.replace(plik_cache)
    print("Zapisano punkty do", plik_cache, flush=True)
    return dane


def dopasuj_pca(X, k):
    F = X.reshape(len(X), X.shape[1], -1)
    n = F.shape[0] * F.shape[1]
    srednia = F.reshape(-1, F.shape[2]).mean(0, dtype=np.float64)
    kow = np.zeros((F.shape[2], F.shape[2]))
    for a in range(0, len(F), PACZKA):
        Z = F[a:a + PACZKA].reshape(-1, F.shape[2]) - srednia
        kow += Z.T @ Z
    wartosci, wektory = np.linalg.eigh(kow / n)
    kol = np.argsort(wartosci)[::-1][:k]
    print(f"PCA kształtu ust: {k} składowych wyjaśnia {wartosci[kol].sum() / wartosci.sum():.1%} wariancji")
    return srednia.astype(np.float32), wektory[:, kol].astype(np.float32)


def rzutuj_pca(X, pca):
    srednia, wektory = pca
    F = X.reshape(len(X), X.shape[1], -1)
    return np.concatenate([(F[a:a + PACZKA] - srednia) @ wektory for a in range(0, len(F), PACZKA)])


def pole(X, kontur):
    x, y = X[:, :, kontur, 0], X[:, :, kontur, 1]
    return 0.5 * np.abs((x * np.roll(y, -1, axis=2) - np.roll(x, -1, axis=2) * y).sum(axis=2))


# Odległości zamiast różnic samych x/y - nie zależą od przechylenia głowy.
def odleglosc(X, a, b):
    return np.linalg.norm(X[:, :, a] - X[:, :, b], axis=-1)


def maska_slowa(granice, T):
    t = np.arange(T, dtype=np.float32)[None]
    m = (t + 1 > granice[:, :1]) & (t < granice[:, 1:])
    # Pusta maska (błędne granice) -> statystyki z całego klipu.
    m[~m.any(1)] = True
    return m


# To samo odbicie na brzegach co tw.przesun, ale każde nagranie może mieć inne przesunięcie (d - liczba albo tablica).
def przesun(X, d):
    T = X.shape[1]
    i = np.abs(np.arange(T)[None] - np.broadcast_to(d, (len(X),))[:, None])
    i = np.where(i > T - 1, 2 * (T - 1) - i, i)
    return X[np.arange(len(X))[:, None], i]


def zaburz(g, odch, T, rng):
    return np.clip(np.sort(g + rng.normal(0, odch, g.shape), 1), 0, T).astype(np.float32)


def losowo_przesun(X, g, rng):
    T = X.shape[1]
    lo = np.maximum(-MAKS_PRZESUNIECIE, np.minimum(0, -g[:, 0]))
    hi = np.minimum(MAKS_PRZESUNIECIE, np.maximum(0, T - g[:, 1]))
    d = np.round(rng.uniform(lo, hi)).astype(int)
    return przesun(X, d), zaburz(g + d[:, None], ZABURZENIE_GRANIC, T, rng)


def cechy(X, granice, pca):
    otwarcie_wewn, szerokosc_wewn = odleglosc(X, 2, 1), odleglosc(X, 26, 8)
    krzywe = {
        "otwarcie_zewn": odleglosc(X, 3, 0),
        "otwarcie_wewn": otwarcie_wewn,
        "szerokosc_zewn": odleglosc(X, 25, 7),
        "szerokosc_wewn": szerokosc_wewn,
        "pole_wewn": pole(X, WEWN),
        "proporcja_wewn": otwarcie_wewn / (szerokosc_wewn + 1e-6),
        "grubosc_gornej": odleglosc(X, 1, 0),
        "grubosc_dolnej": odleglosc(X, 3, 2),
    }
    P = rzutuj_pca(X, pca)
    krzywe.update({f"pca{j}": P[:, :, j] for j in range(P.shape[2])})
    for nazwa in list(krzywe):
        krzywe[nazwa + "_predkosc"] = np.diff(krzywe[nazwa], axis=1, prepend=krzywe[nazwa][:, :1])
    m = maska_slowa(granice, X.shape[1])
    ile = m.sum(1)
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
        sr = np.where(m, k, 0).sum(1) / ile
        kolumny[f"{nazwa}_slowo_srednia"] = sr
        kolumny[f"{nazwa}_slowo_min"] = np.where(m, k, np.inf).min(1)
        kolumny[f"{nazwa}_slowo_max"] = np.where(m, k, -np.inf).max(1)
        kolumny[f"{nazwa}_slowo_odch"] = np.sqrt(np.where(m, (k - sr[:, None]) ** 2, 0).sum(1) / ile)
    return pd.DataFrame({k: np.asarray(v, np.float32) for k, v in kolumny.items()})


def wykres_rund(hist, plik):
    rundy = [h["runda"] for h in hist]
    najl = min(hist, key=lambda h: h["blad"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for a, miara, tytul, skala in ((ax[0], "strata", "Strata (entropia krzyżowa)", 1),
                                   (ax[1], "top1", "Dokładność top-1 [%]", 100)):
        a.plot(rundy, [skala * h[f"{miara}_tr"] for h in hist], label="trening (co 10. nagranie)")
        a.plot(rundy, [skala * h[f"{miara}_val"] for h in hist], label="walidacja")
        a.plot(rundy, [skala * h[f"{miara}_val_przes"] for h in hist], label="walidacja (przesunięcie)")
        a.axvline(najl["runda"], color="k", ls="--", lw=1, label=f"najlepsza runda ({najl['runda']})")
        a.set(title=tytul, xlabel="runda")
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(plik, dpi=120)
    plt.close(fig)


# Runda XGBoosta (100 drzew, po jednym na słowo) jest tu odpowiednikiem epoki sieci.
class Postep(xgb.callback.TrainingCallback):
    def __init__(self, out, rundy, cierpliwosc):
        self.out, self.rundy, self.cierpliwosc = out, rundy, cierpliwosc
        self.hist, self.najlepsza = [], None

    def before_training(self, model):
        self.t0 = self.t_runda = time.time()
        return model

    def after_iteration(self, model, epoch, evals_log):
        # Ostatni zbiór to czysta i przesunięta walidacja razem (po równo), stąd przesunięta = 2 * razem - czysta.
        tr, val, razem = (evals_log[f"validation_{k}"] for k in range(3))
        teraz = time.time()
        h = dict(runda=epoch + 1, strata_tr=tr["mlogloss"][-1], top1_tr=1 - tr["merror"][-1],
                 strata_val=val["mlogloss"][-1], top1_val=1 - val["merror"][-1],
                 strata_val_przes=2 * razem["mlogloss"][-1] - val["mlogloss"][-1],
                 top1_val_przes=1 - 2 * razem["merror"][-1] + val["merror"][-1], blad=razem["merror"][-1], czas_s=teraz - self.t_runda)
        self.t_runda = teraz
        self.hist.append(h)
        nowa = self.najlepsza is None or h["blad"] < self.najlepsza["blad"]
        if nowa:
            self.najlepsza = h
        with open(self.out / "historia.csv", "w" if len(self.hist) == 1 else "a", newline="", encoding="utf-8") as f:
            c = csv.DictWriter(f, fieldnames=list(h))
            if len(self.hist) == 1:
                c.writeheader()
            c.writerow(h)
        if h["runda"] % CO_ILE_WYKRES == 0:
            wykres_rund(self.hist, self.out / "wykres_nauki.png")
        srednio = (teraz - self.t0) / len(self.hist)
        bez_poprawy = h["runda"] - self.najlepsza["runda"]
        stan = "NAJLEPSZY" if nowa else f"bez poprawy {bez_poprawy}/{self.cierpliwosc}"
        # Early stopping zwykle kończy wcześniej, więc czas do ostatniej rundy to górna granica.
        print(f"Runda {h['runda']}/{self.rundy} => strata {h['strata_tr']:.3f} / {h['strata_val']:.3f} | "
              f"top-1 trening {h['top1_tr']:.1%} | walidacja {h['top1_val']:.1%} | przesunięta {h['top1_val_przes']:.1%} | {h['czas_s']:.1f} s | "
              f"koniec najpóźniej za ~{srednio * (self.rundy - h['runda']) / 60:.0f} min | {stan}", flush=True)
        return False

    def after_training(self, model):
        wykres_rund(self.hist, self.out / "wykres_nauki.png")
        n = self.najlepsza
        powod = "early stopping" if len(self.hist) < self.rundy else "osiągnięto limit rund"
        print(f"Koniec uczenia po {len(self.hist)} rundach ({powod}). "
              f"Najlepsza: {n['runda']}, walidacja {n['top1_val']:.1%}, przesunięta {n['top1_val_przes']:.1%}\n", flush=True)
        return model


def main():
    lrw = tw.folder_lrw(TU, LRW)
    slowa = tw.wczytaj_slowa(lrw, LISTA_SLOW)
    out = TU / "wyniki" / NAZWA
    out.mkdir(parents=True, exist_ok=True)
    tw.zapisz_slowa(slowa, out)
    dev, karta = tw.urzadzenie()
    print("[1/4] Wczytywanie danych", flush=True)
    dane = wczytaj_dane(lrw, slowa, TU / PLIK_CACHE)
    (X_tr, y_tr, g_tr), (X_val, y_val, g_val), (X_te, y_te, g_te) = dane["train"], dane["val"], dane["test"]

    print("[2/4] Liczenie cech", flush=True)
    # PCA tylko ze zbioru treningowego (bez wycieku z walidacji i testu).
    pca = dopasuj_pca(X_tr, SKLADOWE_PCA)
    np.savez(out / "pca.npz", srednia=pca[0], wektory=pca[1])
    rng = np.random.default_rng(ZIARNO)
    F_val, F_te = cechy(X_val, g_val, pca), cechy(X_te, g_te, pca)
    F_razem = pd.concat([F_val, cechy(*losowo_przesun(X_val, g_val, np.random.default_rng(ZIARNO + 1)), pca)],
                        ignore_index=True)
    # Jedna tablica wypełniana kolejnymi kopiami: pd.concat zająłby na chwilę dwa razy więcej pamięci.
    M = np.empty((len(X_tr) * (1 + KOPIE), F_val.shape[1]), np.float32)
    for k in range(1 + KOPIE):
        t0 = time.time()
        M[k * len(X_tr):(k + 1) * len(X_tr)] = cechy(*((X_tr, g_tr) if k == 0 else losowo_przesun(X_tr, g_tr, rng)), pca)
        print(f"    trening {'oryginał' if k == 0 else f'kopia {k}/{KOPIE}'}: {time.time() - t0:.0f} s", flush=True)
    F_tr = pd.DataFrame(M, columns=F_val.columns, copy=False)
    y_kopie = np.tile(y_tr, 1 + KOPIE)
    print(f"Cechy: {F_tr.shape[1]}, nagrania: trening {len(F_tr)}, walidacja {len(F_val)}, test {len(F_te)}")

    print("[3/4] Uczenie: przygotowanie danych dla XGBoosta przed pierwszą rundą chwilę trwa", flush=True)
    postep = Postep(out, N_DRZEW, CIERPLIWOSC)
    model = xgb.XGBClassifier(n_estimators=N_DRZEW, max_depth=MAX_DEPTH, learning_rate=LR, tree_method="hist",
                              device=dev, early_stopping_rounds=CIERPLIWOSC, random_state=ZIARNO,
                              subsample=SUBSAMPLE, colsample_bytree=COLSAMPLE,
                              eval_metric=["mlogloss", "merror"], callbacks=[postep])
    t0 = time.time()
    # Early stopping patrzy na ostatni zbiór (walidacja czysta + przesunięta) i ostatnią metrykę (merror).
    model.fit(F_tr, y_kopie, eval_set=[(F_tr[:len(X_tr):10], y_tr[::10]), (F_val, y_val),
                                       (F_razem, np.tile(y_val, 2))], verbose=False)
    czas = time.time() - t0
    model.save_model(out / "model.json")
    print("[4/4] Test najlepszego modelu", flush=True)
    # predict_proba sam używa rund do best_iteration; ostrzeżenie (model na GPU, dane w RAM) jest nieszkodliwe.
    warnings.filterwarnings("ignore", message="(?s).*mismatched devices")

    def ocena(F):
        p = model.predict_proba(F)
        top = np.argsort(-p, axis=1)[:, :5]
        return dict(pred=top[:, 0], praw=y_te, pewn=p.max(axis=1), top1=(top[:, 0] == y_te).mean(),
                    top5=(top == y_te[:, None]).any(axis=1).mean(),
                    strata=float(-np.log(p[np.arange(len(y_te)), y_te] + 1e-12).mean()))

    T, n = X_te.shape[1], len(X_te)
    w = ocena(F_te)
    w_przes = {d: ocena(cechy(przesun(X_te, d), np.clip(g_te + d, 0, T), pca)) for d in PRZESUNIECIA_TEST}
    rng = np.random.default_rng(ZIARNO + 2)
    w_granice = {f"granice_{s:g}": ocena(cechy(X_te, zaburz(g_te, s, T, rng), pca))["top1"] for s in (1.5, 3.0)}
    w_granice["bez_granic"] = ocena(cechy(X_te, np.tile(np.float32([0, T]), (n, 1)), pca))["top1"]
    info = dict(nazwa=NAZWA, karta=karta, slow=len(slowa), nagran_trening=len(X_tr), kopie=KOPIE, liczba_cech=F_tr.shape[1],
                skladowe_pca=SKLADOWE_PCA, max_depth=MAX_DEPTH, learning_rate=LR, subsample=SUBSAMPLE,
                colsample_bytree=COLSAMPLE, maks_przesuniecie=MAKS_PRZESUNIECIE, zaburzenie_granic=ZABURZENIE_GRANIC,
                najlepsza_runda=model.best_iteration + 1,
                liczba_drzew=(model.best_iteration + 1) * len(slowa),
                walidacja_top1=round(postep.najlepsza["top1_val"], 4),
                walidacja_przes_top1=round(postep.najlepsza["top1_val_przes"], 4),
                czas_treningu_min=round(czas / 60, 2))
    podsumowanie = tw.raport_testu(w, slowa, out, info)
    podsumowanie.update({f"test_top1_{k}": round(float(v), 4) for k, v in w_granice.items()})
    podsumowanie.update(tw.raport_przesuniec(w, w_przes, out, MAKS_PRZESUNIECIE))
    tw.zapisz_podsumowanie(podsumowanie, out)


if __name__ == "__main__":
    main()
