import csv
import itertools
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import binomtest

TU = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TU))
from avsr.trening import wspolne as tw
from avsr.trening import fuzja as tf

# Analiza wytrenowanych fuzji na teście LRW: szum poniżej zakresu treningu (do -15 dB), udział obrazu
# w fuzji bramkowanej w zależności od SNR, brak jednej modalności i test McNemara między wariantami.
# Wszystkie fuzje liczą się na tych samych nagraniach i tym samym szumie co test w fuzja.py.

# ======================= USTAWIENIA =======================
TYPY_SZUMU = ["bialy", "babble", "rozowy"]
SNR = [20, 10, 5, 0, -5, -10, -15]
WARUNKI_MCNEMARA = [None, *((t, s) for t in TYPY_SZUMU for s in (-5, -10))]
BATCH = 64
WORKERS = 4
ILE_NAGRAN = None  # None = cały test (5000 nagrań); mniej = szybka próba
WYNIKI = "analiza_fuzji"  # folder w wyniki/ albo pełna ścieżka
# ==========================================================

NAZWY_FUZJI = {("bramkowana", False): "bramkowana", ("konkatenacja", False): "konkatenacja",
               ("cross", False): "cross-attention", ("cross", True): "cross-attention z bramką"}
NAZWY_ENKODEROW = {"audio_100_v3": "log-mel CNN", "audio_resnet1d_100_v3": "1D ResNet",
                   "wideo_100_v3": "3D conv + BiGRU", "wideo_transformer_100": "Transformer"}
# Kolor należy do rodzaju fuzji i jest ten sam na każdym wykresie; modele pojedyncze są szare.
KOLORY = {"bramkowana": "#257de0", "konkatenacja": "#f47230", "cross-attention": "#00b894",
          "cross-attention z bramką": "#f2a600", "późna (iloczyn)": "#ee7fac"}
ZNACZNIKI = {"bramkowana": "o", "konkatenacja": "s", "cross-attention": "^", "cross-attention z bramką": "D",
             "późna (iloczyn)": "v"}
KOLORY_SZUMU = {"bialy": "#257de0", "babble": "#f47230", "rozowy": "#00b894"}
SZARY, TEKST = "#666666", "#191919"


class Warunki(torch.utils.data.Dataset):
    def __init__(self, ds, warunki, idx):
        self.ds, self.warunki, self.idx = ds, warunki, idx

    def __len__(self):
        return len(self.idx) * len(self.warunki)

    def __getitem__(self, j):
        k, r = divmod(j, len(self.idx))
        return (*self.ds.probka(int(self.idx[r]), self.warunki[k]), k, r)


def opis_warunku(w):
    return "czysty" if w is None else f"{w[0]}_{w[1]}dB"


def wspolny(rejestr, folder, modul):
    # Zamrożone enkodery są w każdym pliku fuzji; te same wagi liczą się raz na paczkę dla wszystkich fuzji.
    sd = modul.state_dict()
    for i, kandydat in enumerate(rejestr.setdefault(folder, [])):
        ksd = kandydat.state_dict()
        if all(torch.equal(sd[n], ksd[n].to(sd[n].device)) for n in sd):
            return kandydat, folder if i == 0 else f"{folder}#{i}"
    rejestr[folder].append(modul)
    i = len(rejestr[folder]) - 1
    return modul, folder if i == 0 else f"{folder}#{i}"


def wczytaj_fuzje(slowa, dev):
    modele, rejestr = {}, {}
    for f in sorted((TU / "wyniki").glob("fuzja_*")):
        if not (f / "podsumowanie.json").exists() or not (f / "model_najlepszy.pt").exists():
            continue
        p = json.loads((f / "podsumowanie.json").read_text(encoding="utf-8"))
        if "fuzja" not in p:
            continue
        if (f / "slowa.txt").exists() and tw.wczytaj_slowa(f, "slowa.txt") != slowa:
            raise SystemExit(f"{f.name}: inna lista słów niż {tf.LISTA_SLOW}")
        a = next(k for k, v in tf.ENKODERY_AUDIO.items() if v[1] == p["audio"])
        w = next(k for k, v in tf.ENKODERY_WIDEO.items() if v[1] == p["wideo"])
        glowa = {"cross": lambda: tf.FuzjaCross(len(slowa), bool(p.get("bramka"))),
                 "bramkowana": lambda: tf.FuzjaBramkowana(len(slowa)),
                 "konkatenacja": lambda: tf.FuzjaKonkatenacja(len(slowa))}[p["fuzja"]]()
        m = tf.ModelAV(len(slowa), a, w, glowa)
        m.load_state_dict(torch.load(f / "model_najlepszy.pt", map_location="cpu"))
        m.audio, klucz_a = wspolny(rejestr, p["audio"], m.audio)
        m.wideo, klucz_v = wspolny(rejestr, p["wideo"], m.wideo)
        rodzaj = NAZWY_FUZJI[(p["fuzja"], bool(p.get("bramka")))]
        modele[f.name] = dict(model=m.to(dev).eval(), rodzaj=rodzaj, audio=klucz_a, wideo=klucz_v,
                              para=(p["audio"], p["wideo"]))
    return modele


def licz(modele, ds, warunki, idx, dev):
    W, N = len(warunki), len(idx)
    pusta = lambda: np.full((W, N), -1, np.int16)
    wynik = {n: dict(fuzja=pusta(), bez_audio=pusta(), bez_wideo=pusta()) for n in modele}
    bramki = {}
    audio_sam, wideo_sam, pozna = {}, {}, {}
    y_all = np.full(N, -1, np.int64)
    dl = torch.utils.data.DataLoader(Warunki(ds, warunki, idx), batch_size=BATCH, num_workers=WORKERS,
                                     pin_memory=True)
    t0 = time.time()
    with torch.no_grad():
        for i, (audio, video, granice, y, k, r) in enumerate(dl, 1):
            audio, video, granice = (t.to(dev, non_blocking=True) for t in (audio, video, granice))
            k, r = k.numpy(), r.numpy()
            y_all[r] = y.numpy()
            pam_a, pam_v = {}, {}
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                for nazwa, o in modele.items():
                    m = o["model"]
                    if o["audio"] not in pam_a:
                        with torch.autocast(dev, enabled=False):
                            A = m.sekwencja_a(m.audio, audio.float())
                        pam_a[o["audio"]] = (A, m.audio.fc(A.mean(1)).float())
                    if o["wideo"] not in pam_v:
                        V = m.sekwencja_v(m.wideo, video, granice)
                        pam_v[o["wideo"]] = (V, m.wideo.fc(V.mean(1)).float())
                    (A, la), (V, lv) = pam_a[o["audio"]], pam_v[o["wideo"]]
                    A, V = m.rzut_a(A), m.rzut_v(V)
                    wynik[nazwa]["fuzja"][k, r] = m.fuzja(V, A).argmax(1).cpu().numpy()
                    g = getattr(m.fuzja, "zapis", {}).get("bramka")
                    if g is not None:
                        bramki.setdefault(nazwa, np.zeros((W, N, 2), np.float32))[k, r] = g.float().cpu().numpy()
                    # Brak modalności tak jak w treningu: zera w miejscu cech po rzutowaniu.
                    wynik[nazwa]["bez_audio"][k, r] = m.fuzja(V, torch.zeros_like(A)).argmax(1).cpu().numpy()
                    wynik[nazwa]["bez_wideo"][k, r] = m.fuzja(torch.zeros_like(V), A).argmax(1).cpu().numpy()
                    for slownik, klucz, logity in ((audio_sam, o["audio"], la), (wideo_sam, o["wideo"], lv)):
                        slownik.setdefault(klucz, pusta())[k, r] = logity.argmax(1).cpu().numpy()
                    para = (o["audio"], o["wideo"])
                    pozna.setdefault(para, pusta())[k, r] = \
                        (la.log_softmax(1) + lv.log_softmax(1)).argmax(1).cpu().numpy()
            if i % 100 == 0 or i == len(dl):
                print(f"    [{i}/{len(dl)}] {time.time() - t0:.0f} s", flush=True)
    return y_all, wynik, bramki, audio_sam, wideo_sam, pozna


def mcnemar(a, b, y):
    # Dokładny test McNemara: liczą się tylko nagrania, na których modele się różnią.
    tylko_a = int(((a == y) & (b != y)).sum())
    tylko_b = int(((a != y) & (b == y)).sum())
    n = tylko_a + tylko_b
    return tylko_a, tylko_b, 1.0 if n == 0 else binomtest(min(tylko_a, tylko_b), n, 0.5).pvalue


def holm(p):
    p = np.asarray(p, float)
    kolejnosc = np.argsort(p)
    poprawione = np.empty_like(p)
    biezace = 0.0
    for j, i in enumerate(kolejnosc):
        biezace = max(biezace, min(1.0, (len(p) - j) * p[i]))
        poprawione[i] = biezace
    return poprawione


def styl_osi(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEKST, labelsize=9)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def wykres_snr(out, nazwa_pary, serie, odniesienia):
    # serie: rodzaj -> {typ: [trafność dla "czysty", 20, ..., -15]}; odniesienia: etykieta -> to samo.
    x = np.arange(len(SNR) + 1)
    etykiety = ["czysty", *map(str, SNR)]
    fig, osie = plt.subplots(1, len(TYPY_SZUMU), figsize=(13, 4.2), sharey=True)
    for ax, typ in zip(osie, TYPY_SZUMU):
        poza = SNR.index(min(tf.SNR_TRENING)) + 1
        ax.axvspan(poza + 0.5, len(x) - 0.5, color="#f3f3f3", zorder=0)
        ax.text(len(x) - 0.62, 50, "poza zakresem treningu", ha="center", va="center", rotation=90, fontsize=8,
                color=SZARY)
        for etykieta, (wart, styl) in odniesienia.items():
            ax.plot(x, 100 * np.array(wart[typ]), color=SZARY, linestyle=styl, linewidth=1.5, label=etykieta)
        for rodzaj, wart in serie.items():
            ax.plot(x, 100 * np.array(wart[typ]), color=KOLORY[rodzaj], marker=ZNACZNIKI[rodzaj], markersize=5,
                    linewidth=2, label=rodzaj)
        ax.set_xticks(x, etykiety)
        ax.set_xlabel("SNR [dB]", color=TEKST, fontsize=9)
        ax.set_title(tw.NAZWY_SZUMU[typ], color=TEKST, fontsize=11)
        ax.set_ylim(0, 101)
        styl_osi(ax)
    osie[0].set_ylabel("trafność top-1 [%]", color=TEKST, fontsize=9)
    uchwyty, nazwy = osie[0].get_legend_handles_labels()
    fig.legend(uchwyty, nazwy, loc="lower center", ncol=len(nazwy), frameon=False, fontsize=9)
    fig.suptitle(f"Trafność na teście LRW w szumie: {nazwa_pary}", color=TEKST, fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def wykres_udzialu(out, udzialy):
    # udzialy: opis modelu -> {typ: [udział obrazu dla "czysty", 20, ..., -15]}
    x = np.arange(len(SNR) + 1)
    fig, osie = plt.subplots(1, len(udzialy), figsize=(6 * len(udzialy), 4), sharey=True, squeeze=False)
    for ax, (opis, wart) in zip(osie[0], udzialy.items()):
        ax.axhline(50, color="#bdbdbd", linewidth=1, linestyle="--")
        for typ in TYPY_SZUMU:
            ax.plot(x, 100 * np.array(wart[typ]), color=KOLORY_SZUMU[typ], marker="o", markersize=5, linewidth=2,
                    label=tw.NAZWY_SZUMU[typ])
        ax.set_xticks(x, ["czysty", *map(str, SNR)])
        ax.set_xlabel("SNR [dB]", color=TEKST, fontsize=9)
        ax.set_title(opis, color=TEKST, fontsize=10)
        ax.set_ylim(0, 100)
        styl_osi(ax)
    osie[0][0].set_ylabel("udział obrazu w bramce [%]", color=TEKST, fontsize=9)
    uchwyty, nazwy = osie[0][0].get_legend_handles_labels()
    fig.legend(uchwyty, nazwy, loc="lower center", ncol=len(nazwy), frameon=False, fontsize=9)
    fig.suptitle("Fuzja bramkowana: ile model ufa obrazowi przy rosnącym szumie", color=TEKST, fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def wykres_braku(out, wiersze):
    # wiersze: (opis modelu, fuzja bez wideo, sam model audio, fuzja bez audio, sam model wideo) na czystym teście.
    fig, osie = plt.subplots(1, 2, figsize=(13, 0.45 * len(wiersze) + 1.6), sharey=True)
    yy = np.arange(len(wiersze))[::-1]
    for ax, (i_f, i_s, tytul) in zip(osie, ((1, 2, "dostępny tylko dźwięk"), (3, 4, "dostępny tylko obraz"))):
        fuz = np.array([w[i_f] for w in wiersze]) * 100
        sam = np.array([w[i_s] for w in wiersze]) * 100
        for y, a, b in zip(yy, fuz, sam):
            ax.plot([a, b], [y, y], color="#d9d9d9", linewidth=2, zorder=1)
        ax.scatter(sam, yy, color=SZARY, marker="|", s=160, linewidths=2, zorder=2, label="osobny model tej modalności")
        ax.scatter(fuz, yy, color=KOLORY["bramkowana"], s=40, zorder=3, label="fuzja z wyzerowaną drugą modalnością")
        for y, a in zip(yy, fuz):
            ax.text(a, y + 0.22, f"{a:.1f}", ha="center", va="bottom", fontsize=7.5, color=TEKST)
        ax.set_title(tytul, color=TEKST, fontsize=11)
        ax.set_xlabel("trafność top-1 na czystym teście [%]", color=TEKST, fontsize=9)
        lo = min(fuz.min(), sam.min())
        ax.set_xlim(max(0, lo - 5), 100)
        styl_osi(ax)
        ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
        ax.grid(axis="y", visible=False)
    osie[0].set_yticks(yy, [w[0] for w in wiersze])
    uchwyty, nazwy = osie[0].get_legend_handles_labels()
    fig.legend(uchwyty, nazwy, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Fuzja, gdy brakuje jednej modalności", color=TEKST, fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    dev, karta = tw.urzadzenie()
    lrw = tw.folder_lrw(TU, tf.LRW)
    slowa = tw.wczytaj_slowa(lrw, tf.LISTA_SLOW)
    out = TU / "wyniki" / WYNIKI  # pełna ścieżka w WYNIKI zastępuje wyniki/
    out.mkdir(parents=True, exist_ok=True)
    modele = wczytaj_fuzje(slowa, dev)
    if not modele:
        raise SystemExit("Brak fuzji z wagami: wyniki/fuzja_*/model_najlepszy.pt")
    ds = tf.LRWAudioWideo(lrw, slowa, "test", typy=tf.TYPY_SZUMU, snr=tf.SNR_TRENING, glosy_babble=tf.GLOSY_BABBLE,
                          ziarno=tf.ZIARNO, przesuniecie=tf.MAKS_PRZESUNIECIE)
    idx = np.arange(len(ds))
    if ILE_NAGRAN:
        idx = np.sort(np.random.default_rng(tf.ZIARNO).permutation(len(ds))[:ILE_NAGRAN])
    warunki = [None, *((t, s) for t in TYPY_SZUMU for s in SNR)]
    print(f"{karta} | fuzji: {len(modele)} | nagrań: {len(idx)} | warunków: {len(warunki)}", flush=True)
    for nazwa, o in modele.items():
        print(f"    {nazwa}: {o['rodzaj']}, enkodery {o['audio']} + {o['wideo']}")

    y, wynik, bramki, audio_sam, wideo_sam, pozna = licz(modele, ds, warunki, idx, dev)
    trafne = lambda pred: (pred == y[None]).mean(1)
    k_war = {w: i for i, w in enumerate(warunki)}

    def krzywa(tr):
        return {t: [tr[0], *(tr[k_war[(t, s)]] for s in SNR)] for t in TYPY_SZUMU}

    # 1. Trafność w każdym warunku.
    with open(out / "trafnosc_snr.csv", "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f)
        c.writerow(["model", "rodzaj", "audio", "wideo", "warunek", "szum", "snr", "fuzja", "fuzja_bez_wideo",
                    "fuzja_bez_audio", "sam_audio", "sam_wideo", "pozna_iloczyn", "udzial_obrazu", "bramka_v",
                    "bramka_a"])
        for nazwa, o in modele.items():
            tr = {n: trafne(p) for n, p in wynik[nazwa].items()}
            ta, tv = trafne(audio_sam[o["audio"]]), trafne(wideo_sam[o["wideo"]])
            tp = trafne(pozna[(o["audio"], o["wideo"])])
            for k, w in enumerate(warunki):
                g = bramki[nazwa][k].mean(0) if nazwa in bramki else None
                udzial = f"{g[0]:.4f}" if g is not None and o["rodzaj"] == "bramkowana" else ""
                cross_g = [f"{x:.4f}" for x in g] if g is not None and o["rodzaj"] != "bramkowana" else ["", ""]
                c.writerow([nazwa, o["rodzaj"], NAZWY_ENKODEROW[o["para"][0]], NAZWY_ENKODEROW[o["para"][1]],
                            opis_warunku(w), "" if w is None else w[0], "" if w is None else w[1],
                            *(f"{x:.4f}" for x in (tr["fuzja"][k], tr["bez_wideo"][k], tr["bez_audio"][k], ta[k],
                                                   tv[k], tp[k])), udzial, *cross_g])

    # 2. Wykresy trafności dla każdej pary enkoderów.
    pary = sorted({o["para"] for o in modele.values()})
    for para in pary:
        w_parze = {n: o for n, o in modele.items() if o["para"] == para}
        o0 = next(iter(w_parze.values()))
        serie = {o["rodzaj"]: krzywa(trafne(wynik[n]["fuzja"])) for n, o in
                 sorted(w_parze.items(), key=lambda x: list(KOLORY).index(x[1]["rodzaj"]))}
        serie["późna (iloczyn)"] = krzywa(trafne(pozna[(o0["audio"], o0["wideo"])]))
        odniesienia = {f"sam dźwięk ({NAZWY_ENKODEROW[para[0]]})": (krzywa(trafne(audio_sam[o0["audio"]])), "--"),
                       f"sam obraz ({NAZWY_ENKODEROW[para[1]]})": (krzywa(trafne(wideo_sam[o0["wideo"]])), ":")}
        opis = f"{NAZWY_ENKODEROW[para[0]]} + {NAZWY_ENKODEROW[para[1]]}"
        wykres_snr(out / f"wykres_snr_{para[0]}_{para[1]}.png", opis, serie, odniesienia)

    # 3. Udział obrazu w fuzji bramkowanej.
    udzialy = {f"{NAZWY_ENKODEROW[o['para'][0]]} + {NAZWY_ENKODEROW[o['para'][1]]}":
               krzywa(bramki[n][:, :, 0].mean(1)) for n, o in modele.items() if o["rodzaj"] == "bramkowana"}
    if udzialy:
        wykres_udzialu(out / "wykres_udzial_obrazu.png", udzialy)

    # 4. Brak jednej modalności (czysty test).
    braki = []
    with open(out / "brak_modalnosci.csv", "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f)
        c.writerow(["model", "fuzja_pelna", "fuzja_bez_wideo", "sam_audio", "fuzja_bez_audio", "sam_wideo"])
        for nazwa, o in modele.items():
            r = [trafne(wynik[nazwa][n])[0] for n in ("fuzja", "bez_wideo")] + [trafne(audio_sam[o["audio"]])[0]] + \
                [trafne(wynik[nazwa]["bez_audio"])[0], trafne(wideo_sam[o["wideo"]])[0]]
            c.writerow([nazwa, *(f"{x:.4f}" for x in r)])
            braki.append((f"{o['rodzaj']}\n({NAZWY_ENKODEROW[o['para'][0]]} + {NAZWY_ENKODEROW[o['para'][1]]})",
                          *r[1:]))
    wykres_braku(out / "wykres_brak_modalnosci.png", braki)

    # 5. McNemar: każda para modeli (fuzje, późne fuzje i modele pojedyncze) na tych samych nagraniach,
    # poprawka Holma w obrębie warunku.
    kandydaci = {n: wynik[n]["fuzja"] for n in modele}
    kandydaci.update({f"pozna_iloczyn_{a}_{v}": p for (a, v), p in pozna.items()})
    kandydaci.update({f"sam_{k}": p for k, p in {**audio_sam, **wideo_sam}.items()})
    with open(out / "mcnemar.csv", "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f)
        c.writerow(["warunek", "model_a", "model_b", "trafnosc_a", "trafnosc_b", "tylko_a_dobrze", "tylko_b_dobrze",
                    "p", "p_holm", "istotne_0.05"])
        for w in WARUNKI_MCNEMARA:
            k = k_war[w]
            wiersze = [(a, b, *mcnemar(kandydaci[a][k], kandydaci[b][k], y))
                       for a, b in itertools.combinations(kandydaci, 2)]
            for (a, b, na, nb, p), ph in zip(wiersze, holm([x[-1] for x in wiersze])):
                c.writerow([opis_warunku(w), a, b, f"{(kandydaci[a][k] == y).mean():.4f}",
                            f"{(kandydaci[b][k] == y).mean():.4f}", na, nb, f"{p:.3g}", f"{ph:.3g}",
                            "tak" if ph < 0.05 else "nie"])

    # 6. Zgodność z testem z fuzja.py (te same nagrania i szum) i krótkie podsumowanie.
    linie = [f"Analiza fuzji | {karta} | nagrań testowych: {len(idx)} | warunków: {len(warunki)}", ""]
    for nazwa, o in modele.items():
        tr = trafne(wynik[nazwa]["fuzja"])
        plik = TU / "wyniki" / nazwa / "porownanie_warunkow.csv"
        zgodnosc = ""
        if plik.exists() and ILE_NAGRAN is None:
            jego = {r["warunek"]: float(r["fuzja"]) for r in csv.DictReader(open(plik, encoding="utf-8"))}
            roznice = [abs(jego[opis_warunku(w)] - tr[k]) for k, w in enumerate(warunki) if opis_warunku(w) in jego]
            zgodnosc = f" | maks. różnica z porownanie_warunkow.csv: {100 * max(roznice):.2f} pp"
        linie.append(f"{nazwa}{zgodnosc}")
        linie.append("    " + " | ".join(f"{opis_warunku(w)} {100 * tr[k_war[w]]:.1f}%"
                                         for w in (None, ("babble", -5), ("babble", -10), ("babble", -15))))
    tekst = "\n".join(linie)
    (out / "podsumowanie.txt").write_text(tekst + "\n", encoding="utf-8")
    np.savez_compressed(out / "predykcje_analizy.npz", etykiety=y, nagrania=idx,
                        warunki=np.array([opis_warunku(w) for w in warunki]),
                        **{f"{n}__{r}": p for n, d in wynik.items() for r, p in d.items()},
                        **{f"{n}__bramka": b for n, b in bramki.items()},
                        **{f"pozna_iloczyn_{a}_{v}": p for (a, v), p in pozna.items()},
                        **{f"sam_{k}": p for k, p in {**audio_sam, **wideo_sam}.items()})
    print("\n" + tekst + f"\n\nZapisano w {out}")


if __name__ == "__main__":
    # python avsr/trening/analiza_fuzji.py [liczba nagrań] [folder wyników]
    if len(sys.argv) > 1:
        ILE_NAGRAN = int(sys.argv[1]) or None
    if len(sys.argv) > 2:
        WYNIKI = sys.argv[2]
    main()
