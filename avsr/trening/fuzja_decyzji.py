import csv
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch

TU = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TU))
from avsr.trening import wspolne as tw
from avsr.trening import fuzja as tf

# ======================= USTAWIENIA =======================
AUDIO = ["resnet1d", "spektrogram"]  
WIDEO = ["v3", "transformer"]
REGULY = ["suma", "iloczyn", "entropia"]
ZRODLO = "fuzja_cross_{audio}_{wideo}_100"  
# ==========================================================


def polacz(la, lv, regula):
    la, lv = la.log_softmax(1), lv.log_softmax(1)
    if regula == "suma":
        return torch.logaddexp(la, lv) - math.log(2), None
    if regula == "iloczyn":
        return la + lv, None
    if regula == "entropia":
        h = torch.stack([-(l.exp() * l).sum(1) for l in (lv, la)], 1)
        w = 1 / h.clamp_min(1e-6)
        w = w / w.sum(1, keepdim=True)                           
        return w[:, :1] * lv + w[:, 1:] * la, w
    raise ValueError(f"Nieznana reguła: {regula}")


def main():
    strata = torch.nn.CrossEntropyLoss()
    for wideo, audio in [(w, a) for w in WIDEO for a in AUDIO]:
        zrodlo = TU / "wyniki" / ZRODLO.format(audio=audio, wideo=wideo)
        if not (zrodlo / "predykcje_test.npz").exists():
            print(f"Brak {zrodlo / 'predykcje_test.npz'}, pomijam {audio} + {wideo}.")
            continue
        z = np.load(zrodlo / "predykcje_test.npz")
        warunki = [str(w) for w in z["warunki"]]
        y, war = torch.from_numpy(z["etykiety"]).long(), torch.from_numpy(z["warunek"]).long()
        la, lv = torch.from_numpy(z["logity_audio"]).float(), torch.from_numpy(z["logity_wideo"]).float()
        slowa = [s.strip() for s in (zrodlo / "slowa.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
        trafne = lambda L, m: float((L[m].argmax(1) == y[m]).float().mean())

        for regula in REGULY:
            nazwa = f"fuzja_decyzji_{regula}_{audio}_{wideo}_100"
            out = TU / "wyniki" / nazwa
            out.mkdir(parents=True, exist_ok=True)
            tw.zapisz_slowa(slowa, out)
            L, wagi = polacz(la, lv, regula)
            wyniki = {w: tw.miary(L[war == k], y[war == k], strata) for k, w in enumerate(warunki)}

            with open(out / "porownanie_warunkow.csv", "w", newline="", encoding="utf-8") as f:
                c = csv.writer(f)
                c.writerow(["warunek", "fuzja", "audio", "wideo", "pewnosc_fuzja", "waga_v", "waga_a"])
                for k, w in enumerate(warunki):
                    m = war == k
                    g = [f"{x:.4f}" for x in wagi[m].mean(0).tolist()] if wagi is not None else ["", ""]
                    c.writerow([w, *(f"{trafne(X, m):.4f}" for X in (L, la, lv)),
                                f"{wyniki[w]['pewn'].mean():.4f}", *g])

            info = dict(nazwa=nazwa, regula=regula, audio=tf.ENKODERY_AUDIO[audio][1],
                        wideo=tf.ENKODERY_WIDEO[wideo][1], zrodlo_logitow=zrodlo.name, slow=len(slowa),
                        parametry_uczone_mln=0)
            szumy = {(m[1], int(m[2])): wyniki[w] for w in warunki if (m := re.fullmatch(r"(.+)_(-?\d+)dB", w))}
            przes = {int(w[6:]): wyniki[w] for w in warunki if w.startswith("przes_")}
            inne = [w for w in warunki if w.startswith("granice_") or w == "bez_granic"]
            czyste = war == 0
            podsumowanie = tw.raport_testu(wyniki["czysty"], slowa, out, info)
            podsumowanie.update(tw.raport_szumu(szumy, wyniki["czysty"], out,
                                                f"Fuzja decyzji ({regula}) w szumie (test)", tf.TYPY_SZUMU))
            podsumowanie.update(tw.raport_przesuniec(wyniki["czysty"], przes, out, tf.MAKS_PRZESUNIECIE))
            podsumowanie.update({f"test_top1_{w.removesuffix('.0')}": round(wyniki[w]["top1"], 4) for w in inne})
            podsumowanie.update(test_top1_audio=round(trafne(la, czyste), 4),
                                test_top1_wideo=round(trafne(lv, czyste), 4))
            if wagi is not None:
                podsumowanie.update(sr_waga_v=round(float(wagi[czyste, 0].mean()), 4),
                                    sr_waga_a=round(float(wagi[czyste, 1].mean()), 4))
            tw.zapisz_podsumowanie(podsumowanie, out)


if __name__ == "__main__":
    main()
