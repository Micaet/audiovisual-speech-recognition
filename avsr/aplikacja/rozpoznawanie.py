import importlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TU = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TU))
# ffmpeg z conda-forge leży w <środowisko>\Library\bin, które nie jest w PATH, gdy python.exe uruchamia się bez aktywacji środowiska.
os.environ["PATH"] = str(Path(sys.prefix) / "Library" / "bin") + os.pathsep + os.environ.get("PATH", "")
from avsr.dane import wspolne as cf
from avsr import zaszumianie as zs

FORMATY = (".mp4", ".avi", ".mkv", ".mov")
T_KLIPU = 29
MAKS_BOK = 960
MAKS_DLUGOSC_S = 20
SZUMY = {"brak": None, "biały": "bialy", "różowy": "rozowy", "gwar (babble)": "babble"}
PLIK_GLOSOW = TU / "glosy_babble.npy"

MODELE = {
    "audio": {
        "log-mel + CNN": ("avsr.trening.audio_spektrogram", "ModelAudio", "audio_100_v3"),
        "1D ResNet + BiGRU": ("avsr.trening.audio_resnet1d", "ModelAudioResNet1d", "audio_resnet1d_100_v3"),
    },
    "wideo": {
        "3D conv + ResNet-18 + BiGRU": ("avsr.trening.wideo_v3", "ModelWideo", "wideo_100_v3"),
        "ResNet-18 + Transformer": ("avsr.trening.wideo_transformer", "ModelWideoTransformer", "wideo_transformer_100"),
        "punkty ust + XGBoost": ("avsr.trening.wideo_xgboost", None, "punkty_xgb_100_v3"),
    },
}
NAZWY_FUZJI = {("bramkowana", False): "bramkowana", ("konkatenacja", False): "konkatenacja",
               ("cross", True): "cross-attention z bramką", ("cross", False): "cross-attention"}
KROTKIE_NAZWY = {"audio_100_v3": "log-mel CNN", "audio_resnet1d_100_v3": "1D ResNet", "wideo_100_v3": "3D conv + BiGRU",
                 "wideo_transformer_100": "Transformer"}


# Warianty fuzji z wyniki/fuzja_*: nazwa w GUI -> (folder, podsumowanie treningu z rodzajem fuzji i enkoderami).
def znajdz_fuzje():
    znalezione = []
    for f in sorted((TU / "wyniki").glob("fuzja_*")):
        try:
            p = json.loads((f / "podsumowanie.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        # Fuzja decyzji nie ma trenowanych wag ani pola "fuzja".
        if "fuzja" not in p:
            continue
        rodzaj = (p["fuzja"], bool(p.get("bramka")))
        nazwa = (f"{NAZWY_FUZJI.get(rodzaj, p['fuzja'])} (audio: {KROTKIE_NAZWY.get(p['audio'], p['audio'])}, "
                 f"wideo: {KROTKIE_NAZWY.get(p['wideo'], p['wideo'])})")
        kolejnosc = list(NAZWY_FUZJI).index(rodzaj) if rodzaj in NAZWY_FUZJI else len(NAZWY_FUZJI)
        znalezione.append((kolejnosc, nazwa, f.name, p))
    return {nazwa: (folder, p) for _, nazwa, folder, p in sorted(znalezione)}


FUZJE = znajdz_fuzje()
MODELE["audio-wideo"] = {nazwa: ("avsr.trening.fuzja", "ModelAV", folder) for nazwa, (folder, _) in FUZJE.items()}


class BladNagrania(Exception):
    pass


@dataclass
class Nagranie:
    plik: Path
    klatki: np.ndarray
    audio: np.ndarray
    ma_dzwiek: bool
    jest_mowa: bool = True
    video: np.ndarray = None
    usta_pkt: np.ndarray = None
    wykryto: np.ndarray = None
    srodki: np.ndarray = None
    bok: int = 0
    granice: tuple = (0.0, 0.0)
    okno: tuple = (0, 0)
    czas_s: dict = field(default_factory=dict)

    @property
    def jest_twarz(self):
        return self.video is not None

    @property
    def dlugosc_s(self):
        return len(self.klatki) / cf.FPS


def _rozmiar(plik):
    png = cf.ffmpeg(["-i", str(plik), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"])
    import cv2
    h, w = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR).shape[:2]
    s = min(1.0, MAKS_BOK / max(h, w))
    return int(round(w * s / 2)) * 2, int(round(h * s / 2)) * 2


def wczytaj(plik):
    plik = Path(plik)
    if plik.suffix.lower() not in FORMATY:
        raise BladNagrania(f"Nieobsługiwany format pliku: {plik.suffix or 'brak rozszerzenia'}.\n"
                           f"Obsługiwane formaty: {', '.join(f[1:].upper() for f in FORMATY)}.")
    t0 = time.time()
    try:
        W, H = _rozmiar(plik)
        raw = cf.ffmpeg(["-i", str(plik), "-t", str(MAKS_DLUGOSC_S + 1), "-vf", f"fps={cf.FPS},scale={W}:{H}", "-pix_fmt", "rgb24",
                         "-f", "rawvideo", "-"])
    except Exception as e:
        raise BladNagrania(f"Nie udało się odczytać obrazu z pliku {plik.name}.\n{e}") from e
    klatki = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    if len(klatki) < 3:
        raise BladNagrania(f"Nagranie {plik.name} jest za krótkie ({len(klatki)} klatek).")
    if len(klatki) > MAKS_DLUGOSC_S * cf.FPS:
        raise BladNagrania(f"Nagranie {plik.name} jest za długie. Maksymalna długość to {MAKS_DLUGOSC_S} s, "
                           "a najlepsze jest krótkie nagranie jednego słowa.")
    try:
        pcm = cf.ffmpeg(["-i", str(plik), "-t", str(MAKS_DLUGOSC_S + 1), "-vn", "-af", "highpass=f=80", "-ac", "1", "-ar", str(cf.SR),
                         "-f", "s16le", "-"])
        audio, ma_dzwiek = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0, len(pcm) > 0
    except Exception:
        audio, ma_dzwiek = np.zeros(0, np.float32), False
    audio = cf.dopasuj(audio, len(klatki) * cf.SPF, np.float32)
    n = Nagranie(plik=plik, klatki=klatki, audio=audio, ma_dzwiek=ma_dzwiek)
    n.czas_s["dekodowanie"] = time.time() - t0
    return n


# Najsilniejszy fragment mowy (początek, koniec w próbkach) albo None. Mediana 110 ms usuwa krótkie trzaski.
def znajdz_slowo(audio):
    krok = cf.SR // 100
    k = len(audio) // krok
    if k < 20 or not np.any(audio):
        return None
    e = (audio[:k * krok].reshape(k, krok).astype(np.float64) ** 2).mean(1)
    m = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(e, 5, mode="edge"), 11), axis=1)
    db = 10 * np.log10(m + 1e-12)
    prog = min(max(db.max() - 25, np.percentile(db, 10) + 8), db.max() - 8)
    aktywne = np.flatnonzero(db > prog)
    if not len(aktywne) or m.max() < 1e-9:
        return None
    # Przerwa do 240 ms należy do tego samego słowa (np. zwarcie przed "t", "p", "k").
    ciecia = np.flatnonzero(np.diff(aktywne) > 24)
    fragmenty = list(zip(np.r_[aktywne[0], aktywne[ciecia + 1]], np.r_[aktywne[ciecia], aktywne[-1]] + 1))
    dlugie = [f for f in fragmenty if f[1] - f[0] >= 10]
    a, b = max(dlugie or fragmenty, key=lambda f: m[f[0]:f[1]].sum())
    return int(a) * krok, int(b) * krok


def przygotuj(n):
    t0 = time.time()
    cf.init_lips()
    wynik = cf.usta(n.klatki, cf.landmarks(n.klatki))
    if wynik is not None:
        n.video, n.usta_pkt, n.wykryto, n.bok, n.srodki = wynik
    slowo = znajdz_slowo(n.audio) if n.ma_dzwiek else None
    n.jest_mowa = slowo is not None
    a, b = slowo or (0, len(n.audio))
    n.granice = (a / cf.SPF, b / cf.SPF)
    srodek = (n.granice[0] + n.granice[1]) / 2
    k0 = max(0, min(int(round(srodek - T_KLIPU / 2)), len(n.klatki) - T_KLIPU))
    n.okno = (k0, min(len(n.klatki), k0 + T_KLIPU))
    n.czas_s["twarz_i_slowo"] = time.time() - t0
    return n


def zaszum(n, nazwa_szumu, snr_db, glosy=None):
    rodzaj = SZUMY[nazwa_szumu]
    if rodzaj is None or not n.ma_dzwiek:
        return n.audio
    if glosy is not None and glosy.shape[1] < len(n.audio):
        glosy = np.tile(glosy, (1, -(-len(n.audio) // glosy.shape[1])))
    rng = np.random.default_rng(zs.ziarno(n.plik.name, rodzaj, snr_db))
    return zs.zaszum(n.audio, rodzaj, snr_db, rng, granice=n.granice, glosy=glosy)


def folder_danych(nazwa):
    kandydaci = [TU / nazwa, TU.parent / nazwa]
    if os.environ.get("AVSR_DANE"):
        kandydaci.insert(0, Path(os.environ["AVSR_DANE"]) / nazwa)
    return next((k for k in kandydaci if k.exists()), None)


# Głosy do gwaru: nagrania z części testowej LRW. Plik powstaje przy pierwszym uruchomieniu, jeśli są dane LRW;
# jest w .gitignore, bo to nagrania ze zbioru, którego nie wolno udostępniać.
def wczytaj_glosy(ile=200):
    if not PLIK_GLOSOW.exists():
        lrw = folder_danych("lrw_npz")
        pliki = sorted(lrw.glob("*/test/*.npz")) if lrw else []
        if not pliki:
            return None
        wybrane = np.random.default_rng(1664).choice(len(pliki), min(ile, len(pliki)), replace=False)
        glosy = [np.load(pliki[i])["audio"].astype(np.float32) / 32768.0 for i in sorted(wybrane)]
        n = min(len(g) for g in glosy)
        np.save(PLIK_GLOSOW, np.stack([g[:n] for g in glosy]))
    return np.load(PLIK_GLOSOW)


def wejscie_modelu(n, audio):
    k0, k1 = n.okno
    brak = T_KLIPU - (k1 - k0)
    przod, tyl = brak // 2, brak - brak // 2
    a = audio[k0 * cf.SPF:k1 * cf.SPF]
    d = dict(audio=np.pad(a, (przod * cf.SPF, tyl * cf.SPF)).astype(np.float32),
             granice=(n.granice[0] - k0 + przod, n.granice[1] - k0 + przod))
    if n.jest_twarz:
        d["video"] = np.pad(n.video[k0:k1], ((przod, tyl), (0, 0), (0, 0)), mode="edge")
        d["usta_pkt"] = np.pad(n.usta_pkt[k0:k1], ((przod, tyl), (0, 0), (0, 0)), mode="edge")
    return d


def slowa_modelu(folder):
    lrw = folder_danych("lrw_npz")
    for kandydat in (folder / "slowa.txt", *([lrw / "slowa_100.txt"] if lrw else [])):
        if kandydat.exists():
            return [l.strip() for l in open(kandydat, encoding="utf-8") if l.strip()]
    return None


def trafnosc_testu(folder):
    try:
        p = json.loads((TU / "wyniki" / folder / "podsumowanie.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return p.get("test_top1")


def plik_wag(folder, klasa):
    return folder / ("model.json" if klasa is None else "model_najlepszy.pt")


def dostepne_modele():
    wynik = {}
    for modalnosc, warianty in MODELE.items():
        for nazwa, (modul, klasa, folder) in warianty.items():
            f = TU / "wyniki" / folder
            brak = []
            if not plik_wag(f, klasa).exists():
                brak.append(plik_wag(f, klasa).name)
            if klasa is None and not (f / "pca.npz").exists():
                brak.append("pca.npz")
            if slowa_modelu(f) is None:
                brak.append("lista słów")
            wynik[(modalnosc, nazwa)] = brak
    return wynik


class Rozpoznawacz:
    def __init__(self, dev=None):
        import torch
        self.torch = torch
        self.dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cache = {}

    def _model(self, modalnosc, nazwa):
        klucz = (modalnosc, nazwa)
        if klucz not in self.cache:
            modul, klasa, folder = MODELE[modalnosc][nazwa]
            f = TU / "wyniki" / folder
            slowa = slowa_modelu(f)
            m = importlib.import_module(modul)
            if modalnosc == "audio-wideo":
                p = FUZJE[nazwa][1]
                audio = next(k for k, v in m.ENKODERY_AUDIO.items() if v[1] == p["audio"])
                wideo = next(k for k, v in m.ENKODERY_WIDEO.items() if v[1] == p["wideo"])
                fuzja = {"cross": lambda: m.FuzjaCross(len(slowa), bool(p.get("bramka"))),
                         "bramkowana": lambda: m.FuzjaBramkowana(len(slowa)),
                         "konkatenacja": lambda: m.FuzjaKonkatenacja(len(slowa))}[p["fuzja"]]()
                model = m.ModelAV(len(slowa), audio, wideo, fuzja)
                # Plik wag fuzji zawiera też wagi obu zamrożonych enkoderów.
                model.load_state_dict(self.torch.load(plik_wag(f, klasa), map_location=self.dev))
                self.cache[klucz] = (m, model.to(self.dev).eval(), slowa, p["fuzja"])
            elif klasa is None:
                import xgboost as xgb
                model = xgb.XGBClassifier()
                model.load_model(plik_wag(f, klasa))
                pca = np.load(f / "pca.npz")
                self.cache[klucz] = (m, model, slowa, (pca["srednia"], pca["wektory"]))
            else:
                model = getattr(m, klasa)(len(slowa))
                model.load_state_dict(self.torch.load(plik_wag(f, klasa), map_location=self.dev))
                self.cache[klucz] = (m, model.to(self.dev).eval(), slowa, None)
        return self.cache[klucz]

    # Wejście modeli wideo (v3 i Transformer uczono na tym samym przygotowaniu klatek co v3).
    def _wideo(self, wej):
        tv = importlib.import_module("avsr.trening.wideo_v3")
        v = (wej["video"].astype(np.float32)[:, 4:92, 4:92] / 255.0 - tv.SREDNIA) / tv.ODCHYLENIE
        g = tv.maska_slowa(T_KLIPU, *wej["granice"])
        return (self.torch.from_numpy(v)[None, None].to(self.dev), self.torch.from_numpy(g)[None].to(self.dev))

    # Zwraca (top-k słów z prawdopodobieństwami, słownik, dodatki). Dodatki ma tylko fuzja: osobne wyniki
    # dźwięku i obrazu, a dla fuzji bramkowanej także udział modalności (obraz, dźwięk).
    def rozpoznaj(self, modalnosc, nazwa, wej, k=5):
        m, model, slowa, pca = self._model(modalnosc, nazwa)
        torch = self.torch
        if modalnosc in ("wideo", "audio-wideo") and "video" not in wej:
            raise BladNagrania("W nagraniu nie wykryto twarzy - rozpoznanie z obrazu jest niemożliwe.\n"
                               "Wybierz model audio.")
        dodatki = {}
        if modalnosc == "audio-wideo":
            with torch.no_grad():
                out = model(torch.from_numpy(wej["audio"])[None].to(self.dev), *self._wideo(wej))
            p = out.float().softmax(1)[0].cpu().numpy()
            for n in ("audio", "wideo"):
                q = model.zapis[n].float().softmax(1)[0].cpu().numpy()
                dodatki[n] = (slowa[int(q.argmax())], float(q.max()))
            bramka = getattr(model.fuzja, "zapis", {}).get("bramka")
            if pca == "bramkowana" and bramka is not None:
                dodatki["udzial"] = tuple(float(x) for x in bramka[0].cpu())
        elif pca is not None:
            g = np.array([wej["granice"]], np.float32)
            p = model.predict_proba(m.cechy(wej["usta_pkt"][None], g, pca))[0]
        else:
            with torch.no_grad():
                if modalnosc == "audio":
                    x = torch.from_numpy(wej["audio"])[None].to(self.dev)
                    out = model(x)
                else:
                    out = model(*self._wideo(wej))
                p = out.float().softmax(1)[0].cpu().numpy()
        top = np.argsort(-p)[:k]
        return [(slowa[i], float(p[i])) for i in top], slowa, dodatki
