import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from string import Template

import cv2
import numpy as np
from PySide6.QtCore import QObject, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QKeySequence, QPalette, QPixmap, QShortcut
from PySide6.QtWidgets import (QApplication, QButtonGroup, QComboBox, QFileDialog, QFrame, QGridLayout,
                               QHBoxLayout, QLabel, QMainWindow, QMessageBox, QProgressBar, QPushButton,
                               QRadioButton, QSizePolicy, QSlider, QStatusBar, QVBoxLayout, QWidget)

TU = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TU))
from avsr.aplikacja import rozpoznawanie as rz

try:
    import sounddevice as sd
except Exception:
    sd = None

SR, SPF = 16000, 640
TOP_K = 5
# Kolory w duchu motywów Dark+ i Light+ z VS Code, dobrane na oko (nie skopiowane z plików motywu).
MOTYWY = {
    "ciemny": dict(tlo="#1e1e1e", panel="#252526", ramka="#3c3c3c", pole="#3c3c3c", pole_ramka="#3c3c3c",
                   tekst="#cccccc", tekst_mocny="#e7e7e7", opis="#9d9d9d", wylaczony="#6b6b6b",
                   akcent="#0e639c", akcent_hover="#1177bb", akcent_tekst="#3794ff",
                   przycisk="#3a3d41", przycisk_hover="#45494e", zaznaczenie="#094771", najechanie="#2a2d2e",
                   ekran="#181818", ekran_tekst="#8b8b8b", pasek_tlo="#3c3c3c", pasek_slaby="#5f6368",
                   udzial_tlo="#6b6b6b", uchwyt="#c5c5c5",
                   uwaga_tlo="#2f2b1c", uwaga_ramka="#cca700", uwaga_tekst="#e2c08d",
                   stan="#007acc", stan_tekst="#ffffff", stan_hover="#1f8ad2"),
    "jasny": dict(tlo="#ffffff", panel="#f3f3f3", ramka="#e5e5e5", pole="#ffffff", pole_ramka="#cecece",
                  tekst="#3b3b3b", tekst_mocny="#1e1e1e", opis="#717171", wylaczony="#a6a6a6",
                  akcent="#007acc", akcent_hover="#0062a3", akcent_tekst="#005fb8",
                  przycisk="#e5e5e5", przycisk_hover="#d4d4d4", zaznaczenie="#cce4f7", najechanie="#e8e8e8",
                  ekran="#f8f8f8", ekran_tekst="#8b8b8b", pasek_tlo="#e5e5e5", pasek_slaby="#a6a6a6",
                  udzial_tlo="#b5b5b5", uchwyt="#007acc",
                  uwaga_tlo="#fff8e1", uwaga_ramka="#bf8803", uwaga_tekst="#5c4400",
                  stan="#007acc", stan_tekst="#ffffff", stan_hover="#1f8ad2"),
}
STYL = Template("""
QMainWindow, QDialog, QMessageBox { background: $tlo; }
QWidget { color: $tekst; }
QFrame#edytor { background: $tlo; }
QFrame#karty { background: $panel; border-bottom: 1px solid $ramka; }
QLabel#karta { background: $tlo; color: $tekst_mocny; border-top: 1px solid $akcent_tekst;
               border-right: 1px solid $ramka; padding: 7px 16px; }
QFrame#boczny { background: $panel; border-left: 1px solid $ramka; }
QFrame#sekcja { border-bottom: 1px solid $ramka; }
QLabel#naglowek { color: $tekst_mocny; font-size: 11px; font-weight: 700; }
QPushButton { background: $przycisk; color: $tekst; border: 1px solid transparent; border-radius: 2px; padding: 5px 12px; }
QPushButton:hover { background: $przycisk_hover; }
QPushButton:focus { border: 1px solid $akcent_tekst; }
QPushButton:disabled { color: $wylaczony; }
QPushButton#glowny { background: $akcent; color: #ffffff; font-weight: 600; padding: 6px 18px; }
QPushButton#glowny:hover { background: $akcent_hover; }
QPushButton#glowny:disabled { background: $przycisk; color: $wylaczony; }
QComboBox { background: $pole; color: $tekst; border: 1px solid $pole_ramka; border-radius: 2px; padding: 4px 8px; }
QComboBox:focus, QComboBox:on { border: 1px solid $akcent_tekst; }
QComboBox:disabled { color: $wylaczony; }
QComboBox QAbstractItemView { background: $panel; color: $tekst; border: 1px solid $ramka; outline: 0;
                              selection-background-color: $zaznaczenie; selection-color: $tekst_mocny; }
QRadioButton { spacing: 6px; }
QRadioButton:disabled, QLabel:disabled { color: $wylaczony; }
QSlider::groove:horizontal { height: 4px; background: $pasek_tlo; border-radius: 2px; }
QSlider::sub-page:horizontal { background: $akcent_tekst; border-radius: 2px; }
QSlider::sub-page:horizontal:disabled { background: $wylaczony; }
QSlider::handle:horizontal { background: $uchwyt; width: 12px; height: 12px; margin: -4px 0; border-radius: 6px; }
QSlider::handle:horizontal:disabled { background: $wylaczony; }
QScrollBar:vertical { background: transparent; width: 10px; }
QScrollBar::handle:vertical { background: rgba(121, 121, 121, 0.4); min-height: 20px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
QToolTip { background: $panel; color: $tekst; border: 1px solid $pole_ramka; padding: 4px; }
QLabel#ekran { background: $ekran; color: $ekran_tekst; border: 1px solid transparent; }
QLabel#ekran[cel="true"] { border: 2px dashed $akcent_tekst; color: $akcent_tekst; }
QLabel#komunikat { background: $uwaga_tlo; color: $uwaga_tekst; border-left: 3px solid $uwaga_ramka; padding: 6px 8px; }
QLabel#slowo { font-size: 30px; font-weight: 700; color: $akcent_tekst; }
QLabel#opis { color: $opis; font-size: 11px; }
QPushButton#ikona { font-family: "Segoe UI Symbol"; font-size: 13px; min-width: 22px; }
QLabel[mono="true"] { font-family: "Cascadia Mono", Consolas, monospace; }
QProgressBar { border: none; background: $pasek_tlo; border-radius: 0; max-height: 10px; }
QProgressBar::chunk { background: $pasek_slaby; }
QProgressBar#pierwszy::chunk, QProgressBar#udzial::chunk { background: $akcent_tekst; }
QProgressBar#udzial { background: $udzial_tlo; }
QStatusBar#stan { background: $stan; }
QStatusBar#stan::item { border: none; }
QStatusBar#stan QLabel { color: $stan_tekst; padding: 0 8px; }
QPushButton#przelacznik { background: transparent; color: $stan_tekst; border: none; border-radius: 0; padding: 2px 10px; }
QPushButton#przelacznik:hover { background: $stan_hover; }
""")


def paleta(k):
    # Paleta obejmuje to, czego nie sięga styl: okna komunikatów, wskaźniki przycisków wyboru, podpowiedzi.
    p = QPalette()
    for rola, kolor in ((QPalette.Window, k["tlo"]), (QPalette.WindowText, k["tekst"]), (QPalette.Base, k["pole"]),
                        (QPalette.AlternateBase, k["panel"]), (QPalette.Text, k["tekst"]),
                        (QPalette.Button, k["przycisk"]), (QPalette.ButtonText, k["tekst"]),
                        (QPalette.Highlight, k["akcent"]), (QPalette.HighlightedText, "#ffffff"),
                        (QPalette.ToolTipBase, k["panel"]), (QPalette.ToolTipText, k["tekst"]),
                        (QPalette.PlaceholderText, k["opis"]), (QPalette.Link, k["akcent_tekst"])):
        p.setColor(rola, QColor(kolor))
    for rola in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, rola, QColor(k["wylaczony"]))
    return p


class Motyw(QObject):
    zmiana = Signal(str)

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        # Wybrany motyw zostaje między uruchomieniami (plik %APPDATA%\AVSR\aplikacja.ini).
        self.ustawienia = QSettings(QSettings.IniFormat, QSettings.UserScope, "AVSR", "aplikacja")
        nazwa = self.ustawienia.value("motyw", "ciemny")
        self.nazwa = nazwa if nazwa in MOTYWY else "ciemny"
        app.setStyle("Fusion")
        self.ustaw(self.nazwa, zapisz=False)

    def ustaw(self, nazwa, zapisz=True):
        self.nazwa = nazwa
        k = MOTYWY[nazwa]
        # Schemat kolorów przełącza też pasek tytułu okien Windows (Qt 6.8 robi to sam).
        self.app.styleHints().setColorScheme(Qt.ColorScheme.Dark if nazwa == "ciemny" else Qt.ColorScheme.Light)
        self.app.setPalette(paleta(k))
        self.app.setStyleSheet(STYL.substitute(k))
        if zapisz:
            self.ustawienia.setValue("motyw", nazwa)
        self.zmiana.emit(nazwa)

    def przelacz(self):
        self.ustaw("jasny" if self.nazwa == "ciemny" else "ciemny")


class Sygnaly(QObject):
    gotowe = Signal(object)
    blad = Signal(str)


class Zadanie:
    def __init__(self, fn, *args):
        self.fn, self.args, self.sygnaly = fn, args, Sygnaly()

    def run(self):
        try:
            wynik = self.fn(*self.args)
        except rz.BladNagrania as e:
            self.sygnaly.blad.emit(str(e))
        except Exception as e:
            self.sygnaly.blad.emit(f"{type(e).__name__}: {e}\n\n{traceback.format_exc(limit=3)}")
        else:
            self.sygnaly.gotowe.emit(wynik)


class Odtwarzacz(QObject):
    klatka = Signal(int)
    koniec = Signal()

    def __init__(self):
        super().__init__()
        self.audio, self.n_klatek, self.poz, self.glosnosc = np.zeros(0, np.float32), 0, 0, 0.8
        self.gra, self.strumien, self.t0, self.poz0 = False, None, 0.0, 0
        self.timer = QTimer(self)
        self.timer.setInterval(15)
        self.timer.timeout.connect(self._tik)

    def ustaw(self, audio, n_klatek):
        self.pauza()
        self.audio, self.n_klatek = audio, n_klatek
        self.poz = min(self.poz, len(audio))

    def _callback(self, outdata, frames, czas, status):
        kawalek = self.audio[self.poz:self.poz + frames] * self.glosnosc
        outdata[:len(kawalek), 0] = kawalek
        outdata[len(kawalek):, 0] = 0
        self.poz += frames

    def graj(self, od_poczatku=False):
        if self.n_klatek == 0:
            return
        self.pauza()
        if od_poczatku or self.poz >= len(self.audio) - SPF:
            self.poz = 0
        self.gra = True
        self.strumien = None
        if sd is not None:
            try:
                self.strumien = sd.OutputStream(samplerate=SR, channels=1, dtype="float32", callback=self._callback)
                self.strumien.start()
            except Exception:
                self.strumien = None
        # Bez karty dźwiękowej (albo bez sounddevice) zegarem odtwarzania jest czas systemowy zamiast dźwięku.
        self.t0, self.poz0 = time.monotonic(), self.poz
        self.timer.start()

    def pauza(self):
        self.gra = False
        self.timer.stop()
        if self.strumien is not None:
            self.strumien.stop()
            self.strumien.close()
            self.strumien = None

    def przewin(self, klatka):
        self.poz = int(klatka) * SPF
        self.t0, self.poz0 = time.monotonic(), self.poz
        self.klatka.emit(int(klatka))

    def _tik(self):
        if self.strumien is None:
            self.poz = self.poz0 + int((time.monotonic() - self.t0) * SR)
        k = min(self.poz // SPF, self.n_klatek - 1)
        self.klatka.emit(k)
        if self.poz >= len(self.audio):
            self.pauza()
            self.koniec.emit()


class Okno(QMainWindow):
    def __init__(self, motyw=None):
        super().__init__()
        self.setWindowTitle("Multimodalny system rozpoznawania mowy")
        self.resize(1180, 720)
        self.setAcceptDrops(True)
        self.motyw = motyw or Motyw(QApplication.instance())
        # Jeden stały wątek Pythona: w QThreadPool drugie wywołanie CUDA zawieszało program.
        self.watek = ThreadPoolExecutor(max_workers=1)
        self.zadanie = None
        self.nagranie, self.rozpoznawacz, self.biezaca_klatka = None, None, 0
        self.glosy = rz.wczytaj_glosy()
        self.zaszumione = {}
        # Model wybrany przed tym, jak nagranie bez twarzy albo bez dźwięku wymusiło inny; None po wyborze ręcznym.
        self.zajety, self.opis_okna, self.przed_wymuszeniem = False, "", None
        self.odtwarzacz = Odtwarzacz()
        self.odtwarzacz.klatka.connect(self.pokaz_klatke)
        self.odtwarzacz.koniec.connect(lambda: self.graj_btn.setEnabled(True))

        srodek = QWidget()
        uklad = QHBoxLayout(srodek)
        uklad.setContentsMargins(0, 0, 0, 0)
        uklad.setSpacing(0)
        uklad.addWidget(self._panel_nagranie(), 3)
        boczny = QFrame()
        boczny.setObjectName("boczny")
        prawa = QVBoxLayout(boczny)
        prawa.setContentsMargins(0, 0, 0, 0)
        prawa.setSpacing(0)
        prawa.addWidget(self._panel_szum())
        prawa.addWidget(self._panel_model())
        prawa.addWidget(self._panel_wynik(), 1)
        uklad.addWidget(boczny, 2)
        self.setCentralWidget(srodek)
        self._pasek_stanu()
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self.wybierz_plik)
        QShortcut(QKeySequence("Ctrl+T"), self, activated=self.motyw.przelacz)
        self._ustaw_dostepnosc()
        # Torch i karta graficzna ładują się w tle od razu, więc pierwsze rozpoznanie jest szybsze.
        self.zadanie_start = Zadanie(self._przygotuj_rozpoznawacz)
        self.zadanie_start.sygnaly.gotowe.connect(self.urzadzenie.setText)
        self.zadanie_start.sygnaly.blad.connect(self._blad_urzadzenia)
        self.watek.submit(self.zadanie_start.run)

    @staticmethod
    def _sekcja(tytul):
        # Sekcja w stylu panelu bocznego VS Code: nagłówek wersalikami i cienka linia pod spodem.
        ramka = QFrame()
        ramka.setObjectName("sekcja")
        v = QVBoxLayout(ramka)
        v.setContentsMargins(16, 10, 16, 14)
        v.setSpacing(8)
        naglowek = QLabel(tytul.upper())
        naglowek.setObjectName("naglowek")
        v.addWidget(naglowek)
        return ramka, v

    @staticmethod
    def _mono(etykieta):
        # Liczby czcionką o stałej szerokości nie przesuwają sąsiednich elementów przy zmianie wartości.
        etykieta.setProperty("mono", True)
        return etykieta

    def _panel_nagranie(self):
        box = QFrame()
        box.setObjectName("edytor")
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        karty = QFrame()
        karty.setObjectName("karty")
        h = QHBoxLayout(karty)
        h.setContentsMargins(0, 0, 0, 0)
        self.nazwa_pliku = QLabel("brak pliku")
        self.nazwa_pliku.setObjectName("karta")
        h.addWidget(self.nazwa_pliku)
        h.addStretch(1)
        v.addWidget(karty)

        tresc = QVBoxLayout()
        tresc.setContentsMargins(14, 12, 14, 12)
        tresc.setSpacing(8)
        self.ekran = QLabel("Przeciągnij tutaj plik wideo albo kliknij „Wczytaj plik” (Ctrl+O)\n\n"
                            "MP4, AVI, MKV, MOV · nagranie jednego słowa po angielsku")
        self.ekran.setObjectName("ekran")
        self.ekran.setAlignment(Qt.AlignCenter)
        self.ekran.setMinimumSize(480, 340)
        self.ekran.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        tresc.addWidget(self.ekran, 1)
        self.komunikat = QLabel()
        self.komunikat.setObjectName("komunikat")
        self.komunikat.setWordWrap(True)
        self.komunikat.hide()
        tresc.addWidget(self.komunikat)

        sterowanie = QHBoxLayout()
        self.wczytaj_btn = QPushButton("Wczytaj plik")
        self.wczytaj_btn.setToolTip("Wczytaj nagranie (Ctrl+O); plik można też przeciągnąć na okno")
        self.wczytaj_btn.clicked.connect(self.wybierz_plik)
        self.graj_btn = QPushButton("▶")
        self.graj_btn.setObjectName("ikona")
        self.graj_btn.setToolTip("Odtwórz")
        self.graj_btn.clicked.connect(self.graj)
        self.pauza_btn = QPushButton("❚❚")
        self.pauza_btn.setObjectName("ikona")
        self.pauza_btn.setToolTip("Pauza")
        self.pauza_btn.clicked.connect(self.odtwarzacz.pauza)
        self.pozycja = QSlider(Qt.Horizontal)
        self.pozycja.sliderMoved.connect(self.odtwarzacz.przewin)
        self.czas = self._mono(QLabel("00:00.00 / 00:00.00"))
        self.czas.setObjectName("opis")
        for w in (self.wczytaj_btn, self.graj_btn, self.pauza_btn):
            sterowanie.addWidget(w)
        sterowanie.addWidget(self.pozycja, 1)
        sterowanie.addWidget(self.czas)
        tresc.addLayout(sterowanie)

        dol = QHBoxLayout()
        glosnosc = QLabel("Głośność")
        glosnosc.setObjectName("opis")
        dol.addWidget(glosnosc)
        self.glosnosc = QSlider(Qt.Horizontal)
        self.glosnosc.setRange(0, 100)
        self.glosnosc.setValue(80)
        self.glosnosc.setMaximumWidth(220)
        self.glosnosc.valueChanged.connect(lambda x: setattr(self.odtwarzacz, "glosnosc", x / 100))
        dol.addWidget(self.glosnosc)
        dol.addStretch(1)
        tresc.addLayout(dol)
        v.addLayout(tresc, 1)
        return box

    def _pasek_stanu(self):
        # Niebieski pasek na dole jak w VS Code: urządzenie i stan po lewej, model, czas i motyw po prawej.
        pasek = QStatusBar()
        pasek.setObjectName("stan")
        pasek.setSizeGripEnabled(False)
        self.urzadzenie = QLabel("ładowanie torch…")
        self.urzadzenie.setToolTip("Urządzenie, na którym liczą modele")
        self.stan = QLabel("")
        self.okno_info = QLabel("")
        pasek.addWidget(self.urzadzenie)
        pasek.addWidget(self.stan)
        pasek.addWidget(self.okno_info, 1)
        self.info = QLabel("")
        pasek.addPermanentWidget(self.info)
        self.przelacznik = QPushButton()
        self.przelacznik.setObjectName("przelacznik")
        self.przelacznik.setFocusPolicy(Qt.NoFocus)
        self.przelacznik.setCursor(Qt.PointingHandCursor)
        self.przelacznik.clicked.connect(self.motyw.przelacz)
        pasek.addPermanentWidget(self.przelacznik)
        self.motyw.zmiana.connect(self._opisz_motyw)
        self._opisz_motyw(self.motyw.nazwa)
        self.setStatusBar(pasek)

    def _opisz_motyw(self, nazwa):
        self.przelacznik.setText(f"Motyw: {nazwa}")
        self.przelacznik.setToolTip(f"Przełącz na {'jasny' if nazwa == 'ciemny' else 'ciemny'} motyw (Ctrl+T)")

    def _przygotuj_rozpoznawacz(self):
        if self.rozpoznawacz is None:
            self.rozpoznawacz = rz.Rozpoznawacz()
        r = self.rozpoznawacz
        return f"GPU: {r.torch.cuda.get_device_name(0)}" if r.dev == "cuda" else "CPU"

    def _blad_urzadzenia(self, _tekst):
        self.urzadzenie.setText("urządzenie: nieznane")

    @staticmethod
    def _plik_z(mime):
        pliki = [u.toLocalFile() for u in mime.urls() if u.isLocalFile()] if mime.hasUrls() else []
        return pliki[0] if len(pliki) == 1 else None

    def _podswietl(self, tak):
        self.ekran.setProperty("cel", tak)
        self.ekran.style().unpolish(self.ekran)
        self.ekran.style().polish(self.ekran)

    def dragEnterEvent(self, e):
        if not self.zajety and self._plik_z(e.mimeData()):
            e.acceptProposedAction()
            self._podswietl(True)

    def dragLeaveEvent(self, e):
        self._podswietl(False)

    def dropEvent(self, e):
        self._podswietl(False)
        plik = self._plik_z(e.mimeData())
        if plik and not self.zajety:
            e.acceptProposedAction()
            self.wczytaj_plik(plik)

    def _panel_szum(self):
        box, v = self._sekcja("Zaszumianie")
        g = QGridLayout()
        v.addLayout(g)
        g.addWidget(QLabel("Typ szumu"), 0, 0)
        self.szum = QComboBox()
        self.szum.addItems(list(rz.SZUMY))
        if self.glosy is None:
            i = list(rz.SZUMY).index("gwar (babble)")
            self.szum.model().item(i).setEnabled(False)
            self.szum.setItemData(i, "Brak pliku glosy_babble.npy z nagraniami głosów do gwaru", Qt.ToolTipRole)
        self.szum.currentIndexChanged.connect(self.zmiana_szumu)
        g.addWidget(self.szum, 0, 1, 1, 2)
        g.addWidget(QLabel("SNR"), 1, 0)
        self.snr = QSlider(Qt.Horizontal)
        self.snr.setRange(-10, 20)
        self.snr.setValue(0)
        self.snr.valueChanged.connect(self.zmiana_szumu)
        g.addWidget(self.snr, 1, 1)
        self.snr_opis = self._mono(QLabel("0 dB"))
        self.snr_opis.setMinimumWidth(56)
        self.snr_opis.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        g.addWidget(self.snr_opis, 1, 2)
        zakres = QLabel("trening modeli audio: od -5 do 20 dB")
        zakres.setObjectName("opis")
        g.addWidget(zakres, 2, 1, 1, 2)
        self.oryginal_btn = QPushButton("▶ Oryginał")
        self.oryginal_btn.clicked.connect(lambda: self.odtworz_wersje(False))
        self.zaszumione_btn = QPushButton("▶ Zaszumione")
        self.zaszumione_btn.clicked.connect(lambda: self.odtworz_wersje(True))
        g.addWidget(self.oryginal_btn, 3, 0, 1, 2)
        g.addWidget(self.zaszumione_btn, 3, 2)
        return box

    def _panel_model(self):
        box, v = self._sekcja("Model")
        h = QHBoxLayout()
        self.modalnosc = QButtonGroup(self)
        self.radio = {}
        for i, (klucz, opis) in enumerate((("audio", "audio"), ("wideo", "wideo"), ("audio-wideo", "audio-wideo"))):
            r = QRadioButton(opis)
            self.radio[klucz] = r
            self.modalnosc.addButton(r, i)
            h.addWidget(r)
        # Domyślnie fuzja, jeśli są wagi któregoś jej wariantu.
        dostepne = rz.dostepne_modele()
        self.jest_fuzja = any(not dostepne[("audio-wideo", n)] for n in rz.MODELE["audio-wideo"])
        self.radio["audio-wideo" if self.jest_fuzja else "audio"].setChecked(True)
        self.modalnosc.idToggled.connect(
            lambda *_: (self._wypelnij_warianty(), self._wyczysc_wynik(), setattr(self, "przed_wymuszeniem", None)))
        h.addStretch(1)
        self.rozpoznaj_btn = QPushButton("Rozpoznaj")
        self.rozpoznaj_btn.setObjectName("glowny")
        self.rozpoznaj_btn.clicked.connect(self.rozpoznaj)
        h.addWidget(self.rozpoznaj_btn)
        v.addLayout(h)
        h2 = QHBoxLayout()
        h2.addWidget(QLabel("Wariant"))
        self.wariant = QComboBox()
        self.wariant.currentIndexChanged.connect(lambda *_: (self._ustaw_dostepnosc(), self._wyczysc_wynik()))
        h2.addWidget(self.wariant, 1)
        v.addLayout(h2)
        self._wypelnij_warianty()
        return box

    def _panel_wynik(self):
        box, v = self._sekcja("Wynik")
        box.setObjectName("")
        gora = QHBoxLayout()
        self.slowo = QLabel("—")
        self.slowo.setObjectName("slowo")
        gora.addWidget(self.slowo, 1)
        slownik_btn = QPushButton("Słownik")
        slownik_btn.setToolTip("Słowa, które model potrafi rozpoznać")
        slownik_btn.clicked.connect(self.pokaz_slownik)
        gora.addWidget(slownik_btn, 0, Qt.AlignTop)
        v.addLayout(gora)
        siatka = QGridLayout()
        self.paski = []
        for i in range(TOP_K):
            nazwa, pasek, proc = QLabel(""), QProgressBar(), self._mono(QLabel(""))
            pasek.setRange(0, 1000)
            pasek.setTextVisible(False)
            pasek.setValue(0)
            if i == 0:
                pasek.setObjectName("pierwszy")
            proc.setMinimumWidth(44)
            proc.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            siatka.addWidget(nazwa, i, 0)
            siatka.addWidget(pasek, i, 1)
            siatka.addWidget(proc, i, 2)
            self.paski.append((nazwa, pasek, proc))
        siatka.setColumnStretch(1, 1)
        v.addLayout(siatka)
        self.udzial = QLabel("")
        self.udzial.setObjectName("opis")
        self.udzial.setWordWrap(True)
        v.addWidget(self.udzial)
        self.udzial_pasek = QProgressBar()
        self.udzial_pasek.setRange(0, 1000)
        self.udzial_pasek.setTextVisible(False)
        self.udzial_pasek.setObjectName("udzial")
        self.udzial_pasek.setToolTip("Niebieska część: udział obrazu, szara: udział dźwięku")
        self.udzial_wiersz = QWidget()
        h = QHBoxLayout(self.udzial_wiersz)
        h.setContentsMargins(0, 0, 0, 0)
        for w in (QLabel("obraz"), self.udzial_pasek, QLabel("dźwięk")):
            if isinstance(w, QLabel):
                w.setObjectName("opis")
            h.addWidget(w, 1 if w is self.udzial_pasek else 0)
        self.udzial_wiersz.hide()
        v.addWidget(self.udzial_wiersz)
        v.addStretch(1)
        return box

    def _modalnosc(self):
        return next(k for k, r in self.radio.items() if r.isChecked())

    def _klucz_modelu(self):
        return self._modalnosc(), self.wariant.currentData()

    def _wypelnij_warianty(self):
        modalnosc = self._modalnosc()
        dostepne = rz.dostepne_modele()
        poprzedni = self.wariant.currentData()
        self.wariant.blockSignals(True)
        self.wariant.clear()
        wybrany, trafnosci = None, {}
        for nazwa in rz.MODELE[modalnosc]:
            brak = dostepne[(modalnosc, nazwa)]
            folder = rz.MODELE[modalnosc][nazwa][2]
            self.wariant.addItem(nazwa + ("" if not brak else "  (brak wag)"), nazwa)
            i = self.wariant.count() - 1
            if brak:
                self.wariant.model().item(i).setEnabled(False)
                self.wariant.setItemData(i, f"Brakuje: {', '.join(brak)} w wyniki/{folder}. "
                                         "Wag nie ma w repozytorium - trzeba wytrenować model albo skopiować plik.",
                                         Qt.ToolTipRole)
                continue
            t = rz.trafnosc_testu(folder)
            trafnosci[i] = -1.0 if t is None else t
            if t is not None:
                self.wariant.setItemData(i, f"Trafność na teście LRW bez szumu: {t:.1%}", Qt.ToolTipRole)
            if nazwa == poprzedni:
                wybrany = i
        # Bez wcześniejszego wyboru domyślny jest wariant z najwyższą trafnością na teście.
        if wybrany is None and trafnosci:
            wybrany = max(trafnosci, key=trafnosci.get)
        self.wariant.setCurrentIndex(wybrany if wybrany is not None else 0)
        self.wariant.blockSignals(False)
        self._ustaw_dostepnosc()

    def _ustaw_dostepnosc(self):
        n = self.nagranie
        jest = n is not None
        for w in (self.graj_btn, self.pauza_btn, self.pozycja, self.oryginal_btn):
            w.setEnabled(jest)
        self.zaszumione_btn.setEnabled(jest and n.ma_dzwiek and self.szum.currentText() != "brak")
        self.wczytaj_btn.setEnabled(not self.zajety)
        self.radio["audio"].setEnabled(not self.zajety and (not jest or n.ma_dzwiek))
        self.radio["wideo"].setEnabled(not self.zajety and (not jest or n.jest_twarz))
        self.radio["audio-wideo"].setEnabled(not self.zajety and self.jest_fuzja
                                             and (not jest or (n.ma_dzwiek and n.jest_twarz)))
        self.radio["audio-wideo"].setToolTip(
            "" if self.jest_fuzja else "Brak wag fuzji: plik model_najlepszy.pt w wyniki/fuzja_*")
        self.wariant.setEnabled(not self.zajety)
        self.szum.setEnabled(not self.zajety)
        self.snr.setEnabled(not self.zajety and self.szum.currentText() != "brak")
        modalnosc, nazwa = self._klucz_modelu()
        wagi = nazwa is not None and not rz.dostepne_modele()[(modalnosc, nazwa)]
        dane = jest and (modalnosc != "wideo" or n.jest_twarz) and (modalnosc != "audio" or n.ma_dzwiek) \
            and (modalnosc != "audio-wideo" or (n.ma_dzwiek and n.jest_twarz))
        self.rozpoznaj_btn.setEnabled(bool(wagi and dane and not self.zajety))
        if not wagi:
            self.rozpoznaj_btn.setToolTip("Brak wytrenowanego modelu dla tego wariantu")
        elif not jest:
            self.rozpoznaj_btn.setToolTip("Najpierw wczytaj nagranie")
        else:
            self.rozpoznaj_btn.setToolTip("")

    def wybierz_plik(self):
        plik, _ = QFileDialog.getOpenFileName(self, "Wczytaj nagranie", str(Path.home()),
                                              "Wideo (*.mp4 *.avi *.mkv *.mov);;Wszystkie pliki (*)")
        if plik:
            self.wczytaj_plik(plik)

    def _uruchom(self, zadanie, gotowe, blad):
        self.zadanie = zadanie
        zadanie.sygnaly.gotowe.connect(gotowe)
        zadanie.sygnaly.blad.connect(blad)
        self.watek.submit(zadanie.run)

    def wczytaj_plik(self, plik):
        if self.zajety:
            return
        self.odtwarzacz.pauza()
        self.zajety, self.nagranie, self.zaszumione = True, None, {}
        self.nazwa_pliku.setText("brak pliku")
        self.nazwa_pliku.setToolTip("")
        self._wyczysc_wynik()
        self.okno_info.setText("")
        self.stan.setText("Wczytywanie nagrania…")
        self._ustaw_dostepnosc()
        self.ekran.setText("Wczytywanie nagrania i wyszukiwanie twarzy…")
        self.komunikat.hide()
        self._uruchom(Zadanie(lambda p: rz.przygotuj(rz.wczytaj(p)), plik), self._wczytano, self._blad_wczytania)

    def _blad_wczytania(self, tekst):
        self.zajety = False
        self.stan.setText("")
        self.ekran.setText("Nie udało się wczytać nagrania")
        self._ustaw_dostepnosc()
        QMessageBox.warning(self, "Błąd wczytywania", tekst)

    def _wczytano(self, n):
        self.zajety = False
        self.stan.setText("")
        self.nagranie, self.zaszumione = n, {}
        self.nazwa_pliku.setText(n.plik.name)
        self.nazwa_pliku.setToolTip(str(n.plik))
        self.pozycja.setRange(0, len(n.klatki) - 1)
        uwagi = []
        if not n.jest_twarz and not n.ma_dzwiek:
            uwagi.append("Nagranie nie ma ani widocznej twarzy, ani dźwięku - nie ma czego rozpoznawać.")
        elif not n.jest_twarz:
            uwagi.append("Nie wykryto twarzy w nagraniu - dostępne jest tylko rozpoznawanie z dźwięku.")
            self._wymus("audio")
        elif not n.ma_dzwiek:
            uwagi.append("Nagranie nie ma ścieżki dźwiękowej - dostępne jest tylko rozpoznawanie z obrazu.")
            self._wymus("wideo")
        elif self.przed_wymuszeniem is not None:
            # Przy pełnym nagraniu wraca model wybrany przed wymuszeniem.
            self.radio[self.przed_wymuszeniem].setChecked(True)
            self.przed_wymuszeniem = None
        if n.ma_dzwiek and not n.jest_mowa:
            uwagi.append("Nie wykryto mowy w dźwięku - model analizuje środek nagrania.")
        elif n.dlugosc_s > 3:
            uwagi.append(f"Nagranie trwa {n.dlugosc_s:.1f} s. Model analizuje 1,16 s wokół najsilniejszego "
                         "fragmentu mowy - najlepiej, gdy nagranie zawiera jedno słowo.")
        self.komunikat.setText("\n".join(uwagi))
        self.komunikat.setVisible(bool(uwagi))
        gdzie = f"Słowo wykryte w {n.granice[0] / 25:.2f}–{n.granice[1] / 25:.2f} s" if n.jest_mowa else "Nie wykryto mowy"
        self.opis_okna = f"{gdzie} · okno modelu {n.okno[0] / 25:.2f}–{n.okno[1] / 25:.2f} s"
        self._wyczysc_wynik()
        self.odtwarzacz.przewin(0)
        self._ustaw_audio()
        self._wypelnij_warianty()
        self.pokaz_klatke(0)
        self.okno_info.setText(self.opis_okna)
        if self.rozpoznaj_btn.isEnabled():
            self.rozpoznaj()

    def _wymus(self, modalnosc):
        przed = self.przed_wymuszeniem or self._modalnosc()
        self.radio[modalnosc].setChecked(True)
        self.przed_wymuszeniem = przed if przed != modalnosc else None

    def biezace_audio(self):
        n = self.nagranie
        if n is None:
            return None
        klucz = (self.szum.currentText(), self.snr.value())
        if klucz[0] == "brak":
            return n.audio
        if klucz not in self.zaszumione:
            self.zaszumione = {}
            self.zaszumione[klucz] = rz.zaszum(n, klucz[0], klucz[1], self.glosy)
        return self.zaszumione[klucz]

    def _ustaw_audio(self, zaszumione=True):
        if self.nagranie is not None:
            audio = self.biezace_audio() if zaszumione else self.nagranie.audio
            self.odtwarzacz.ustaw(audio, len(self.nagranie.klatki))

    def zmiana_szumu(self, *_):
        self.snr_opis.setText(f"{self.snr.value()} dB")
        self._wyczysc_wynik()
        self._ustaw_audio()
        self._ustaw_dostepnosc()

    # Zwykłe odtwarzanie zawsze gra to, co dostaje model; oryginał jest tylko pod przyciskiem "Oryginał".
    def graj(self):
        self._ustaw_audio()
        self.odtwarzacz.graj()

    def odtworz_wersje(self, zaszumione):
        self._ustaw_audio(zaszumione)
        self.odtwarzacz.graj(od_poczatku=True)

    def pokaz_klatke(self, k):
        n = self.nagranie
        if n is None:
            return
        k = int(max(0, min(k, len(n.klatki) - 1)))
        self.biezaca_klatka = k
        obraz = n.klatki[k].copy()
        if n.jest_twarz:
            cx, cy = n.srodki[k]
            p = n.bok // 2
            w = max(2, obraz.shape[1] // 300)
            kolor = (80, 220, 120) if n.okno[0] <= k < n.okno[1] else (240, 200, 80)
            cv2.rectangle(obraz, (int(cx - p), int(cy - p)), (int(cx + p), int(cy + p)), kolor, w)
            m = max(6, obraz.shape[1] // 60)
            bok = min(max(64, obraz.shape[1] // 4), min(obraz.shape[:2]) - m - 2)
            if bok >= 16:
                wstawka = cv2.cvtColor(cv2.resize(n.video[k], (bok, bok)), cv2.COLOR_GRAY2RGB)
                y0, x0 = obraz.shape[0] - bok - m, obraz.shape[1] - bok - m
                obraz[y0 - 2:y0 + bok + 2, x0 - 2:x0 + bok + 2] = 255
                obraz[y0:y0 + bok, x0:x0 + bok] = wstawka
        h, w_, _ = obraz.shape
        qimg = QImage(obraz.data, w_, h, 3 * w_, QImage.Format_RGB888).copy()
        self.ekran.setPixmap(QPixmap.fromImage(qimg).scaled(self.ekran.size(), Qt.KeepAspectRatio,
                                                            Qt.SmoothTransformation))
        if not self.pozycja.isSliderDown():
            self.pozycja.blockSignals(True)
            self.pozycja.setValue(k)
            self.pozycja.blockSignals(False)
        t, T = k / 25, len(n.klatki) / 25
        self.czas.setText(f"{int(t // 60):02d}:{t % 60:05.2f} / {int(T // 60):02d}:{T % 60:05.2f}")

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.pokaz_klatke(self.biezaca_klatka)

    def closeEvent(self, e):
        self.odtwarzacz.pauza()
        self.watek.shutdown(wait=True, cancel_futures=True)
        super().closeEvent(e)

    def _wyczysc_wynik(self):
        self.slowo.setText("—")
        self.info.setText("")
        for nazwa, pasek, proc in self.paski:
            nazwa.setText("")
            pasek.setValue(0)
            proc.setText("")
        self.udzial.setText("")
        self.udzial_wiersz.hide()

    def _rozpoznaj_w_tle(self, modalnosc, nazwa, wej, warunki):
        if self.rozpoznawacz is None:
            self.rozpoznawacz = rz.Rozpoznawacz()
        t0 = time.time()
        top, slowa, dodatki = self.rozpoznawacz.rozpoznaj(modalnosc, nazwa, wej, TOP_K)
        return top, slowa, dodatki, time.time() - t0, modalnosc, nazwa, warunki

    def rozpoznaj(self):
        n = self.nagranie
        modalnosc, nazwa = self._klucz_modelu()
        wej = rz.wejscie_modelu(n, self.biezace_audio())
        szum = self.szum.currentText()
        warunki = "bez szumu" if szum == "brak" or modalnosc == "wideo" else f"{szum}, {self.snr.value()} dB"
        self._wyczysc_wynik()
        self.slowo.setText("…")
        self.zajety = True
        self.stan.setText("Rozpoznawanie…")
        self._ustaw_dostepnosc()
        self._uruchom(Zadanie(self._rozpoznaj_w_tle, modalnosc, nazwa, wej, warunki), self._rozpoznano, self._blad_rozpoznania)

    def _rozpoznano(self, wynik):
        top, slowa, dodatki, czas, modalnosc, nazwa, warunki = wynik
        self.zajety = False
        self.stan.setText("")
        self.slowniki = slowa
        self.slowo.setText(top[0][0])
        for (nazwa_l, pasek, proc), (s, p) in zip(self.paski, top):
            nazwa_l.setText(s)
            pasek.setValue(int(p * 1000))
            proc.setText(f"{p:.0%}")
        if modalnosc == "audio-wideo":
            (sa, pa), (sv, pv) = dodatki["audio"], dodatki["wideo"]
            tekst = f"Sam dźwięk: {sa} ({pa:.0%}) · sam obraz: {sv} ({pv:.0%})"
            if "udzial" in dodatki:
                obraz, dzwiek = dodatki["udzial"]
                tekst += f"\nUdział modalności: obraz {obraz:.0%} · dźwięk {dzwiek:.0%}"
                self.udzial_pasek.setValue(int(obraz * 1000))
                self.udzial_wiersz.show()
            else:
                tekst += "\nUdział modalności podaje tylko fuzja bramkowana."
            self.udzial.setText(tekst)
        self.info.setText(f"{modalnosc} · {nazwa} · {warunki} · {czas:.2f} s")
        self._ustaw_dostepnosc()

    def _blad_rozpoznania(self, tekst):
        self.zajety = False
        self.stan.setText("")
        self.slowo.setText("—")
        self._ustaw_dostepnosc()
        QMessageBox.warning(self, "Błąd rozpoznawania", tekst)

    def pokaz_slownik(self):
        slowa = getattr(self, "slowniki", None) or rz.slowa_modelu(TU / "wyniki")
        if not slowa:
            QMessageBox.information(self, "Słownik", "Brak listy słów - nie znaleziono slowa.txt ani slowa_100.txt.")
            return
        kol = 5
        wiersze = [slowa[i:i + kol] for i in range(0, len(slowa), kol)]
        html = "<table cellspacing='6'>" + "".join(
            "<tr>" + "".join(f"<td>{s.lower()}</td>" for s in w) + "</tr>" for w in wiersze) + "</table>"
        QMessageBox.information(self, f"Słownik ({len(slowa)} słów)",
                                "Model rozpoznaje tylko te słowa (angielskie):<br>" + html)


def main():
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    okno = Okno(Motyw(app))
    okno.show()
    if len(sys.argv) > 1:
        okno.wczytaj_plik(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
