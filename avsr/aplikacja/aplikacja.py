import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QButtonGroup, QComboBox, QFileDialog, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QMainWindow, QMessageBox, QProgressBar, QPushButton,
                               QRadioButton, QSizePolicy, QSlider, QVBoxLayout, QWidget)

TU = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TU))
from avsr.aplikacja import rozpoznawanie as rz

try:
    import sounddevice as sd
except Exception:
    sd = None

SR, SPF = 16000, 640
TOP_K = 5
STYL = """
QMainWindow { background: #eef0f3; }
QGroupBox { background: white; border: 1px solid #d4d8de; border-radius: 8px; margin-top: 16px;
            font-weight: 600; font-size: 13px; padding: 10px 8px 8px 8px; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; }
QPushButton { background: #f7f8fa; border: 1px solid #c9ced6; border-radius: 6px; padding: 6px 12px; }
QPushButton:hover { background: #eceff3; }
QPushButton:disabled { color: #a0a6ae; }
QPushButton#glowny { background: #2563eb; color: white; border: none; font-weight: 600; padding: 8px 18px; }
QPushButton#glowny:hover { background: #1d4ed8; }
QPushButton#glowny:disabled { background: #9db6ee; }
QLabel#ekran { background: #1f2227; border-radius: 6px; color: #9aa1ab; }
QLabel#komunikat { background: #fff4d6; border: 1px solid #f0d58a; border-radius: 6px; padding: 6px; color: #6b4e00; }
QLabel#slowo { font-size: 30px; font-weight: 700; color: #111827; }
QLabel#opis { color: #6b7280; font-size: 11px; }
QProgressBar { border: none; background: #edf0f4; border-radius: 3px; height: 12px; }
QProgressBar::chunk { background: #2563eb; border-radius: 3px; }
"""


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
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Multimodalny system rozpoznawania mowy")
        self.resize(1180, 720)
        # Jeden stały wątek Pythona: w QThreadPool drugie wywołanie CUDA zawieszało program.
        self.watek = ThreadPoolExecutor(max_workers=1)
        self.zadanie = None
        self.nagranie, self.rozpoznawacz, self.biezaca_klatka = None, None, 0
        self.glosy = rz.wczytaj_glosy()
        self.zaszumione = {}
        self.zajety, self.opis_okna = False, ""
        self.odtwarzacz = Odtwarzacz()
        self.odtwarzacz.klatka.connect(self.pokaz_klatke)
        self.odtwarzacz.koniec.connect(lambda: self.graj_btn.setEnabled(True))

        srodek = QWidget()
        uklad = QHBoxLayout(srodek)
        uklad.setContentsMargins(14, 8, 14, 14)
        uklad.setSpacing(14)
        uklad.addWidget(self._panel_nagranie(), 3)
        prawa = QVBoxLayout()
        prawa.setSpacing(4)
        prawa.addWidget(self._panel_szum())
        prawa.addWidget(self._panel_model())
        prawa.addWidget(self._panel_wynik(), 1)
        uklad.addLayout(prawa, 2)
        self.setCentralWidget(srodek)
        self._ustaw_dostepnosc()

    def _panel_nagranie(self):
        box = QGroupBox("A   Nagranie")
        v = QVBoxLayout(box)
        self.ekran = QLabel("Wczytaj plik wideo (MP4, AVI, MKV, MOV)\nz nagraniem jednego słowa po angielsku")
        self.ekran.setObjectName("ekran")
        self.ekran.setAlignment(Qt.AlignCenter)
        self.ekran.setMinimumSize(480, 340)
        self.ekran.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        v.addWidget(self.ekran, 1)
        self.komunikat = QLabel()
        self.komunikat.setObjectName("komunikat")
        self.komunikat.setWordWrap(True)
        self.komunikat.hide()
        v.addWidget(self.komunikat)

        sterowanie = QHBoxLayout()
        self.wczytaj_btn = QPushButton("Wczytaj plik")
        self.wczytaj_btn.clicked.connect(self.wybierz_plik)
        self.graj_btn = QPushButton("▶")
        self.graj_btn.clicked.connect(self.graj)
        self.pauza_btn = QPushButton("❚❚")
        self.pauza_btn.clicked.connect(self.odtwarzacz.pauza)
        self.pozycja = QSlider(Qt.Horizontal)
        self.pozycja.sliderMoved.connect(self.odtwarzacz.przewin)
        self.czas = QLabel("00:00 / 00:00")
        self.czas.setObjectName("opis")
        for w in (self.wczytaj_btn, self.graj_btn, self.pauza_btn):
            sterowanie.addWidget(w)
        sterowanie.addWidget(self.pozycja, 1)
        sterowanie.addWidget(self.czas)
        v.addLayout(sterowanie)

        dol = QHBoxLayout()
        dol.addWidget(QLabel("Głośność"))
        self.glosnosc = QSlider(Qt.Horizontal)
        self.glosnosc.setRange(0, 100)
        self.glosnosc.setValue(80)
        self.glosnosc.setMaximumWidth(220)
        self.glosnosc.valueChanged.connect(lambda x: setattr(self.odtwarzacz, "glosnosc", x / 100))
        dol.addWidget(self.glosnosc)
        dol.addStretch(1)
        self.nazwa_pliku = QLabel("brak pliku")
        self.nazwa_pliku.setObjectName("opis")
        dol.addWidget(self.nazwa_pliku)
        v.addLayout(dol)
        return box

    def _panel_szum(self):
        box = QGroupBox("B   Zaszumianie")
        g = QGridLayout(box)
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
        self.snr_opis = QLabel("0 dB")
        self.snr_opis.setMinimumWidth(48)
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
        box = QGroupBox("C   Model")
        v = QVBoxLayout(box)
        h = QHBoxLayout()
        self.modalnosc = QButtonGroup(self)
        self.radio = {}
        for i, (klucz, opis) in enumerate((("audio", "audio"), ("wideo", "wideo"), ("audio-wideo", "audio-wideo"))):
            r = QRadioButton(opis)
            self.radio[klucz] = r
            self.modalnosc.addButton(r, i)
            h.addWidget(r)
        self.radio["audio-wideo"].setEnabled(False)
        self.radio["audio-wideo"].setToolTip("Dostępne po zrealizowaniu modułu fuzji (etap 4)")
        self.radio["audio"].setChecked(True)
        self.modalnosc.idToggled.connect(lambda *_: (self._wypelnij_warianty(), self._wyczysc_wynik()))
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
        box = QGroupBox("D   Wynik")
        v = QVBoxLayout(box)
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
            nazwa, pasek, proc = QLabel(""), QProgressBar(), QLabel("")
            pasek.setRange(0, 1000)
            pasek.setTextVisible(False)
            pasek.setValue(0)
            proc.setMinimumWidth(44)
            proc.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            siatka.addWidget(nazwa, i, 0)
            siatka.addWidget(pasek, i, 1)
            siatka.addWidget(proc, i, 2)
            self.paski.append((nazwa, pasek, proc))
        siatka.setColumnStretch(1, 1)
        v.addLayout(siatka)
        self.udzial = QLabel("Udział modalności: dostępny dla modelu fuzji")
        self.udzial.setObjectName("opis")
        v.addWidget(self.udzial)
        v.addStretch(1)
        self.info = QLabel("")
        self.info.setObjectName("opis")
        self.info.setWordWrap(True)
        v.addWidget(self.info)
        return box

    def _klucz_modelu(self):
        modalnosc = "audio" if self.radio["audio"].isChecked() else "wideo"
        return modalnosc, self.wariant.currentData()

    def _wypelnij_warianty(self):
        modalnosc = "audio" if self.radio["audio"].isChecked() else "wideo"
        dostepne = rz.dostepne_modele()
        poprzedni = self.wariant.currentData()
        self.wariant.blockSignals(True)
        self.wariant.clear()
        pierwszy = None
        for nazwa in rz.MODELE[modalnosc]:
            brak = dostepne[(modalnosc, nazwa)]
            self.wariant.addItem(nazwa + ("" if not brak else "  (brak wag)"), nazwa)
            i = self.wariant.count() - 1
            if brak:
                self.wariant.model().item(i).setEnabled(False)
                self.wariant.setItemData(i, "Brakuje: " + ", ".join(brak) + " - najpierw wytrenuj model",
                                         Qt.ToolTipRole)
            elif pierwszy is None or nazwa == poprzedni:
                pierwszy = i
        self.wariant.setCurrentIndex(pierwszy if pierwszy is not None else 0)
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
        self.wariant.setEnabled(not self.zajety)
        self.szum.setEnabled(not self.zajety)
        self.snr.setEnabled(not self.zajety and self.szum.currentText() != "brak")
        modalnosc, nazwa = self._klucz_modelu()
        wagi = nazwa is not None and not rz.dostepne_modele()[(modalnosc, nazwa)]
        dane = jest and ((modalnosc == "audio" and n.ma_dzwiek) or (modalnosc == "wideo" and n.jest_twarz))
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
        self._wyczysc_wynik()
        self.info.setText("")
        self._ustaw_dostepnosc()
        self.ekran.setText("Wczytywanie nagrania i wyszukiwanie twarzy…")
        self.komunikat.hide()
        self._uruchom(Zadanie(lambda p: rz.przygotuj(rz.wczytaj(p)), plik), self._wczytano, self._blad_wczytania)

    def _blad_wczytania(self, tekst):
        self.zajety = False
        self.ekran.setText("Nie udało się wczytać nagrania")
        self._ustaw_dostepnosc()
        QMessageBox.warning(self, "Błąd wczytywania", tekst)

    def _wczytano(self, n):
        self.zajety = False
        self.nagranie, self.zaszumione = n, {}
        self.nazwa_pliku.setText(f"plik: {n.plik.name}")
        self.pozycja.setRange(0, len(n.klatki) - 1)
        uwagi = []
        if not n.jest_twarz and not n.ma_dzwiek:
            uwagi.append("Nagranie nie ma ani widocznej twarzy, ani dźwięku - nie ma czego rozpoznawać.")
        elif not n.jest_twarz:
            uwagi.append("Nie wykryto twarzy w nagraniu - dostępne jest tylko rozpoznawanie z dźwięku.")
            self.radio["audio"].setChecked(True)
        elif not n.ma_dzwiek:
            uwagi.append("Nagranie nie ma ścieżki dźwiękowej - dostępne jest tylko rozpoznawanie z obrazu.")
            self.radio["wideo"].setChecked(True)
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
        self.info.setText(self.opis_okna)
        if self.rozpoznaj_btn.isEnabled():
            self.rozpoznaj()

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
        self.info.setText(self.opis_okna if self.nagranie is not None else "")
        for nazwa, pasek, proc in self.paski:
            nazwa.setText("")
            pasek.setValue(0)
            proc.setText("")

    def _rozpoznaj_w_tle(self, modalnosc, nazwa, wej, warunki):
        if self.rozpoznawacz is None:
            self.rozpoznawacz = rz.Rozpoznawacz()
        t0 = time.time()
        top, slowa = self.rozpoznawacz.rozpoznaj(modalnosc, nazwa, wej, TOP_K)
        return top, slowa, time.time() - t0, modalnosc, nazwa, warunki

    def rozpoznaj(self):
        n = self.nagranie
        modalnosc, nazwa = self._klucz_modelu()
        wej = rz.wejscie_modelu(n, self.biezace_audio())
        szum = self.szum.currentText()
        warunki = "bez szumu" if szum == "brak" or modalnosc == "wideo" else f"{szum}, {self.snr.value()} dB"
        self._wyczysc_wynik()
        self.slowo.setText("…")
        self.zajety = True
        self._ustaw_dostepnosc()
        self._uruchom(Zadanie(self._rozpoznaj_w_tle, modalnosc, nazwa, wej, warunki), self._rozpoznano, self._blad_rozpoznania)

    def _rozpoznano(self, wynik):
        top, slowa, czas, modalnosc, nazwa, warunki = wynik
        self.zajety = False
        self.slowniki = slowa
        self.slowo.setText(top[0][0])
        for (nazwa_l, pasek, proc), (s, p) in zip(self.paski, top):
            nazwa_l.setText(s)
            pasek.setValue(int(p * 1000))
            proc.setText(f"{p:.0%}")
        self.info.setText(f"Model: {modalnosc} · {nazwa} · {warunki} · {czas:.2f} s\n{self.opis_okna}")
        self._ustaw_dostepnosc()

    def _blad_rozpoznania(self, tekst):
        self.zajety = False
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
    # Styl okna jest jasny; przy ciemnym motywie Windows napisy byłyby białe na białym tle.
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    app.setStyleSheet(STYL)
    app.setFont(QFont("Segoe UI", 10))
    okno = Okno()
    okno.show()
    if len(sys.argv) > 1:
        okno.wczytaj_plik(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
