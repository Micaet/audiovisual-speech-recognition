# audiovisual-speech-recognition

Praca inżynierska na Wydziale Matematyki i Nauk Informacyjnych Politechniki Warszawskiej: multimodalny system
rozpoznawania pojedynczych słów z dźwięku i obrazu ust (LRW, MODALITY, OuluVS).

## Struktura

```
audiovisual-speech-recognition/
├── avsr/                         kod projektu (pakiet)
│   ├── zaszumianie.py            szum biały, różowy, brązowy i babble przy zadanym SNR
│   ├── dane/                     surowe nagrania -> pliki .npz
│   │   ├── wspolne.py            detekcja twarzy, wycinek ust, zapis .npz
│   │   ├── lrw.py                przetwarzanie LRW
│   │   ├── modality.py           przetwarzanie MODALITY
│   │   ├── oulu.py               przetwarzanie OuluVS
│   │   └── wypakuj_oulu.py       wypakowanie nagrań OuluVS z zaszyfrowanego ZIP-a
│   ├── trening/                  trening i test modeli
│   │   ├── wspolne.py            zbiór audio, pętla treningu, testy w szumie, raporty
│   │   ├── audio_spektrogram.py  audio: spektrogram melowy + sieć splotowa 2D
│   │   ├── audio_resnet1d.py     audio: 1D ResNet + BiGRU na surowym sygnale
│   │   ├── wideo_v3.py           wideo: splot 3D + ResNet-18 + BiGRU
│   │   ├── wideo_transformer.py  wideo: ResNet-18 + Transformer
│   │   ├── wideo_xgboost.py      wideo: punkty konturu ust + XGBoost
│   │   ├── fuzja.py              fuzja trenowana: cross-attention, bramkowana, konkatenacja
│   │   ├── fuzja_decyzji.py      fuzja decyzji bez treningu: suma, iloczyn, wagi z entropii
│   │   └── analiza_fuzji.py      analiza fuzji: szum do -15 dB, udział obrazu, brak modalności, McNemar
│   └── aplikacja/                aplikacja okienkowa (PySide6)
│       ├── aplikacja.py          okno: nagranie, szum, rozpoznane słowo
│       └── rozpoznawanie.py      wczytywanie modeli i rozpoznawanie
├── tests/                        testy jednostkowe (pytest)
├── wyniki/                       wyniki i wagi modeli, po jednym folderze na trening
└── environment.yml               środowisko conda
```

Dane (`lrw_npz/`, `modality_npz/`, `oulu_npz/`) nie są w repozytorium - licencje zbiorów zabraniają ich
udostępniania. Skrypty szukają ich w katalogu repozytorium albo obok niego. Dane w innym miejscu wskazuje
zmienna środowiskowa `AVSR_DANE` z folderem, w którym leży `lrw_npz` (np. `set AVSR_DANE=D:\Dane`).

## Środowisko

```
conda env create -f environment.yml
conda activate avsr
```

## Uruchamianie

Wszystkie polecenia z katalogu repozytorium. Ustawienia każdego skryptu są w bloku `USTAWIENIA` na jego początku.

| Krok | Polecenie |
|---|---|
| Przetworzenie LRW do .npz | `python avsr/dane/lrw.py` (domyślnie `lrw/lipread_mp4` -> `lrw_npz`) |
| Trening modelu audio | `python avsr/trening/audio_spektrogram.py` albo `audio_resnet1d.py` |
| Trening modelu wideo | `python avsr/trening/wideo_v3.py`, `wideo_transformer.py` albo `wideo_xgboost.py` |
| Fuzja: przebiegi z listy `PRZEBIEGI` (gotowe są pomijane) | `python avsr/trening/fuzja.py` |
| Fuzja: jeden przebieg | `python avsr/trening/fuzja.py bramkowana False resnet1d transformer` |
| Fuzja decyzji (po fuzja.py) | `python avsr/trening/fuzja_decyzji.py` |
| Analiza fuzji (po fuzja.py, wyniki w `wyniki/analiza_fuzji`) | `python avsr/trening/analiza_fuzji.py` |
| Aplikacja | `python avsr/aplikacja/aplikacja.py` |
| Testy | `python -m pytest tests` |

Każdy trening zapisuje wyniki w `wyniki/<nazwa>/`: historię i wykres nauki, wagi (`model_najlepszy.pt`),
podsumowanie testu oraz raporty dla słów, szumu i przesunięć słowa. Fuzja wczytuje wagi modeli audio
i wideo z ich folderów w `wyniki/`.

Aplikacja rozpoznaje słowo z wczytanego nagrania modelem audio, wideo albo fuzją (audio-wideo). Korzysta z wag
w `wyniki/<nazwa>/model_najlepszy.pt` (XGBoost: `model.json` i `pca.npz`). Wag nie ma w repozytorium - trzeba
je wytrenować albo skopiować; warianty bez wag są wyszarzone. Plik wag fuzji zawiera też wagi obu enkoderów.
Szum babble korzysta z pliku `glosy_babble.npy`, który aplikacja tworzy przy pierwszym uruchomieniu z części
testowej `lrw_npz` (bez danych LRW ten szum jest niedostępny). Nagranie można też przeciągnąć na okno
(albo Ctrl+O). Motyw ciemny lub jasny przełącza przycisk w pasku stanu (albo Ctrl+T); wybór zostaje
w `%APPDATA%\AVSR\aplikacja.ini`.

Testy działają na sztucznie generowanych danych, bez LRW i bez karty graficznej
(pakiety testów są w `environment.yml`; pokrycie kodu:
`python -m pytest tests --cov --cov-branch --cov-config=tests/.coveragerc`).
