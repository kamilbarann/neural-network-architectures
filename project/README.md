# REINVENT4 playground

Notebook `REINVENT4_playground.ipynb` bada generator **Reinvent**: sampling z priora PubChem, analizę RDKit, krótki RL z QED i porównanie świeżych próbek priora oraz agenta. Nie obejmuje innych generatorów REINVENT4.

## Uruchomienie później

W tym katalogu:

```sh
uv sync
uv run jupyter lab REINVENT4_playground.ipynb
```

Te polecenia utworzą środowisko `.venv` i lockfile `uv.lock`. Nie zostały wykonane podczas przygotowania. Zależności kodu REINVENT4 przypięto do commita `3cf206ea5b385ac955dc44bbae6063b55ee31e0a` (4.8.24); pełne zależności przechodnie zapisano teraz w `uv.lock`. Używaj `uv sync --locked`.

Uruchamiaj komórki po kolei. Pierwsze wykonanie notebooka pobiera oficjalny prior `reinvent_pubchem.prior` (~23 MB) z rekordu Zenodo 20701824 i sprawdza MD5 z metadanych. Zapisuje też SHA256 w manifeście. Pobieranie można wyłączyć parametrem `DOWNLOAD_PRIOR`; wtedy plik musi już istnieć w `priors/`. Nie pobrano teraz modelu. Każdy eksperyment ma osobny katalog `runs/` z TOML, manifestem, logami, CSV, wykresem i checkpointem.

## Ten Mac

Wykryto MacBook Air M4, architekturę arm64, 16 GB RAM i macOS 26.6.2. Sampling oraz małe RL powinny działać lokalnie. Domyślne CPU, batch 32, 256 próbek i 30 kroków są ustawieniami startowymi. To ocena zgodności na podstawie sprzętu i dokumentacji, a nie wynik testu uruchomieniowego.

Opcjonalnie ustaw `DEVICE = 'mps'`, aby spróbować GPU Apple przez PyTorch. REINVENT4 deklaruje obsługę MPS; zgodność wszystkich operacji i wydajność tego konkretnego RNN wymagają sprawdzenia. Przy problemach wybierz CPU. Nie używaj CUDA na tym Macu. Projekt jawnie wyłącza mapowania źródeł uv dla `torch` i `torchvision` przez `no-sources-package`, aby korzystać z PyPI zamiast indeksu CUDA upstream. Resolver wymaga też kół dla macOS arm64.

16 GB pamięci współdzielonej wystarczy do małych eksperymentów, ale nie oznacza 16 GB wolnych dla modelu. Długie treningi i większe serie lepiej przenieść na maszynę z GPU; Air może zwalniać przy długim obciążeniu. Nie oszacowano czasu bez benchmarku.

## Walidacja i ograniczenia

Sprawdzono statycznie strukturę notebooka, składnię wszystkich komórek Python i TOML oraz nazwy komponentów i konfiguracji w źródłach REINVENT4. Sprawdzono obecność priora w metadanych Zenodo. Po zgłoszeniu problemu CUDA odświeżono lockfile resolverem uv i potwierdzono koła macOS arm64 dla torch i torchvision z PyPI. Notebooka, treningu ani instalacji nie uruchomiono; zgodność runtime pozostaje niesprawdzona.

QED to heurystyka, nie dowód aktywności biologicznej. Notebook raportuje validity, uniqueness, QED, MW, logP, scaffolds i internal diversity. Nowość względem baseline nie jest nowością względem danych treningowych. Do wniosków badawczych potrzeba kilku seedów i większych prób.

Źródła: [REINVENT4](https://github.com/MolecularAI/REINVENT4), [oficjalny sampling](https://github.com/MolecularAI/REINVENT4/blob/main/configs/sampling.toml), [oficjalny RL](https://github.com/MolecularAI/REINVENT4/blob/main/configs/staged_learning.toml), [modele](https://zenodo.org/records/20701824).
