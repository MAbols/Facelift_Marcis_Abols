# 3D sejas rekonstrukcija no viena fotoattēla ar FaceLift

Datorredzes praktiskais darbs: esošas 3D sejas rekonstrukcijas metodes palaišana ar saviem fotoattēliem (pretskats un profils), rezultātu vizualizēšana un analīze.

- **Metode:** FaceLift (ICCV 2025), oriģinālais projekts: <https://github.com/weijielyu/FaceLift>
- **Izmantotā versija:** commit [`0a9420c`](https://github.com/weijielyu/FaceLift/tree/0a9420c1480db1e22daa6dee192b76a013295992), pievienots kā git submodulis mapē `external/FaceLift/` (oriģinālais kods nav mainīts)
- **Vide:** Google Colab, NVIDIA T4 GPU
- **Galvenais izpildes punkts:** [`notebooks/facelift_colab.ipynb`](notebooks/facelift_colab.ipynb)

---

## Saturs

1. [Metodes izvēle un pamatojums](#1-metodes-izvēle-un-pamatojums)
2. [Kā FaceLift darbojas](#2-kā-facelift-darbojas)
3. [Repozitorija struktūra](#3-repozitorija-struktūra)
4. [Vide, aparatūra un atkarības](#4-vide-aparatūra-un-atkarības)
5. [Ārējie resursi (svari un modeļi)](#5-ārējie-resursi-svari-un-modeļi)
6. [Instalēšana](#6-instalēšana)
7. [Izmaiņas salīdzinājumā ar oriģinālo projektu](#7-izmaiņas-salīdzinājumā-ar-oriģinālo-projektu)
8. [Fotoattēli un priekšapstrāde](#8-fotoattēli-un-priekšapstrāde)
9. [Palaišana](#9-palaišana)
10. [Rezultātu atrašanās vietas](#10-rezultātu-atrašanās-vietas)
11. [Rezultātu ekrānattēli](#11-rezultātu-ekrānattēli)
12. [Analīze](#12-analīze)
13. [Zināmās kļūdas un ierobežojumi](#13-zināmās-kļūdas-un-ierobežojumi)
14. [Atsauces un licences](#14-atsauces-un-licences)

---

## 1. Metodes izvēle un pamatojums

Izvēlēta metode **FaceLift**. Tās galvenais rezultāts ir **pilnas galvas 3D Gausa attēlojums**, ko var renderēt no jebkura skatpunkta, arī no aizmugures.

Pamatojums:

- **Atbilst darba analīzes mērķim.** FaceLift rekonstruē visu galvu, ne tikai fotoattēlā redzamo sejas daļu. Tāpēc rezultātā skaidri redzama atšķirība starp to, kas *novērots* ievades attēlā, un to, ko metode *prognozē* (pakausis, neredzamā sejas puse, ausis). Tieši šī atšķirība ir darba analīzes centrā.
- **Labi parāda atšķirību starp vizuālo ticamību un ģeometrisko precizitāti.** FaceLift izmanto difūzijas modeli, kas ģenerē reālistiskus skatus. Reālistisks renders šeit nepierāda pareizu ģeometriju, tāpēc šo atšķirību var analizēt uz konkrēta piemēra.
- **Praktiski piemērota Colab videi.** Iepriekš apmācītie svari tiek lejupielādēti automātiski no HuggingFace, bez reģistrācijas. MICA un DECA abām vajadzīgs FLAME modeļa konts un vecākas bibliotēku versijas (DECA: Python 3.7, PyTorch 1.6), bet FaceLift izmanto PyTorch 2.4.

Salīdzinājumam: MICA dod neitrālas sejas režģi ar metrisku identitātes formu, bet DECA dod formu, izteiksmi un smalkas virsmas detaļas. Abas balstās uz FLAME parametrisko galvas modeli: rezultāts ir fiksētas topoloģijas režģis bez matiem un krāsas. FaceLift ģenerē visu galvu ar matiem un krāsu kā Gausa attēlojumu.

## 2. Kā FaceLift darbojas

FaceLift ir *feed-forward* metode: tā neveic optimizāciju katram attēlam, bet izpilda divus iepriekš apmācītus tīklus pēc kārtas. Galvu dati apmācībai bija **sintētiski** (GS-LRM iepriekš apmācīts arī uz Objaverse 3D objektiem).

```
fotoattēls
  │ 1. fona noņemšana (rembg) + sejas noteikšana (MTCNN) + izlīdzināšana uz 512×512
  ▼
input.png
  │ 2. daudzskatu difūzija (balstīta uz Era3D): ģenerē 6 galvas skatus
  │    (priekša, priekša-labā, labā, aizmugure, kreisā, priekša-kreisā)
  ▼
multiview.png
  │ 3. GS-LRM (Large Reconstruction Model): no 6 skatiem izveido 3D Gausa attēlojumu
  ▼
gaussians.ply  →  renderi no jebkura skatpunkta (output.png, turntable.mp4, views/)
```

Svarīgi analīzei: **3D rekonstrukcija (3. solis) neredz oriģinālo fotoattēlu.** Tā redz tikai 6 difūzijas modeļa *ģenerētos* skatus. Tāpēc viss, kas nav redzams fotoattēlā, ir difūzijas modeļa prognoze.

## 3. Repozitorija struktūra

```
├── README.md                     šis fails
├── notebooks/facelift_colab.ipynb  viss process Colab vidē, soli pa solim
├── setup/
│   ├── setup_colab.sh            vides izveide un instalēšana
│   └── requirements-colab.txt    precīzas pakotņu versijas
├── scripts/
│   ├── prepare_inputs.py         fotoattēlu priekšapstrāde (oriģināli netiek mainīti)
│   ├── run_reconstruction.py     FaceLift izpilde vienam fotoattēlam
│   ├── render_views.py           renderi no izvēlētiem skatpunktiem ar parakstiem
│   ├── collect_environment.py    vides, versiju un aparatūras pieraksts
│   └── common.py                 kopīgas palīgfunkcijas un ceļi
├── external/FaceLift/            oriģinālais projekts (git submodulis, commit 0a9420c)
├── data/
│   ├── raw/                      oriģinālie fotoattēli (nav repozitorijā, sk. .gitignore)
│   └── prepared/                 sagatavotās kopijas + preprocessing_log.json
├── results/                      rezultāti, katrai ievadei sava mape
└── docs/screenshots/             papildu ekrānattēli README failam
```

Visi skripti ceļus veido no repozitorija saknes (`scripts/common.py`), tāpēc tie nav atkarīgi no personīgām mapēm un darbojas no jebkuras darba mapes.

## 4. Vide, aparatūra un atkarības

Izpilde notika **mākoņvidē Google Colab** ar bezmaksas NVIDIA T4 GPU. Visi trīs piedāvātie projekti prasa NVIDIA CUDA GPU, un mana datora AMD grafiskā karte CUDA neatbalsta.

| Parametrs | Vērtība |
|---|---|
| Vide | Google Colab (mākoņvide) |
| GPU | NVIDIA Tesla T4, 15 GB (14,6 GB pieejami), compute capability 7.5 |
| Python | 3.11 (atsevišķa virtuālā vide `/content/facelift-venv`) |
| PyTorch / CUDA | 2.4.0 / CUDA 12.4 |
| xformers | 0.0.27.post2 |
| diffusers / transformers | 0.30.3 / 4.44.2 |
| diff-gaussian-rasterization | commit `59f5f77`, kompilēts Colab vidē ar CUDA 12.6 kompilatoru (Colab pašam ir CUDA 13.0) |
| OS, draiveris, RAM | Ubuntu 24.04.4 LTS, NVIDIA draiveris 580.82.07, 12,7 GB RAM |
| Colab sistēmas CUDA | 13.0 (izmantots tikai draiveris; PyTorch lieto savu CUDA 12.4 bibliotēku) |
| Projekta commit izpildes laikā | `5b78529` (FaceLift `0a9420c`) |

Pilnu tabulu ģenerē `scripts/collect_environment.py` → `results/environment.md`, visu pakotņu precīzās versijas → `results/pip_freeze.txt`.

## 5. Ārējie resursi (svari un modeļi)

Modeļu svari **nav iekļauti šajā repozitorijā**. Tie tiek lejupielādēti automātiski, un to licence neļauj tos izplatīt tālāk.

| Resurss | Izmērs | Kā iegūt | Licence |
|---|---|---|---|
| FaceLift svari ([`wlyu/OpenFaceLift`](https://huggingface.co/wlyu/OpenFaceLift)): daudzskatu difūzija + GS-LRM | ~9,3 GB | automātiski pirmajā `run_reconstruction.py` palaišanā → `external/FaceLift/checkpoints/` | Adobe Research License v1.2 (tikai nekomerciāliem pētījumiem) |
| rembg `u2net.onnx` (fona noņemšana) | 176 MB | automātiski pirmajā palaišanā → `~/.u2net/` | rembg: MIT; U²-Net modelis: Apache-2.0 |
| MTCNN svari (sejas noteikšana) | mazi | iekļauti `facenet-pytorch` pakotnē | MIT |
| VGG19 svari (MatConvNet `imagenet-vgg-verydeep-19.mat`) | 548 MB | automātiski no vlfeat.org → `~/.cache/openfacelift/` vai no ceļa vides mainīgajā `VGG19_WEIGHTS_PATH`. Tos izmanto tikai GS-LRM apmācības zudumu funkcija, bet modeļa konstruktors tos ielādē vienmēr. | VGG modeļa autori (Oxford VGG), MatConvNet |
| diff-gaussian-rasterization | — | kompilē `setup_colab.sh` no [GitHub](https://github.com/graphdeco-inria/diff-gaussian-rasterization) | Inria / MPII nekomerciāla licence |

Manuāla lejupielāde (nav obligāta): FaceLift README apraksta, ka failus var ievietot `external/FaceLift/checkpoints/mvdiffusion/pipeckpts/` un `external/FaceLift/checkpoints/gslrm/ckpt_0000000000021125.pt`.

## 6. Instalēšana

### Ieteicamais veids: Colab piezīmju grāmatiņa

1. Atvērt [`notebooks/facelift_colab.ipynb`](notebooks/facelift_colab.ipynb) Google Colab vidē (`File > Open notebook > GitHub`).
2. `Runtime > Change runtime type > T4 GPU`.
3. 2. šūnā ierakstīt sava repozitorija adresi un izpildīt šūnas pēc kārtas.

### Tās pašas komandas bez piezīmju grāmatiņas (Linux ar NVIDIA GPU)

```bash
git clone --recurse-submodules <šī-repozitorija-adrese> facelift-project
cd facelift-project
bash setup/setup_colab.sh                    # vide: /content/facelift-venv (var mainīt ar VENV_DIR=...)
PY=/content/facelift-venv/bin/python
```

`setup_colab.sh` izveido Python 3.11 virtuālo vidi, instalē pakotnes no `setup/requirements-colab.txt` un kompilē Gausa rasterizatoru. Beigās tas pārbauda, vai visi vajadzīgie moduļi importējas.

## 7. Izmaiņas salīdzinājumā ar oriģinālo projektu

Oriģinālā projekta faili **nav mainīti**. Submodulis norāda uz commit `0a9420c`. Visas izmaiņas ir šī repozitorija skriptos.

**Instalēšana.** Oriģinālais `setup_env.sh` 2026. gada decembrī vairs neinstalējas bez kļūdām:

| Izmaiņa | Iemesls |
|---|---|
| Atsevišķa **Python 3.11** virtuālā vide | Oriģināls Python versiju nenorāda. `scikit-image==0.21.0` nav gatavu pakotņu Python 3.12+, un atsevišķa vide novērš konfliktus ar Colab iepriekš instalētajām pakotnēm. |
| Visas versijas vienā failā `requirements-colab.txt` | Oriģinālā 9 secīgas `pip install` komandas var cita citai pārrakstīt versijas; viens fails ļauj pip atrisināt visas atkarības kopā. Versijas ir tās pašas. |
| `rembg` → `rembg[cpu]==2.0.68` | Oriģinālā `rembg` bez versijas. Jaunākā versija prasa `numpy>=2.3`, kas ir pretrunā ar oriģinālā fiksēto `numpy==1.26.4`, un bez `[cpu]` neinstalē ONNX izpildes vidi. 2.0.68 (2025. g. novembris) atbilst citu fiksēto versiju laikam. |
| `diff-gaussian-rasterization` ar `--no-build-isolation`, fiksēts commit | Pakotnes `setup.py` importē `torch`, bet pip ≥ 25.3 katru pakotni būvē izolētā vidē bez `torch`, tāpēc oriģinālā komanda beidzas ar `No module named 'torch'`. |
| Rasterizatora būvēšanai uzinstalēts **CUDA 12.6 kompilators** (`cuda-nvcc-12-6`, `cuda-cudart-dev-12-6`, `cuda-cccl-12-6` no NVIDIA apt repozitorija) blakus Colab CUDA 13.0 | Colab GPU vide tagad ir Ubuntu 24.04 ar CUDA 13.0 ([googlecolab/backend-info](https://github.com/googlecolab/backend-info)). PyTorch 2.4 ir būvēts ar CUDA 12.4, un `torch.utils.cpp_extension` atsakās kompilēt ar citu *galveno* versiju. CUDA 12.4 pakotņu Ubuntu 24.04 nav, tāpēc izmantota 12.6 (atšķirīga *apakšversija* dod tikai brīdinājumu). |
| Rasterizatora failā `cuda_rasterizer/rasterizer_impl.h` pievienota rinda `#include <cstdint>` | Fails izmanto `uint32_t` un `std::uintptr_t`, neiekļaujot `<cstdint>`. Vecāki gcc to iekļāva netieši, bet gcc 13 (Colab) ne, tāpēc būvēšana beidzas ar `'uintptr_t' in namespace 'std' does not name a type`. |
| Pievienots `pillow-heif` | iPhone HEIC fotoattēlu nolasīšanai (`prepare_inputs.py`). |

**Izpilde** (`scripts/run_reconstruction.py` izmanto oriģinālā `inference.py` un `utils_folder/face_utils.py` funkcijas):

| Izmaiņa | Iemesls |
|---|---|
| **Sejas noteikšana ir atklāta.** Visas MTCNN noteiktās sejas un to ticamība tiek saglabātas `run_log.json` un attēlotas `detection.png`. Ja seja netiek atrasta, izpilde **apstājas ar kļūdu**. | Oriģināls šādā gadījumā tikai izdrukā vienu brīdinājuma rindu, turpina ar visu neapgriezto attēlu un tomēr izveido 3D galvu. To viegli sajaukt ar īstu rezultātu, bet uzdevums prasa neuzdot neizdevušos rezultātu par veiksmīgu. |
| Papildu mēģinājumi: `--min-confidence`, `--face-box`, `--crop-mode none` | Dokumentētiem risinājuma mēģinājumiem, ja profila seja netiek noteikta. `--face-box` izmanto to pašu FaceLift izlīdzināšanas kodu (`crop_face`), tikai ar norādītu sejas rāmi. |
| `--crop-mode none` patiešām izslēdz apgriešanu | Oriģinālā `--auto_crop` ir `action="store_true", default=True`, tāpēc to nav iespējams izslēgt. |
| Uz GPU ar compute capability < 8.0 (piem., **T4**) GS-LRM izmanto PyTorch `scaled_dot_product_attention`, nevis xformers FlashAttention | GS-LRM vienmēr pieprasa FlashAttention kodolus, kas pastāv tikai Ampere un jaunākiem GPU, tāpēc uz T4 oriģināls avarē. Abi ceļi aprēķina to pašu precīzo uzmanības mehānismu; alternatīvais ceļš jau ir FaceLift kodā (`use_flashatt_v2=False`). |
| Difūzijas modelis tiek atbrīvots pirms GS-LRM ielādes; GS-LRM darbojas `eval()` režīmā ar `torch.no_grad()` | Lai ietilptu Colab 15 GB GPU un ~12 GB RAM (GS-LRM kontrolpunkts vien ir 3,7 GB). To pašu dara arī oficiālā HuggingFace demonstrācija. |
| Viens fotoattēls vienā palaišanā, `run_log.json` ar iestatījumiem, laikiem un GPU atmiņu | Katrai ievadei atsevišķa mape un atkārtojams pieraksts. |

Uz parauga attēla pārbaudīts, ka `run_reconstruction.py` izlīdzinātais `input.png` sakrīt pikseli pa pikselim ar oriģinālā `preprocess_image()` rezultātu.

**Jauni skripti:** `prepare_inputs.py` (priekšapstrāde), `render_views.py` (renderi no izvēlētiem skatpunktiem; kameras izmanto tās pašas konvencijas kā FaceLift `get_turntable_cameras()`, visas 150 kameras pārbaudītas skaitliski), `collect_environment.py` (vides pieraksts).

## 8. Fotoattēli un priekšapstrāde

### Uzņemšana

Abi fotoattēli uzņemti ar iPhone (HEIC formāts, 4284×5712 px) vienā sesijā telpās: gaiša, vienkrāsaina tapešu siena kā fons, silts mākslīgais apgaismojums bez izteiktām ēnām, kamera aptuveni acu augstumā. Attālums abos bija līdzīgs: noteiktās sejas augstums sagatavotajos attēlos ir 672 px (pretskats) un 691 px (profils). Mute aizvērta; pretskatā redzams viegls smaids (mutes kaktiņi nedaudz pacelti).

| Fails | Poza |
|---|---|
| `frontal.HEIC` | pretskats: skatiens kamerā, galva taisni, visa seja redzama |
| `profile.HEIC` | profils: galva pagriezta ~80–90° pa kreisi, tāpēc redzama **sejas labā puse**; redzams deguns, lūpas, zods un auss. Zods nedaudz pacelts, skatiens vērsts vēl tālāk pa labi. |

Oriģināli glabājas `data/raw/` un iesniegti ORTUS. Publiskajā repozitorijā tie nav iekļauti (`.gitignore`).

### Priekšapstrāde (`scripts/prepare_inputs.py`)

Oriģinālie faili netiek mainīti. To SHA-256 kontrolsummas ir saglabātas `data/prepared/preprocessing_log.json`. Katram fotoattēlam:

1. **pagriešana stāvus** pēc EXIF `Orientation` atzīmes (telefoni attēlu glabā sāniski un tikai iestata šo atzīmi; bez tā sejas detektors redzētu guļošu seju);
2. pārveidošana par 8 bitu **RGB**;
3. **samazināšana**, lai garākā mala būtu ≤ 1600 px (Lanczos, nekad nepalielina). Seja telefona fotoattēlā ir daudz lielāka par FaceLift 512×512 ievadi, tāpēc noderīga informācija nezūd, bet fona noņemšana un sejas noteikšana kļūst ātrāka;
4. saglabāšana kā bezzudumu **PNG bez metadatiem** (noņemti EXIF un GPS dati).

Apgriešanu, fona noņemšanu un izlīdzināšanu skripts **neveic**. Tā ir FaceLift metodes daļa (1. solis 2. nodaļā), un tās rezultāts katrai ievadei saglabāts kā `results/<ievade>/input.png`:

- fons noņemts ar rembg (u2net) un aizstāts ar baltu;
- seja noteikta ar MTCNN (ticamības slieksnis 0,8, izvēlas lielāko seju);
- attēls mērogots un nobīdīts tā, lai sejas izmērs būtu ~194 px un centrs (252, 280) 512×512 attēlā. Šīs vērtības ir FaceLift apmācības datu statistika.

Faktiskie soļi (`data/prepared/preprocessing_log.json`):

| | Oriģināls | Sagatavotais | FaceLift sejas rāmis | Mērogs izlīdzināšanā |
|---|---|---|---|---|
| pretskats | HEIC 4284×5712, EXIF orientācija 1 | PNG 1200×1600 (koef. 0,2801) | 503×672 px, ticamība 1,0 | 0,3305 |
| profils | HEIC 4284×5712, EXIF orientācija 1 | PNG 1200×1600 (koef. 0,2801) | 405×691 px, ticamība 1,0 | 0,3545 |

pillow-heif HEIC attēlu jau atdod stāvus, tāpēc papildu pagriešana nebija vajadzīga. Profila sejas rāmis aptver tikai sejas priekšējo daļu (no vaiga līdz deguna galam), tāpēc izlīdzinātajā `input.png` galva ir nobīdīta pa labi un ~7 % lielāka nekā pretskatā (0,3545 / 0,3305 = 1,07): FaceLift izlīdzināšanas statistika ir veidota pretskata sejām.

## 9. Palaišana

Visas komandas izpilda no repozitorija saknes. `PY=/content/facelift-venv/bin/python`.

```bash
# 1. Priekšapstrāde: data/raw/ → data/prepared/
$PY scripts/prepare_inputs.py

# 2. Pretskata rekonstrukcija
$PY scripts/run_reconstruction.py --image data/prepared/frontal.png

# 3. Profila rekonstrukcija: atsevišķi, ar to pašu metodi un iestatījumiem
$PY scripts/run_reconstruction.py --image data/prepared/profile.png

# 3b. Tikai ja profila seja netika noteikta: dokumentēti mēģinājumi, katrs savā mapē
$PY scripts/run_reconstruction.py --image data/prepared/profile.png --min-confidence 0.5 --run-name profile_conf050
$PY scripts/run_reconstruction.py --image data/prepared/profile.png --face-box X1 Y1 X2 Y2 --run-name profile_manual_box
$PY scripts/run_reconstruction.py --image data/prepared/profile.png --crop-mode none --run-name profile_no_crop

# 4. Renderi no izvēlētiem skatpunktiem ar parakstiem (katram veiksmīgam rezultātam)
$PY scripts/render_views.py --run-dir results/frontal --gif

# 5. Vides pieraksts
$PY scripts/collect_environment.py
```

**Būtiskie iestatījumi** (FaceLift noklusējuma vērtības, nav mainītas):

| Iestatījums | Vērtība |
|---|---|
| Nejaušības sēkla (`--seed`) | 4 |
| Difūzijas soļi (`--steps`) | 50 |
| Guidance scale (`--guidance-scale`) | 3,0 |
| Ievades izmērs | 512×512 |
| Sejas noteikšanas slieksnis | 0,8 |
| Gausa filtri pirms saglabāšanas | kā oriģinālā `inference.py` (`opacity 0,04`, `scaling 0,1`, `floater 0,6`, apgriešanas kaste ±0,91) |

Faktiski izpildītā komanda, laiki un GPU atmiņa katrai palaišanai ir `results/<ievade>/run_log.json`. Uz T4:

| Solis | pretskats | profils | GPU atmiņa (maks.) |
|---|---|---|---|
| fona noņemšana + sejas noteikšana | 4,2 s | 3,7 s | 0,1 GB |
| svaru lejupielāde (tikai pirmo reizi) | 51 s | — | — |
| daudzskatu difūzija (50 soļi) | 69 s | 67 s | 6,6 GB |
| GS-LRM rekonstrukcija | 52 s | 33 s | 4,3–4,6 GB |
| 360° video | 5 s | 4 s | 0,7 GB |

## 10. Rezultātu atrašanās vietas

Katrai ievadei sava mape `results/<ievade>/` (`frontal`, `profile`, papildu mēģinājumiem `profile_...`):

| Fails | Saturs |
|---|---|
| `detection.png` | fotoattēls bez fona ar noteiktajām sejām (zaļa = izmantota, sarkana = noraidīta) un ticamību |
| `input.png` | FaceLift apgrieztā un izlīdzinātā 512×512 ievade |
| `multiview.png` | difūzijas modeļa ģenerētie skati |
| `gaussians.ply` | **galvenais rezultāts**: 3D Gausa attēlojums (oriģinālais formāts) |
| `output.png` | Gausa attēlojuma renderi no 6 skatu virzieniem |
| `turntable.mp4` | 360° rotācijas video |
| `views/*.png`, `views/*_labelled.png` | renderi no izvēlētiem skatpunktiem, ar parakstu un bez |
| `views/contact_sheet.png` | ievade + visi skati vienā attēlā |
| `views/turntable.gif` | neliela animācija README failam |
| `run_log.json` | statuss, komanda, iestatījumi, sejas noteikšana, laiki, GPU atmiņa, failu izmēri |

Izmēri: `frontal/gaussians.ply` 36,9 MB (161 747 Gausi), `profile/gaussians.ply` 31,3 MB (137 256 Gausi), `turntable.mp4` 6,3 MB un 7,0 MB. Visi ir zem GitHub 100 MB faila limita, tāpēc ir iekļauti repozitorijā. `.ply` failu var apskatīt pārlūkā, piemēram, ar [SuperSplat](https://superspl.at/editor). Mapes `results/detect_*` (ātrā sejas noteikšanas pārbaude no piezīmju grāmatiņas 6. soļa) repozitorijā nav.

## 11. Rezultātu ekrānattēli

Skatpunktu nosaukumi: `yaw` ir kameras pagrieziens ap galvu (0° = FaceLift "priekšas" kamera), `pitch` ir kameras pacēlums (negatīvs = no apakšas). **yaw +90° rāda galvas kreiso pusi, yaw −90° labo pusi**, t. i., to pašu pusi, kas redzama `profile.HEIC`. Katrs ekrānattēls ir parakstīts ar ievades failu un skatpunktu.

### Ievade: `frontal.HEIC` (veiksmīgs)

![frontal: kopskats](results/frontal/views/contact_sheet.png)

| Pretskats | Trīs ceturtdaļu skats | Sānskats (labā puse) | No apakšas |
|---|---|---|---|
| ![](results/frontal/views/front_labelled.png) | ![](results/frontal/views/yaw_plus45_labelled.png) | ![](results/frontal/views/yaw_minus90_labelled.png) | ![](results/frontal/views/below_labelled.png) |

Difūzijas modeļa ģenerētie 6 skati (GS-LRM ievade):

![frontal multiview](results/frontal/multiview.png)

360° rotācija: ![frontal turntable](results/frontal/views/turntable.gif)

### Ievade: `profile.HEIC` (izpildīts, bet ģeometriski nederīgs, sk. 12.3)

![profile: kopskats](results/profile/views/contact_sheet.png)

| yaw 0° ("priekšas" kamera) | yaw +45° | yaw −45° | Aizmugure |
|---|---|---|---|
| ![](results/profile/views/front_labelled.png) | ![](results/profile/views/yaw_plus45_labelled.png) | ![](results/profile/views/yaw_minus45_labelled.png) | ![](results/profile/views/back_labelled.png) |

Difūzijas modeļa ģenerētie 6 skati. Pirmais atkārto ievadi, un modelis to uzskata par "priekšu":

![profile multiview](results/profile/multiview.png)

360° rotācija: ![profile turntable](results/profile/views/turntable.gif)

## 12. Analīze

### 12.1. Kuras redzamās sejas proporcijas vai pazīmes šķiet saglabātas?

Pretskata rekonstrukcijā (`frontal.HEIC`):

- **No priekšas (yaw 0°) seja ļoti tuva ievadei:** uzacu forma un biezums, acu forma un attālums starp tām, deguna platums un nāsu forma, mutes platums ar vieglo smaidu, sejas ovāls, vidus šķirtne un mati pār pieri. Identitāte ir viegli atpazīstama.
- **Trīs ceturtdaļu skatos (±45°)** šīs pazīmes saglabājas, un rotācija ir vienmērīga: galva izskatās kā viens konsekvents objekts.
- **Krāsas un vispārējā forma:** matu krāsa, ādas tonis, īsā frizūra, kakls un tumšais apģērbs ir ticami arī no sāniem un aizmugures.
- **Sānskatā** (salīdzinājums ar īsto profila foto 12.6. nodaļā) aptuveni sakrīt pazīmju izkārtojums: auss atrodas aiz vaiga apmēram acu–deguna augstumā, un pieres–deguna–lūpu–zoda secība un matu līnija virs auss ir līdzīga.

### 12.2. Kādas atšķirības vai defektus novērojat, un ar ko tie varētu būt saistīti?

| Novērojums | Iespējamais cēlonis |
|---|---|
| No sāniem **deguns mazāks un mazāk izvirzīts**, **zods un žokļa leņķis mīkstāki** nekā īstajā profila foto | Pretskatā dziļums nav tieši redzams, tāpēc modelis to prognozē no sintētisko galvu apmācības datiem. Ietekmē arī telefona perspektīva tuvā attālumā un tas, ka FaceLift pieņem citu kameru (50° redzes lauks). |
| **Auss mazāka un vairāk pārklāta ar matiem**, mati sānos garāki un pilnāki ("bļodas" forma), bet īstenībā sāni ir īsāki un auss atsegta | **Aizsegums:** pretskatā ausis gandrīz pilnībā paslēptas matos, tāpēc to formu un frizūras sānus modelis izdomā. |
| Āda **gludāka**, sīkās detaļas (poras, apsārtums, rugāji) izlīdzinātas | **Attēla kvalitāte / metode:** 512×512 ievade, difūzijas modeļa ģenerētie skati un Gausi bez skata atkarīgas krāsas (`sh_degree 0`). |
| Džemperis vienkāršots (nav rāvējslēdzēja, kapuces forma izplūdusi), plecu malās **tumši, izplūduši plankumi**, apakšējā mala nogriezta | Ķermenis ir ārpus metodes mērķa; FaceLift filtri izmet Gausus ārpus kastes ±0,91 un lielos "peldošos" Gausus. |
| Vieglais **smaids saglabājies visos skatos** | **Izteiksme** tiek "iecepta" ģeometrijā; metode to neatdala no identitātes. |
| Ģenerētie skati nav pilnīgi vienādi (sānu skatos mati gaišāki, cits apgaismojums) | Difūzijas modelis katru skatu ģenerē ar nelielām atšķirībām; GS-LRM tās vidējo. |

### 12.3. Kā atšķiras pretskata un profila ievades rezultāti?

Profila apstrāde **tehniski izdevās**: MTCNN atrada seju ar ticamību 1,0 (`results/profile/run_log.json`: `"status": "success"`), tāpēc papildu mēģinājumi (`--min-confidence`, `--face-box`, `--crop-mode none`) nebija vajadzīgi. **Ģeometriski rezultāts tomēr nav derīgs**, un to nevar uzskatīt par profila rekonstrukciju:

1. **FaceLift pieņem, ka ievade ir pretskats.** Daudzskatu difūzija profilu uztvēra kā "priekšu" un ģenerēja pārējos skatus attiecībā pret to (`results/profile/multiview.png`). 2.–4. skatā redzama auss un pakausis, bet sejas priekšpuse parādās tikai 5. skatā (kreisais profils, +90° kamera) un 6. skatā (gandrīz pretskats, +45° kamera). Turklāt šī seja ir izdomāta: biezākas, izliektas uzacis, tumša svītra pierē, platāka seja, citāda frizūra pār pieri.
2. **Skati neatbilst vienai galvai, tāpēc GS-LRM izveido "čaulu"**, kas katru ievades skatu atkārto tikai no savas kameras. To parāda viena un tā pati kamera pirms un pēc FaceLift Gausu filtrēšanas:

   ![filtrēšanas ietekme](docs/screenshots/filtresanas_ietekme_yaw0.png)

   Pretskata rezultātam abi attēli sakrīt. Profilam pirms filtrēšanas priekšas kamera rāda ievades profilu ar caurspīdīgu, dubultotu kaklu. Saglabātajā `gaussians.ply` no tās pašas kameras redzama plata, deformēta seja ar artefaktiem pierē, jo profila izskatu nesa Gausi, kurus filtrs izmet. (Ka mani renderi ir pareizi, pārbaudīts: `render_views.py` yaw 0° renders sakrīt ar FaceLift paša `turntable.mp4` pirmo kadru, vidējā starpība < 1 no 255.)
3. **Arī izlīdzināšana nav paredzēta profilam:** sejas rāmis aptver tikai sejas priekšējo daļu, tāpēc galva ir nobīdīta un ~7 % lielāka (8. nodaļa).

Pretskata ievade dod konsekventu, ticamu galvu; profila ievade dod reālistiskus atsevišķus skatus, bet nesaskaņotu 3D objektu.

### 12.4. Kuri apgabali ievadē nebija redzami un tāpēc ir metodes prognoze?

- **Pretskata ievadei:** pakausis un visa galvas aizmugure, ausis (gandrīz paslēptas matos), frizūra sānos, sejas sānu dziļums (deguna izvirzījums, acu iedobumi, zoda izvirzījums), zoda apakšpuse un kakls no apakšas. 12.6. nodaļas salīdzinājums parāda, ka tieši šajos apgabalos (deguna izvirzījums, auss, sānu mati) rodas lielākās atšķirības.
- **Profila ievadei:** visa sejas kreisā puse, seja no priekšas (platums, acu attālums, uzacu forma), pakausis. Ģenerētā seja no priekšas nesakrīt ar īsto pretskata foto.

Visi šie apgabali nāk no difūzijas modeļa ģenerētajiem skatiem (`multiview.png`), nevis no novērojuma.

### 12.5. Vizuālā ticamība nav ģeometriskā precizitāte

- Pretskata rekonstrukcija izskatās reālistiska un vienmērīgi rotē, bet no sāniem deguna izvirzījums, auss un frizūra atšķiras no īstā profila. Ticams renders **nepierāda pareizu formu**.
- Profila gadījums ir galējs piemērs: FaceLift iekšējie renderi katrā ievades kamerā izskatās pārliecinoši, bet 3D galva nav saskaņota. Pat vairāki reālistiski skati neko nepierāda par ģeometriju.
- FaceLift **apzināti izmet absolūto mērogu**: priekšapstrādē katra seja tiek mērogota līdz vienam un tam pašam izmēram (~194 px 512 px attēlā), un rezultāts ir normalizētās koordinātēs (kameras 2,7 vienību attālumā, apgriešanas kaste ±0,91). Tāpēc no rezultāta **nevar iegūt izmērus milimetros**, un šajā darbā tie netiek norādīti.
- Arī proporciju precizitāti bez neatkarīga etalona var vērtēt tikai kvalitatīvi.

### 12.6. Pārbaude

**Šajā darbā veikta daļēja pārbaude.** Profila fotoattēls netika izmantots pretskata rekonstrukcijā, tāpēc tas ir neatkarīgs skatpunkts. Salīdzinājumā ar pretskata rekonstrukcijas renderu no tās pašas puses (yaw −90°):

![pārbaude ar profila foto](docs/screenshots/parbaude_profils_pret_rekonstrukciju.png)

- **Sakrīt:** vispārējais galvas un sejas izkārtojums, auss novietojums aiz vaiga, matu līnija virs pieres, ādas un matu krāsa.
- **Atšķiras:** īstais deguns ir garāks un vairāk izvirzīts ar noapaļotu galu, īstais zods un žokļa leņķis ir izteiktāki, auss ir lielāka un pilnībā atsegta, un mati sānos ir īsāki.
- **Ierobežojumi:** poza nav identiska (fotoattēlā galva pagriezta ~80–90°, zods nedaudz pacelts, skatiens sāņus), un mērogs izlīdzināts tikai vizuāli. Tāpēc salīdzinājums ir kvalitatīvs.

**Ierosinātā pilnā pārbaude:** tajā pašā sesijā uzņemt kontrolfotoattēlu ~45° leņķī ar fiksētu galvas pozu, renderēt Gausa attēlojumu ar `render_views.py` tādā pašā leņķī un salīdzināt:

1. siluetu (deguna, zoda, žokļa kontūru), pārklājot abus attēlus pēc mēroga un nobīdes izlīdzināšanas;
2. sejas orientieru (acu kaktiņi, deguna gals, mutes kaktiņi, zods) relatīvos attālumus, ko abos attēlos nosaka ar to pašu orientieru detektoru.

Precīzākai pārbaudei var izmantot kalibrētu 3D skenējumu (piem., ar strukturētās gaismas skeneri) un salīdzināt Gausu centrus ar skenējuma virsmu pēc līdzības transformācijas (rotācija, nobīde, mērogs), jo FaceLift mērogs nav metrisks.

## 13. Zināmās kļūdas un ierobežojumi

- **FlashAttention uz T4:** oriģinālais GS-LRM kods uz GPU ar compute capability < 8.0 avarē; šeit tas apiets (7. nodaļa).
- **Oriģinālā instalēšana:** `setup_env.sh` vairs neinstalējas bez izmaiņām (7. nodaļa).
- **CUDA versijas Colab vidē:** rasterizators tiek kompilēts ar CUDA 12.6, bet PyTorch izmanto savu CUDA 12.4 izpildes bibliotēku. Šāda apakšversiju atšķirība CUDA 12 ietvaros ir atbalstīta, bet, ja Colab mainīs vidi (piem., noņems NVIDIA apt repozitoriju), `setup_colab.sh` apstāsies ar skaidru kļūdu.
- **Profila ievade:** FaceLift pieņem pretskata ievadi (fiksētas kameru pozīcijas). Šeit profila seja tika noteikta (ticamība 1,0) un izpilde beidzās veiksmīgi, bet rezultāts ir nesaskaņota 3D galva ar izdomātu seju no priekšas (12.3. nodaļa). Tas jāuzskata par kļūmi, nevis profila rekonstrukciju.
- **`--crop-mode none` kropļo proporcijas,** ja fotoattēls nav kvadrātveida: oriģinālā funkcija mērogo uz 512×512, nesaglabājot malu attiecību. Kropļojuma koeficienti tiek ierakstīti `run_log.json`.
- **Nejaušība:** difūzija ir stohastiska; rezultāts ir atkārtojams ar to pašu sēklu (4) un tām pašām versijām, bet cita sēkla dod citu (arī ticamu) galvu. Tas vēlreiz parāda, ka neredzamās daļas ir prognoze.
- **Nav metriskā mēroga** (12.5. nodaļa).
- **Faili:** `gaussians.ply` (31–37 MB) un `turntable.mp4` (6–7 MB) ir zem GitHub 100 MB limita un iekļauti repozitorijā; daudz lielāki rezultāti būtu jāglabā ārpus tā.
- **Papildu lejupielāde no vlfeat.org:** GS-LRM konstruktors vienmēr lejupielādē 548 MB VGG19 svarus, kas vajadzīgi tikai apmācībai. Ja vlfeat.org nav pieejams, rekonstrukcija nesākas; tad failu var ievietot ar `VGG19_WEIGHTS_PATH` (5. nodaļa).
- **Colab:** sesijas laiks ierobežots, un pēc sesijas beigām faili tiek dzēsti, tāpēc rezultāti jāsaglabā (piezīmju grāmatiņas 12. solis).
- **Ķermeņa artefakti:** plecu un džempera malās ir izplūduši, tumši "peldoši" Gausi un nogriezta apakšmala (12.2. nodaļa).
- **Ģenerēto skatu nesaskaņotība:** difūzijas skati atšķiras apgaismojumā un matu tonī; profila gadījumā tie neatbilst vienai galvai.
- **Vides pieraksts:** `results/environment.json` laukā `nvcc` redzams Colab sistēmas kompilators (CUDA 13.0), nevis CUDA 12.x kompilators, ar ko `setup_colab.sh` būvē rasterizatoru (tā izvadē: `Building with ... release 12.6`).

## 14. Atsauces un licences

- W. Lyu, Y. Zhou, M.-H. Yang, Z. Shu. *FaceLift: Learning Generalizable Single Image 3D Face Reconstruction from Synthetic Heads.* ICCV 2025. [arXiv:2412.17812](https://arxiv.org/abs/2412.17812), [projekta lapa](https://weijielyu.github.io/FaceLift), [kods](https://github.com/weijielyu/FaceLift).
- FaceLift balstās uz [Era3D](https://penghtyx.github.io/Era3D/) (daudzskatu difūzija) un [GS-LRM](https://sai-bi.github.io/project/gs-lrm/) (Gausa rekonstrukcija).
- 3D Gausa renderēšana: [graphdeco-inria/diff-gaussian-rasterization](https://github.com/graphdeco-inria/diff-gaussian-rasterization).
- Fona noņemšana: [rembg](https://github.com/danielgatis/rembg); sejas noteikšana: MTCNN no [facenet-pytorch](https://github.com/timesler/facenet-pytorch).

Licences: FaceLift kods: Apache-2.0; FaceLift modeļu svari: Adobe Research License v1.2 (nekomerciāliem pētījumiem); diff-gaussian-rasterization: nekomerciāla Inria/MPII licence. Šī repozitorija skripti izmantoti tikai mācību nolūkā.
