# 3D sejas rekonstrukcija no viena fotoattēla ar FaceLift

Datorredzes praktiskais darbs: esošas 3D sejas rekonstrukcijas metodes palaišana ar saviem fotoattēliem (pretskats un profils), rezultātu vizualizēšana un analīze.

- **Metode:** FaceLift (ICCV 2025), oriģinālais projekts: <https://github.com/weijielyu/FaceLift>
- **Izmantotā versija:** commit [`0a9420c`](https://github.com/weijielyu/FaceLift/tree/0a9420c1480db1e22daa6dee192b76a013295992), pievienots kā git submodulis mapē `external/FaceLift/` (oriģinālais kods nav mainīts)
- **Vide:** Google Colab, NVIDIA T4 GPU
- **Galvenais izpildes punkts:** [`notebooks/facelift_colab.ipynb`](notebooks/facelift_colab.ipynb)

> Vietas, kas jāaizpilda pēc savas palaišanas, ir apzīmētas ar **[AIZPILDĪT]**.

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
| GPU | NVIDIA T4, 15 GB, compute capability 7.5 **[AIZPILDĪT no `results/environment.md`]** |
| Python | 3.11 (atsevišķa virtuālā vide `/content/facelift-venv`) |
| PyTorch / CUDA | 2.4.0 / CUDA 12.4 |
| xformers | 0.0.27.post2 |
| diffusers / transformers | 0.30.3 / 4.44.2 |
| diff-gaussian-rasterization | commit `59f5f77`, kompilēts Colab vidē ar CUDA 12.6 kompilatoru (Colab pašam ir CUDA 13.0) |
| OS, draiveris, RAM | **[AIZPILDĪT no `results/environment.md`]** |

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

**[AIZPILDĪT: ierīce (piem., iPhone 17, galvenā kamera), datums, apgaismojums, fons, attālums]**

Abi fotoattēli uzņemti vienā sesijā: neitrāls fons, vienmērīgs apgaismojums, neitrāla izteiksme ar aizvērtu muti, kamera aptuveni acu augstumā, līdzīgs attālums.

| Fails | Poza |
|---|---|
| `frontal.jpg` | pretskats: skatiens kamerā, galva taisni, visa seja redzama |
| `profile.jpg` | profils: galva pagriezta ~90° pa **[AIZPILDĪT: kreisi/labi]**, redzams deguns, lūpas, zods |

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

**[AIZPILDĪT: faktiskie izmēri un soļi no `preprocessing_log.json`, piem., "4032×3024 → pagriezts → 1200×1600"]**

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

Faktiski izpildītā komanda, laiki un GPU atmiņa katrai palaišanai ir `results/<ievade>/run_log.json`.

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

`gaussians.ply` un `turntable.mp4` var būt lieli (GitHub faila limits ir 100 MB), tāpēc pēc noklusējuma tie nav repozitorijā (`.gitignore`). Faktiskie izmēri: **[AIZPILDĪT no `run_log.json` → `outputs`]**. Tie pieejami: **[AIZPILDĪT: Google Drive saite vai GitHub Release]**. `.ply` failu var apskatīt pārlūkā, piemēram, ar [SuperSplat](https://superspl.at/editor).

## 11. Rezultātu ekrānattēli

Skatpunktu nosaukumi: `yaw` ir kameras pagrieziens ap galvu (0° = pretskats), `pitch` ir kameras pacēlums (negatīvs = no apakšas). **[AIZPILDĪT pēc renderu apskates: yaw +90° rāda galvas kreiso/labo pusi]**

### Ievade: `frontal.jpg`

![frontal: kopskats](results/frontal/views/contact_sheet.png)

| Pretskats | Trīs ceturtdaļu skats | Sānskats | No apakšas |
|---|---|---|---|
| ![](results/frontal/views/front_labelled.png) | ![](results/frontal/views/yaw_plus45_labelled.png) | ![](results/frontal/views/yaw_plus90_labelled.png) | ![](results/frontal/views/below_labelled.png) |

Difūzijas modeļa ģenerētie skati: ![frontal multiview](results/frontal/multiview.png)

### Ievade: `profile.jpg`

**[AIZPILDĪT: ja izdevās, tāds pats bloks ar `results/profile/...`; ja neizdevās, `results/profile/detection.png`, kļūdas teksts no `run_log.json` un ekrānattēls no Colab]**

## 12. Analīze

> **[AIZPILDĪT pēc rezultātu apskates.]** Zemāk katram jautājumam ir sagatavota struktūra un fakti par metodi, kas tieši ietekmē atbildi.

### 12.1. Kuras redzamās sejas proporcijas vai pazīmes šķiet saglabātas?

**[AIZPILDĪT]** Salīdzināt pretskata renderu (`front`) ar `input.png`: acu attālums, deguna platums, mutes platums, sejas ovāls un matu līnija. Trīs ceturtdaļu un sānskatā: deguna profils, zoda izvirzījums un žokļa līnija salīdzinājumā ar `profile.jpg`.

### 12.2. Kādas atšķirības vai defektus novērojat, un ar ko tie varētu būt saistīti?

**[AIZPILDĪT]** Iespējamie cēloņi, ko pārbaudīt:

- **poza:** neliels galvas sasvērums pretskata fotoattēlā difūzijas modelim izskatās kā sejas asimetrija;
- **izteiksme:** modelis apmācīts uz sintētiskām galvām, un izteiksme tiek "iecepta" ģeometrijā;
- **attēla kvalitāte un perspektīva:** telefona platleņķa objektīvs tuvu sejai palielina degunu; FaceLift pieņem kameru ar 50° redzes lauku 2,7 vienību attālumā;
- **aizsegums:** mati, ausis, kakls; rembg var nogriezt matu malas vai pleca daļu;
- **difūzijas "halucinācijas":** detaļas, kas izskatās ticami, bet nav ievadē (ausu forma, matu tekstūra aizmugurē).

### 12.3. Kā atšķiras pretskata un profila ievades rezultāti (vai kāpēc profila apstrāde neizdevās)?

**[AIZPILDĪT]** FaceLift kods pieņem, ka ievade ir **pretskats**: ģenerētie skati tiek piesaistīti fiksētām kameru pozīcijām (priekša, ±45°, ±90°, aizmugure, visas acu augstumā), un ievade vienmēr kļūst par "priekšu". Ievadot profilu, metode to apstrādā tā, it kā deguna sāns būtu sejas priekšpuse, tāpēc sagaidāms, ka galva būs nepareizi "pagriezta" vai deformēta. Turklāt sejas detektors MTCNN pilnā profilā bieži dod zemāku ticamību vai seju neatrod vispār; to parāda `detection.png`. Rezultāts no `run_log.json` (`status`, `detections`, `error`) un, ja bija, papildu mēģinājumu rezultāti: **[AIZPILDĪT]**.

### 12.4. Kuri apgabali ievadē nebija redzami un tāpēc ir metodes prognoze?

- **Pretskata ievadei:** pakausis un galvas aizmugure, ausu aizmugure, sejas sānu dziļums (deguna izvirzījums, acu iedobumu dziļums, zoda izvirzījums) un zoda apakšpuse. Pretskatā dziļums nav tieši novērojams, tikai netieši (ēnas, perspektīva).
- **Profila ievadei:** visa otra sejas puse (simetrijas pieņēmums), sejas platums, acu attālums, pakausis.

Visi šie apgabali nāk no difūzijas modeļa ģenerētajiem skatiem (`multiview.png`), nevis no novērojuma.

### 12.5. Vizuālā ticamība nav ģeometriskā precizitāte

- Reālistisks renders vai vienmērīga rotācija (`turntable.mp4`) parāda tikai to, ka **rezultāts ir iekšēji konsekvents un ticams**, nevis to, ka tas atbilst manai galvai fiziski.
- FaceLift **apzināti izmet absolūto mērogu**: priekšapstrādē katra seja tiek mērogota līdz vienam un tam pašam izmēram (~194 px 512 px attēlā), un rezultāts ir normalizētās koordinātēs (kameras 2,7 vienību attālumā, apgriešanas kaste ±0,91). Tāpēc no rezultāta **nevar iegūt izmērus milimetros**, un šajā darbā tie netiek norādīti.
- Pat proporciju (piem., deguna garums pret sejas platumu) precizitāti nevar apgalvot bez neatkarīga etalona, jo neredzamās daļas ir ģenerētas.

### 12.6. Ierosinātā pārbaude

**Papildu kontrolfotoattēls no cita skatpunkta.** Tajā pašā sesijā uzņemt trešo fotoattēlu ~45° leņķī (to neizmanto rekonstrukcijā). Pēc tam renderēt Gausa attēlojumu ar `render_views.py` tādā pašā leņķī un salīdzināt:

1. siluetu (deguna, zoda, žokļa kontūru), pārklājot abus attēlus pēc mēroga un nobīdes izlīdzināšanas;
2. sejas orientieru (acu kaktiņi, deguna gals, mutes kaktiņi, zods) relatīvos attālumus, ko abos attēlos nosaka ar to pašu orientieru detektoru.

Tā pārbauda ģeometriju tieši tajos apgabalos, kas pretskatā nebija redzami. Precīzākai pārbaudei var izmantot kalibrētu 3D skenējumu (piem., ar strukturētās gaismas skeneri) un salīdzināt Gausu centrus ar skenējuma virsmu pēc līdzības transformācijas (rotācija, nobīde, mērogs), jo FaceLift mērogs nav metrisks.

## 13. Zināmās kļūdas un ierobežojumi

- **FlashAttention uz T4:** oriģinālais GS-LRM kods uz GPU ar compute capability < 8.0 avarē; šeit tas apiets (7. nodaļa).
- **Oriģinālā instalēšana:** `setup_env.sh` vairs neinstalējas bez izmaiņām (7. nodaļa).
- **CUDA versijas Colab vidē:** rasterizators tiek kompilēts ar CUDA 12.6, bet PyTorch izmanto savu CUDA 12.4 izpildes bibliotēku. Šāda apakšversiju atšķirība CUDA 12 ietvaros ir atbalstīta, bet, ja Colab mainīs vidi (piem., noņems NVIDIA apt repozitoriju), `setup_colab.sh` apstāsies ar skaidru kļūdu.
- **Profila ievade:** FaceLift pieņem pretskata ievadi (fiksētas kameru pozīcijas), un MTCNN pilnā profilā bieži nesasniedz ticamības slieksni. **[AIZPILDĪT: kas notika ar profilu]**
- **`--crop-mode none` kropļo proporcijas,** ja fotoattēls nav kvadrātveida: oriģinālā funkcija mērogo uz 512×512, nesaglabājot malu attiecību. Kropļojuma koeficienti tiek ierakstīti `run_log.json`.
- **Nejaušība:** difūzija ir stohastiska; rezultāts ir atkārtojams ar to pašu sēklu (4) un tām pašām versijām, bet cita sēkla dod citu (arī ticamu) galvu. Tas vēlreiz parāda, ka neredzamās daļas ir prognoze.
- **Nav metriskā mēroga** (12.5. nodaļa).
- **Lieli faili:** `gaussians.ply` un `turntable.mp4` nav repozitorijā (10. nodaļa).
- **Papildu lejupielāde no vlfeat.org:** GS-LRM konstruktors vienmēr lejupielādē 548 MB VGG19 svarus, kas vajadzīgi tikai apmācībai. Ja vlfeat.org nav pieejams, rekonstrukcija nesākas; tad failu var ievietot ar `VGG19_WEIGHTS_PATH` (5. nodaļa).
- **Colab:** sesijas laiks ierobežots, un pēc sesijas beigām faili tiek dzēsti, tāpēc rezultāti jāsaglabā (piezīmju grāmatiņas 12. solis).
- **[AIZPILDĪT: citas novērotās problēmas]**

## 14. Atsauces un licences

- W. Lyu, Y. Zhou, M.-H. Yang, Z. Shu. *FaceLift: Learning Generalizable Single Image 3D Face Reconstruction from Synthetic Heads.* ICCV 2025. [arXiv:2412.17812](https://arxiv.org/abs/2412.17812), [projekta lapa](https://weijielyu.github.io/FaceLift), [kods](https://github.com/weijielyu/FaceLift).
- FaceLift balstās uz [Era3D](https://penghtyx.github.io/Era3D/) (daudzskatu difūzija) un [GS-LRM](https://sai-bi.github.io/project/gs-lrm/) (Gausa rekonstrukcija).
- 3D Gausa renderēšana: [graphdeco-inria/diff-gaussian-rasterization](https://github.com/graphdeco-inria/diff-gaussian-rasterization).
- Fona noņemšana: [rembg](https://github.com/danielgatis/rembg); sejas noteikšana: MTCNN no [facenet-pytorch](https://github.com/timesler/facenet-pytorch).

Licences: FaceLift kods: Apache-2.0; FaceLift modeļu svari: Adobe Research License v1.2 (nekomerciāliem pētījumiem); diff-gaussian-rasterization: nekomerciāla Inria/MPII licence. Šī repozitorija skripti izmantoti tikai mācību nolūkā.
