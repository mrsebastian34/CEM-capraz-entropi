# Çapraz Entropi Yöntemi ile Gezgin Satıcı Problemi (kroA100)

KMÜ Veri Bilimi ve Analitiği · Python Programlama Dönem Projesi · 2026-2027 Güz

- **Grup adı:** CEM
- **Üyeler:**

  | Ad Soyad | Öğrenci numarası | GitHub deposu |
  |---|---|---|
  | Adile Aylin Everek | 251108013 | https://github.com/aylueee/CEM-capraz-entropi |
  | Ufuk Sağcan | 251108021 | https://github.com/ufuksagcan927-star/CEM-capraz-entropi |
  | Furkan Karaağaç | 251108032 | https://github.com/mrsebastian34/CEM-capraz-entropi |
- **Algoritma:** Çapraz Entropi Yöntemi (Cross-Entropy Method, CEM; de Boer vd., 2005), elit turlara 2-opt uygulanan melez sürüm

[![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrsebastian34/CEM-capraz-entropi/blob/main/cem_tsp.ipynb)

## Nasıl çalıştırılır?

**Colab:** Yukarıdaki düğmeye tıklayın, sonra *Çalışma zamanı → Tümünü çalıştır*. Veri dosyaları ilk hücrede bu depodan otomatik indirilir, ayrıca yükleme gerekmez. Tamamı yaklaşık 6 dakika sürer.

**VS Code (uv ile):**

```
uv init --python 3.12
uv add numpy matplotlib pandas
uv add --dev ipykernel
```

Ardından `cem_tsp.py` dosyasını açıp `# %%` hücrelerini sırayla **Run Cell** ile çalıştırın (ya da `cem_tsp.ipynb`'yi açın).

## Dosyalar

| Dosya | İçerik |
|---|---|
| `cem_tsp.ipynb` | Notebook: her aşama ayrı hücre, üstünde açıklaması |
| `cem_tsp.py` | Aynı kod (yaklaşık 300 satır), VS Code `# %%` hücre biçiminde |
| `data/` | berlin52 ve kroA100 (TSPLIB), optimal turlar, veri seti açıklaması |
| `results/` | 4 grafik (150 dpi PNG) |

## Sonuçlar (kroA100, optimum 21282, her yöntem 10 koşu)

| Yöntem | En iyi | Ortalama | Optimumdan sapma (%) | Süre (s) |
|---|---|---|---|---|
| En yakın komşu | 25943 | 27077.7 | 27.23 | <0.1 |
| En yakın komşu + 2-opt | 21864 | 22356.4 | 5.05 | <0.1 |
| Genetik algoritma (derste, 2000 nesil) | 22562 | 23426.1 | 10.07 | ~5 |
| Saf CEM | 25863 | 26553.5 | 24.77 | ~12 |
| **CEM + 2-opt** | **21282** | **21304.8** | **0.11** | ~6 |
