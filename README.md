# Çapraz Entropi Yöntemi ile Gezgin Satıcı Problemi (kroA100)

KMÜ Veri Bilimi ve Analitiği · Python Programlama Dönem Projesi · 2026-2027 Güz

- **Grup adı:** _(doldurun)_
- **Üyeler:**

  | Ad Soyad | Öğrenci numarası |
  |---|---|
  | Adile Aylin Everek | 251108013 |
  | Ufuk Sağcan | 251108021 |
  | Furkan Karaağaç | 251108032 |
- **Algoritma:** Çapraz Entropi Yöntemi (Cross-Entropy Method, CEM; Rubinstein, 1999), elit turlara 2-opt uygulanan melez sürüm

[![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrsebastian34/capraz-entropi-tsp/blob/main/cem_tsp.ipynb)

## Nasıl çalıştırılır?

**Colab:** Yukarıdaki düğmeye tıklayın, sonra *Çalışma zamanı → Tümünü çalıştır*. Veri dosyaları ilk hücrede bu depodan otomatik indirilir, ayrıca yükleme gerekmez. Tamamı yaklaşık 7-10 dakika sürer.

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
| `results/` | 4 grafik (150 dpi PNG) ve sonuç tabloları (CSV) |

## Sonuçlar (kroA100, optimum 21282, her yöntem 10 koşu)

| Yöntem | En iyi | Ortalama | Optimumdan sapma (%) | Süre (s) |
|---|---|---|---|---|
| En yakın komşu | 25647 | 26694.7 | 25.43 | 0.00 |
| En yakın komşu + 2-opt | 21703 | 22263.8 | 4.61 | 0.01 |
| Genetik algoritma (derste) | 22319 | 23082.0 | 8.46 | ~4 |
| Saf CEM | 25568 | 26838.5 | 26.11 | ~4 |
| **CEM + 2-opt** | **21282** | **21308.3** | **0.12** | ~4 |
