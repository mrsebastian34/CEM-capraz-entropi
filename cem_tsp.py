# %% [markdown]
# # Çapraz Entropi Yöntemi ile Gezgin Satıcı Problemi (kroA100)
#
# Bu çalışmada **Çapraz Entropi Yöntemi** (Cross-Entropy Method, CEM; Rubinstein, 1999) ile
# gezgin satıcı problemini (TSP) çözüyoruz. Yöntemin fikri basittir:
#
# 1. Turları rastgele üreten bir **olasılık modeli** tut: `P[i][j]` = "i şehrinden sonra j'ye gitme olasılığı".
# 2. Bu modelden çok sayıda tur **örnekle**.
# 3. En kısa turların küçük bir kısmını (**elit** turlar, en iyi %ρ) seç.
# 4. Modeli elit turlara benzeyecek şekilde **güncelle**. Bu güncelleme, model ile elit turların
#    dağılımı arasındaki **çapraz entropiyi en aza indirir**; yöntemin adı buradan gelir.
# 5. Model tek bir tura yoğunlaşana kadar tekrarla.
#
# Kod, derste yazdığımız genetik algoritma dosyasıyla aynı düzende ilerler: her aşama ayrı bir blok,
# her bloğun sonunda **Beklenen** çıktı yazılı. Kural: kod ve değişken adları İngilizce, açıklamalar Türkçe.
#
# Önce kodu berlin52 (optimum 7542) üzerinde tanıyıp parametreleri seçiyoruz, sonuçları kroA100
# (optimum 21282) üzerinde veriyoruz.

# %% [markdown]
# ## Aşama 0: Ortam testi ve klasörler
# Kütüphaneler kurulu mu? Bu blok hata vermeden çalışıyorsa ortam hazırdır. Ayrıca grafiklerin
# ve sonuç tablolarının kaydedileceği `results` klasörünü oluşturuyoruz. Veri dosyalarının
# `data` klasöründe olması gerekir.

# %%
import sys
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

print("Hazır! Python", sys.version.split()[0], "| numpy", np.__version__,
      "| matplotlib", matplotlib.__version__, "| pandas", pd.__version__)

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)            # klasör yoksa oluştur
pd.set_option("display.width", 200)       # tablolar tek satırda görünsün
pd.set_option("display.max_columns", None)  # bütün sütunları göster
print("veri dosyaları:", sorted(p.name for p in DATA_DIR.glob("*.tsp")))
# Beklenen (sürümler farklı olabilir):
# Hazır! Python 3.12.x | numpy 2.x | matplotlib 3.x | pandas 2.x
# veri dosyaları: ['berlin52.tsp', 'kroA100.tsp']

# %% [markdown]
# ## Aşama 1: Veriyi oku
# TSPLIB dosyası düz metindir. Başlık satırlarını atlıyoruz; `NODE_COORD_SECTION` satırından sonra
# her satırdan x ve y'yi alıyor, `EOF` satırında duruyoruz. Koordinatları NumPy dizisine
# çeviriyoruz, çünkü CEM binlerce turu aynı anda işleyecek ve NumPy bunu hızlı yapar.

# %%
def read_tsp(path):
    lines = Path(path).read_text().splitlines()
    coords = []                       # okunan koordinatlar buraya eklenecek
    in_coords = False                 # bayrak: koordinat bölümüne geldik mi?
    for line in lines:
        line = line.strip()
        if line == "NODE_COORD_SECTION":
            in_coords = True          # bundan sonraki satırlar koordinat
        elif line == "EOF":
            break                     # dosya sonu
        elif in_coords and line != "":
            parts = line.split()      # "1 1380 939" -> ['1', '1380', '939']
            coords.append((float(parts[1]), float(parts[2])))
    return np.array(coords)           # (şehir sayısı, 2) boyutlu dizi


berlin = read_tsp(DATA_DIR / "berlin52.tsp")
kroa = read_tsp(DATA_DIR / "kroA100.tsp")
print(berlin.shape, berlin[:3].tolist())
print(kroa.shape, kroa[:3].tolist())
# Beklenen:
# (52, 2) [[565.0, 575.0], [25.0, 185.0], [345.0, 750.0]]
# (100, 2) [[1380.0, 939.0], [2848.0, 96.0], [3510.0, 1671.0]]

# %% [markdown]
# ## Aşama 2: Mesafe matrisi
# TSPLIB'de (EUC_2D) mesafe tam sayıdır: Öklid mesafesi en yakın tam sayıya yuvarlanır.
# Derste bunu iki iç içe döngüyle yazmıştık; burada NumPy ile tek satırda bütün şehir
# çiftleri için hesaplıyoruz. `D[i, j]`, i ile j arasındaki mesafedir.

# %%
def distance_matrix(coords):
    diff = coords[:, None, :] - coords[None, :, :]       # her çift için (dx, dy)
    exact = np.sqrt((diff ** 2).sum(axis=2))             # Öklid mesafesi
    return np.floor(exact + 0.5).astype(int)             # en yakın tam sayıya yuvarla (TSPLIB kuralı)


D_berlin = distance_matrix(berlin)
D_kroa = distance_matrix(kroa)
print(D_berlin[0, 1], D_berlin[0, :6].tolist())
print(D_kroa[0, 1], D_kroa[0, :6].tolist())
# Beklenen:
# 666 [0, 666, 281, 396, 291, 326]
# 1693 [0, 1693, 2252, 1104, 2523, 397]

# %% [markdown]
# ## Aşama 3: Tur uzunluğu ve doğrulama
# Kodumuz doğru mu? TSPLIB'in optimal turlarını kendi fonksiyonumuzla ölçüyoruz:
# berlin52 için tam 7542, kroA100 için tam 21282 çıkmalı (ödev yönergesindeki zorunlu kontrol).
#
# `tour_lengths` fonksiyonu birçok turu aynı anda ölçer: her satır bir tur. `np.roll` turu bir
# adım kaydırır, böylece her şehrin "bir sonraki şehri" elde edilir; son şehirden başa dönüş de
# kendiliğinden hesaba katılır.

# %%
def tour_length(tour, D):
    tour = np.asarray(tour)
    next_cities = np.roll(tour, -1)   # [a, b, c] -> [b, c, a]: son şehirden başa dönüş dahil
    return int(D[tour, next_cities].sum())


def tour_lengths(tours, D):
    next_cities = np.roll(tours, -1, axis=1)   # her satırı (her turu) bir adım kaydır
    return D[tours, next_cities].sum(axis=1)   # her turun uzunluğu


def read_tour(path):
    lines = Path(path).read_text().splitlines()
    tour = []
    in_tour = False                   # bayrak: tur bölümüne geldik mi?
    for line in lines:
        line = line.strip()
        if line == "TOUR_SECTION":
            in_tour = True
        elif in_tour:
            if line == "-1":          # tur -1 ile biter
                break
            tour.append(int(line) - 1)   # dosyada şehirler 1'den, Python'da 0'dan başlar
    return tour


OPT_BERLIN = 7542
OPT_KROA = 21282
opt_berlin = read_tour(DATA_DIR / "berlin52.opt.tour")
opt_kroa = read_tour(DATA_DIR / "kroA100.opt.tour")
print("berlin52:", len(opt_berlin), tour_length(opt_berlin, D_berlin))
print("kroA100:", len(opt_kroa), tour_length(opt_kroa, D_kroa))
# Beklenen:
# berlin52: 52 7542
# kroA100: 100 21282

# %% [markdown]
# ## Aşama 4: Taban çizgisi, 2-opt ve çizim
# CEM'i neyle kıyaslayacağız? Rastgele tur, **en yakın komşu** (her adımda en yakın gidilmemiş
# şehre git) ve **en yakın komşu + 2-opt**.
#
# 2-opt, turdaki iki kenarı söküp ters bağlar (aradaki parçayı ters çevirir) ve bu tur kısalıyorsa
# kabul eder; hiçbir hamle iyileştirmeyene kadar devam eder. Dersteki 2-opt ile aynı mantık; tek fark,
# sabit bir `i` için bütün `j` değerlerini NumPy ile aynı anda denememiz. CEM her iterasyonda
# 2-opt'u birçok kez çağıracağı için bu hızlandırma gerekli.

# %%
def random_tour(n, rng):
    return rng.permutation(n)         # 0..n-1 sayılarının rastgele bir sırası


def nearest_neighbor(D, start=0):
    n = len(D)
    tour = [start]
    visited = np.zeros(n, dtype=bool)   # gidilen şehirler True olacak
    visited[start] = True
    for _ in range(n - 1):
        last = tour[-1]                         # şu an bulunduğumuz şehir
        candidates = np.where(visited, np.inf, D[last])   # gidilmişleri sonsuz say
        nearest = int(np.argmin(candidates))    # en yakın gidilmemiş şehir
        tour.append(nearest)
        visited[nearest] = True
    return np.array(tour)


def two_opt(tour, D):
    tour = np.array(tour)             # kopya: verilen tur bozulmasın
    n = len(tour)
    improved = True
    while improved:                   # bir tam taramada iyileşme olmayana kadar
        improved = False
        for i in range(n - 2):
            a = tour[i]                       # 1. kenar: a -> b
            b = tour[i + 1]
            c = tour[i + 2:]                  # 2. kenar adayları: c -> d (bütün j'ler birden)
            d = np.roll(tour, -1)[i + 2:]
            change = D[a, c] + D[b, d] - D[a, b] - D[c, d]   # yeni kenarlar - eski kenarlar
            if i == 0:
                change = change[:-1]          # i = 0 iken son kenar ilk kenarla bitişik, atla
            best = int(np.argmin(change))
            if change[best] < 0:              # tur kısalıyorsa hamleyi yap
                j = best + i + 2
                tour[i + 1 : j + 1] = tour[i + 1 : j + 1][::-1].copy()   # aradaki parçayı ters çevir
                improved = True
    return tour


def plot_tour(tour, coords, title="", path=None):
    closed = list(tour) + [tour[0]]   # başa dönüş çizilsin diye ilk şehri sona ekle
    plt.figure(figsize=(7, 4.5))
    plt.plot(coords[closed, 0], coords[closed, 1], "-", color="gray", linewidth=1)
    plt.plot(coords[:, 0], coords[:, 1], "o", markersize=4, label="şehir")
    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend(loc="best")
    plt.tight_layout()
    if path is not None:
        plt.savefig(path, dpi=150)    # ödev: PNG, en az 150 dpi
    plt.show()


rng = np.random.default_rng(1)
rand = random_tour(len(D_berlin), rng)
nn = nearest_neighbor(D_berlin)
nn_2opt = two_opt(nn, D_berlin)
print("rastgele:", tour_length(rand, D_berlin))
print("en yakın komşu:", tour_length(nn, D_berlin))
print("en yakın komşu + 2-opt:", tour_length(nn_2opt, D_berlin))
plot_tour(nn_2opt, berlin, f"En yakın komşu + 2-opt: {tour_length(nn_2opt, D_berlin)}")
# Beklenen:
# rastgele: 29503
# en yakın komşu: 8980
# en yakın komşu + 2-opt: 8009

# %% [markdown]
# ## Aşama 5a: Olasılık matrisi ve entropi
# CEM'in "modeli" bir **geçiş olasılık matrisidir**: `P[i, j]`, turda i şehrinden hemen sonra j'ye
# gitme olasılığıdır. Her satırın toplamı 1'dir, köşegen 0'dır (şehir kendine gidemez).
#
# Başlangıç için iki seçenek var:
# - **Düzgün (β = 0):** her şehir eşit olasılıklı. Model hiçbir şey bilmiyor.
# - **Mesafeye dayalı (β > 0):** `P[i, j] ∝ (1 / D[i, j])^β`. Yakın şehirler daha olası. β büyüdükçe
#   model en yakın komşuya benzer.
#
# Modelin ne kadar "kararsız" olduğunu **entropiyle** ölçüyoruz: satır başına ortalama
# `-Σ P log P`. Düzgün matriste entropi en yüksektir (`log(n-1)`); model tek bir tura
# yoğunlaştıkça 0'a iner. Bu değer, algoritmanın ne zaman yakınsadığını gösterir.

# %%
def initial_matrix(D, beta=0.0):
    n = len(D)
    safe_D = np.where(D == 0, 1, D).astype(float)   # 0'a bölmeyi önle (köşegen)
    P = (1.0 / safe_D) ** beta        # beta = 0 ise bütün değerler 1 olur (düzgün)
    np.fill_diagonal(P, 0.0)          # şehir kendine gidemez
    return P / P.sum(axis=1, keepdims=True)   # her satırı 1'e normalize et


def mean_entropy(P):
    safe_P = np.where(P > 0, P, 1.0)          # log(0) yerine log(1) = 0
    return float(-(P * np.log(safe_P)).sum(axis=1).mean())


for beta in [0, 1, 2, 5]:
    P = initial_matrix(D_berlin, beta)
    print(f"beta={beta}: P[0, :4] = {np.round(P[0, :4], 4).tolist()} | entropi = {mean_entropy(P):.3f}")
print("en yüksek entropi log(51) =", round(np.log(51), 3))
# Beklenen:
# beta=0: P[0, :4] = [0.0, 0.0196, 0.0196, 0.0196] | entropi = 3.932
# beta=1: P[0, :4] = [0.0, 0.0073, 0.0173, 0.0123] | entropi = 3.636
# beta=2: P[0, :4] = [0.0, 0.0015, 0.0082, 0.0041] | entropi = 2.768
# beta=5: P[0, :4] = [0.0, 0.0, 0.0001, 0.0] | entropi = 1.114
# en yüksek entropi log(51) = 3.932

# %% [markdown]
# ## Aşama 5b: Modelden tur örnekleme
# Bir tur şöyle üretilir: rastgele bir başlangıç şehri seç; her adımda bulunduğun şehrin satırındaki
# olasılıklarla bir sonraki şehri seç, ama **daha önce gidilen şehirlerin olasılığını sıfırla** ve
# kalanları yeniden normalize et. n adımda geçerli bir tur (permütasyon) çıkar.
#
# Seçim için "rulet çarkı" kullanıyoruz: olasılıkların birikimli toplamını alıp `[0, toplam)`
# aralığında rastgele bir sayı çekiyor, o sayının düştüğü dilimi seçiyoruz. NumPy sayesinde
# `n_samples` turun hepsini **aynı anda** adım adım kuruyoruz (her satır bir tur).

# %%
def sample_tours(P, n_samples, rng):
    n = len(P)
    tours = np.empty((n_samples, n), dtype=int)
    rows = np.arange(n_samples)                       # 0, 1, ..., n_samples-1
    tours[:, 0] = rng.integers(0, n, n_samples)       # her tur için rastgele başlangıç
    visited = np.zeros((n_samples, n), dtype=bool)
    visited[rows, tours[:, 0]] = True
    for step in range(1, n):
        weights = P[tours[:, step - 1]].copy()        # her turun bulunduğu şehrin satırı
        weights[visited] = 0.0                        # gidilmiş şehirleri yasakla
        weights += (~visited) * 1e-12                 # olasılık 0'a inse bile seçilebilsin
        cumulative = weights.cumsum(axis=1)           # rulet çarkı: birikimli toplam
        r = rng.random(n_samples) * cumulative[:, -1] # her tur için [0, toplam) arası sayı
        next_city = (cumulative <= r[:, None]).sum(axis=1)   # sayının düştüğü dilim
        next_city = np.minimum(next_city, n - 1)      # yuvarlama hatasına karşı güvenlik
        tours[:, step] = next_city
        visited[rows, next_city] = True
    return tours


rng = np.random.default_rng(1)
P0 = initial_matrix(D_berlin, beta=0)
sample = sample_tours(P0, 5, rng)
print(sample[0, :8].tolist(), "geçerli mi:", all(sorted(t) == list(range(52)) for t in sample.tolist()))
print("5 turun uzunluğu:", tour_lengths(sample, D_berlin).tolist())
# Beklenen:
# [24, 49, 28, 40, 9, 51, 7, 38] geçerli mi: True
# 5 turun uzunluğu: [31696, 27561, 29736, 32645, 31864]

# %% [markdown]
# ## Aşama 5c: Elit turların seçimi
# Örneklenen turları uzunluklarına göre sıralayıp en kısa **%ρ**'lik kısmı (elit turlar) alıyoruz.
# En uzun elit turun uzunluğuna **γ (gama) eşiği** denir: CEM'de amaç, γ'yı iterasyonlar boyunca
# aşağı çekmektir. ρ küçükse model az ama çok iyi turdan öğrenir (hızlı ama erken yakınsamaya açık);
# ρ büyükse daha çok turdan, daha yavaş öğrenir.

# %%
def select_elite(tours, lengths, rho):
    n_elite = max(2, int(round(rho * len(tours))))   # en az 2 elit tur
    order = np.argsort(lengths)                      # kısadan uzuna sıra numaraları
    elite_index = order[:n_elite]
    gamma = lengths[elite_index[-1]]                 # en uzun elit tur = gama eşiği
    return tours[elite_index], lengths[elite_index], gamma


rng = np.random.default_rng(1)
tours = sample_tours(initial_matrix(D_berlin, beta=0), 1000, rng)
lengths = tour_lengths(tours, D_berlin)
elite, elite_lengths, gamma = select_elite(tours, lengths, rho=0.05)
print("örnek:", len(tours), "| elit:", len(elite), "| en iyi:", elite_lengths[0], "| gama:", gamma,
      "| ortalama:", round(lengths.mean()))
# Beklenen:
# örnek: 1000 | elit: 50 | en iyi: 24676 | gama: 27201 | ortalama: 29869

# %% [markdown]
# ## Aşama 5d: Modeli güncelleme (çapraz entropi adımı)
# Elit turlarda her kenarın (i → j) kaç kez geçtiğini sayıyoruz ve her satırı normalize ediyoruz.
# Bu sıklık matrisi `Q`, elit turlarla model arasındaki **çapraz entropiyi en küçük yapan**
# olasılık matrisidir (Rubinstein ve Kroese, 2004). TSP simetrik olduğu için her kenarı iki yönde de
# sayıyoruz (i → j ve j → i).
#
# Modeli bir anda `Q`'ya eşitlemek, olasılıkları çok hızlı 0'a ve 1'e iter ve arama erken durur.
# Bu yüzden **yumuşatma** (smoothing) kullanıyoruz: `P_yeni = α·Q + (1 − α)·P_eski`.
# α büyükse model hızlı değişir, küçükse yavaş ve temkinli.

# %%
def update_matrix(P, elite, alpha):
    n = len(P)
    Q = np.zeros((n, n))
    from_cities = elite.ravel()                       # bütün elit turların bütün kenarları
    to_cities = np.roll(elite, -1, axis=1).ravel()    # her şehrin turdaki bir sonraki şehri
    np.add.at(Q, (from_cities, to_cities), 1)         # i -> j kenarını say
    np.add.at(Q, (to_cities, from_cities), 1)         # simetrik: j -> i de say
    Q = Q / Q.sum(axis=1, keepdims=True)              # satırları normalize et
    return alpha * Q + (1 - alpha) * P                # yumuşatılmış güncelleme


P1 = update_matrix(P0, elite, alpha=0.7)
print("satır toplamları 1 mi:", np.allclose(P1.sum(axis=1), 1))
print(f"entropi: önce {mean_entropy(P0):.3f} -> sonra {mean_entropy(P1):.3f}")
print("0. şehirden en olası 3 geçiş:", np.argsort(P1[0])[::-1][:3].tolist(),
      np.round(np.sort(P1[0])[::-1][:3], 3).tolist())
# Beklenen:
# satır toplamları 1 mi: True
# entropi: önce 3.932 -> sonra 3.800
# 0. şehirden en olası 3 geçiş: [48, 18, 29] [0.034, 0.034, 0.034]

# %% [markdown]
# ## Aşama 6: Ana döngü
# Parçaları birleştiriyoruz: **örnekle → ölç → elitleri seç → (isteğe bağlı) 2-opt → modeli güncelle**.
#
# `local_search=True` olduğunda elit turlara 2-opt uygulanır ve model bu iyileştirilmiş turlardan
# öğrenir. Bu **melez** (hibrit) sürüm bizim ana sürümümüzdür; saf CEM karşılaştırma içindir.
#
# Parametreler:
# - `n_samples` (N): her iterasyonda örneklenen tur sayısı
# - `rho` (ρ): elit oranı
# - `alpha` (α): yumuşatma katsayısı
# - `beta` (β): başlangıç matrisinde mesafenin etkisi
# - `iterations`: iterasyon sayısı
#
# Her iterasyonda o ana kadarki en iyi uzunluğu, gama eşiğini ve modelin entropisini kaydediyoruz.

# %%
def cem(D, n_samples=200, rho=0.05, alpha=0.7, beta=2.0, iterations=100, local_search=True, seed=1):
    rng = np.random.default_rng(seed)
    P = initial_matrix(D, beta)

    best_tour = None
    best_length = np.inf
    history = []                      # her iterasyonun en iyi uzunluğu
    gammas = []                       # her iterasyonun gama eşiği
    entropies = []                    # her iterasyonun model entropisi
    for it in range(iterations):
        # 1. Örnekle ve ölç
        tours = sample_tours(P, n_samples, rng)
        lengths = tour_lengths(tours, D)

        # 2. Elit turları seç
        elite, elite_lengths, gamma = select_elite(tours, lengths, rho)

        # 3. (Melez sürüm) elit turları 2-opt ile iyileştir
        if local_search:
            elite = np.array([two_opt(t, D) for t in elite])
            elite_lengths = tour_lengths(elite, D)

        # 4. En iyiyi güncelle
        k = int(np.argmin(elite_lengths))
        if elite_lengths[k] < best_length:
            best_length = int(elite_lengths[k])
            best_tour = elite[k].copy()

        # 5. Modeli elit turlara doğru güncelle (çapraz entropi adımı)
        P = update_matrix(P, elite, alpha)

        # 6. Kaydet
        history.append(best_length)
        gammas.append(int(gamma))
        entropies.append(mean_entropy(P))

    return best_tour, best_length, history, gammas, entropies


start = time.time()
best_tour, best_length, history, gammas, entropies = cem(D_berlin, local_search=False, n_samples=1000,
                                                         iterations=100, seed=1)
gap = 100 * (best_length - OPT_BERLIN) / OPT_BERLIN
print(f"saf CEM: {best_length} | sapma: %{gap:.2f} | süre: {time.time() - start:.1f} s")

start = time.time()
best_tour, best_length, history, gammas, entropies = cem(D_berlin, seed=1)
gap = 100 * (best_length - OPT_BERLIN) / OPT_BERLIN
print(f"CEM + 2-opt: {best_length} | sapma: %{gap:.2f} | süre: {time.time() - start:.1f} s")
# Beklenen (süreler bilgisayara göre değişir):
# saf CEM: 8310 | sapma: %10.18 | süre: 2.5 s
# CEM + 2-opt: 7542 | sapma: %0.00 | süre: 1.5 s

# %% [markdown]
# ## Aşama 7: berlin52 grafikleri
# Soldaki grafikte en iyi uzunluk ve gama eşiğinin nasıl düştüğünü, sağdakinde modelin entropisinin
# nasıl azaldığını görüyoruz. Entropi 0'a yaklaştığında model neredeyse hep aynı turu üretir:
# algoritma yakınsamıştır ve daha fazla iterasyon işe yaramaz.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(history, label="en iyi")
axes[0].plot(gammas, label="gama (en uzun elit)", alpha=0.7)
axes[0].axhline(OPT_BERLIN, linestyle="--", color="gray", label="optimum")
axes[0].set_xlabel("iterasyon")
axes[0].set_ylabel("tur uzunluğu")
axes[0].set_title("berlin52: CEM + 2-opt yakınsama")
axes[0].legend()
axes[1].plot(entropies, color="tab:red")
axes[1].set_xlabel("iterasyon")
axes[1].set_ylabel("ortalama satır entropisi")
axes[1].set_title("Modelin entropisi")
plt.tight_layout()
plt.show()
plot_tour(best_tour, berlin, f"berlin52, CEM + 2-opt: {best_length}")

# %% [markdown]
# ## Aşama 8: kroA100 üzerinde 10 koşu (ana sürüm)
# Parametreleri berlin52'de seçtik: N = 200, ρ = 0,05, α = 0,7, β = 2, 100 iterasyon, elitlere 2-opt.
# Şimdi ödevin istediği gibi kroA100 üzerinde **10 farklı tohumla** çalıştırıyoruz.
# Sapma (%) = (bulunan − 21282) / 21282 × 100.

# %%
CEM_PARAMS = dict(n_samples=200, rho=0.05, alpha=0.7, beta=2.0, iterations=100, local_search=True)

main_rows = []
main_histories = []
overall_best_tour = None
overall_best_length = np.inf
for seed in range(1, 11):
    start = time.time()
    tour, length, history, gammas, entropies = cem(D_kroa, seed=seed, **CEM_PARAMS)
    seconds = time.time() - start
    main_rows.append({"seed": seed, "length": length, "seconds": seconds})
    main_histories.append(history)
    if length < overall_best_length:
        overall_best_length = length
        overall_best_tour = tour
    print(f"tohum {seed:2d}: {length} | sapma %{100 * (length - OPT_KROA) / OPT_KROA:.2f} | {seconds:.1f} s")

main_df = pd.DataFrame(main_rows)
main_df["gap"] = 100 * (main_df["length"] - OPT_KROA) / OPT_KROA
main_df.to_csv(RESULTS_DIR / "cem_kroA100_10_kosu.csv", index=False)
print(main_df["gap"].agg(["min", "mean", "std"]).round(2).to_dict())
# Beklenen (yaklaşık 1 dakika sürer):
# tohum  1: 21353 | sapma %0.33 | 4.1 s
# tohum  2: 21292 | sapma %0.05 | 4.0 s
# ...
# tohum  7: 21282 | sapma %0.00 | 3.6 s
# ...
# tohum 10: 21353 | sapma %0.33 | 4.2 s
# {'min': 0.0, 'mean': 0.12, 'std': 0.16}

# %% [markdown]
# ## Aşama 9: Grafik 1 ve Grafik 2
# **Grafik 1:** 10 koşudaki en iyi tur; başlıkta uzunluk ve optimumdan sapma yazar.
#
# **Grafik 2:** Yakınsama grafiği. Çizgi 10 koşunun ortalaması, gölgeli bant en iyi ile en kötü koşu
# arasındaki aralık, kesikli çizgi optimum (21282).

# %%
best_gap = 100 * (overall_best_length - OPT_KROA) / OPT_KROA
plot_tour(overall_best_tour, kroa, f"Grafik 1: kroA100, CEM + 2-opt en iyi tur: {overall_best_length} "
          f"(sapma %{best_gap:.2f})", path=RESULTS_DIR / "grafik1_en_iyi_tur.png")

H = np.array(main_histories)          # (10 koşu, iterasyon) boyutlu
plt.figure(figsize=(7, 4.5))
plt.plot(H.mean(axis=0), label="10 koşunun ortalaması")
plt.fill_between(range(H.shape[1]), H.min(axis=0), H.max(axis=0), alpha=0.3, label="en iyi - en kötü aralığı")
plt.axhline(OPT_KROA, linestyle="--", color="gray", label="optimum (21282)")
plt.xlabel("iterasyon")
plt.ylabel("tur uzunluğu")
plt.title("Grafik 2: kroA100, CEM + 2-opt yakınsama")
plt.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / "grafik2_yakinsama.png", dpi=150)
plt.show()

# %% [markdown]
# ## Aşama 10: Algoritmaya özel görev, parametre deneyi
# CEM'in iki temel parametresi elit oranı **ρ** ve yumuşatma katsayısı **α**'dır. Her birinin
# 3 değerini, diğer parametreler sabitken, 10'ar tohumla deniyoruz:
# - ρ ∈ {0,02; 0,05; 0,10} (α = 0,7)
# - α ∈ {0,3; 0,7; 0,9} (ρ = 0,05)
#
# ρ = 0,05 ve α = 0,7 ayarı iki deneyde de ortaktır, onu Aşama 8'deki koşulardan alıyoruz.

# %%
param_rows = []
for rho in [0.02, 0.05, 0.10]:
    for alpha in [0.3, 0.7, 0.9]:
        if rho != 0.05 and alpha != 0.7:
            continue                  # yalnızca biri değişsin, diğeri sabit kalsın
        for seed in range(1, 11):
            if rho == 0.05 and alpha == 0.7:
                length = main_rows[seed - 1]["length"]      # ana koşudan al
                seconds = main_rows[seed - 1]["seconds"]
            else:
                params = dict(CEM_PARAMS, rho=rho, alpha=alpha)
                start = time.time()
                _, length, _, _, _ = cem(D_kroa, seed=seed, **params)
                seconds = time.time() - start
            param_rows.append({"rho": rho, "alpha": alpha, "seed": seed, "length": length, "seconds": seconds})

param_df = pd.DataFrame(param_rows)
param_df["gap"] = 100 * (param_df["length"] - OPT_KROA) / OPT_KROA
param_df.to_csv(RESULTS_DIR / "parametre_deneyi.csv", index=False)
print(param_df.groupby(["rho", "alpha"])[["gap", "seconds"]].agg(["mean", "std"]).round(2))
# Beklenen (yaklaşık 4 dakika sürer):
#              gap       seconds
#             mean   std    mean   std
# rho  alpha
# 0.02 0.7    0.24  0.29    2.14  0.06
# 0.05 0.3    0.02  0.02    6.23  0.60
#      0.7    0.12  0.16    4.09  0.79
#      0.9    0.13  0.17    3.35  0.21
# 0.10 0.7    0.05  0.10   10.65  0.81

# %% [markdown]
# ## Aşama 11: Grafik 3, parametre karşılaştırması
# Her ayar için 10 koşunun optimumdan sapmalarını kutu grafiğiyle (boxplot) gösteriyoruz.
# Solda ρ'nun, sağda α'nın etkisi.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
rho_values = [0.02, 0.05, 0.10]
rho_data = [param_df[(param_df["rho"] == r) & (param_df["alpha"] == 0.7)]["gap"] for r in rho_values]
axes[0].boxplot(rho_data)
axes[0].set_xticks([1, 2, 3], [f"ρ = {r}" for r in rho_values])
axes[0].set_title("Elit oranı ρ (α = 0,7)")
axes[0].set_ylabel("optimumdan sapma (%)")
alpha_values = [0.3, 0.7, 0.9]
alpha_data = [param_df[(param_df["rho"] == 0.05) & (param_df["alpha"] == a)]["gap"] for a in alpha_values]
axes[1].boxplot(alpha_data)
axes[1].set_xticks([1, 2, 3], [f"α = {a}" for a in alpha_values])
axes[1].set_title("Yumuşatma α (ρ = 0,05)")
fig.suptitle("Grafik 3: kroA100, CEM + 2-opt parametre karşılaştırması (her ayar 10 koşu)")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "grafik3_parametre.png", dpi=150)
plt.show()

# %% [markdown]
# ## Aşama 12: Saf CEM ve CEM + 2-opt
# 2-opt'un katkısını ayırmak için saf CEM'i de 10 tohumla çalıştırıyoruz. Saf sürüme yerel arama
# olmadığı için daha çok örnek veriyoruz (N = 500), başlangıç matrisini mesafeye daha çok
# dayandırıyoruz (β = 5) ve daha yavaş öğrenmesini sağlıyoruz (α = 0,3). Süresi ana sürüme yakındır.

# %%
pure_rows = []
for seed in range(1, 11):
    start = time.time()
    _, length, _, _, _ = cem(D_kroa, n_samples=500, rho=0.05, alpha=0.3, beta=5.0, iterations=100,
                             local_search=False, seed=seed)
    pure_rows.append({"seed": seed, "length": length, "seconds": time.time() - start})
pure_df = pd.DataFrame(pure_rows)
pure_df["gap"] = 100 * (pure_df["length"] - OPT_KROA) / OPT_KROA
print("saf CEM:", pure_df["gap"].agg(["min", "mean", "std"]).round(2).to_dict(),
      "| ortalama süre:", round(pure_df["seconds"].mean(), 1), "s")
# Beklenen:
# saf CEM: {'min': 20.14, 'mean': 26.11, 'std': 3.75} | ortalama süre: 4.3 s

# %% [markdown]
# ## Aşama 13: Karşılaştırma yöntemleri
# Ödevin istediği karşılaştırmalar:
# - **En yakın komşu:** 10 farklı başlangıç şehri
# - **En yakın komşu + 2-opt:** aynı 10 başlangıç
# - **Genetik algoritma:** derste yazdığımız GA (sıralı çaprazlama + ters çevirme mutasyonu), 10 tohum.
#   Mantık dersteki ile aynıdır; çaprazlamada `in` kontrolü hız için bir kümeyle (set) yapılır.
#   Ödev, yöntemlere yaklaşık aynı süreyi vermemizi istediği için GA'yı 2000 nesil çalıştırıyoruz
#   (süresi CEM + 2-opt'a yakın).

# %%
import random


def tournament(population, lengths, k, rng):
    candidates = rng.sample(range(len(population)), k)   # k farklı sıra numarası
    winner = candidates[0]
    for i in candidates:
        if lengths[i] < lengths[winner]:
            winner = i                # daha kısa turlu aday kazanır
    return population[winner]


def order_crossover(p1, p2, rng):
    n = len(p1)
    positions = rng.sample(range(n), 2)
    a = min(positions)
    b = max(positions)
    child = [None] * n
    child[a : b + 1] = p1[a : b + 1]  # birinci ebeveynin parçası aynı yerine
    reading_order = list(range(b + 1, n)) + list(range(0, b + 1))   # dairesel okuma sırası
    in_child = set(child[a : b + 1])
    remaining = [p2[i] for i in reading_order if p2[i] not in in_child]
    k = 0
    for i in reading_order:           # boş yerleri ikinci ebeveynin sırasıyla doldur
        if child[i] is None:
            child[i] = remaining[k]
            k = k + 1
    return child


def inversion(tour, rng):
    positions = rng.sample(range(len(tour)), 2)
    i = min(positions)
    j = max(positions)
    tour[i : j + 1] = tour[i : j + 1][::-1]   # parçayı ters çevir


def ga(D, pop_size=100, generations=1000, pc=0.9, pm=0.5, k=5, elite=2, seed=1):
    rng = random.Random(seed)
    n = len(D)
    population = []
    for _ in range(pop_size):
        tour = list(range(n))
        rng.shuffle(tour)
        population.append(tour)
    for gen in range(generations + 1):
        lengths = [tour_length(t, D) for t in population]       # değerlendir
        order = sorted(range(pop_size), key=lambda i: lengths[i])   # sırala
        if gen == generations:
            break
        new_population = [population[i][:] for i in order[:elite]]   # elitizm
        while len(new_population) < pop_size:
            p1 = tournament(population, lengths, k, rng)
            p2 = tournament(population, lengths, k, rng)
            child = order_crossover(p1, p2, rng) if rng.random() < pc else p1[:]
            if rng.random() < pm:
                inversion(child, rng)
            new_population.append(child)
        population = new_population
    return population[order[0]], lengths[order[0]]


compare_rows = []
start_cities = np.random.default_rng(0).choice(len(D_kroa), 10, replace=False)   # 10 başlangıç şehri
for start_city in start_cities:
    start = time.time()
    nn = nearest_neighbor(D_kroa, int(start_city))
    t_nn = time.time() - start
    compare_rows.append({"method": "En yakın komşu", "length": tour_length(nn, D_kroa), "seconds": t_nn})
    start = time.time()
    nn_opt = two_opt(nn, D_kroa)
    compare_rows.append({"method": "En yakın komşu + 2-opt", "length": tour_length(nn_opt, D_kroa),
                         "seconds": t_nn + time.time() - start})

for seed in range(1, 11):
    start = time.time()
    _, length = ga(D_kroa, generations=2000, seed=seed)
    compare_rows.append({"method": "Genetik algoritma (derste)", "length": length, "seconds": time.time() - start})
    print(f"GA tohum {seed}: {length}")

for row in pure_rows:
    compare_rows.append({"method": "Saf CEM", "length": row["length"], "seconds": row["seconds"]})
for row in main_rows:
    compare_rows.append({"method": "CEM + 2-opt (ana sürüm)", "length": row["length"], "seconds": row["seconds"]})

compare_df = pd.DataFrame(compare_rows)
compare_df["gap"] = 100 * (compare_df["length"] - OPT_KROA) / OPT_KROA
# Beklenen (GA yaklaşık 1 dakika sürer):
# GA tohum 1: 22417
# GA tohum 2: 24158
# ...
# GA tohum 10: 22489

# %% [markdown]
# ## Aşama 14: Sonuç tablosu
# Ödevdeki tablonun aynısı: en iyi, ortalama, standart sapma, ortalama sapma (%) ve ortalama süre.
# Tablo `results/sonuc_tablosu.csv` olarak da kaydedilir; rapora buradan aktarılabilir.

# %%
method_order = ["En yakın komşu", "En yakın komşu + 2-opt", "Genetik algoritma (derste)", "Saf CEM",
                "CEM + 2-opt (ana sürüm)"]
summary = compare_df.groupby("method").agg(
    best=("length", "min"),
    mean=("length", "mean"),
    std=("length", "std"),
    gap_percent=("gap", "mean"),
    seconds=("seconds", "mean"),
).reindex(method_order).round(2)
summary.columns = ["En iyi", "Ortalama", "Standart sapma", "Optimumdan sapma (%)", "Süre (s)"]
summary.to_csv(RESULTS_DIR / "sonuc_tablosu.csv")
print(summary)
# Beklenen:
#                             En iyi  Ortalama  Standart sapma  Optimumdan sapma (%)  Süre (s)
# method
# En yakın komşu               25647   26694.7          660.32                 25.43      0.00
# En yakın komşu + 2-opt       21703   22263.8          440.11                  4.61      0.01
# Genetik algoritma (derste)   22412   22988.8          695.37                  8.02      4.12
# Saf CEM                      25568   26838.5          797.21                 26.11      4.49
# CEM + 2-opt (ana sürüm)      21282   21308.3           33.54                  0.12      3.77

# %% [markdown]
# ## Aşama 15: Grafik 4, yöntem karşılaştırması
# Her yöntemin 10 sonucunun optimumdan sapmasını kutu grafiğiyle gösteriyoruz. En yakın komşu ve
# saf CEM'in sapması diğerlerinden çok büyük olduğu için grafiği iki panele böldük: solda bütün
# yöntemler, sağda ayrıntı görünsün diye yalnızca ortalama sapması %10'un altında kalanlar.

# %%
data = [compare_df[compare_df["method"] == m]["gap"] for m in method_order]
labels = ["En yakın\nkomşu", "En yakın\nkomşu + 2-opt", "Genetik\nalgoritma", "Saf\nCEM", "CEM +\n2-opt"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].boxplot(data)
axes[0].set_xticks(range(1, 6), labels)
axes[0].set_ylabel("optimumdan sapma (%)")
axes[0].set_title("Bütün yöntemler")
close = [i for i, d in enumerate(data) if d.mean() < 10]   # ortalama sapması %10'dan küçük olanlar
axes[1].boxplot([data[i] for i in close])
axes[1].set_xticks(range(1, len(close) + 1), [labels[i] for i in close])
axes[1].set_ylabel("optimumdan sapma (%)")
axes[1].set_title("Yakın plan (ortalama sapma < %10)")
fig.suptitle("Grafik 4: kroA100, yöntem karşılaştırması (her yöntem 10 sonuç)")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "grafik4_yontemler.png", dpi=150)
plt.show()
print("kaydedilen dosyalar:", sorted(p.name for p in RESULTS_DIR.iterdir()))
# Beklenen:
# kaydedilen dosyalar: ['cem_kroA100_10_kosu.csv', 'grafik1_en_iyi_tur.png', 'grafik2_yakinsama.png',
#  'grafik3_parametre.png', 'grafik4_yontemler.png', 'parametre_deneyi.csv', 'sonuc_tablosu.csv']
