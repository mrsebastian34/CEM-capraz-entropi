# %% [markdown]
# # Çapraz Entropi Yöntemi ile Gezgin Satıcı Problemi (kroA100)
# CEM (de Boer vd., 2005) bir olasılık tablosundan turlar üretir, en kısa turları (elitler) seçer ve tabloyu onlara
# benzetir; bu güncelleme **çapraz entropiyi en aza indirir**. Deneme berlin52'de, sonuçlar kroA100'de.
#
# **Aşama 0: Ortam ve veri.** Kütüphaneleri yüklüyoruz; `data` klasöründe dosya yoksa GitHub'dan indiriyoruz.

# %%
import random, time, urllib.request
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
pd.set_option("display.max_columns", None)   # tablolar kesilmeden yazılsın
URL = "https://raw.githubusercontent.com/mrsebastian34/CEM-capraz-entropi/main/data/"
Path("data").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)      # grafikler buraya kaydedilecek
for name in ["berlin52.tsp", "berlin52.opt.tour", "kroA100.tsp", "kroA100.opt.tour"]:
    if not (Path("data") / name).exists():   # dosya yoksa indir
        urllib.request.urlretrieve(URL + name, Path("data") / name)

# %% [markdown]
# ## Aşama 1: Veriyi oku, mesafe matrisi, doğrulama
# Derstekiyle aynı. Kodumuz doğruysa optimal turlar berlin52 için 7542, kroA100 için 21282 çıkmalı.

# %%
def read_section(path, start):
    rows = []
    inside = False                        # bayrak: istenen bölüme geldik mi?
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line == start:
            inside = True
        elif line in ("EOF", "-1"):       # bölüm sonu
            break
        elif inside:
            rows.append(line.split())     # "1 1380 939" -> ['1', '1380', '939']
    return rows

def read_tsp(path):
    return [(float(r[1]), float(r[2])) for r in read_section(path, "NODE_COORD_SECTION")]

def read_tour(path):
    return [int(r[0]) - 1 for r in read_section(path, "TOUR_SECTION")]   # dosyada 1'den, Python'da 0'dan

def distance_matrix(cities):
    n = len(cities)
    D = np.zeros((n, n), dtype=int)       # NumPy tablosu: D[i, j] = i ile j arası mesafe
    for i in range(n):
        for j in range(n):
            dx, dy = cities[i][0] - cities[j][0], cities[i][1] - cities[j][1]
            D[i, j] = int((dx ** 2 + dy ** 2) ** 0.5 + 0.5)   # Öklid, en yakın tam sayıya (TSPLIB)
    return D

def tour_length(tour, D):
    total = 0
    for i in range(len(tour)):
        total = total + D[tour[i - 1]][tour[i]]   # i = 0 iken tour[-1]: başa dönüş kenarı
    return int(total)

berlin, kroa = read_tsp("data/berlin52.tsp"), read_tsp("data/kroA100.tsp")
D_berlin, D_kroa = distance_matrix(berlin), distance_matrix(kroa)
print(len(berlin), tour_length(read_tour("data/berlin52.opt.tour"), D_berlin))
print(len(kroa), tour_length(read_tour("data/kroA100.opt.tour"), D_kroa))
# Beklenen: 52 7542 / 100 21282

# %% [markdown]
# ## Aşama 2: En yakın komşu, 2-opt ve çizim
# Derstekiyle aynı. 2-opt'ta tek fark: CEM onu binlerce kez çağıracağı için bütün `j`'ler NumPy ile birlikte denenir.

# %%
def nearest_neighbor(D, start=0):
    tour = [start]
    unvisited = list(range(len(D)))
    unvisited.remove(start)
    while len(unvisited) > 0:
        last = tour[-1]
        nearest = unvisited[0]
        for city in unvisited:
            if D[last][city] < D[last][nearest]:
                nearest = city            # daha yakını bulundu
        tour.append(nearest)
        unvisited.remove(nearest)
    return tour

def two_opt(tour, D):
    tour = np.array(tour)                 # kopya: verilen tur bozulmasın
    n = len(tour)
    improved = True
    while improved:                       # iyileşme olmayana kadar tara
        improved = False
        for i in range(n - 2):
            a = tour[i]                   # 1. kenar: a - b
            b = tour[i + 1]
            c = tour[i + 2:]              # 2. kenar adayları: c - d (bütün j'ler birden)
            d = np.append(tour[i + 3:], tour[0])
            gain = D[a, c] + D[b, d] - D[a, b] - D[c, d]   # yeni kenarlar - eski kenarlar
            if i == 0:
                gain = gain[:-1]          # son kenar ilk kenara bitişik, atla
            j = np.argmin(gain)
            if gain[j] < 0:               # tur kısalıyorsa parçayı ters çevir
                j = j + i + 2
                tour[i + 1 : j + 1] = tour[i + 1 : j + 1][::-1]
                improved = True
    return list(tour)

def finish_plot(title, xlabel, ylabel, file=None):
    plt.title(title)                      # her grafikte başlık ve eksen adları olmalı
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if file is not None:
        plt.savefig(file, dpi=150)        # ödev: PNG, en az 150 dpi
    plt.show()

def plot_tour(tour, cities, title, file=None):
    xs = [cities[c][0] for c in tour] + [cities[tour[0]][0]]   # başa dönüş için ilk şehri sona ekle
    ys = [cities[c][1] for c in tour] + [cities[tour[0]][1]]
    plt.figure(figsize=(7, 4.5))
    plt.plot(xs, ys, "-o", markersize=3)
    finish_plot(title, "x", "y", file)

nn = nearest_neighbor(D_berlin)
print("en yakın komşu:", tour_length(nn, D_berlin), "/ en yakın komşu + 2-opt:", tour_length(two_opt(nn, D_berlin), D_berlin))
# Beklenen: en yakın komşu: 8980 / en yakın komşu + 2-opt: 8009

# %% [markdown]
# ## Aşama 3: CEM'in dört parçası
# 1. **Olasılık tablosu:** `P[i, j]` = i'den sonra j'ye gitme olasılığı; yakın şehirler daha olası: `(1 / D[i, j]) ** beta`.
# 2. **Tur üretme:** bulunduğun şehrin satırındaki olasılıklarla gidilmemiş bir şehir seç (rulet çarkı).
# 3. **Elit seçimi:** turları kısadan uzuna sırala, en iyi %rho'yu al.
# 4. **Güncelleme:** elitlerdeki kenarları say, satırları 1'e böl (Q; çapraz entropiyi en küçük yapan tablo),
#    sonra `P = alpha*Q + (1-alpha)*P`.

# %%
def initial_matrix(D, beta):
    n = len(D)
    P = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:                    # şehir kendine gidemez, köşegen 0 kalır
                P[i, j] = (1 / D[i, j]) ** beta
        P[i] = P[i] / P[i].sum()          # satır toplamı 1 olsun
    return P

def sample_tour(P, rng):
    n = len(P)
    tour = [int(rng.integers(n))]         # rastgele başlangıç şehri
    visited = np.zeros(n, dtype=bool)     # hangi şehirlere gidildi?
    visited[tour[0]] = True
    for _ in range(n - 1):
        weights = np.where(visited, 0, P[tour[-1]] + 1e-12)   # gidilen şehirleri yasakla
        wheel = np.cumsum(weights)                           # rulet çarkı: birikimli toplam
        next_city = min(int(np.searchsorted(wheel, rng.random() * wheel[-1])), n - 1)   # çarkı çevir
        tour.append(next_city)
        visited[next_city] = True
    return tour

def select_elite(tours, D, rho):
    pairs = [(tour_length(tour, D), tour) for tour in tours]   # (uzunluk, tur) çiftleri
    pairs.sort(key=lambda pair: pair[0])  # kısadan uzuna sırala
    n_elite = max(2, int(rho * len(tours)))
    return [pair[1] for pair in pairs[:n_elite]]

def update_matrix(P, elite, alpha):
    Q = np.zeros(P.shape)
    for tour in elite:                    # elit turlardaki her kenarı say
        for i in range(len(tour)):
            Q[tour[i - 1], tour[i]] += 1
            Q[tour[i], tour[i - 1]] += 1  # simetrik TSP: iki yönde say
    Q = Q / Q.sum(axis=1, keepdims=True)  # her satırı 1'e böl
    return alpha * Q + (1 - alpha) * P    # yumuşatılmış güncelleme

rng = np.random.default_rng(1)
P = initial_matrix(D_berlin, beta=2)
tours = [sample_tour(P, rng) for _ in range(200)]
elite = select_elite(tours, D_berlin, rho=0.05)
print("elit:", len(elite), "| en iyi elit:", tour_length(elite[0], D_berlin), "| satır toplamı 1 mi:",
      np.allclose(update_matrix(P, elite, alpha=0.7).sum(axis=1), 1))
# Beklenen: elit: 10 | en iyi elit: 13242 | satır toplamı 1 mi: True

# %% [markdown]
# ## Aşama 4: Ana döngü
# **Tur üret → elitleri seç → (ana sürümde) elitlere 2-opt → tabloyu güncelle.** `local_search=False` saf CEM'dir.

# %%
def cem(D, n_samples=200, rho=0.05, alpha=0.7, beta=2, iterations=50, local_search=True, seed=1):
    rng, P = np.random.default_rng(seed), initial_matrix(D, beta)
    best_tour, best_length = None, float("inf")
    history = []                          # her iterasyonun en iyi uzunluğu
    for it in range(iterations):
        tours = [sample_tour(P, rng) for _ in range(n_samples)]   # 1. tur üret
        elite = select_elite(tours, D, rho)                         # 2. elitleri seç
        if local_search:
            elite = [two_opt(tour, D) for tour in elite]            # 3. elitleri iyileştir
        for tour in elite:                                          # 4. en iyiyi kaydet
            if tour_length(tour, D) < best_length:
                best_tour, best_length = tour, tour_length(tour, D)
        P = update_matrix(P, elite, alpha)                          # 5. tabloyu güncelle
        history.append(best_length)
    return best_tour, best_length, history

def gap(length, opt):
    return 100 * (length - opt) / opt     # optimumdan sapma (%)

tour, length, history = cem(D_berlin)
print("berlin52 CEM + 2-opt:", length, f"| sapma: %{gap(length, 7542):.2f}")
# Beklenen: berlin52 CEM + 2-opt: 7542 | sapma: %0.00

# %% [markdown]
# ## Aşama 5: kroA100'de 10 koşu, Grafik 1 ve 2
# Ana sürüm 10 tohumla. Grafik 1: en iyi tur. Grafik 2: ortalama, en iyi - en kötü bandı ve optimum çizgisi.

# %%
rows, histories = [], []                  # bütün yöntemlerin sonuçları rows'ta toplanacak
for seed in range(1, 11):
    start = time.time()
    tour, length, history = cem(D_kroa, seed=seed)
    rows.append({"method": "CEM + 2-opt", "length": length, "seconds": time.time() - start, "tour": tour})
    histories.append(history)
    print("tohum", seed, ":", length)
best = min(rows, key=lambda row: row["length"])
plot_tour(best["tour"], kroa, f"Grafik 1: CEM + 2-opt: {best['length']} (sapma %{gap(best['length'], 21282):.2f})",
          "results/grafik1_en_iyi_tur.png")
H = np.array(histories)                   # satır: koşu, sütun: iterasyon
plt.figure(figsize=(7, 4.5))
plt.plot(H.mean(axis=0), label="ortalama")
plt.fill_between(range(H.shape[1]), H.min(axis=0), H.max(axis=0), alpha=0.3, label="en iyi - en kötü")
plt.axhline(21282, linestyle="--", color="gray", label="optimum")
plt.legend()
finish_plot("Grafik 2: kroA100 yakınsama (10 koşu)", "iterasyon", "tur uzunluğu", "results/grafik2_yakinsama.png")
# Beklenen (yaklaşık 2 dakika): 10 koşunun en iyisi 21282, çoğu 21292

# %% [markdown]
# ## Aşama 6: Parametre deneyi (Grafik 3)
# Elit oranı rho'nun 3 değeri, 10'ar tohum (rho = 0,05 Aşama 5'ten). Aynı döngüyle alpha da denenebilir.

# %%
param_rows = []
for rho in [0.02, 0.05, 0.10]:
    for seed in range(1, 11):
        if rho == 0.05:
            length = rows[seed - 1]["length"]     # Aşama 5'te zaten çalıştırıldı
        else:
            tour, length, history = cem(D_kroa, rho=rho, seed=seed)
        param_rows.append({"rho": rho, "gap": gap(length, 21282)})
param_df = pd.DataFrame(param_rows)
print(param_df.groupby("rho")["gap"].agg(["min", "mean", "std"]).round(2))
param_df.boxplot(column="gap", by="rho")   # her rho için bir kutu
plt.suptitle("")
finish_plot("Grafik 3: elit oranı (rho) etkisi, 10 koşu", "rho", "optimumdan sapma (%)", "results/grafik3_parametre.png")
# Beklenen (yaklaşık 4 dakika), ortalama sapma: rho=0.02: 0.41 | rho=0.05: 0.11 | rho=0.10: 0.04

# %% [markdown]
# ## Aşama 7: Yöntem karşılaştırması (Grafik 4)
# En yakın komşu (10 başlangıç), + 2-opt, dersteki GA'nın kısa hâli (turnuva, OX, ters çevirme, elitizm) ve saf CEM.

# %%
def ga(D, pop_size=100, generations=2000, k=5, seed=1):   # 2000 nesil: süresi CEM'e yakın
    rng, n = random.Random(seed), len(D)
    population = [rng.sample(range(n), n) for _ in range(pop_size)]
    for gen in range(generations):
        lengths = [tour_length(t, D) for t in population]
        order = sorted(range(pop_size), key=lambda i: lengths[i])
        new_population = [population[order[0]], population[order[1]]]   # elitizm
        while len(new_population) < pop_size:
            p1 = population[min(rng.sample(range(pop_size), k), key=lambda i: lengths[i])]   # turnuva
            p2 = population[min(rng.sample(range(pop_size), k), key=lambda i: lengths[i])]
            a, b = sorted(rng.sample(range(n), 2))
            middle = p1[a : b + 1]                                       # sıralı çaprazlama (OX)
            rest = [c for c in p2[b + 1 :] + p2[: b + 1] if c not in middle]
            child = rest[n - b - 1 :] + middle + rest[: n - b - 1]
            if rng.random() < 0.5:                                       # ters çevirme mutasyonu
                a, b = sorted(rng.sample(range(n), 2))
                child[a : b + 1] = child[a : b + 1][::-1]
            new_population.append(child)
        population = new_population
    return min(tour_length(t, D) for t in population)

for start_city in range(0, 100, 10):      # 10 farklı başlangıç şehri
    nn = nearest_neighbor(D_kroa, start_city)
    rows.append({"method": "En yakın komşu", "length": tour_length(nn, D_kroa), "seconds": 0})
    rows.append({"method": "En yakın komşu + 2-opt", "length": tour_length(two_opt(nn, D_kroa), D_kroa), "seconds": 0})
    # (ikisinin süresi de 0,1 saniyenin altında olduğu için 0 yazıyoruz)
for seed in range(1, 11):
    start = time.time()
    length = ga(D_kroa.tolist(), seed=seed)   # liste hâlinde daha hızlı
    rows.append({"method": "Genetik algoritma", "length": length, "seconds": time.time() - start})
    start = time.time()
    tour, length, history = cem(D_kroa, n_samples=500, alpha=0.3, beta=5, local_search=False, seed=seed)
    rows.append({"method": "Saf CEM", "length": length, "seconds": time.time() - start})

df = pd.DataFrame(rows)
df["gap"] = gap(df["length"], 21282)
summary = df.groupby("method").agg({"length": ["min", "mean", "std"], "gap": "mean", "seconds": "mean"}).round(2)
print(summary)                            # rapordaki sonuç tablosu
df.boxplot(column="gap", by="method", figsize=(10, 4.5))
plt.suptitle("")
finish_plot("Grafik 4: kroA100 yöntem karşılaştırması", "yöntem", "optimumdan sapma (%)", "results/grafik4_yontemler.png")
# Beklenen (yaklaşık 5 dakika), ortalama sapma (%): CEM + 2-opt 0.11 | en yakın komşu 27.23 | + 2-opt 5.05 | GA 10.07 | saf CEM 24.77
