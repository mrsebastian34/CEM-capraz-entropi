# %% [markdown]
# # Çapraz Entropi Yöntemi ile Gezgin Satıcı Problemi (kroA100)
# **Çapraz Entropi Yöntemi** (CEM; Rubinstein, 1999) bir olasılık modelinden tur örnekler, en iyi turları (elitler)
# seçer ve modeli onlara benzetir; bu güncelleme model ile elitler arasındaki **çapraz entropiyi en aza indirir**.
# Parametreler berlin52'de (optimum 7542) seçilir, sonuçlar kroA100'de (optimum 21282) verilir.

# %% [markdown]
# ## Aşama 0: Kurulum ve veri
# Kütüphaneleri yükler, `data` klasörü yoksa TSPLIB dosyalarını GitHub deposundan indirir (Colab için).

# %%
import random, time, urllib.request
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/mrsebastian34/capraz-entropi-tsp/main/data/"
DATA, RESULTS = Path("data"), Path("results")
DATA.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
for name in ["berlin52.tsp", "berlin52.opt.tour", "kroA100.tsp", "kroA100.opt.tour"]:
    if not (DATA / name).exists():                 # dosya yoksa indir
        urllib.request.urlretrieve(URL + name, DATA / name)
pd.set_option("display.width", 200); print(sorted(p.name for p in DATA.glob("*.t*")))
# Beklenen: ['berlin52.opt.tour', 'berlin52.tsp', 'kroA100.opt.tour', 'kroA100.tsp']

# %% [markdown]
# ## Aşama 1: Veri okuma, mesafe matrisi ve doğrulama
# `NODE_COORD_SECTION` ile `EOF` arasındaki satırlardan koordinatları okuruz. TSPLIB kuralı: Öklid mesafesi en
# yakın tam sayıya yuvarlanır. Kodun doğruluğunu optimal turları ölçerek kontrol ederiz: 7542 ve 21282 çıkmalı.

# %%
def read_section(path, start):                    # start satırından sonraki satırları -1 / EOF'a kadar oku
    lines = Path(path).read_text().splitlines()
    i = [l.strip() for l in lines].index(start)
    rows = []
    for line in lines[i + 1:]:
        if line.strip() in ("EOF", "-1", ""): break
        rows.append(line.split())
    return rows

read_tsp = lambda path: np.array([[float(r[1]), float(r[2])] for r in read_section(path, "NODE_COORD_SECTION")])
read_tour = lambda path: [int(r[0]) - 1 for r in read_section(path, "TOUR_SECTION")]   # 1'den değil 0'dan

def distance_matrix(xy):
    diff = xy[:, None, :] - xy[None, :, :]        # bütün şehir çiftleri için (dx, dy)
    return np.floor(np.sqrt((diff ** 2).sum(axis=2)) + 0.5).astype(int)

def tour_lengths(tours, D):                       # her satır bir tur; np.roll başa dönüşü de ekler
    tours = np.atleast_2d(tours)
    return D[tours, np.roll(tours, -1, axis=1)].sum(axis=1)

tour_length = lambda tour, D: int(tour_lengths(tour, D)[0])
berlin, kroa = read_tsp(DATA / "berlin52.tsp"), read_tsp(DATA / "kroA100.tsp")
D_berlin, D_kroa = distance_matrix(berlin), distance_matrix(kroa)
OPT_BERLIN, OPT_KROA = 7542, 21282
print(len(berlin), tour_length(read_tour(DATA / "berlin52.opt.tour"), D_berlin))
print(len(kroa), tour_length(read_tour(DATA / "kroA100.opt.tour"), D_kroa))
# Beklenen: 52 7542 / 100 21282

# %% [markdown]
# ## Aşama 2: Taban çizgisi ve 2-opt
# **En yakın komşu:** her adımda en yakın gidilmemiş şehre git. **2-opt:** iki kenarı söküp aradaki parçayı ters
# çevirir, tur kısalıyorsa kabul eder. Sabit bir `i` için bütün `j`'ler NumPy ile birlikte denenir (hız için).

# %%
def nearest_neighbor(D, start=0):
    tour, visited = [start], np.zeros(len(D), dtype=bool)
    visited[start] = True
    for _ in range(len(D) - 1):
        nxt = int(np.argmin(np.where(visited, np.inf, D[tour[-1]])))   # en yakın gidilmemiş şehir
        tour.append(nxt); visited[nxt] = True
    return np.array(tour)

def two_opt(tour, D):
    tour, n, improved = np.array(tour), len(tour), True
    while improved:                               # bir tam taramada iyileşme kalmayana kadar
        improved = False
        for i in range(n - 2):
            a, b, c, d = tour[i], tour[i + 1], tour[i + 2:], np.roll(tour, -1)[i + 2:]
            change = D[a, c] + D[b, d] - D[a, b] - D[c, d]   # yeni kenarlar - eski kenarlar
            if i == 0: change = change[:-1]       # son kenar ilk kenarla bitişik
            j = int(np.argmin(change))
            if change[j] < 0:
                j += i + 2
                tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1].copy()   # parçayı ters çevir
                improved = True
    return tour

def plot_tour(tour, xy, title, path=None):
    t = list(tour) + [tour[0]]                    # başa dönüş çizilsin diye
    plt.figure(figsize=(7, 4.5))
    plt.plot(xy[t, 0], xy[t, 1], "-", color="gray", lw=1)
    plt.plot(xy[:, 0], xy[:, 1], "o", ms=4, label="şehir")
    plt.title(title); plt.xlabel("x"); plt.ylabel("y"); plt.legend(); plt.tight_layout()
    if path: plt.savefig(path, dpi=150)           # ödev: PNG, en az 150 dpi
    plt.show()

nn = nearest_neighbor(D_berlin)
print("en yakın komşu:", tour_length(nn, D_berlin), "| + 2-opt:", tour_length(two_opt(nn, D_berlin), D_berlin))
# Beklenen: en yakın komşu: 8980 | + 2-opt: 8009

# %% [markdown]
# ## Aşama 3: CEM'in parçaları
# - **Model:** `P[i, j]` = i'den sonra j'ye gitme olasılığı; başlangıçta `P ∝ (1/D)^β` (β = 0: düzgün).
# - **Entropi:** modelin kararsızlığı; düzgün matriste log(n−1), model yakınsadıkça 0'a iner.
# - **Örnekleme:** gidilmiş şehirler yasaklanır, sonraki şehir rulet çarkıyla seçilir (bütün turlar birlikte).
# - **Elit seçimi:** en kısa %ρ tur; en uzun elitin uzunluğu **γ (gama) eşiğidir**.
# - **Güncelleme:** elit kenar sıklıkları `Q` çapraz entropiyi en küçük yapan matristir: `P = α·Q + (1−α)·P`.

# %%
def initial_matrix(D, beta):
    P = (1.0 / np.where(D == 0, 1, D)) ** beta    # beta = 0 ise bütün değerler 1
    np.fill_diagonal(P, 0)                        # şehir kendine gidemez
    return P / P.sum(axis=1, keepdims=True)

mean_entropy = lambda P: float(-(P * np.log(np.where(P > 0, P, 1))).sum(axis=1).mean())
def sample_tours(P, m, rng):
    n, rows = len(P), np.arange(m)
    tours = np.empty((m, n), dtype=int)
    tours[:, 0] = rng.integers(0, n, m)           # rastgele başlangıç şehirleri
    visited = np.zeros((m, n), dtype=bool); visited[rows, tours[:, 0]] = True
    for k in range(1, n):
        w = np.where(visited, 0.0, P[tours[:, k - 1]] + 1e-12)   # gidilmişleri yasakla
        cum = w.cumsum(axis=1)                    # rulet çarkı
        r = rng.random(m) * cum[:, -1]
        tours[:, k] = np.minimum((cum <= r[:, None]).sum(axis=1), n - 1)
        visited[rows, tours[:, k]] = True
    return tours

def select_elite(tours, lengths, rho):
    idx = np.argsort(lengths)[:max(2, round(rho * len(tours)))]
    return tours[idx], lengths[idx[-1]]           # elit turlar ve gama eşiği

def update_matrix(P, elite, alpha):
    Q, a, b = np.zeros_like(P), elite.ravel(), np.roll(elite, -1, axis=1).ravel()
    np.add.at(Q, (a, b), 1); np.add.at(Q, (b, a), 1)   # kenarları iki yönde say
    return alpha * Q / Q.sum(axis=1, keepdims=True) + (1 - alpha) * P

rng = np.random.default_rng(1)
P = initial_matrix(D_berlin, 0)
tours = sample_tours(P, 1000, rng)
elite, gamma = select_elite(tours, tour_lengths(tours, D_berlin), 0.05)
P1 = update_matrix(P, elite, 0.7)
print("elit:", len(elite), "| en iyi:", tour_length(elite[0], D_berlin), "| gama:", gamma)
print(f"entropi: {mean_entropy(P):.3f} -> {mean_entropy(P1):.3f} | satır toplamı 1 mi: {np.allclose(P1.sum(1), 1)}")
# Beklenen:
# elit: 50 | en iyi: 24676 | gama: 27201
# entropi: 3.932 -> 3.800 | satır toplamı 1 mi: True

# %% [markdown]
# ## Aşama 4: Ana döngü
# **Örnekle → ölç → elitleri seç → (melez sürümde) elitlere 2-opt → modeli güncelle.** `local_search=True` ana
# sürümümüzdür; saf CEM karşılaştırma içindir. Her iterasyonda en iyi uzunluk, γ ve entropi kaydedilir.

# %%
def cem(D, n_samples=200, rho=0.05, alpha=0.7, beta=2.0, iterations=100, local_search=True, seed=1):
    rng = np.random.default_rng(seed)
    P, best_tour, best = initial_matrix(D, beta), None, np.inf
    log = {"best": [], "gamma": [], "entropy": []}
    for _ in range(iterations):
        tours = sample_tours(P, n_samples, rng)
        elite, gamma = select_elite(tours, tour_lengths(tours, D), rho)
        if local_search:
            elite = np.array([two_opt(t, D) for t in elite])
        lengths = tour_lengths(elite, D)
        if lengths.min() < best:
            best, best_tour = int(lengths.min()), elite[lengths.argmin()].copy()
        P = update_matrix(P, elite, alpha)        # çapraz entropi adımı
        log["best"].append(best); log["gamma"].append(int(gamma)); log["entropy"].append(mean_entropy(P))
    return best_tour, best, log

gap = lambda length, opt: 100 * (length - opt) / opt   # optimumdan sapma (%)

# %% [markdown]
# ## Aşama 5: berlin52 üzerinde deneme
# Saf CEM ile CEM + 2-opt'u karşılaştırır, yakınsamayı ve entropinin düşüşünü çizeriz.

# %%
_, length, _ = cem(D_berlin, n_samples=1000, local_search=False)
print(f"saf CEM: {length} (%{gap(length, OPT_BERLIN):.2f})")
tour, length, log = cem(D_berlin)
print(f"CEM + 2-opt: {length} (%{gap(length, OPT_BERLIN):.2f})")
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(log["best"], label="en iyi"); ax[0].plot(log["gamma"], label="gama", alpha=0.7)
ax[0].axhline(OPT_BERLIN, ls="--", color="gray", label="optimum")
ax[0].set(xlabel="iterasyon", ylabel="tur uzunluğu", title="berlin52: CEM + 2-opt"); ax[0].legend()
ax[1].plot(log["entropy"], color="tab:red")
ax[1].set(xlabel="iterasyon", ylabel="ortalama entropi", title="Modelin entropisi")
plt.tight_layout(); plt.show()
# Beklenen: saf CEM: 8310 (%10.18) / CEM + 2-opt: 7542 (%0.00)

# %% [markdown]
# ## Aşama 6: kroA100, 10 koşu (Grafik 1 ve 2)
# Ana sürüm (N = 200, ρ = 0,05, α = 0,7, β = 2, 100 iterasyon), 10 tohum. Grafik 1: en iyi tur; Grafik 2: ortalama ve bant.

# %%
runs = []
for seed in range(1, 11):
    t0 = time.time(); tour, length, log = cem(D_kroa, seed=seed)
    runs.append({"seed": seed, "length": length, "seconds": time.time() - t0, "tour": tour, "history": log["best"]})
    print(f"tohum {seed:2d}: {length} (%{gap(length, OPT_KROA):.2f})")
best_run = min(runs, key=lambda r: r["length"])
plot_tour(best_run["tour"], kroa, f"Grafik 1: CEM + 2-opt en iyi tur: {best_run['length']} "
          f"(sapma %{gap(best_run['length'], OPT_KROA):.2f})", RESULTS / "grafik1_en_iyi_tur.png")
H = np.array([r["history"] for r in runs])
plt.figure(figsize=(7, 4.5))
plt.plot(H.mean(0), label="10 koşunun ortalaması")
plt.fill_between(range(H.shape[1]), H.min(0), H.max(0), alpha=0.3, label="en iyi - en kötü")
plt.axhline(OPT_KROA, ls="--", color="gray", label="optimum (21282)")
plt.xlabel("iterasyon"); plt.ylabel("tur uzunluğu"); plt.title("Grafik 2: kroA100 yakınsama")
plt.legend(); plt.tight_layout(); plt.savefig(RESULTS / "grafik2_yakinsama.png", dpi=150); plt.show()
# Beklenen (yaklaşık 1 dakika): en iyi 21282 (%0.00), 10 koşunun ortalama sapması %0.12

# %% [markdown]
# ## Aşama 7: Parametre deneyi (Grafik 3)
# Algoritmaya özel görev: elit oranı ρ ∈ {0,02; 0,05; 0,10} (α = 0,7) ve yumuşatma α ∈ {0,3; 0,7; 0,9}
# (ρ = 0,05), her ayar 10 tohumla. Ortak ayar (ρ = 0,05, α = 0,7) Aşama 6'dan alınır.

# %%
settings = [(0.02, 0.7), (0.10, 0.7), (0.05, 0.3), (0.05, 0.9)]
rows = [{"rho": 0.05, "alpha": 0.7, "length": r["length"], "seconds": r["seconds"]} for r in runs]
for rho, alpha in settings:
    for seed in range(1, 11):
        t0 = time.time(); _, length, _ = cem(D_kroa, rho=rho, alpha=alpha, seed=seed)
        rows.append({"rho": rho, "alpha": alpha, "length": length, "seconds": time.time() - t0})
params = pd.DataFrame(rows)
params["gap"] = gap(params["length"], OPT_KROA)
params.to_csv(RESULTS / "parametre_deneyi.csv", index=False)
print(params.groupby(["rho", "alpha"])[["gap", "seconds"]].mean().round(2))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for a, key, fixed, values in [(ax[0], "rho", ("alpha", 0.7), [0.02, 0.05, 0.10]),
                              (ax[1], "alpha", ("rho", 0.05), [0.3, 0.7, 0.9])]:
    sub = params[params[fixed[0]] == fixed[1]]
    a.boxplot([sub[sub[key] == v]["gap"] for v in values])
    a.set_xticks([1, 2, 3], [f"{'ρ' if key == 'rho' else 'α'} = {v}" for v in values])
    a.set_title(f"{'Elit oranı ρ' if key == 'rho' else 'Yumuşatma α'} ({fixed[0]} = {fixed[1]})")
ax[0].set_ylabel("optimumdan sapma (%)")
fig.suptitle("Grafik 3: kroA100 parametre karşılaştırması (her ayar 10 koşu)")
plt.tight_layout(); plt.savefig(RESULTS / "grafik3_parametre.png", dpi=150); plt.show()
# Beklenen (yaklaşık 4 dakika), ortalama sapma: ρ=0.02: 0.24 | ρ=0.05: 0.12 | ρ=0.10: 0.05 | α=0.3: 0.02 | α=0.9: 0.13

# %% [markdown]
# ## Aşama 8: Yöntem karşılaştırması (tablo ve Grafik 4)
# En yakın komşu (10 başlangıç şehri), en yakın komşu + 2-opt, dersteki genetik algoritma (sıralı çaprazlama +
# ters çevirme, ~4 s olsun diye 2000 nesil), saf CEM (N = 500, α = 0,3, β = 5) ve ana sürüm. Süreler yakın tutulur.

# %%
def ga(D, pop_size=100, generations=2000, pc=0.9, pm=0.5, k=5, elite=2, seed=1):
    rng, n = random.Random(seed), len(D)
    pop = [rng.sample(range(n), n) for _ in range(pop_size)]
    for gen in range(generations + 1):
        lengths = [tour_length(t, D) for t in pop]
        order = sorted(range(pop_size), key=lengths.__getitem__)
        if gen == generations: return lengths[order[0]]
        pick = lambda: pop[min(rng.sample(range(pop_size), k), key=lengths.__getitem__)]   # turnuva
        new = [pop[i][:] for i in order[:elite]]  # elitizm
        while len(new) < pop_size:
            p1, p2 = pick(), pick()
            child = p1[:]
            if rng.random() < pc:                 # sıralı çaprazlama (OX)
                a, b = sorted(rng.sample(range(n), 2))
                part = set(p1[a:b + 1])
                rest = [c for c in p2[b + 1:] + p2[:b + 1] if c not in part]
                child = rest[n - b - 1:] + p1[a:b + 1] + rest[:n - b - 1]
            if rng.random() < pm:                 # ters çevirme mutasyonu
                a, b = sorted(rng.sample(range(n), 2))
                child[a:b + 1] = child[a:b + 1][::-1]
            new.append(child)
        pop = new

compare = []
def add(method, fn):                              # bir yöntemi çalıştır, sonucunu ve süresini kaydet
    t0 = time.time(); length = fn()
    compare.append({"Yöntem": method, "length": length, "seconds": time.time() - t0})

for s in np.random.default_rng(0).choice(100, 10, replace=False):
    add("En yakın komşu", lambda: tour_length(nearest_neighbor(D_kroa, int(s)), D_kroa))
    add("En yakın komşu + 2-opt", lambda: tour_length(two_opt(nearest_neighbor(D_kroa, int(s)), D_kroa), D_kroa))
for seed in range(1, 11):
    add("Genetik algoritma", lambda: ga(D_kroa, seed=seed))
    add("Saf CEM", lambda: cem(D_kroa, 500, 0.05, 0.3, 5.0, local_search=False, seed=seed)[1])
compare += [{"Yöntem": "CEM + 2-opt", "length": r["length"], "seconds": r["seconds"]} for r in runs]
df = pd.DataFrame(compare)
df["gap"] = gap(df["length"], OPT_KROA)
methods = list(dict.fromkeys(df["Yöntem"]))
table = df.groupby("Yöntem").agg(**{"En iyi": ("length", "min"), "Ortalama": ("length", "mean"),
    "Std": ("length", "std"), "Sapma (%)": ("gap", "mean"), "Süre (s)": ("seconds", "mean")}).loc[methods].round(2)
table.to_csv(RESULTS / "sonuc_tablosu.csv")
print(table)
plt.figure(figsize=(9, 4.5))
plt.boxplot([df[df["Yöntem"] == m]["gap"] for m in methods])
plt.xticks(range(1, 6), [m.replace(" + ", "\n+ ") for m in methods])
plt.ylabel("optimumdan sapma (%)"); plt.title("Grafik 4: kroA100 yöntem karşılaştırması (10'ar sonuç)")
plt.tight_layout(); plt.savefig(RESULTS / "grafik4_yontemler.png", dpi=150); plt.show()
# Beklenen (yaklaşık 1,5 dakika), ortalama sapma (%): en yakın komşu 25.43 | + 2-opt 4.61 | GA 8.46 |
# saf CEM 26.11 | CEM + 2-opt 0.12 (en iyi 21282). 2-opt'lu CEM aynı sürede diğerlerinden belirgin biçimde iyidir.
