# Veri seti: Çapraz Entropi Yöntemi ile Gezgin Satıcı Problemi

Projede iki TSPLIB örneği kullanılır. berlin52 parametre ayarı (deneme) için, kroA100 ise rapordaki asıl sonuçlar içindir (ödev yönergesine uygun).

| Dosya | İçerik |
|---|---|
| `berlin52.tsp` | 52 şehrin koordinatları (TSPLIB, EUC_2D) |
| `berlin52.opt.tour` | berlin52'nin kanıtlanmış optimal turu (uzunluk 7542) |
| `kroA100.tsp` | 100 şehrin koordinatları (TSPLIB, EUC_2D) |
| `kroA100.opt.tour` | kroA100'ün kanıtlanmış optimal turu (uzunluk 21282) |
| `berlin52_coords.csv`, `kroA100_coords.csv` | Aynı koordinatlar, pandas ile kolay okunsun diye CSV (city, x, y) |
| `veri_seti_gorsel.png` | İki örneğin şehirleri ve optimal turları (150 dpi) |

## Özellikler

| Örnek | Şehir sayısı | x aralığı | y aralığı | Ortalama şehirler arası mesafe | Optimum |
|---|---|---|---|---|---|
| berlin52 | 52 | 25 – 1740 | 5 – 1175 | 575,3 | 7542 |
| kroA100 | 100 | 19 – 3955 | 24 – 1969 | 1710,7 | 21282 |

## Mesafe kuralı

EUC_2D: iki şehir arasındaki Öklid mesafesi en yakın tam sayıya yuvarlanır, `int(sqrt(dx² + dy²) + 0.5)`.

## Doğrulama

Optimal tur dosyaları bu kuralla ölçüldü: berlin52 = **7542**, kroA100 = **21282**. İkisi de TSPLIB'in verdiği değerle birebir aynı; yani okuma ve mesafe kodu doğru.

## Neden bu veri seti?

Çapraz entropi yöntemi (Cross-Entropy Method, CEM; de Boer vd., 2005) TSP'ye ilk uygulandığında da TSPLIB örnekleriyle test edilmiştir (de Boer vd., 2005). Optimumu bilinen bir örnek kullanmak, "optimumdan sapma (%)" ölçütünü hesaplamayı ve sonuçları literatürle kıyaslamayı mümkün kılar.

## Kaynak

TSPLIB 95: https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/ (kroA100: Krolak, Felts ve Nelson; berlin52: Groetschel).
