# Sinir Ağı Tabanlı Evrimsel Simülasyon

Küçük sinir ağlarıyla hareket eden canlıların, yalnızca evrimle (seçilim, çaprazlama, mutasyon) yiyecek bulmayı ve avcıdan kaçmayı öğrenip öğrenemediğini inceleyen bir simülasyon. Geri yayılım (backpropagation) kullanılmaz; ağırlıklar yalnızca nesilden nesile evrimle değişir.

## Nasıl çalışır

**Dünya.** Kenarları birbirine bağlı (torus) kare bir alan. İçinde yiyecekler ve istenirse avcılar bulunur. Yenen yiyecek rastgele bir yerde yeniden çıkar.

**Canlı.** Her canlının bir beyni (sinir ağı) vardır. Beyin en yakın yiyeceğin açısını ve yakınlığını girdi alır; dünyada avcı varsa en yakın avcının açısı ve yakınlığı da eklenir. İki çıktı verir: dönüş ve hız. Varsayılan ağda 6 gizli nöron vardır.

**Avcı.** Avcılar evrimleşmez. Görüş alanındaki en yakın canlıyı kovalar, kimseyi görmüyorsa rastgele dolaşır. Canlının en yüksek hızından biraz yavaştır (1.9'a karşı 2.0). Yakaladığı canlı ölür ve ömrünün kalanında yiyecek yiyemez; avcı her yakalamadan sonra kısa süre dinlenir.

**Evrim.** Her nesil 300 adım yaşar. Bir canlının puanı yediği yiyecek sayısıdır. Yeni nesil şöyle oluşur:

1. En iyi 2 canlı değişmeden geçer (elitizm).
2. Geri kalanlar için anne ve baba turnuva seçilimiyle seçilir (rastgele 3 canlıdan en yüksek puanlısı).
3. Çocuğun her geni %50 olasılıkla anneden, %50 olasılıkla babadan gelir.
4. Her gen, mutasyon oranı kadar olasılıkla küçük bir rastgele değişime uğrar.

**Karşılaştırma ölçütleri.** Sonuçlar iki referansla kıyaslanır: tamamen rastgele hareket eden canlılar (alt sınır) ve elle yazılmış bir kural (her zaman en yakın yiyeceğe dönüp tam hızla giden, avcıları umursamayan canlı).

## Kurulum

Python 3 gerekir. Komutlar proje klasöründe çalıştırılır.

**macOS / Linux** (Terminal):

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

macOS'ta Python yüklü değilse [python.org](https://www.python.org/downloads/) üzerinden ya da Homebrew ile (`brew install python`) kurulabilir.

**Windows** (Komut İstemi veya PowerShell):

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Çalıştırma

| Komut | Ne yapar |
|---|---|
| `python evrim_sim.py` | Avcısız ve 3 avcılı birer evrim koşusu yapar, nesil nesil puanları yazdırır. |
| `python deneyler.py` | Dört deneyi koşar (140 koşu), tablo ve grafikleri `sonuclar` klasörüne yazar. Birkaç dakika sürebilir. |
| `python goster.py` | Evrimi canlı gösteren pencereyi açar. |

`deneyler.py` biten koşuları `sonuclar/onbellek` klasörüne kaydeder; yarıda kesilirse kaldığı yerden sürer. Her şeyi baştan koşmak için bu klasörü silin.

### Canlı gösterim

![Canlı gösterim penceresi: solda dünya, sağda puan grafiği ve liderin sinir ağı](gorseller/canli_gosterim.png)

Solda dünya görünür: mavi daireler canlılar, yeşil noktalar yiyecekler, kırmızı üçgenler avcılar, gri çarpılar yakalanan canlılardır. Kırmızı halka o an en çok yiyen canlıyı (lideri), turuncu halka geçen neslin en iyi iki canlısını gösterir. Sağdaki panelde nesiller boyunca puan ve hayatta kalma grafiği ile liderin sinir ağı yer alır.

| Tuş | İşlev |
|---|---|
| BOŞLUK | Hızlı mod: çizmeden nesil atlar |
| P | Duraklat / devam |
| ↑ / ↓ | İzleme hızı |
| G | Liderin görüş alanını aç / kapa |
| A | Avcıları aç / kapa (evrim baştan başlar) |
| R | Evrimi baştan başlat |
| ESC | Çıkış |

## Dosyalar

| Dosya | İçerik |
|---|---|
| `evrim_sim.py` | Simülasyonun çekirdeği: ayarlar, beyin, dünya, avcılar, evrim |
| `deneyler.py` | Deneyler, tablolar ve grafikler |
| `goster.py` | Canlı gösterim |
| `sonuclar/` | Deney çıktıları: 7 grafik, `ozet_tablo.csv`, `ham_veri.csv` |
| `gorseller/` | README'de kullanılan ekran görüntüsü |

## Deneyler ve bulgular

Her koşul 10 farklı başlangıç tohumu (seed) ile 60 nesil koşuldu. Aşağıdaki puanlar son 10 neslin popülasyon ortalamasıdır (10 koşunun ortalaması ± standart sapması). Referanslar: rastgele hareket 1.50, elle yazılmış kural 9.27.

### Temel sonuç

Varsayılan ayarlarla popülasyon ortalaması ilk nesilde 1'in altındayken 60 nesilde 10.73'e çıkar ve elle yazılmış kuralı geçer.

![Öğrenme eğrisi](sonuclar/1_ogrenme_egrisi.png)

![İlk nesilde ve 60. nesilde sekiz canlının izlediği yollar](sonuclar/5_yollar.png)

Evrimleşmiş en iyi beynin, yiyeceğin açısına göre verdiği dönüş ve hız çıktıları elle yazılmış kurala çok benzer:

![Evrimleşmiş en iyi beynin davranışı](sonuclar/6_beyin_davranisi.png)

### Deney 1: Mutasyon oranı

| Mutasyon oranı | Puan |
|---|---|
| 0.0 | 9.80 ± 0.91 |
| 0.01 | 10.38 ± 0.35 |
| 0.1 | 10.73 ± 0.26 |
| 0.5 | 10.61 ± 0.20 |

Mutasyon hiç olmasa bile popülasyon öğrenir; başlangıçtaki rastgele çeşitlilik ve çaprazlama bunun için yeterlidir. Mutasyon sonucu bir miktar iyileştirir ve koşular arasındaki farkı azaltır, ama oranlar arasındaki fark küçüktür.

![Mutasyon oranı deneyi](sonuclar/2_mutasyon.png)

### Deney 2: Popülasyon büyüklüğü

| Popülasyon | Puan |
|---|---|
| 20 | 10.13 ± 2.41 |
| 50 | 10.73 ± 0.26 |
| 100 | 10.74 ± 0.19 |

Küçük popülasyon ortalamada benzer puana ulaşır ama güvenilir değildir: koşular arasındaki fark çok büyüktür ve 10 koşudan biri öğrenme eşiğine (kural puanının %80'i) hiç ulaşamaz. 50 ile 100 arasında belirgin bir fark yoktur.

![Popülasyon büyüklüğü deneyi](sonuclar/3_populasyon.png)

### Deney 3: Gizli nöron sayısı

| Gizli nöron | Puan |
|---|---|
| 0 | 9.15 ± 1.33 |
| 2 | 10.64 ± 0.25 |
| 6 | 10.73 ± 0.26 |
| 16 | 10.79 ± 0.31 |

Gizli katmanı olmayan ağ ancak kural düzeyine yaklaşır. İki gizli nöron bu görev için yeterlidir; daha fazlası kayda değer bir kazanç getirmez.

![Gizli nöron sayısı deneyi](sonuclar/4_gizli_noron.png)

### Deney 4: Avcı sayısı

| Avcı | Puan | Ömür sonunda hayatta kalan |
|---|---|---|
| 0 | 10.73 ± 0.26 | %100 |
| 2 | 7.87 ± 0.32 | %62 |
| 4 | 6.18 ± 0.36 | %47 |

Canlılar avcıdan kaçmayı öğrenir: 4 avcılı dünyada hayatta kalma oranı ilk nesilde yaklaşık %13 iken 60. nesilde %47'ye çıkar; avcıları umursamayan kuralda bu oran yaklaşık %35'tir. Buna karşılık 60 nesil, puanda kuralı geçmeye yetmez: 4 avcıda evrimleşen popülasyon 6.18 puan alırken kural yaklaşık 6.9 alır. 2 avcıda evrim ile kural hem puanda hem hayatta kalmada birbirine çok yakındır.

![Avcı sayısı deneyi](sonuclar/7_avci.png)

## Sınırlılıklar

- Aynı tohumla yapılan koşular farklı makinelerde ya da farklı kütüphane sürümlerinde birebir aynı sayıları vermeyebilir. Ortalamalar tutarlı kalır, tek tek değerler biraz oynayabilir.
- Avcılar sabit bir kuralla hareket eder; avcı ile avın birlikte evrimleştiği durum incelenmemiştir.
- Avcı deneyi 60 nesille sınırlıdır; daha uzun koşularda sonucun nasıl değiştiği bu tablolarda yer almaz.
