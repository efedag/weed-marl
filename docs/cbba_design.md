# Sıralı açık artırma ve CBBA tasarım notu

Kod: `baselines/auction/`. Testler: `tests/test_auction.py`. Deneyler: `experiments/run_auction.py`.

```python
from baselines.auction import make_policy

env.reset(seed=0)
policy = make_policy("cbba")  # ya da "sequential_auction", "independent_nearest"
policy.reset(env)
while env.agents:
    env.step(policy.act())
```

## Ortak kurallar

- **Görev:** bilinen ve ilaçlanmamış her ot hücresi bir görevdir.
- **Bilgi:** robot yalnızca kendisine ulaşan raporları, kendi 5×5 penceresinde gördüğü ilaçlanmış hücreleri ve ulaşan mesajları kullanır. Gerçek ot haritasına bakılmaz.
- **Drone'lar:** üç yöntemde de aynıdır. Tarla drone sayısı kadar yatay banda bölünür, her drone kendi bandını `2r + 1` aralıklı şeritlerle tarar.
- **Mesajlar:** `env.channel` üzerinden gider; Bernoulli ve Gilbert-Elliott kaybından drone raporları gibi etkilenir.

## Yöntemler

| Yöntem | Karar veren | Adım başına koordinasyon mesajı (N drone, M robot) |
|---|---|---|
| `independent_nearest` | Her robot tek başına: bildiği en yakın ot. Koordinasyonsuz referans | 0 |
| `sequential_auction` | Drone satıcı, robotlar teklif verir | en fazla N·M ilan + N·M durum + N atama |
| `cbba` | Robotlar kendi aralarında uzlaşır | M·(M − 1) |

### Sıralı açık artırma

1. Her drone, bulduğu sahipsiz otlardan en eskisini robotlara ilan eder (adımda bir ot).
2. Robot, otu kuyruğunda en ucuz yere eklemenin ek maliyetini hesaplar ve kalan batarya oranına böler. Bataryası yetmiyorsa ya da kuyruğu doluysa teklif vermez.
3. Drone, ulaşan tekliflerin en düşüğüne otu atar.

Atama mesajı kaybolursa drone bunu robotun sonraki durum mesajındaki kuyruktan anlar ve otu yeniden açar.

### CBBA (Choi, Brunet, How, 2009)

Her robot adım başına bir kez iki aşamayı çalıştırır:

1. **Paket kurma:** en fazla `max_bundle` ot, en yüksek marjinal kazançla ve en iyi araya ekleme yeriyle yola eklenir.
2. **Uzlaşma:** robotlar kazanan teklifleri (y), kazananları (z), zaman damgalarını (s) ve biten hücreleri gönderir. Alıcı her hücre için "güncelle / sıfırla / bırak" kararını Tablo I'e göre verir. Bir otu kaybeden robot, yolunda ondan sonra gelen otları da bırakır.

| Karar | Seçim | Neden |
|---|---|---|
| Ödül | λ^t, t = otun ilaçlanacağı **mutlak** adım, λ = 0.95 | Planına uyan robotun teklifi değişmez, gereksiz el değiştirme olmaz |
| Azalan marjinal kazanç | Her teklif, paketteki bir öncekini geçemez | CBBA'nın yakınsama koşulu |
| Paketi yenileme | Her adımda baştan kurulur | Otlar bölüm sırasında keşfedilir; yeni bulunan yakın ot hemen değerlendirilir |
| Uzlaşma turu | Adım başına 1 | Nayak et al. (2020) ACBBA için 1 tur seçmiştir; ayrıca mesaj sayısını düşük tutar |
| Eşit teklif | Küçük numaralı robot kazanır | Belirlenimci sonuç |

**Karar tablosunun doğrulanması:** 17 kural bağımsız bir açık kaynak uygulamayla ([zehuilu/CBBA-Python](https://github.com/zehuilu/CBBA-Python)) karşılaştırıldı. Tek fark 12. kuralda: iki taraf farklı üçüncü robotları kazanan biliyorsa ve m'ye ait zaman damgaları **eşitse** o uygulama günceller; biz yalnızca damga kesin olarak yeniyse güncelleriz. Bu durum en az 4 robot gerektirir. Makalenin özgün Tablo I'ine erişilemedi; bildiriden önce onunla da karşılaştırılmalı.

## Parametre seçimi

Nayak et al. gibi ayar kusursuz iletişimde yapıldı; değerlendirmede kullanılmayan tohumlar (100–102) ve 3 tarla kullanıldı.

| Yöntem | Denenen | Seçilen |
|---|---|---|
| Sıralı açık artırma, `max_queue` | 3, 5, 10, 20 → ilaçlanan ot %70,0 / 71,6 / 73,2 / 76,4 | 20 |
| CBBA, `max_bundle` | 3, 5, 10 → %96,3 / 96,4 / 96,8 | 5 (fark küçük, hesap daha hızlı) |
| CBBA, `discount` | 0.90, 0.95, 0.98 → %96,9 / 96,4 / 96,6 | 0.95 (fark küçük) |

Sıralı açık artırmada en iyi değer denenen aralığın ucunda; daha uzun kuyruk biraz daha iyi olabilir.

## Bilinen sınırlar

- CBBA mesajı bütün teklif haritasını taşır. Mesaj **sayısı** ölçülüyor, mesaj **boyutu** ölçülmüyor.
- `independent_nearest` biten hücreleri paylaşmaz. CBBA ile farkı hem görev paylaşımından hem de bu bilgiden gelir.
- Robotlar ot raporlarını birbirine aktarmaz; bir robota ulaşmayan rapor yalnızca drone o bölgeyi yeniden görürse telafi edilir.
- Robot, her drone'dan gelen son raporu doğru kabul eder. Dedektör hatasında birden çok bakışı güven puanıyla birleştirmek denenmedi.
