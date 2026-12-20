import os
import time
import statistics
import cv2
import numpy as np

# 8K UHD çözünürlük (Genişlik x Yükseklik = 7680 x 4320)
genislik, yukseklik = 7680, 4320
giris_yolu = "8k_orijinal.bmp"
cikis_yolu = "8k_yari_parlaklik.bmp"
TEKRAR_SAYISI = 10

# 1. 8K çözünürlükte 3-kanallı (BGR) sentetik BMP resim oluştur ve kaydet
olusturulan = np.empty((yukseklik, genislik, 3), dtype=np.uint8)
olusturulan[:, :, 0] = np.linspace(0, 255, genislik, dtype=np.uint8)            # B
olusturulan[:, :, 1] = np.linspace(0, 255, yukseklik, dtype=np.uint8)[:, None]  # G
olusturulan[:, :, 2] = 200                                                      # R

if not cv2.imwrite(giris_yolu, olusturulan):
    raise IOError(f"Görüntü kaydedilemedi: {giris_yolu}")
del olusturulan  # Gereksiz bellek kullanımını bırak

# 2. Resmi OpenCV ile aç (süre ölçümüne dahil değil)
goruntu = cv2.imread(giris_yolu, cv2.IMREAD_COLOR)
if goruntu is None:
    raise FileNotFoundError(f"Görüntü okunamadı: {giris_yolu}")

h, w, c = goruntu.shape
print(f"Açılan görüntü: {w}x{h}, kanal: {c}, veri tipi: {goruntu.dtype}")
print(f"Toplam piksel: {w * h:,} | Toplam veri (bayt): {goruntu.nbytes:,}")

# 3. YALNIZCA resim düzenleme kısmını hassas şekilde ölç (tekrarlı ölçüm)
sureler_ns = []
for _ in range(TEKRAR_SAYISI):
    baslangic_ns = time.perf_counter_ns()
    duzenlenmis = goruntu // 2
    bitis_ns = time.perf_counter_ns()
    sureler_ns.append(bitis_ns - baslangic_ns)

ilk_ns = sureler_ns[0]
en_iyi_ns = min(sureler_ns)
en_kotu_ns = max(sureler_ns)
medyan_ns = statistics.median(sureler_ns)
ortalama_ns = statistics.mean(sureler_ns)


def goster(etiket, ns):
    print(f"{etiket:<10}: {ns:>14,.0f} ns | {ns / 1e6:>10.4f} ms | {ns / 1e9:.6f} s")


print(f"\n--- Düzenleme Süresi (açma ve kaydetme hariç, {TEKRAR_SAYISI} tekrar) ---")
print("Yöntem    : NumPy tam sayı bölme (goruntu // 2)")
goster("İlk ölçüm", ilk_ns)
goster("En iyi", en_iyi_ns)
goster("Medyan", medyan_ns)
goster("Ortalama", ortalama_ns)
goster("En kötü", en_kotu_ns)

# 4. Düzenlenen resmi BMP olarak kaydet (süre ölçümüne dahil değil)
if not cv2.imwrite(cikis_yolu, duzenlenmis):
    raise IOError(f"Düzenlenen görüntü kaydedilemedi: {cikis_yolu}")

# 5. Doğrulama: işlem doğruluğu, örnek piksel ve disk boyutları
assert np.array_equal(duzenlenmis, goruntu // 2), "Düzenleme sonucu hatalı!"
assert duzenlenmis.max() <= 127, "Piksel değerleri 127'yi aşmamalı!"

print("\n--- Doğrulama ---")
print("Doğruluk testi: BAŞARILI (her piksel 2'ye bölündü)")
print(f"Örnek piksel [1000, 2000] Önce : {goruntu[1000, 2000]}")
print(f"Örnek piksel [1000, 2000] Sonra: {duzenlenmis[1000, 2000]}")
print(f"Orijinal disk boyutu   : {os.path.getsize(giris_yolu):,} bayt")
print(f"Düzenlenen disk boyutu : {os.path.getsize(cikis_yolu):,} bayt")