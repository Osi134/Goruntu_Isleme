import os
import cv2

renkli_yol = "renkli_1000x1000.bmp"
gri_yol = "gri_1000x1000.bmp"

# 1. Renkli BMP görüntüsünü oku (BGR, 3 kanal, 8-bit/kanal)
renkli = cv2.imread(renkli_yol, cv2.IMREAD_COLOR)
if renkli is None:
    raise FileNotFoundError(f"Görüntü dosyası bulunamadı veya okunamadı: {renkli_yol}")

yukseklik, genislik, kanal_renkli = renkli.shape
print(f"Renkli görüntü: {genislik}x{yukseklik}, kanal sayısı: {kanal_renkli}, veri tipi: {renkli.dtype}")

# 2. Renkli görüntüyü ekranda göster
cv2.imshow("Renkli BMP (1000x1000)", renkli)

# 3. Gri tonlu görüntüye dönüştür (BT.601 ağırlıklı) ve BMP olarak kaydet
gri = cv2.cvtColor(renkli, cv2.COLOR_BGR2GRAY)
basarili = cv2.imwrite(gri_yol, gri)
if not basarili:
    raise IOError(f"Gri görüntü kaydedilemedi: {gri_yol}")

kanal_gri = 1 if gri.ndim == 2 else gri.shape[2]
print(f"Gri görüntü:    {gri.shape[1]}x{gri.shape[0]}, kanal sayısı: {kanal_gri}, veri tipi: {gri.dtype}")

# Gri görüntüyü ekranda göster
cv2.imshow("Gri Tonlu BMP (1000x1000)", gri)

# 4. Disk boyutları ve başlık/palet farklarını hesapla
renkli_disk = os.path.getsize(renkli_yol)
gri_disk = os.path.getsize(gri_yol)

print("\n--- Disk Boyutu Karşılaştırması ---")
print(
    f"Renkli BMP | Piksel verisi: {renkli.nbytes:,} bayt | "
    f"Disk: {renkli_disk:,} bayt | Başlık: {renkli_disk - renkli.nbytes} bayt"
)
print(
    f"Gri BMP    | Piksel verisi: {gri.nbytes:,} bayt | "
    f"Disk: {gri_disk:,} bayt | Başlık + Palet: {gri_disk - gri.nbytes} bayt"
)
print(f"Ham piksel oranı (Renkli / Gri): {renkli.nbytes / gri.nbytes:.4f}")
print(f"Disk boyutu oranı (Renkli / Gri): {renkli_disk / gri_disk:.4f}")
print(f"Tasarruf: {renkli_disk - gri_disk:,} bayt (%{(1 - gri_disk / renkli_disk) * 100:.2f})")

# Herhangi bir tuşa basılana kadar pencereleri açık tut
cv2.waitKey(0)
cv2.destroyAllWindows()