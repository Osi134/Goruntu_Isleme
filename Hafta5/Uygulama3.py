import cv2
import numpy as np

# 1. Renkli resmi oku
resim = cv2.imread("renklimanzara.png")

if resim is None:
    print("HATA: Resim bulunamadı!")
    exit()

# 2. Hazır fonksiyon ile griye dönüştürme (OpenCV)
gri_hazir = cv2.cvtColor(resim, cv2.COLOR_BGR2GRAY)

# 3. Manuel olarak griye dönüştürme
mavi = resim[:, :, 0]
yesil = resim[:, :, 1]
kirmizi = resim[:, :, 2]

gri_manuel = np.round(0.114 * mavi + 0.587 * yesil + 0.299 * kirmizi).astype("uint8")

# 4. HATA RAPORU HESAPLAMA
# İki görüntü arasındaki piksel piksel mutlak farkı alıyoruz
fark_resmi = cv2.absdiff(gri_hazir, gri_manuel)

# İstatistiksel hata değerleri
toplam_hata = np.sum(fark_resmi)
ortalama_hata = np.mean(fark_resmi)
max_hata = np.max(fark_resmi)

print("=" * 35)
print("         HATA RAPORU         ")
print("=" * 35)
print(f"Toplam Mutlak Hata          : {toplam_hata}")
print(f"Piksel Başına Ortalama Hata : {ortalama_hata:.4f}")
print(f"En Büyük Tekil Piksel Farkı  : {max_hata}")
print("=" * 35)

# 5. Görüntüleri ve Fark Resmi'ni Ekrana Bas
cv2.namedWindow("1 - Orijinal Renkli", cv2.WINDOW_NORMAL)
cv2.namedWindow("2 - Hazir Fonksiyon", cv2.WINDOW_NORMAL)
cv2.namedWindow("3 - Manuel Hesaplama", cv2.WINDOW_NORMAL)
cv2.namedWindow("4 - Mutlak Fark Resmi", cv2.WINDOW_NORMAL)

cv2.imshow("1 - Orijinal Renkli", resim)
cv2.imshow("2 - Hazir Fonksiyon", gri_hazir)
cv2.imshow("3 - Manuel Hesaplama", gri_manuel)
cv2.imshow("4 - Mutlak Fark Resmi", fark_resmi)

cv2.waitKey(0)
cv2.destroyAllWindows()