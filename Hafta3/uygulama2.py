import cv2
import numpy as np

# Resmi oku (Dosya yolunu kendine göre tekrar kontrol et)
resim = cv2.imread('dusukkontrast2.jpg', cv2.IMREAD_GRAYSCALE)

if resim is None:
    print("HATA: Resim bulunamadı!")
    exit()

yukseklik, genislik = resim.shape
toplam_piksel = yukseklik * genislik

# 1. ADIM: HİSTOGRAM ÇIKARTMA
# 0'dan 255'e kadar (256 adet) elemanı 0 olan bir liste oluşturuyoruz
histogram = [0] * 256

# Pikselleri tek tek gezip, pikselin değerine karşılık gelen kutunun sayısını 1 artırıyoruz
for y in range(yukseklik):
    for x in range(genislik):
        piksel_degeri = resim[y, x]
        histogram[piksel_degeri] += 1

# 2. ADIM: KÜMÜLATİF (YIĞILIMLI) HİSTOGRAM HESAPLAMA
kumulatif_histogram = [0] * 256
toplam = 0

for i in range(256):
    toplam += histogram[i]
    kumulatif_histogram[i] = toplam

# Histogram eşitleme formülü için sıfırdan büyük en küçük kümülatif değeri (cdf_min) bulmamız lazım
cdf_min = 0
for deger in kumulatif_histogram:
    if deger > 0:
        cdf_min = deger
        break

# 3. ADIM: YENİ PİKSEL DEĞERLERİNİ HESAPLAMA (Eşitleme Formülü)
# Her bir parlaklık değerinin formülden geçtikten sonra yeni değerinin ne olacağını haritalıyoruz
# Formül: Yeni_Değer = ((Kümülatif_Değer - cdf_min) / (Toplam_Piksel - cdf_min)) * 255
yeni_degerler = [0] * 256

for i in range(256):
    if kumulatif_histogram[i] > 0:
        yeni_piksel = ((kumulatif_histogram[i] - cdf_min) / (toplam_piksel - cdf_min)) * 255
        # Çıkan ondalıklı sayıyı tam sayıya çeviriyoruz (Örn: 145.7 -> 146)
        yeni_degerler[i] = int(round(yeni_piksel))

# 4. ADIM: YENİ RESMİ OLUŞTURMA
yeni_resim = np.zeros((yukseklik, genislik), dtype=np.uint8)

# Resmin piksellerini tekrar gezip, eski parlaklık değerine karşılık gelen "yeni değeri" atıyoruz
for y in range(yukseklik):
    for x in range(genislik):
        eski_piksel = resim[y, x]
        yeni_resim[y, x] = yeni_degerler[eski_piksel]

# 5. ADIM: EKRANDA GÖSTERME (Büyük resimler için yeniden boyutlandırılabilir pencere)
cv2.namedWindow("Orijinal Resim", cv2.WINDOW_NORMAL)
cv2.namedWindow("Histogram Esitlenmis", cv2.WINDOW_NORMAL)

cv2.resizeWindow("Orijinal Resim", 800, 600)
cv2.resizeWindow("Histogram Esitlenmis", 800, 600)

cv2.imshow("Orijinal Resim", resim)
cv2.imshow("Histogram Esitlenmis", yeni_resim)

cv2.waitKey(0)
cv2.destroyAllWindows()