import sys
import cv2
import cupy as cp  # CPU tarafındaki NumPy yerine GPU tarafındaki CuPy'ı kullanıyoruz

# Resmi yükle
resim = cv2.imread('dusukkontrast2.jpg', cv2.IMREAD_GRAYSCALE)

if resim is None:
    print("HATA: Resim bulunamadı!")
    sys.exit()

yukseklik, genislik = resim.shape
toplam_piksel = yukseklik * genislik

# -------------------------------------------------------------
# CUDA 1. ADIM: Görüntüyü RAM'den GPU Belleğine (VRAM) kopyala
# -------------------------------------------------------------
d_resim = cp.array(resim)

# -------------------------------------------------------------
# CUDA 2. ADIM: Histogram ve Kümülatif Histogram (CDF) Hesaplama
# GPU paralel frekans sayımı ve birikimli toplam yapar
# -------------------------------------------------------------
histogram = cp.bincount(d_resim.ravel(), minlength=256)
kumulatif_histogram = cp.cumsum(histogram)

# -------------------------------------------------------------
# CUDA 3. ADIM: cdf_min Değerini GPU'da Bul
# Sıfırdan büyük ilk kümülatif değeri seçiyoruz
# -------------------------------------------------------------
pozitif_cdf = kumulatif_histogram[kumulatif_histogram > 0]
cdf_min = pozitif_cdf[0] if len(pozitif_cdf) > 0 else 0

# -------------------------------------------------------------
# CUDA 4. ADIM: Dönüşüm Haritasını (Lookup Table) Oluştur
# Formül: Yeni_Değer = ((Kümülatif_Değer - cdf_min) / (Toplam_Piksel - cdf_min)) * 255
# -------------------------------------------------------------
yeni_degerler = ((kumulatif_histogram - cdf_min) / (toplam_piksel - cdf_min)) * 255
yeni_degerler = cp.round(yeni_degerler).astype(cp.uint8)

# -------------------------------------------------------------
# CUDA 5. ADIM: Yeni Değerleri Tüm Piksellere Aynı Anda Uygula
# CPU'daki 'yeni_resim[y, x] = yeni_degerler[eski_piksel]' döngüsünün GPU karşılığıdır
# -------------------------------------------------------------
d_yeni_resim = yeni_degerler[d_resim]

# -------------------------------------------------------------
# CUDA 6. ADIM: İşlenmiş görüntüyü GPU'dan CPU RAM'ine geri çek
# -------------------------------------------------------------
yeni_resim = cp.asnumpy(d_yeni_resim)

# Gösterim adımları (Aynen korundu)
cv2.namedWindow("Orijinal Resim", cv2.WINDOW_NORMAL)
cv2.namedWindow("Histogram Esitlenmis (CUDA)", cv2.WINDOW_NORMAL)

cv2.resizeWindow("Orijinal Resim", 800, 600)
cv2.resizeWindow("Histogram Esitlenmis (CUDA)", 800, 600)

cv2.imshow("Orijinal Resim", resim)
cv2.imshow("Histogram Esitlenmis (CUDA)", yeni_resim)

cv2.waitKey(0)
cv2.destroyAllWindows()