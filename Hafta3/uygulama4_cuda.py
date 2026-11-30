import sys
import cv2
import cupy as cp

# 1. GÖRÜNTÜYÜ YÜKLE
resim = cv2.imread('tuzbiber.png', cv2.IMREAD_GRAYSCALE)

if resim is None:
    print("HATA: Resim bulunamadı!")
    sys.exit()

yukseklik, genislik = resim.shape

# -------------------------------------------------------------
# 1. ADIM: Verileri GPU Belleğine (VRAM) Aktar
# -------------------------------------------------------------
d_resim = cp.array(resim, dtype=cp.float32)

# 3x3 Ortalama Filtresi katsayısı (1/9)
k = 1.0 / 9.0

# -------------------------------------------------------------
# 2. ADIM: Padding (Sınır Pikselleri Koruma)
# -------------------------------------------------------------
cerceveli = cp.pad(d_resim, pad_width=1, mode='constant', constant_values=0)

# -------------------------------------------------------------
# 3. ADIM: CUDA Paralel Konvolüsyon (3x3 Pencere Toplamı)
# 3x3 matrisin 9 komşu piksel alanı GPU üzerinde eşzamanlı çarpılıp toplanır.
# -------------------------------------------------------------
d_yeni_resim = (
    cerceveli[0:yukseklik,   0:genislik]   * k +  # Sol Üst
    cerceveli[0:yukseklik,   1:genislik+1] * k +  # Üst
    cerceveli[0:yukseklik,   2:genislik+2] * k +  # Sağ Üst
    cerceveli[1:yukseklik+1, 0:genislik]   * k +  # Sol
    cerceveli[1:yukseklik+1, 1:genislik+1] * k +  # MERKEZ
    cerceveli[1:yukseklik+1, 2:genislik+2] * k +  # Sağ
    cerceveli[2:yukseklik+2, 0:genislik]   * k +  # Sol Alt
    cerceveli[2:yukseklik+2, 1:genislik+1] * k +  # Alt
    cerceveli[2:yukseklik+2, 2:genislik+2] * k    # Sağ Alt
)

# Değerleri 0-255 aralığında sınırla ve uint8 formatına dönüştür
d_yeni_resim = cp.clip(d_yeni_resim, 0, 255).astype(cp.uint8)

# -------------------------------------------------------------
# 4. ADIM: İşlenmiş Görüntüyü GPU'dan CPU'ya Al
# -------------------------------------------------------------
yeni_resim = cp.asnumpy(d_yeni_resim)

# -------------------------------------------------------------
# SONUÇLARI GÖSTER
# -------------------------------------------------------------
cv2.namedWindow("Gürültülü Orijinal Resim", cv2.WINDOW_NORMAL)
cv2.namedWindow("3x3 Ortalama Filtre (CUDA)", cv2.WINDOW_NORMAL)

cv2.resizeWindow("Gürültülü Orijinal Resim", 600, 400)
cv2.resizeWindow("3x3 Ortalama Filtre (CUDA)", 600, 400)

cv2.imshow("Gürültülü Orijinal Resim", resim)
cv2.imshow("3x3 Ortalama Filtre (CUDA)", yeni_resim)

cv2.waitKey(0)
cv2.destroyAllWindows()