import sys
import cv2
import cupy as cp  # NumPy yerine CUDA destekli CuPy kullanıyoruz

# Resmi yükle
resim = cv2.imread("dusukkontrast2.jpg", cv2.IMREAD_GRAYSCALE)

if resim is None:
    print("Hata: Resim bulunamadı.")
    sys.exit()

# -------------------------------------------------------------
# CUDA 1. ADIM: Veriyi CPU (RAM)'dan GPU VRAM'ine aktar
# -------------------------------------------------------------
d_resim = cp.array(resim, dtype=cp.float32)

# -------------------------------------------------------------
# CUDA 2. ADIM: Min ve Max parlaklık değerlerini GPU'da bul
# GPU üzerindeki binlerce çekirdek paralelleştirme yaparak aynı anda bulur
# -------------------------------------------------------------
min_parlaklik = cp.min(d_resim)
max_parlaklik = cp.max(d_resim)

# -------------------------------------------------------------
# CUDA 3. ADIM: Doğrusal germe formülünü GPU çekirdeklerinde uygula
# Tüm pikseller için matris işlemi GPU üzerinde paralel olarak yürütülür
# Formül: Yeni = ((Eski - Min) / (Max - Min)) * 255
# -------------------------------------------------------------
if max_parlaklik > min_parlaklik:
    d_yeni_resim = ((d_resim - min_parlaklik) / (max_parlaklik - min_parlaklik)) * 255
else:
    d_yeni_resim = d_resim

# Değerleri 0-255 aralığına tam sayı (uint8) olarak yuvarla/dönüştür
d_yeni_resim = cp.clip(d_yeni_resim, 0, 255).astype(cp.uint8)

# -------------------------------------------------------------
# CUDA 4. ADIM: İşlenmiş görüntüyü VRAM'den CPU RAM'ine geri çek
# -------------------------------------------------------------
yeni_resim = cp.asnumpy(d_yeni_resim)

# -------------------------------------------------------------
# Gösterim adımları (Aynen korundu)
# -------------------------------------------------------------
cv2.namedWindow("Orijinal Resim", cv2.WINDOW_NORMAL)
cv2.namedWindow("Kontrasti Artirilmis Resim (CUDA)", cv2.WINDOW_NORMAL)

cv2.resizeWindow("Orijinal Resim", 800, 600)
cv2.resizeWindow("Kontrasti Artirilmis Resim (CUDA)", 800, 600)

cv2.imshow("Orijinal Resim", resim)
cv2.imshow("Kontrasti Artirilmis Resim (CUDA)", yeni_resim)

cv2.waitKey(0)
cv2.destroyAllWindows()