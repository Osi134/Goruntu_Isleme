import sys
import cv2
import cupy as cp


def ozel_median_filtre_cuda(goruntu_gpu, kernel_boyutu=5):
    """5x5 Medyan filtresini GPU üzerinde döngüsüz / paralel olarak uygular."""
    yukseklik, genislik = goruntu_gpu.shape
    pad = kernel_boyutu // 2  # 5x5 için pad = 2

    # 1. Padding (GPU Üzerinde)
    padded = cp.pad(goruntu_gpu, pad, mode="edge")

    # 2. 5x5=25 Pencere Elemanını Matris Kaydırma Yöntemiyle Topla
    # GPU çekirdeklerinin her bir piksel için 25 komşuyu aynı anda görmesini sağlar
    pencereler = []
    for ki in range(kernel_boyutu):
        for kj in range(kernel_boyutu):
            pencereler.append(padded[ki : ki + yukseklik, kj : kj + genislik])

    # 25 adet matrisi tek bir 3D matriste birleştir: Dizi Şekli -> (25, yukseklik, genislik)
    pencereler_3d = cp.stack(pencereler, axis=0)

    # 3. 25 Elemanın Medyanını (Ortancasını) GPU Üzerinde Paralel Hesapla
    cikis_gpu = cp.median(pencereler_3d, axis=0)

    return cikis_gpu.astype(cp.uint8)


# --- ANA AKIŞ ---
resim = cv2.imread("tuzbiber.png", cv2.IMREAD_GRAYSCALE)

if resim is None:
    print("HATA: Resim bulunamadı!")
    sys.exit()

# -------------------------------------------------------------
# 1. ŞART: OpenCV Hazır Medyan Filtresi (CPU)
# -------------------------------------------------------------
opencv_temiz_resim = cv2.medianBlur(resim, 5)

# -------------------------------------------------------------
# 2. ŞART: Manuel CUDA / GPU Medyan Filtresi
# -------------------------------------------------------------
# Veriyi GPU VRAM'ine Aktar
d_resim = cp.array(resim, dtype=cp.float32)

# Manuel GPU Filtresini Çağır
d_manuel_temiz = ozel_median_filtre_cuda(d_resim, kernel_boyutu=5)

# GPU VRAM -> CPU RAM
manuel_temiz_resim = cp.asnumpy(d_manuel_temiz)

# -------------------------------------------------------------
# Gösterim Adımları
# -------------------------------------------------------------
cv2.namedWindow("1 - Orijinal Gurultulu", cv2.WINDOW_NORMAL)
cv2.namedWindow("2 - OpenCV cv2.medianBlur (5x5)", cv2.WINDOW_NORMAL)
cv2.namedWindow("3 - Manuel CUDA Medyan Filtre (5x5)", cv2.WINDOW_NORMAL)

cv2.resizeWindow("1 - Orijinal Gurultulu", 500, 350)
cv2.resizeWindow("2 - OpenCV cv2.medianBlur (5x5)", 500, 350)
cv2.resizeWindow("3 - Manuel CUDA Medyan Filtre (5x5)", 500, 350)

cv2.imshow("1 - Orijinal Gurultulu", resim)
cv2.imshow("2 - OpenCV cv2.medianBlur (5x5)", opencv_temiz_resim)
cv2.imshow("3 - Manuel CUDA Medyan Filtre (5x5)", manuel_temiz_resim)

cv2.waitKey(0)
cv2.destroyAllWindows()