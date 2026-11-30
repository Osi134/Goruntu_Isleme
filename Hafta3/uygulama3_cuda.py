
import sys
import cv2
import cupy as cp

# -------------------------------------------------------------
# 1. GÖRÜNTÜYÜ YÜKLE
# -------------------------------------------------------------

resim = cv2.imread("dusukkontrast2.jpg", cv2.IMREAD_GRAYSCALE)

if resim is None:
    print("HATA: Resim bulunamadı!")
    sys.exit()

resim = cv2.resize(resim, (800, 600))

yukseklik, genislik = resim.shape

# -------------------------------------------------------------
# 2. IZGARA AYARLARI
# -------------------------------------------------------------

grid_y, grid_x = 8, 8

kutu_h = yukseklik // grid_y
kutu_w = genislik // grid_x

kirpma_siniri = max(
    1,
    int((kutu_h * kutu_w / 256) * 3)
)

# -------------------------------------------------------------
# 3. CUDA GPU KONTROLÜ
# -------------------------------------------------------------

if cp.cuda.runtime.getDeviceCount() == 0:
    print("HATA: CUDA destekli GPU bulunamadı!")
    sys.exit()

print("Kullanılan GPU:",
      cp.cuda.runtime.getDeviceProperties(0)["name"])

# -------------------------------------------------------------
# 4. GÖRÜNTÜYÜ GPU VRAM'E AKTAR
# -------------------------------------------------------------

d_resim = cp.asarray(resim, dtype=cp.uint8)

haritalar = cp.zeros(
    (grid_y, grid_x, 256),
    dtype=cp.float32
)

# -------------------------------------------------------------
# 5. CLAHE HISTOGRAM VE DÖNÜŞÜM HARİTALARI
# -------------------------------------------------------------

for i in range(grid_y):

    for j in range(grid_x):

        # Görüntü kutusunu al
        kutu = d_resim[
            i * kutu_h:(i + 1) * kutu_h,
            j * kutu_w:(j + 1) * kutu_w
        ]

        # GPU üzerinde histogram
        hist = cp.bincount(
            kutu.ravel().astype(cp.int32),
            minlength=256
        ).astype(cp.int32)

        # Histogram kırpma
        tasan = cp.maximum(hist - kirpma_siniri, 0)

        tasan_pikseller = cp.sum(tasan)

        hist = cp.minimum(hist, kirpma_siniri)

        # Taşan pikselleri eşit dağıt
        dagitilacak = int(tasan_pikseller) // 256

        kalan = int(tasan_pikseller) % 256

        hist += dagitilacak

        # Kalan pikselleri histogram kutularına dağıt
        if kalan > 0:

            hist[:kalan] += 1

        # Kümülatif histogram
        toplam = cp.cumsum(hist)

        # Dönüşüm haritası
        haritalar[i, j] = (
            toplam.astype(cp.float32) /
            (kutu_h * kutu_w)
        ) * 255.0

# -------------------------------------------------------------
# 6. BILINEAR INTERPOLASYON
# -------------------------------------------------------------

y_coords, x_coords = cp.meshgrid(
    cp.arange(yukseklik),
    cp.arange(genislik),
    indexing="ij"
)

piksel = d_resim.astype(cp.int32)

# Kutu merkezlerine göre koordinatlar
fy = (y_coords - kutu_h / 2.0) / kutu_h
fx = (x_coords - kutu_w / 2.0) / kutu_w

# Alt ve üst kutu indeksleri
y0 = cp.floor(fy).astype(cp.int32)
x0 = cp.floor(fx).astype(cp.int32)

y1 = y0 + 1
x1 = x0 + 1

# İnterpolasyon ağırlıkları
ry = fy - y0
rx = fx - x0

# Sınır kontrolü
y0 = cp.clip(y0, 0, grid_y - 1)
y1 = cp.clip(y1, 0, grid_y - 1)

x0 = cp.clip(x0, 0, grid_x - 1)
x1 = cp.clip(x1, 0, grid_x - 1)

# İlgili dönüşüm haritalarından değerleri al
sol_ust = haritalar[y0, x0, piksel]
sag_ust = haritalar[y0, x1, piksel]

sol_alt = haritalar[y1, x0, piksel]
sag_alt = haritalar[y1, x1, piksel]

# Yatay interpolasyon
ust_gecis = (
    sol_ust * (1.0 - rx) +
    sag_ust * rx
)

alt_gecis = (
    sol_alt * (1.0 - rx) +
    sag_alt * rx
)

# Dikey interpolasyon
son_deger = (
    ust_gecis * (1.0 - ry) +
    alt_gecis * ry
)

# Son görüntü
d_yeni_resim = cp.clip(
    son_deger, 0, 255
).astype(cp.uint8)

# -------------------------------------------------------------
# 7. GPU VRAM -> CPU RAM
# -------------------------------------------------------------

yeni_resim = cp.asnumpy(d_yeni_resim)

# -------------------------------------------------------------
# 8. GÖRÜNTÜLERİ GÖSTER
# -------------------------------------------------------------

cv2.namedWindow("Orijinal", cv2.WINDOW_NORMAL)

cv2.namedWindow(
    "CLAHE (CUDA - CuPy)",
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow("Orijinal", 800, 600)

cv2.resizeWindow(
    "CLAHE (CUDA - CuPy)",
    800, 600
)

cv2.imshow("Orijinal", resim)

cv2.imshow(
    "CLAHE (CUDA - CuPy)",
    yeni_resim
)

cv2.waitKey(0)
cv2.destroyAllWindows()
