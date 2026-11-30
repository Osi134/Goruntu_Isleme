import time
import cv2
import numpy as np

# Manuel kodla birebir aynı gri tonlamalı görüntüleri yükle
img_left = cv2.imread("scene1.row3.col1.ppm", cv2.IMREAD_GRAYSCALE)
img_right = cv2.imread("scene1.row3.col3.ppm", cv2.IMREAD_GRAYSCALE)

if img_left is None or img_right is None:
  raise FileNotFoundError("PPM dosyaları bulunamadı; dosya yolunu kontrol et.")

window_size = 5
min_disp = 0
num_disp = 32

# Manuel SGBC ile aynı P1, P2 ve pencere boyutuna sahip hazır StereoSGBM
stereo = cv2.StereoSGBM_create(
    minDisparity=min_disp,
    numDisparities=num_disp,
    blockSize=window_size,
    P1=8 * 1 * window_size**2,  # 200 (Manuel kodla aynı)
    P2=32 * 1 * window_size**2,  # 800 (Manuel kodla aynı)
    disp12MaxDiff=1,  # Sağ-sol tutarlılık kontrolü
    preFilterCap=63,
    uniquenessRatio=10,  # Belirsiz eşleşmeleri eleme
    speckleWindowSize=100,  # İzole gürültü adacıklarını temizleme
    speckleRange=32,
    mode=cv2.STEREO_SGBM_MODE_HH,  # 8 yönlü tam Hirschmüller modu
)

t0 = time.time()
# OpenCV çıktıyı 16 ile çarpılmış (alt-piksel hassasiyetli) döndürür
disp_raw = stereo.compute(img_left, img_right).astype(np.float32) / 16.0
print(f"Hazır OpenCV StereoSGBM süresi: {(time.time() - t0) * 1000:.2f} ms")

# Geçersiz (-1) pikselleri 0'a çek ve 0-255 aralığına ölçekle
disp_clean = np.where(disp_raw < min_disp, min_disp, disp_raw)
disp_8u = cv2.normalize(disp_clean, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
disp_color = cv2.applyColorMap(disp_8u, cv2.COLORMAP_INFERNO)

cv2.imshow("Hazir OpenCV SGBM (Gri)", disp_8u)
cv2.imshow("Hazir OpenCV SGBM (Renkli)", disp_color)
cv2.waitKey(0)
cv2.destroyAllWindows()