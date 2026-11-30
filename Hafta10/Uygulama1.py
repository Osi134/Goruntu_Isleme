#bu kodda bm(hazır fonksiyon) kullandık bunun  bide sgbm(hazır fonk) versiyonu var o daha gelişmiş

import cv2
import numpy as np

# 1. StereoBM için görüntüleri mutlaka GRİ TONLAMALI (IMREAD_GRAYSCALE) yükle
img_left = cv2.imread("scene1.row3.col1.ppm", cv2.IMREAD_GRAYSCALE)
img_right = cv2.imread("scene1.row3.col3.ppm", cv2.IMREAD_GRAYSCALE)

if img_left is None or img_right is None:
    raise FileNotFoundError("Dosyalar bulunamadı; klasör yolunu kontrol et.")

# 2. StereoBM nesnesini oluştur
# numDisparities: 16'nın katı (col1-col3 için 32)
# blockSize: Tek sayı olmalı (BM'de küçük değerler çok gürültü üretir, 11-21 arası idealdir)
stereo = cv2.StereoBM_create(numDisparities=32, blockSize=15)


# 3. Disparity haritasını hesapla ve 16.0'a böl
disparity = stereo.compute(img_left, img_right).astype(np.float32) / 16.0
disparity_clean = np.where(disparity < 0, 0, disparity)

# 4. Görselleştirme için 0-255 aralığına ölçekle
disp_8u = cv2.normalize(disparity_clean, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
disp_color = cv2.applyColorMap(disp_8u, cv2.COLORMAP_INFERNO)

cv2.imshow("BM Disparity (Gri)", disp_8u)
cv2.imshow("BM Disparity (Renkli)", disp_color)
cv2.waitKey(0)
cv2.destroyAllWindows()