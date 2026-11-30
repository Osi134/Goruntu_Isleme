#Şimdi stereoBM i kendimiz yazıyoruz

import time
import cv2
import numpy as np


def custom_block_matching(
    left_img: np.ndarray,
    right_img: np.ndarray,
    num_disparities: int = 32,
    block_size: int = 5,
) -> np.ndarray:
  """
    5x5 pencere ve SAD (Mutlak Farklar Toplamı) metriği ile
    disparity (piksel kayması) haritası üretir.
    """
  if block_size % 2 == 0:
    raise ValueError("block_size tek sayı olmalıdır.")

  left = left_img.astype(np.int32)
  right = right_img.astype(np.int32)

  height, width = left.shape
  half_block = block_size // 2

  disparity_map = np.zeros((height, width), dtype=np.float32)

  for y in range(half_block, height - half_block):
    for x in range(half_block, width - half_block):
      left_block = left[
          y - half_block : y + half_block + 1,
          x - half_block : x + half_block + 1,
      ]

      min_sad = float("inf")
      best_disparity = 0

      for d in range(num_disparities):
        if x - d - half_block < 0:
          break

        right_block = right[
            y - half_block : y + half_block + 1,
            x - d - half_block : x - d + half_block + 1,
        ]

        sad = np.sum(np.abs(left_block - right_block))

        if sad < min_sad:
          min_sad = sad
          best_disparity = d

      disparity_map[y, x] = best_disparity

  return disparity_map


# 1. Tsukuba col1 (sol) ve col3 (sağ) görüntülerini gri tonlamalı yükle
img_left = cv2.imread("scene1.row3.col1.ppm", cv2.IMREAD_GRAYSCALE)
img_right = cv2.imread("scene1.row3.col3.ppm", cv2.IMREAD_GRAYSCALE)

if img_left is None or img_right is None:
  raise FileNotFoundError("Görüntü dosyaları bulunamadı; dosya yolunu kontrol et.")

# 2. 5x5 pencere ile blok eşleştirmeyi çalıştır
baslangic = time.time()
disparity = custom_block_matching(
    img_left, img_right, num_disparities=32, block_size=5
)
sure = time.time() - baslangic
print(f"5x5 Hesaplama süresi: {sure:.2f} saniye")

# 3. Görselleştirme için 0-255 aralığına ölçekle
disp_8u = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
disp_color = cv2.applyColorMap(disp_8u, cv2.COLORMAP_INFERNO)

cv2.imshow("5x5 Kendi BM - Gri Disparity", disp_8u)
cv2.imshow("5x5 Kendi BM - Renkli Disparity", disp_color)
cv2.waitKey(0)
cv2.destroyAllWindows()