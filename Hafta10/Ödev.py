import time
import cv2
import numpy as np


def sparse_edge_stereo(
    left_img: np.ndarray,
    right_img: np.ndarray,
    num_disparities: int = 32,
    block_size: int = 5,
    canny_low: int = 80,
    canny_high: int = 160,
) -> tuple[np.ndarray, np.ndarray]:
  """
    Rektifiye edilmiş stereo çiftinde Canny ile kenarları bulur ve
    yalnızca kenar pikselleri için SAD blok eşleştirme yaparak
    seyrek (sparse) disparity haritası üretir.
    """
  # 1. Kenar Tespiti (Gürültüyü bastırmak için önce hafif Gaussian filtre)
  left_blur = cv2.GaussianBlur(left_img, (3, 3), 0)
  edges_left = cv2.Canny(left_blur, canny_low, canny_high)

  left_f = left_img.astype(np.float32)
  right_f = right_img.astype(np.float32)

  h, w = left_img.shape
  r = block_size // 2

  # Seyrek disparity matrisi (kenar olmayan yerler 0 kalır)
  sparse_disparity = np.zeros((h, w), dtype=np.float32)

  # Sadece kenar piksellerinin koordinatlarını al
  edge_ys, edge_xs = np.where(edges_left > 0)

  # 2. Yalnızca Kenar Bölgelerinde Epipolar Çizgi Boyunca Eşleştirme
  for y, x in zip(edge_ys, edge_xs):
    if y < r or y >= h - r or x < r or x >= w - r:
      continue

    left_block = left_f[y - r : y + r + 1, x - r : x + r + 1]

    min_sad = float("inf")
    best_d = 0

    # Rektifiye görüntü olduğu için aynı y satırında sola doğru (x - d) ara
    for d in range(num_disparities):
      if x - d - r < 0:
        break

      right_block = right_f[y - r : y + r + 1, x - d - r : x - d + r + 1]
      sad = np.sum(np.abs(left_block - right_block))

      if sad < min_sad:
        min_sad = sad
        best_d = d

    sparse_disparity[y, x] = best_d

  return edges_left, sparse_disparity


# 1. Rektifiye edilmiş stereo görüntü çiftini gri tonlamalı yükle
img_left = cv2.imread("scene1.row3.col1.ppm", cv2.IMREAD_GRAYSCALE)
img_right = cv2.imread("scene1.row3.col3.ppm", cv2.IMREAD_GRAYSCALE)

if img_left is None or img_right is None:
  raise FileNotFoundError("Görüntü dosyaları bulunamadı; dosya yolunu kontrol et.")

# 2. Seyrek stereo eşleştirmeyi çalıştır
t0 = time.time()
edges, sparse_disp = sparse_edge_stereo(
    img_left,
    img_right,
    num_disparities=32,
    block_size=5,
    canny_low=80,
    canny_high=160,
)
sure = time.time() - t0

toplam_piksel = img_left.shape[0] * img_left.shape[1]
kenar_piksel = np.count_nonzero(edges)
print(f"İşlenen kenar piksel oranı: %{(kenar_piksel / toplam_piksel) * 100:.1f}")
print(f"Seyrek stereo hesaplama süresi: {sure:.3f} saniye")

# 3. Görselleştirme
disp_8u = cv2.normalize(sparse_disp, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
disp_color = cv2.applyColorMap(disp_8u, cv2.COLORMAP_INFERNO)

# Kenar olmayan arka plan piksellerini saf siyah yap ki sadece kenar derinlikleri görünsün
disp_color[edges == 0] = (0, 0, 0)

cv2.imshow("1. Sol Goruntu", img_left)
cv2.imshow("2. Canny Kenar Haritasi", edges)
cv2.imshow("3. Seyrek Disparity Haritasi (Gri)", disp_8u)
cv2.imshow("4. Seyrek Disparity Haritasi (Renkli)", disp_color)

cv2.imwrite("seyrek_kenarlar.png", edges)
cv2.imwrite("seyrek_disparity_renkli.png", disp_color)

cv2.waitKey(0)
cv2.destroyAllWindows()