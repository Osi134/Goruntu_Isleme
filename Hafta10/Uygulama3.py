import time
import cv2
import numpy as np


def block_matching_compare(
    left_img: np.ndarray,
    right_img: np.ndarray,
    method: str = "SAD",
    num_disparities: int = 32,
    block_size: int = 3,
) -> np.ndarray:
  """
    Verilen benzerlik metriğine ('SAD', 'SSD' veya 'ZNCC') göre
    blok eşleştirme yaparak disparity haritası üretir.
    """
  method = method.upper()
  if method not in ("SAD", "SSD", "ZNCC"):
    raise ValueError("Yöntem 'SAD', 'SSD' veya 'ZNCC' olmalıdır.")
  if block_size % 2 == 0:
    raise ValueError("block_size tek sayı olmalıdır.")

  # Taşma (overflow/underflow) olmaması için float32 kullan
  left = left_img.astype(np.float32)
  right = right_img.astype(np.float32)

  height, width = left.shape
  half_block = block_size // 2
  disparity_map = np.zeros((height, width), dtype=np.float32)

  for y in range(half_block, height - half_block):
    for x in range(half_block, width - half_block):
      left_block = left[
          y - half_block : y + half_block + 1,
          x - half_block : x + half_block + 1,
      ]

      # ZNCC için sol bloğun sıfır ortalamalı halini ve normunu önceden hesapla
      if method == "ZNCC":
        l_zero = left_block - np.mean(left_block)
        l_norm = np.sqrt(np.sum(l_zero**2))
        # Tamamen düz (varyansı 0) bloklarda sıfıra bölmeyi önle
        if l_norm < 1e-6:
          disparity_map[y, x] = 0
          continue

      # SAD ve SSD maliyeti minimize eder; ZNCC benzerliği maksimize eder
      best_score = -float("inf") if method == "ZNCC" else float("inf")
      best_disparity = 0

      for d in range(num_disparities):
        if x - d - half_block < 0:
          break

        right_block = right[
            y - half_block : y + half_block + 1,
            x - d - half_block : x - d + half_block + 1,
        ]

        if method == "SAD":
          score = np.sum(np.abs(left_block - right_block))
          if score < best_score:
            best_score = score
            best_disparity = d

        elif method == "SSD":
          diff = left_block - right_block
          score = np.sum(diff * diff)
          if score < best_score:
            best_score = score
            best_disparity = d

        elif method == "ZNCC":
          r_zero = right_block - np.mean(right_block)
          r_norm = np.sqrt(np.sum(r_zero**2))
          if r_norm < 1e-6:
            continue
          score = np.sum(l_zero * r_zero) / (l_norm * r_norm)
          if score > best_score:
            best_score = score
            best_disparity = d

      disparity_map[y, x] = best_disparity

  return disparity_map


# 1. Görüntüleri gri tonlamalı yükle
img_left = cv2.imread("scene1.row3.col1.ppm", cv2.IMREAD_GRAYSCALE)
img_right = cv2.imread("scene1.row3.col3.ppm", cv2.IMREAD_GRAYSCALE)

if img_left is None or img_right is None:
  raise FileNotFoundError("PPM dosyaları bulunamadı; dosya yolunu kontrol et.")

# 2. Üç yöntemi sırayla çalıştır ve sürelerini ölç
sonuclar_gri = []
sonuclar_renkli = []

for yontem in ["SAD", "SSD", "ZNCC"]:
  t0 = time.time()
  disp = block_matching_compare(
      img_left, img_right, method=yontem, num_disparities=32, block_size=5
  )
  sure = time.time() - t0
  print(f"{yontem:4s} tamamlandı -> Süre: {sure:.2f} sn")

  disp_8u = cv2.normalize(disp, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
  disp_color = cv2.applyColorMap(disp_8u, cv2.COLORMAP_INFERNO)

  # Görsel üzerine yöntem adını yaz
  cv2.putText(
      disp_8u, yontem, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2
  )
  cv2.putText(
      disp_color,
      yontem,
      (10, 25),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.8,
      (255, 255, 255),
      2,
  )

  sonuclar_gri.append(disp_8u)
  sonuclar_renkli.append(disp_color)

# 3. Üç sonucu yan yana birleştirip göster ve kaydet
karsilastirma_gri = np.hstack(sonuclar_gri)
karsilastirma_renkli = np.hstack(sonuclar_renkli)

cv2.imwrite("karsilastirma_gri.png", karsilastirma_gri)
cv2.imwrite("karsilastirma_renkli.png", karsilastirma_renkli)

cv2.imshow("SAD vs SSD vs ZNCC (Gri)", karsilastirma_gri)
cv2.imshow("SAD vs SSD vs ZNCC (Renkli)", karsilastirma_renkli)
cv2.waitKey(0)
cv2.destroyAllWindows()