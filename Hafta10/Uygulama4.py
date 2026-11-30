import time
import cv2
import numpy as np


def compute_cost_volume(
    left_img: np.ndarray,
    right_img: np.ndarray,
    num_disparities: int = 32,
    block_size: int = 5,
) -> np.ndarray:
  """
    1. Aşama: Hazır filtre kullanmadan her (y, x, d) için SAD maliyet hacmini oluşturur.
    Çıktı boyutu: (H, W, num_disparities)
    """
  left = left_img.astype(np.float32)
  right = right_img.astype(np.float32)
  h, w = left.shape
  r = block_size // 2

  cost_volume = np.zeros((h, w, num_disparities), dtype=np.float32)

  for d in range(num_disparities):
    # Sağ görüntüyü d piksel kaydırarak mutlak piksel farkını al
    pixel_diff = np.full((h, w), 255.0, dtype=np.float32)
    if d == 0:
      pixel_diff = np.abs(left - right)
    else:
      pixel_diff[:, d:] = np.abs(left[:, d:] - right[:, :-d])

    # WxW komşuluk penceresi içindeki farkları manuel kaydırma ile topla (SAD)
    padded = np.pad(pixel_diff, r, mode="edge")
    sad = np.zeros((h, w), dtype=np.float32)
    for dy in range(block_size):
      for dx in range(block_size):
        sad += padded[dy : dy + h, dx : dx + w]

    cost_volume[:, :, d] = sad

  return cost_volume


def aggregate_1d_path(
    cost_slice: np.ndarray, P1: float, P2: float
) -> np.ndarray:
  """
    2. Aşama: Tek bir yön boyunca dinamik programlama ile smoothness (P1, P2) cezalarını uygular.
    Formül: L_r(p, d) = C(p, d) + min(L(p-r, d), L(p-r, d-1)+P1, L(p-r, d+1)+P1, min_k L(p-r, k)+P2) - min_k L(p-r, k)
    """
  steps, batch, num_disp = cost_slice.shape
  L = np.zeros_like(cost_slice)
  L[0] = cost_slice[0]

  for i in range(1, steps):
    prev = L[i - 1]  # Önceki adımın maliyetleri: (batch, D)
    min_prev = np.min(prev, axis=1, keepdims=True)  # min_k L(p-r, k)

    # Durum 1: Komşuyla aynı disparity (Ceza = 0)
    cost_same = prev

    # Durum 2: Disparity 1 azalmış (d - 1) -> Ceza = P1
    cost_minus = np.full_like(prev, 1e9)
    cost_minus[:, 1:] = prev[:, :-1] + P1

    # Durum 3: Disparity 1 artmış (d + 1) -> Ceza = P1
    cost_plus = np.full_like(prev, 1e9)
    cost_plus[:, :-1] = prev[:, 1:] + P1

    # Durum 4: 1 pikselden büyük sıçrama -> Ceza = P2
    cost_jump = min_prev + P2

    # 4 olasılığın en küçüğünü seç ve sayısal taşmayı önlemek için min_prev çıkar
    min_path = np.minimum(
        np.minimum(cost_same, cost_minus), np.minimum(cost_plus, cost_jump)
    )
    L[i] = cost_slice[i] + min_path - min_prev

  return L


def manual_sgbc(
    left_img: np.ndarray,
    right_img: np.ndarray,
    num_disparities: int = 32,
    block_size: int = 5,
    P1: float = None,
    P2: float = None,
) -> np.ndarray:
  """
    4 yönlü manuel SGBC / SGBM algoritması.
    """
  # Smoothness cezaları belirtilmezse blok boyutuna göre ölçekle
  if P1 is None:
    P1 = 8.0 * (block_size**2)
  if P2 is None:
    P2 = 32.0 * (block_size**2)

  # 1. Maliyet hacmini hesapla
  cost_vol = compute_cost_volume(
      left_img, right_img, num_disparities, block_size
  )

  # 2. 4 ana yönde yol maliyetlerini birleştir
  # Yön 1: Soldan Sağa (Left -> Right)
  L_lr = aggregate_1d_path(cost_vol.transpose(1, 0, 2), P1, P2).transpose(
      1, 0, 2
  )

  # Yön 2: Sağdan Sola (Right -> Left)
  L_rl = aggregate_1d_path(
      cost_vol[:, ::-1, :].transpose(1, 0, 2), P1, P2
  ).transpose(1, 0, 2)[:, ::-1, :]

  # Yön 3: Yukarıdan Aşağıya (Top -> Bottom)
  L_tb = aggregate_1d_path(cost_vol, P1, P2)

  # Yön 4: Aşağıdan Yukarıya (Bottom -> Top)
  L_bt = aggregate_1d_path(cost_vol[::-1, :, :], P1, P2)[::-1, :, :]

  # 3. Tüm yönlerin maliyetlerini topla
  total_cost = L_lr + L_rl + L_tb + L_bt

  # 4. Winner-Takes-All: En düşük toplam maliyeti veren disparity indeksini seç
  disparity_map = np.argmin(total_cost, axis=2).astype(np.float32)

  return disparity_map


# --- ÇALIŞTIRMA VE TEST ---
img_left = cv2.imread("scene1.row3.col1.ppm", cv2.IMREAD_GRAYSCALE)
img_right = cv2.imread("scene1.row3.col3.ppm", cv2.IMREAD_GRAYSCALE)

if img_left is None or img_right is None:
  raise FileNotFoundError("PPM dosyaları bulunamadı; dosya yolunu kontrol et.")

t0 = time.time()
# 5x5 pencere ile manuel SGBC çalıştır
disp_sgbc = manual_sgbc(
    img_left,
    img_right,
    num_disparities=32,
    block_size=5,
    P1=8 * 25,  # Küçük eğim smoothness cezası (200)
    P2=32 * 25,  # Keskin sıçrama smoothness cezası (800)
)
print(f"Manuel SGBC süresi: {time.time() - t0:.2f} saniye")

disp_8u = cv2.normalize(disp_sgbc, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
disp_color = cv2.applyColorMap(disp_8u, cv2.COLORMAP_INFERNO)

cv2.imshow("Manuel SGBC (Gri)", disp_8u)
cv2.imshow("Manuel SGBC (Renkli)", disp_color)
cv2.waitKey(0)
cv2.destroyAllWindows()