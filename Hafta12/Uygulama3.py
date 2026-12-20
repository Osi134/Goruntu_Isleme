import os
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt


def dosya_bul(ad):
    """Uzantı farkı (.png / .jpg) varsa mevcut dosyayı bulur."""
    if os.path.exists(ad):
        return ad
    kok = os.path.splitext(ad)[0]
    for ext in (".png", ".jpg", ".jpeg"):
        if os.path.exists(kok + ext):
            return kok + ext
    raise FileNotFoundError(f"Dosya bulunamadı: {ad}")


def my_ssd(img, template):
    """
    Hazır eşleştirme fonksiyonu kullanmadan, yalnızca NumPy ile
    Sum of Squared Differences (SSD / cv2.TM_SQDIFF karşılığı) hesaplar.
    Formül: R(x, y) = sum_{x', y'} (T(x', y') - I(x + x', y + y'))^2
    """
    img_f = img.astype(np.float64)
    tmpl_f = template.astype(np.float64)

    H, W = img_f.shape
    th, tw = tmpl_f.shape
    out_h, out_w = H - th + 1, W - tw + 1

    windows = np.lib.stride_tricks.sliding_window_view(img_f, (th, tw))
    result = np.empty((out_h, out_w), dtype=np.float64)

    blok = 32
    for y in range(0, out_h, blok):
        y_son = min(y + blok, out_h)
        diff = windows[y:y_son] - tmpl_f
        result[y:y_son] = np.sum(diff * diff, axis=(2, 3))

    return result


def my_ncc(img, template, eps=1e-12):
    """
    Hazır eşleştirme fonksiyonu kullanmadan, yalnızca NumPy ile
    Zero-Mean Normalized Cross-Correlation (ZNCC / cv2.TM_CCOEFF_NORMED karşılığı) hesaplar.
    Formül: R(x, y) = sum(T' * I') / sqrt(sum(T'^2) * sum(I'^2))
    """
    img_f = img.astype(np.float64)
    tmpl_f = template.astype(np.float64)

    H, W = img_f.shape
    th, tw = tmpl_f.shape
    out_h, out_w = H - th + 1, W - tw + 1

    tmpl_zero = tmpl_f - np.mean(tmpl_f)
    tmpl_norm = np.sqrt(np.sum(tmpl_zero * tmpl_zero))

    windows = np.lib.stride_tricks.sliding_window_view(img_f, (th, tw))
    result = np.empty((out_h, out_w), dtype=np.float64)

    blok = 32
    for y in range(0, out_h, blok):
        y_son = min(y + blok, out_h)
        win_block = windows[y:y_son]

        win_mean = np.mean(win_block, axis=(2, 3), keepdims=True)
        win_zero = win_block - win_mean

        pay = np.sum(win_zero * tmpl_zero, axis=(2, 3))
        win_norm = np.sqrt(np.sum(win_zero * win_zero, axis=(2, 3)))
        payda = tmpl_norm * win_norm + eps

        result[y:y_son] = pay / payda

    return result


# 1. Yalnızca sablon_parca ve fikstur_B görüntülerini yükle
tmpl = cv2.imread(dosya_bul("sablon_parca.png"), cv2.IMREAD_GRAYSCALE)
fikstur_B_yolu = dosya_bul("fikstur_B.png")
img_B = cv2.imread(fikstur_B_yolu, cv2.IMREAD_GRAYSCALE)
img_B_rgb = cv2.cvtColor(cv2.imread(fikstur_B_yolu), cv2.COLOR_BGR2RGB)
th, tw = tmpl.shape

# 2. Süre ve Piksel Farkı Karşılaştırması (fikstur_B üzerinde)
t0 = time.perf_counter()
res_my_ssd = my_ssd(img_B, tmpl)
sure_my_ssd = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
res_cv_ssd = cv2.matchTemplate(img_B, tmpl, cv2.TM_SQDIFF)
sure_cv_ssd = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
res_my_ncc = my_ncc(img_B, tmpl)
sure_my_ncc = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
res_cv_ncc = cv2.matchTemplate(img_B, tmpl, cv2.TM_CCOEFF_NORMED)
sure_cv_ncc = (time.perf_counter() - t0) * 1000

ssd_fark = np.abs(res_my_ssd - res_cv_ssd.astype(np.float64))
ncc_fark = np.abs(res_my_ncc - res_cv_ncc.astype(np.float64))

print("=" * 76)
print("1) NUMPY vs OPENCV KARŞILAŞTIRMASI (fikstur_B)")
print("=" * 76)
print(f"{'Yöntem':<26} {'Süre (ms)':<15} {'Hız Oranı':<14} {'Ort. Piksel Farkı':<18} {'Maks. Fark'}")
print("-" * 76)
print(
    f"{'my_ssd vs TM_SQDIFF':<26} "
    f"{sure_my_ssd:6.2f} / {sure_cv_ssd:4.2f}   "
    f"{sure_my_ssd / max(sure_cv_ssd, 1e-6):6.1f}x yavaş   "
    f"{np.mean(ssd_fark):<18.3e} {np.max(ssd_fark):.3e}"
)
print(
    f"{'my_ncc vs TM_CCOEFF_NORMED':<26} "
    f"{sure_my_ncc:6.2f} / {sure_cv_ncc:4.2f}   "
    f"{sure_my_ncc / max(sure_cv_ncc, 1e-6):6.1f}x yavaş   "
    f"{np.mean(ncc_fark):<18.3e} {np.max(ncc_fark):.3e}"
)

# 3. Eğimli Işık Altında Aydınlık Merkez vs Karanlık Kenar Cep Skorları
ssd_min_y, ssd_min_x = np.unravel_index(np.argmin(res_my_ssd), res_my_ssd.shape)
ncc_max_y, ncc_max_x = np.unravel_index(np.argmax(res_my_ncc), res_my_ncc.shape)

print("\n" + "=" * 76)
print("2) FİKSTÜR_B EĞİMLİ IŞIK TESTİ: MERKEZ (AYDINLIK) vs KENAR (KARANLIK)")
print("=" * 76)
ornek_cepler = [
    ("Sol-Üst Boş Cep (0,0)", 100, 100),
    ("Sol-Alt Karanlık Dolu Cep (3,0)", 100, 430),
    ("Merkez Aydınlık Dolu Cep (1,2)", 320, 210),
    ("Sağ-Üst Karanlık Dolu Cep (0,5)", 650, 100),
]
for ad, cx, cy in ornek_cepler:
    y1, y2 = max(0, cy - th // 2 - 5), min(res_my_ssd.shape[0], cy - th // 2 + 6)
    x1, x2 = max(0, cx - tw // 2 - 5), min(res_my_ssd.shape[1], cx - tw // 2 + 6)
    en_iyi_ssd = np.min(res_my_ssd[y1:y2, x1:x2])
    en_iyi_ncc = np.max(res_my_ncc[y1:y2, x1:x2])
    print(f"{ad:<34} -> my_ssd: {en_iyi_ssd:10.1f} | my_ncc: {en_iyi_ncc:.4f}")

# 4. Görselleştirme
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

im0 = axes[0, 0].imshow(ncc_fark, cmap="magma")
axes[0, 0].set_title(f"Piksel Farkı: |my_ncc - TM_CCOEFF_NORMED|\nMaks Fark: {np.max(ncc_fark):.2e}")
axes[0, 0].axis("off")
plt.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

im1 = axes[0, 1].imshow(res_my_ssd, cmap="jet_r")
axes[0, 1].plot(ssd_min_x, ssd_min_y, "wo", markersize=8, markeredgecolor="black")
axes[0, 1].set_title(f"fikstur_B: my_ssd Skor Haritası\nEn İyi (Min): ({ssd_min_x}, {ssd_min_y})")
axes[0, 1].axis("off")
plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

im2 = axes[1, 0].imshow(res_my_ncc, cmap="jet")
axes[1, 0].plot(ncc_max_x, ncc_max_y, "wo", markersize=8, markeredgecolor="black")
axes[1, 0].set_title(f"fikstur_B: my_ncc Skor Haritası\nEn İyi (Max): ({ncc_max_x}, {ncc_max_y})")
axes[1, 0].axis("off")
plt.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.04)

vis_B = img_B_rgb.copy()
cv2.rectangle(vis_B, (ssd_min_x, ssd_min_y), (ssd_min_x + tw, ssd_min_y + th), (255, 50, 50), 3)
cv2.putText(vis_B, "my_ssd", (ssd_min_x, ssd_min_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 50, 50), 2)
cv2.rectangle(vis_B, (ncc_max_x, ncc_max_y), (ncc_max_x + tw, ncc_max_y + th), (0, 230, 0), 2)
cv2.putText(vis_B, "my_ncc", (ncc_max_x, ncc_max_y + th + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 0), 2)
axes[1, 1].imshow(vis_B)
axes[1, 1].set_title("fikstur_B: En İyi Konumlar (Kırmızı: my_ssd, Yeşil: my_ncc)")
axes[1, 1].axis("off")

plt.tight_layout()
plt.show()