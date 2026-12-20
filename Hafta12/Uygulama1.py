import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Görüntüleri yükle
fikstur_yolu = "fikstur_A.png" if os.path.exists("fikstur_A.png") else "fikstur_A.jpg"
img_gray = cv2.imread(fikstur_yolu, cv2.IMREAD_GRAYSCALE)
img_bgr = cv2.imread(fikstur_yolu)
template = cv2.imread("sablon_parca.png", cv2.IMREAD_GRAYSCALE)

if img_gray is None or template is None:
    raise FileNotFoundError("fikstur_A veya sablon_parca.png dosyası bulunamadı.")

img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
h, w = template.shape

# OpenCV matchTemplate için 6 farklı yöntem
methods = [
    ("cv2.TM_SQDIFF", cv2.TM_SQDIFF),
    ("cv2.TM_SQDIFF_NORMED", cv2.TM_SQDIFF_NORMED),
    ("cv2.TM_CCORR", cv2.TM_CCORR),
    ("cv2.TM_CCORR_NORMED", cv2.TM_CCORR_NORMED),
    ("cv2.TM_CCOEFF", cv2.TM_CCOEFF),
    ("cv2.TM_CCOEFF_NORMED", cv2.TM_CCOEFF_NORMED),
]

fig, axes = plt.subplots(2, 6, figsize=(22, 7))

for idx, (method_name, method) in enumerate(methods):
    # Şablon eşleştirme skor haritasını hesapla
    res = cv2.matchTemplate(img_gray, template, method)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)

    # SQDIFF yöntemlerinde en küçük değer, diğerlerinde en büyük değer en iyi eşleşmedir
    if method in (cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED):
        top_left = min_loc
        best_score = min_val
    else:
        top_left = max_loc
        best_score = max_val

    bottom_right = (top_left[0] + w, top_left[1] + h)

    # Bulunan konumu dikdörtgen ile işaretle
    img_marked = img_rgb.copy()
    cv2.rectangle(img_marked, top_left, bottom_right, (255, 0, 0), 3)

    print(f"{method_name:22s} -> Konum: {top_left}, En İyi Skor: {best_score:.4f}")

    # Üst satır: 6 skor haritası yan yana
    ax_map = axes[0, idx]
    im = ax_map.imshow(res, cmap="jet")
    ax_map.plot(top_left[0], top_left[1], "wo", markersize=6, markeredgecolor="black")
    ax_map.set_title(f"{method_name}\nSkor Haritası", fontsize=9)
    ax_map.axis("off")
    plt.colorbar(im, ax=ax_map, fraction=0.046, pad=0.04)

    # Alt satır: Fikstür üzerinde işaretlenen konum
    ax_img = axes[1, idx]
    ax_img.imshow(img_marked)
    ax_img.set_title(f"Konum: {top_left}\nSkor: {best_score:.3f}", fontsize=9)
    ax_img.axis("off")

plt.tight_layout()
plt.show()