import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import (graycomatrix, graycoprops, hog,
                             local_binary_pattern)

ROI = (50, 40, 200, 150)  # x, y, genişlik, yükseklik


def resim_oku(yol):
    if not Path(yol).is_file():
        raise FileNotFoundError(f"Dosya bulunamadı: {yol}")
    veri = np.fromfile(str(yol), dtype=np.uint8)
    img = cv2.imdecode(veri, cv2.IMREAD_COLOR) if veri.size else None
    if img is None:
        raise ValueError(f"Resim okunamadı: {yol}")
    return img


def roi_kes(img, roi):
    x, y, w, h = roi
    if (x < 0 or y < 0 or w < 3 or h < 3
            or x + w > img.shape[1] or y + h > img.shape[0]):
        raise ValueError("ROI geçersiz veya resmin dışına taşıyor.")
    return img[y:y + h, x:x + w]


def lbp_histogrami(gri, p=8, r=1):
    """Doku: her piksel komşularıyla karşılaştırılır (uniform LBP, 10 bin)."""
    lbp = local_binary_pattern(gri, p, r, method="uniform")
    hist, _ = np.histogram(lbp, bins=np.arange(p + 3))
    return hist / hist.sum()


def hog_vektoru(gri):
    """Şekil/kenar: gradyan yönlerinin histogramı (1764 eleman)."""
    boyutlu = cv2.resize(gri, (128, 128))  # vektör boyu sabit kalsın
    return hog(boyutlu, orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2), block_norm="L2-Hys")


def renk_histogrami(bgr):
    """Renk: HSV histogramı (8x8x8 = 512 eleman)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8],
                        [0, 180, 0, 256, 0, 256]).flatten()
    return hist / hist.sum()


def glcm_vektoru(gri):
    """Doku: kontrast, homojenlik, enerji, korelasyon."""
    az_seviyeli = gri // 32  # 256 gri seviye -> 8 seviye
    glcm = graycomatrix(az_seviyeli, distances=[1],
                        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=8, symmetric=True, normed=True)
    ozellikler = ["contrast", "homogeneity", "energy", "correlation"]
    return np.array([graycoprops(glcm, o).mean() for o in ozellikler])


def istatistik_vektoru(bgr):
    """B, G, R kanallarının ortalaması ve standart sapması (0-1 arası)."""
    ort, std = cv2.meanStdDev(bgr)
    return np.concatenate([ort.ravel(), std.ravel()]) / 255.0


def main():
    yol = sys.argv[1] if len(sys.argv) > 1 else "ornek.jpg"
    bolge = roi_kes(resim_oku(yol), ROI)
    gri = cv2.cvtColor(bolge, cv2.COLOR_BGR2GRAY)

    vektorler = {
        "LBP": lbp_histogrami(gri),
        "HoG": hog_vektoru(gri),
        "Renk": renk_histogrami(bolge),
        "GLCM": glcm_vektoru(gri),
        "Istatistik": istatistik_vektoru(bolge),
    }

    for ad, v in vektorler.items():
        print(f"{ad}: boyut={v.size}, ilk elemanlar={np.round(v[:4], 4)}")
        np.savetxt(f"{ad.lower()}.csv", v, fmt="%.6f")

    birlesik = np.concatenate(list(vektorler.values()))
    np.savetxt("birlesik.csv", birlesik, fmt="%.6f")
    print("Birleşik vektör boyutu:", birlesik.size)

    fig, eksenler = plt.subplots(2, 3, figsize=(14, 7))
    eksenler = eksenler.ravel()
    eksenler[0].imshow(cv2.cvtColor(bolge, cv2.COLOR_BGR2RGB))
    eksenler[0].set_title("ROI")
    eksenler[0].axis("off")
    for eksen, (ad, v) in zip(eksenler[1:], vektorler.items()):
        eksen.bar(range(v.size), v, width=1.0)
        eksen.set_title(f"{ad} ({v.size})")
    fig.tight_layout()
    fig.savefig("oznitelikler.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()