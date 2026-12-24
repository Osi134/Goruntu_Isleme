import sys

import cv2
import numpy as np

from roi_oznitelikler import (hog_vektoru, lbp_histogrami,
                              renk_histogrami, resim_oku, roi_kes)

ROI_1 = (50, 40, 100, 100)   # x, y, genişlik, yükseklik
ROI_2 = (160, 40, 100, 100)


def ki_kare_uzakligi(a, b, eps=1e-10):
    """d = 1/2 * toplam((a-b)^2 / (a+b)). 0 ise iki vektör aynıdır.
    Histogram gibi negatif olmayan vektörler içindir."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("Vektörlerin boyutu aynı olmalı.")
    return 0.5 * np.sum((a - b) ** 2 / (a + b + eps))


def oznitelikler(img, roi):
    bolge = roi_kes(img, roi)
    gri = cv2.cvtColor(bolge, cv2.COLOR_BGR2GRAY)
    return {"LBP": lbp_histogrami(gri),
            "HoG": hog_vektoru(gri),
            "Renk": renk_histogrami(bolge)}


def main():
    yol1 = sys.argv[1] if len(sys.argv) > 1 else "ornek.jpg"
    yol2 = sys.argv[2] if len(sys.argv) > 2 else yol1

    v1 = oznitelikler(resim_oku(yol1), ROI_1)
    v2 = oznitelikler(resim_oku(yol2), ROI_2)

    for ad in v1:
        print(f"{ad}: ki-kare uzaklığı = {ki_kare_uzakligi(v1[ad], v2[ad]):.4f}")


if __name__ == "__main__":
    main()