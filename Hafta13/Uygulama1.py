import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

BINS = (8, 8, 8)  # H, S, V kanallarının aralık sayıları
ROI = (50, 40, 200, 150)  # x, y, genişlik, yükseklik


def resim_oku(yol):
    """Resmi BGR olarak okur (Türkçe karakterli yolları da destekler)."""
    if not Path(yol).is_file():
        raise FileNotFoundError(f"Dosya bulunamadı: {yol}")
    veri = np.fromfile(str(yol), dtype=np.uint8)
    img = cv2.imdecode(veri, cv2.IMREAD_COLOR) if veri.size else None
    if img is None:
        raise ValueError(f"Resim okunamadı: {yol}")
    return img


def oznitelik_cikar(img, roi, bins=BINS):
    """ROI'nin HSV renk histogramını normalize edilmiş vektöre çevirir."""
    x, y, w, h = roi
    if w <= 0 or h <= 0:
        raise ValueError("ROI genişliği ve yüksekliği pozitif olmalı.")
    if x < 0 or y < 0 or x + w > img.shape[1] or y + h > img.shape[0]:
        raise ValueError("ROI resmin dışına taşıyor.")

    hsv = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(bins),
                        [0, 180, 0, 256, 0, 256])
    vektor = hist.flatten()
    return vektor / vektor.sum()  # L1 normalizasyon: toplam = 1


def sonuclari_goster(img, roi, vektor):
    """ROI bölgesini ve öznitelik vektörünü çizer."""
    x, y, w, h = roi
    onizleme = img.copy()
    cv2.rectangle(onizleme, (x, y), (x + w, y + h), (0, 255, 0), 2)

    fig, (sol, sag) = plt.subplots(1, 2, figsize=(12, 4))
    sol.imshow(cv2.cvtColor(onizleme, cv2.COLOR_BGR2RGB))
    sol.set_title("ROI")
    sol.axis("off")

    sag.bar(range(len(vektor)), vektor, width=1.0)
    sag.set_title("Öznitelik vektörü")
    sag.set_xlabel("Bin indeksi")
    sag.set_ylabel("Piksel oranı")

    fig.tight_layout()
    fig.savefig("sonuc.png", dpi=150)
    plt.show()


def main():
    yol = sys.argv[1] if len(sys.argv) > 1 else "ornek.jpg"
    img = resim_oku(yol)
    vektor = oznitelik_cikar(img, ROI)

    print(f"ROI (x, y, w, h): {ROI}")
    print(f"Vektör boyutu: {vektor.size}")
    print(f"Toplam: {vektor.sum():.4f}")

    print("En baskın 3 bin:")
    for i in np.argsort(vektor)[::-1][:3]:
        h, s, v = np.unravel_index(i, BINS)
        print(f"  indeks {i} (H={h}, S={s}, V={v}): %{vektor[i] * 100:.1f}")

    np.savetxt("oznitelik.csv", vektor, fmt="%.6f")
    sonuclari_goster(img, ROI, vektor)


if __name__ == "__main__":
    main()