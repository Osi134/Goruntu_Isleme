import os
import cv2
import numpy as np


def rgb_ten_maskesi(rgb: np.ndarray) -> np.ndarray:
    """
    Klasik RGB ten tespiti kuralı (Kovac vd. / gün ışığı koşulu).
    Çıktı: ten = 255, ten dışı = 0 (uint8 tek kanal)
    """
    # uint8 çıkarma taşmasını (underflow) önlemek için int16'ya çevir
    rgb_i16 = rgb.astype(np.int16)
    r = rgb_i16[:, :, 0]
    g = rgb_i16[:, :, 1]
    b = rgb_i16[:, :, 2]

    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)

    kosul = (
        (r > 95)
        & (g > 40)
        & (b > 20)
        & ((max_c - min_c) > 15)
        & (np.abs(r - g) > 15)
        & (r > g)
        & (r > b)
    )
    return np.where(kosul, 255, 0).astype(np.uint8)


def ycbcr_ten_maskesi(bgr: np.ndarray) -> np.ndarray:
    """
    YCbCr (OpenCV'de YCrCb sırası) ten tespiti (Chai & Ngan aralıkları).
    Kanal sırası: [0]=Y, [1]=Cr, [2]=Cb
    """
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    alt_sinir = np.array([0, 133, 77], dtype=np.uint8)
    ust_sinir = np.array([255, 173, 127], dtype=np.uint8)
    return cv2.inRange(ycrcb, alt_sinir, ust_sinir)


def hsv_ten_maskesi(bgr: np.ndarray, kirmizi_ust_aralik_ekle: bool = False) -> np.ndarray:
    """
    HSV ten tespiti.
    OpenCV uint8 aralıkları: H [0–179], S [0–255], V [0–255]
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    alt_1 = np.array([0, 48, 60], dtype=np.uint8)
    ust_1 = np.array([20, 255, 255], dtype=np.uint8)
    maske = cv2.inRange(hsv, alt_1, ust_1)

    # İsteğe bağlı: pembe/kırmızımsı ten alt tonları için 170–179 bandı eklenebilir
    if kirmizi_ust_aralik_ekle:
        alt_2 = np.array([170, 48, 60], dtype=np.uint8)
        ust_2 = np.array([179, 255, 255], dtype=np.uint8)
        maske = cv2.bitwise_or(maske, cv2.inRange(hsv, alt_2, ust_2))

    return maske


def ten_disini_kirmizi_yap(bgr: np.ndarray, maske: np.ndarray) -> np.ndarray:
    """Maskede 0 olan (ten dışı) pikselleri OpenCV BGR düzeninde tam kırmızı (0, 0, 255) yapar."""
    sonuc = bgr.copy()
    sonuc[maske == 0] = (0, 0, 255)
    return sonuc


def kaydet_ve_raporla(ad: str, maske: np.ndarray, sonuc_bgr: np.ndarray, cikis_yolu: str) -> None:
    if not cv2.imwrite(cikis_yolu, sonuc_bgr):
        raise IOError(f"Görüntü kaydedilemedi: {cikis_yolu}")
    ten_orani = (np.count_nonzero(maske) / maske.size) * 100
    print(f"[{ad:<6}] Ten olarak işaretlenen alan: %{ten_orani:5.2f} -> {cikis_yolu}")


if __name__ == "__main__":
    giris_yolu = "ornek_insan.jpg"  # .bmp, .png veya .jpg kullanabilirsiniz
    cikis_klasoru = "ten_tespiti_sonuclari"
    os.makedirs(cikis_klasoru, exist_ok=True)

    # 1. Görüntüyü oku (OpenCV BGR sırasıyla yükler)
    bgr = cv2.imread(giris_yolu, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"'{giris_yolu}' bulunamadı veya okunamadı.")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    print(f"Görüntü yüklendi: {bgr.shape[1]}x{bgr.shape[0]}")

    # 2. Üç farklı renk uzayında ten maskelerini oluştur
    maske_rgb = rgb_ten_maskesi(rgb)
    maske_ycbcr = ycbcr_ten_maskesi(bgr)
    maske_hsv = hsv_ten_maskesi(bgr, kirmizi_ust_aralik_ekle=False)

    # 3. Ten dışı bölgeleri tam kırmızı (BGR: 0, 0, 255) ile boya
    sonuc_rgb = ten_disini_kirmizi_yap(bgr, maske_rgb)
    sonuc_ycbcr = ten_disini_kirmizi_yap(bgr, maske_ycbcr)
    sonuc_hsv = ten_disini_kirmizi_yap(bgr, maske_hsv)

    # 4. Kayıpsız BMP olarak kaydet ve oranları yazdır
    kaydet_ve_raporla("RGB", maske_rgb, sonuc_rgb, os.path.join(cikis_klasoru, "sonuc_rgb.bmp"))
    kaydet_ve_raporla("YCbCr", maske_ycbcr, sonuc_ycbcr, os.path.join(cikis_klasoru, "sonuc_ycbcr.bmp"))
    kaydet_ve_raporla("HSV", maske_hsv, sonuc_hsv, os.path.join(cikis_klasoru, "sonuc_hsv.bmp"))

    # 5. Sonuçları ekranda göster (herhangi bir tuşa basınca kapanır)
    cv2.imshow("Orijinal", bgr)
    cv2.imshow("RGB Ten Tespiti", sonuc_rgb)
    cv2.imshow("YCbCr Ten Tespiti", sonuc_ycbcr)
    cv2.imshow("HSV Ten Tespiti", sonuc_hsv)
    cv2.waitKey(0)
    cv2.destroyAllWindows()