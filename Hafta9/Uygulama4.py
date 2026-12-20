import os
import cv2
import numpy as np


def rgb_to_hsi(rgb: np.ndarray) -> np.ndarray:
    """
    uint8 RGB görüntüyü HSI renk uzayına dönüştürür (Gonzalez & Woods)
    ve BMP kaydı için 3 kanalı da uint8 [0, 255] aralığına ölçekler.
    """
    rgb_norm = rgb.astype(np.float64) / 255.0
    r = rgb_norm[:, :, 0]
    g = rgb_norm[:, :, 1]
    b = rgb_norm[:, :, 2]

    # 1. Intensity (I): [0, 1]
    I = (r + g + b) / 3.0

    # 2. Saturation (S): [0, 1]
    toplam = r + g + b
    min_rgb = np.minimum(np.minimum(r, g), b)
    S = np.zeros_like(I)
    nonzero_mask = toplam > 0
    S[nonzero_mask] = 1.0 - (3.0 * min_rgb[nonzero_mask] / toplam[nonzero_mask])
    S = np.clip(S, 0.0, 1.0)

    # 3. Hue (H): [0, 2*pi) radyan -> [0, 1) normalize
    pay = 0.5 * ((r - g) + (r - b))
    payda_kare = np.maximum((r - g) ** 2 + (r - b) * (g - b), 0.0)
    payda = np.sqrt(payda_kare)

    theta = np.zeros_like(I)
    renkli_mask = payda > 1e-12  # Tam gri / siyah / beyaz piksellerde sıfıra bölmeyi önler
    kosinus = np.clip(pay[renkli_mask] / payda[renkli_mask], -1.0, 1.0)
    theta[renkli_mask] = np.arccos(kosinus)

    H_rad = np.where(b <= g, theta, 2.0 * np.pi - theta)
    H_rad = np.where(renkli_mask, H_rad, 0.0)
    H = (H_rad / (2.0 * np.pi)) % 1.0

    # BMP (uint8) olarak kaydedilebilmesi için [0, 255] aralığına taşı
    hsi = np.stack([H, S, I], axis=2)
    return np.clip(np.round(hsi * 255.0), 0, 255).astype(np.uint8)


def raporla_ve_kaydet(ad: str, goruntu: np.ndarray, cikis_yolu: str, kanal_adlari: tuple[str, str, str]) -> None:
    if not cv2.imwrite(cikis_yolu, goruntu):
        raise IOError(f"{cikis_yolu} kaydedilemedi.")

    # Kayıpsız BMP yazma doğrulaması (geri okuma kontrolü)
    okunan = cv2.imread(cikis_yolu, cv2.IMREAD_COLOR)
    eslesiyor = np.array_equal(goruntu, okunan)

    print(f"\n[{ad}] -> {cikis_yolu}")
    print(f"  Boyut: {goruntu.shape[1]}x{goruntu.shape[0]}, veri tipi: {goruntu.dtype}, disk: {os.path.getsize(cikis_yolu):,} bayt")
    for idx, k_ad in enumerate(kanal_adlari):
        kanal = goruntu[:, :, idx]
        print(f"  Kanal {idx} ({k_ad}): min={kanal.min():3d}, max={kanal.max():3d}")
    print(f"  BMP geri-okuma doğrulaması: {'Başarılı (birebir aynı)' if eslesiyor else 'Fark var!'}")


if __name__ == "__main__":
    giris_yolu = "ornek_rgb.bmp"
    cikis_klasoru = "donusturulmus_bmpler"
    os.makedirs(cikis_klasoru, exist_ok=True)

    # 0. Giriş dosyası yoksa 800x600 renkli bir örnek BMP üret
    if not os.path.exists(giris_yolu):
        ornek = np.zeros((600, 800, 3), dtype=np.uint8)
        ornek[:, :, 0] = np.linspace(0, 255, 800, dtype=np.uint8)[None, :]   # B
        ornek[:, :, 1] = np.linspace(0, 255, 600, dtype=np.uint8)[:, None]   # G
        ornek[:, :, 2] = 128                                                 # R
        if not cv2.imwrite(giris_yolu, ornek):
            raise IOError(f"Örnek görüntü oluşturulamadı: {giris_yolu}")
        print(f"'{giris_yolu}' bulunamadı, örnek bir renkli BMP oluşturuldu.")

    # 1. Renkli BMP görüntüsünü aç (OpenCV BGR sırasıyla okur)
    bgr = cv2.imread(giris_yolu, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(
            f"'{giris_yolu}' bulunamadı veya okunamadı. Geçerli bir renkli BMP dosya yolu belirtin."
        )

    # 2. İşlemlerin RGB renk uzayı üzerinden yürütülmesi için BGR -> RGB dönüşümü
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    print(f"Giriş görüntüsü açıldı: {rgb.shape[1]}x{rgb.shape[0]}, kanal: {rgb.shape[2]}, veri tipi: {rgb.dtype}")

    # 3. Hedef renk uzaylarına dönüşümler
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hsi = rgb_to_hsi(rgb)
    yuv = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)

    # 4. BMP formatında kaydet ve kanal aralıklarını doğrula
    raporla_ve_kaydet("HSV", hsv, os.path.join(cikis_klasoru, "cikis_hsv.bmp"), ("H", "S", "V"))
    raporla_ve_kaydet("HSI", hsi, os.path.join(cikis_klasoru, "cikis_hsi.bmp"), ("H", "S", "I"))
    raporla_ve_kaydet("YUV", yuv, os.path.join(cikis_klasoru, "cikis_yuv.bmp"), ("Y", "U", "V"))
    raporla_ve_kaydet("CIE Lab", lab, os.path.join(cikis_klasoru, "cikis_lab.bmp"), ("L", "a", "b"))

    # 5. İsteğe bağlı: Ekranda önizleme (herhangi bir tuşa basınca kapanır)
    cv2.imshow("Orijinal (RGB -> BGR gosterim)", bgr)
    cv2.imshow("HSV (Ham kanal verisi)", hsv)
    cv2.imshow("HSI (Ham kanal verisi)", hsi)
    cv2.imshow("YUV (Ham kanal verisi)", yuv)
    cv2.imshow("CIE Lab (Ham kanal verisi)", lab)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
