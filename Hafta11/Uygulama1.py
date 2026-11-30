import cv2
import matplotlib.pyplot as plt
import numpy as np


def yerel_histogram_ve_grafik(goruntu_yolu: str, cikti_yolu: str, n: int = 5):
    gri_resim = cv2.imread(goruntu_yolu, cv2.IMREAD_GRAYSCALE)
    if gri_resim is None:
        raise FileNotFoundError(f"Görüntü yüklenemedi: {goruntu_yolu}")

    # 1. Pikselleri 0..7 arası 8 seleye ayır
    sele_indeksleri = gri_resim // 32

    # 2. Her pikselin n x n komşuluğu için 8-seleli histogramı hesapla
    histogram_katmanlari = []
    for sele_id in range(8):
        sele_maskesi = (sele_indeksleri == sele_id).astype(np.float32)
        komsu_sayisi = cv2.boxFilter(
            sele_maskesi,
            ddepth=-1,
            ksize=(n, n),
            normalize=False,
            borderType=cv2.BORDER_REFLECT,
        )
        histogram_katmanlari.append(komsu_sayisi)

    histogram_yigini = np.stack(histogram_katmanlari, axis=0)

    # 3. En yüksek frekanslı sele ID'sini bul ve 32 ile çarp
    baskin_sele_id = np.argmax(histogram_yigini, axis=0).astype(np.uint8)
    cikti_resim = baskin_sele_id * 32
    cv2.imwrite(cikti_yolu, cikti_resim)

    # --- HİSTOGRAM GRAFİKLERİNİ OLUŞTURMA ---
    # Resmin tam ortasındaki tek bir pikselin n x n komşuluk histogramı
    merkez_y, merkez_x = gri_resim.shape[0] // 2, gri_resim.shape[1] // 2
    ornek_piksel_hist = histogram_yigini[:, merkez_y, merkez_x]

    # Çıktı resimdeki 8 selenin toplam piksel dağılımı
    genel_sele_dagilimi = [np.sum(baskin_sele_id == i) for i in range(8)]

    fig, eksenler = plt.subplots(1, 3, figsize=(15, 4))

    # Sol: Çıktı görüntü
    eksenler[0].imshow(cikti_resim, cmap="gray", vmin=0, vmax=255)
    eksenler[0].set_title(f"Çıktı Resim ({n}x{n} Komşuluk)")
    eksenler[0].axis("off")

    # Orta: Tek bir pikselin yerel 8-seleli histogramı
    eksenler[1].bar(range(8), ornek_piksel_hist, color="steelblue")
    eksenler[1].set_title(
        f"Merkez Pikselin ({merkez_x},{merkez_y})\n{n}x{n} Komşuluk Histogramı"
    )
    eksenler[1].set_xlabel("Sele ID (0 - 7)")
    eksenler[1].set_ylabel("Komşu Piksel Sayısı")
    eksenler[1].set_xticks(range(8))

    # Sağ: Tüm resmin genel sele dağılımı
    eksenler[2].bar(range(8), genel_sele_dagilimi, color="darkorange")
    eksenler[2].set_title("Çıktı Resimdeki Genel\nSele Dağılımı")
    eksenler[2].set_xlabel("Sele ID (0 - 7)")
    eksenler[2].set_ylabel("Toplam Piksel Sayısı")
    eksenler[2].set_xticks(range(8))

    plt.tight_layout()
    plt.show()


yerel_histogram_ve_grafik("renklimanzara.png", "cikti_32x.png", n=5)