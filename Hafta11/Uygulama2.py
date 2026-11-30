import cv2
import matplotlib.pyplot as plt
import numpy as np


def lbp_oznitelik_cikar(goruntu_yolu: str, cikti_yolu: str = "lbp_oznitelik.png"):
    # 1. Görüntüyü gri seviye olarak oku
    gri = cv2.imread(goruntu_yolu, cv2.IMREAD_GRAYSCALE)
    if gri is None:
        raise FileNotFoundError(f"Görüntü yüklenemedi: {goruntu_yolu}")

    yukseklik, genislik = gri.shape

    # 2. Kenar piksellerinin 8 komşusunu eksiksiz alabilmek için 1 piksellik çerçeve ekle
    cerceveli = cv2.copyMakeBorder(gri, 1, 1, 1, 1, cv2.BORDER_REFLECT)

    # Karşılaştırma yapılacak merkez pikseller
    merkez = cerceveli[1 : yukseklik + 1, 1 : genislik + 1]

    # 3. Saat yönünde 8 komşuyu merkezle kıyasla ve ikilik basamak ağırlıklarıyla çarp
    # Sıra: Sol-Üst (2^0) -> Üst (2^1) -> Sağ-Üst (2^2) ... -> Sol (2^7)
    komsular = [
        (cerceveli[0:yukseklik, 0:genislik], 1),  # Sol-Üst
        (cerceveli[0:yukseklik, 1 : genislik + 1], 2),  # Üst
        (cerceveli[0:yukseklik, 2 : genislik + 2], 4),  # Sağ-Üst
        (cerceveli[1 : yukseklik + 1, 2 : genislik + 2], 8),  # Sağ
        (cerceveli[2 : yukseklik + 2, 2 : genislik + 2], 16),  # Sağ-Alt
        (cerceveli[2 : yukseklik + 2, 1 : genislik + 1], 32),  # Alt
        (cerceveli[2 : yukseklik + 2, 0:genislik], 64),  # Sol-Alt
        (cerceveli[1 : yukseklik + 1, 0:genislik], 128),  # Sol
    ]

    lbp_resim = np.zeros((yukseklik, genislik), dtype=np.uint8)

    for komsu, agirlik in komsular:
        # Komşu >= Merkez ise True (1), değilse False (0) olur; ağırlıkla çarpılıp toplanır
        lbp_resim += (komsu >= merkez).astype(np.uint8) * agirlik

    # 4. Öznitelik resmini kaydet ve yan yana görselleştir
    cv2.imwrite(cikti_yolu, lbp_resim)

    fig, eksenler = plt.subplots(1, 2, figsize=(12, 5))

    eksenler[0].imshow(gri, cmap="gray")
    eksenler[0].set_title("Orijinal Gri Görüntü")
    eksenler[0].axis("off")

    eksenler[1].imshow(lbp_resim, cmap="gray")
    eksenler[1].set_title("LBP Öznitelik Görüntüsü")
    eksenler[1].axis("off")

    plt.tight_layout()
    plt.show()

    return lbp_resim


# Kendi resim dosyanızın adını yazarak çalıştırın
lbp_oznitelik_cikar("trafik.png")