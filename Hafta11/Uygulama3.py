import cv2
import matplotlib.pyplot as plt
from skimage import exposure
from skimage.feature import hog


def hog_oznitelik_cikar(
    goruntu_yolu: str, cikti_yolu: str = "hog_oznitelik.png"
):
    # 1. Görüntüyü gri seviye olarak oku
    gri = cv2.imread(goruntu_yolu, cv2.IMREAD_GRAYSCALE)
    if gri is None:
        raise FileNotFoundError(f"Görüntü yüklenemedi: {goruntu_yolu}")

    # 2. HOG öznitelik vektörünü ve görselleştirme resmini hesapla
    # orientations=9: 0-180 derece arası kenar açılarını 9 seleye (20'şer derece) böler
    # pixels_per_cell=(8, 8): Resmi 8x8 piksellik küçük hücrelere ayırır
    # cells_per_block=(2, 2): Işık değişimlerine karşı 2x2 hücrelik bloklarla normalizasyon yapar
    oznitelik_vektoru, hog_resim = hog(
        gri,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=True,
    )

    # 3. Çizgilerin ekranda net görünmesi için parlaklık kontrastını ölçekle
    ust_sinir = hog_resim.max() * 0.4 if hog_resim.max() > 0 else 1.0
    hog_resim_parlak = exposure.rescale_intensity(
        hog_resim, in_range=(0, ust_sinir)
    )

    # 4. Kaydet (0-1 aralığındaki görüntüyü 0-255 formatına çevirerek)
    cv2.imwrite(cikti_yolu, (hog_resim_parlak * 255).astype("uint8"))

    print(f"Çıkarılan HOG öznitelik vektörü boyutu: {oznitelik_vektoru.shape}")

    # 5. Yan yana görselleştir
    fig, eksenler = plt.subplots(1, 2, figsize=(12, 5))

    eksenler[0].imshow(gri, cmap="gray")
    eksenler[0].set_title("Orijinal Gri Görüntü")
    eksenler[0].axis("off")

    eksenler[1].imshow(hog_resim_parlak, cmap="gray")
    eksenler[1].set_title("HOG Öznitelik Görselleştirmesi")
    eksenler[1].axis("off")

    plt.tight_layout()
    plt.show()

    return oznitelik_vektoru, hog_resim_parlak


# Kendi resim dosyanızın adını yazarak çalıştırın
hog_oznitelik_cikar("trafik.png")