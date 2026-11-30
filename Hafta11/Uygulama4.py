import cv2
import matplotlib.pyplot as plt


def sift_oznitelik_cikar(
    goruntu_yolu: str, cikti_yolu: str = "sift_oznitelik.png"
):
    # 1. Görüntüyü oku ve SIFT hesaplaması için gri seviyeye çevir
    renkli = cv2.imread(goruntu_yolu)
    if renkli is None:
        raise FileNotFoundError(f"Görüntü yüklenemedi: {goruntu_yolu}")

    gri = cv2.cvtColor(renkli, cv2.COLOR_BGR2GRAY)

    # 2. SIFT nesnesini oluştur, anahtar noktaları ve 128 boyutlu öznitelik vektörlerini çıkar
    sift = cv2.SIFT_create()
    anahtar_noktalar, tanimlayicilar = sift.detectAndCompute(gri, None)

    print(f"Tespit edilen anahtar nokta sayısı: {len(anahtar_noktalar)}")
    if tanimlayicilar is not None:
        print(f"Öznitelik matrisi boyutu: {tanimlayicilar.shape}")

    # 3. Anahtar noktaları ölçek ve yönelim bilgisiyle birlikte görüntü üzerine çiz
    sift_resim = cv2.drawKeypoints(
        renkli,
        anahtar_noktalar,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )

    # 4. Kaydet ve yan yana görselleştir (Matplotlib için BGR -> RGB dönüşümü yapılır)
    cv2.imwrite(cikti_yolu, sift_resim)

    fig, eksenler = plt.subplots(1, 2, figsize=(12, 5))
    eksenler[0].imshow(cv2.cvtColor(renkli, cv2.COLOR_BGR2RGB))
    eksenler[0].set_title("Orijinal Görüntü")
    eksenler[0].axis("off")

    eksenler[1].imshow(cv2.cvtColor(sift_resim, cv2.COLOR_BGR2RGB))
    eksenler[1].set_title(
        f"SIFT Anahtar Noktaları ({len(anahtar_noktalar)} Nokta)"
    )
    eksenler[1].axis("off")

    plt.tight_layout()
    plt.show()

    return anahtar_noktalar, tanimlayicilar


# Kendi resim dosyanızın adını yazarak çalıştırın
sift_oznitelik_cikar("trafik.png")