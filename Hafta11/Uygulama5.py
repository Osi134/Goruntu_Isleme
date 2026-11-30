import cv2
import matplotlib.pyplot as plt


def orb_temiz_gorsellestir(
    goruntu_yolu: str, cikti_yolu: str = "orb_temiz.png"
):
    renkli = cv2.imread(goruntu_yolu)
    if renkli is None:
        raise FileNotFoundError(f"Görüntü yüklenemedi: {goruntu_yolu}")

    gri = cv2.cvtColor(renkli, cv2.COLOR_BGR2GRAY)

    # Nokta sayısını 150 ile sınırlayıp yama boyutunu 15 piksele düşürüyoruz
    orb = cv2.ORB_create(
        nfeatures=150,
        patchSize=15,
        edgeThreshold=15,
        fastThreshold=30,  # Yalnızca en keskin köşeleri seçer
    )
    anahtar_noktalar, tanimlayicilar = orb.detectAndCompute(gri, None)

    # Seçenek 1: Sadece net nokta merkezleri (en temiz görünüm)
    sade_noktalar = cv2.drawKeypoints(
        renkli, anahtar_noktalar, None, color=(0, 255, 0), flags=0
    )

    # Seçenek 2: Küçültülmüş ölçek ve yönelim daireleri
    olcekli_noktalar = cv2.drawKeypoints(
        renkli,
        anahtar_noktalar,
        None,
        color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )

    cv2.imwrite(cikti_yolu, sade_noktalar)

    fig, eksenler = plt.subplots(1, 2, figsize=(13, 5))
    eksenler[0].imshow(cv2.cvtColor(sade_noktalar, cv2.COLOR_BGR2RGB))
    eksenler[0].set_title(
        f"Sade Nokta Görünümü ({len(anahtar_noktalar)} Nokta)"
    )
    eksenler[0].axis("off")

    eksenler[1].imshow(cv2.cvtColor(olcekli_noktalar, cv2.COLOR_BGR2RGB))
    eksenler[1].set_title(f"Küçültülmüş Ölçek/Yön Daireleri (patchSize=15)")
    eksenler[1].axis("off")

    plt.tight_layout()
    plt.show()

    return anahtar_noktalar, tanimlayicilar


orb_temiz_gorsellestir("trafik.png")