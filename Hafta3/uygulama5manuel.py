import sys
import cv2
import numpy as np


def ozel_median_filtre(goruntu, kernel_boyutu=5):
    """5x5 Medyan filtresini hazır fonksiyon kullanmadan uygular."""
    yukseklik, genislik = goruntu.shape
    pad = kernel_boyutu // 2  # 5x5 için pad = 2 (her kenara 2 piksel eklenir)

    # 1. Kenar pikselleri işleyebilmek için görüntüye çerçeve (padding) ekle
    # 'edge' modu kenardaki piksel değerlerini dışarı doğru kopyalar
    padded_goruntu = np.pad(goruntu, pad, mode="edge")

    # Çıkış görüntüsü için boş bir matris oluştur
    cikis = np.zeros_like(goruntu)

    # 2. Her pikselin üzerinde 5x5 pencereyi gezdir
    for i in range(yukseklik):
        for j in range(genislik):
            # 5x5'lik pencere alanını kes (slice)
            pencere = padded_goruntu[i : i + kernel_boyutu, j : j + kernel_boyutu]

            # 25 pikselin medyanını (ortanca değerini) hesapla ve atama yap ki en üst piksel değeri ortalamayı alınca bütün değerleri yukarı çıkarmasın o yüzden ortalama değil medyan alıyoruz
            cikis[i, j] = np.median(pencere)

    return cikis.astype(np.uint8)


# --- Sizin Yazdığınız Kod Akışı ---

resim = cv2.imread("tuzbiber.png", cv2.IMREAD_GRAYSCALE)

if resim is None:
    print("Hata: Resim bulunamadı.")
    sys.exit()

# Hazır cv2.medianBlur(resim, 5) yerine kendi yazdığımız fonksiyonu çağırıyoruz
temiz_resim = ozel_median_filtre(resim, kernel_boyutu=5)

cv2.namedWindow("1 - Tuz ve Biber Gurultusu", cv2.WINDOW_NORMAL)
cv2.namedWindow("2 - 5x5 Medyan Filtresi (Sıfırdan)", cv2.WINDOW_NORMAL)

cv2.resizeWindow("1 - Tuz ve Biber Gurultusu", 600, 400)
cv2.resizeWindow("2 - 5x5 Medyan Filtresi (Sıfırdan)", 600, 400)

cv2.imshow("1 - Tuz ve Biber Gurultusu", resim)
cv2.imshow("2 - 5x5 Medyan Filtresi (Sıfırdan)", temiz_resim)

cv2.waitKey(0)
cv2.destroyAllWindows()