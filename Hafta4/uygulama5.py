#Bu kodda laplacian işlemini kendimiz manuel yapıyoruz hazır fonksiyon yok
import cv2
import numpy as np

# 1. Resmi gri tonlamalı olarak oku (Kendi resim yolunu buraya yaz)
resim = cv2.imread('kenarliresim.png', cv2.IMREAD_GRAYSCALE)

if resim is None:
    print("HATA: Resim bulunamadı!")
    exit()

# 2. Ön İşleme: Görüntüyü Gauss Filtresi ile hafif yumuşat (LoG mantığı)
yumusatilmis_resim = cv2.GaussianBlur(resim, (3, 3), 0)

# 3. Laplacian Çekirdek (Kernel) Matrisi Tanımlama
# Standart 4 yönlü 3x3 Laplacian filtresi
laplacian_kernel = np.array([[ 0,  1,  0],
                             [ 1, -4,  1],
                             [ 0,  1,  0]], dtype=np.float32)

# 4. Konvolüsyon İşlemi
# İkinci dereceden türev olduğu için negatif değerleri korumak adına 16-bit kullanıyoruz
laplacian_ham = cv2.filter2D(yumusatilmis_resim, cv2.CV_16S, laplacian_kernel)

# 5. Mutlak değerini alıp ekranda gösterilebilir 8-bit (0-255) resim formatına çevir
sonuc_resmi = cv2.convertScaleAbs(laplacian_ham)

# 6. Pencereleri Ayarlanabilir (WINDOW_NORMAL) Olarak Oluştur ve Göster
cv2.namedWindow("1 - Orijinal Resim", cv2.WINDOW_NORMAL)
cv2.namedWindow("2 - Laplacian Sonucu", cv2.WINDOW_NORMAL)

cv2.resizeWindow("1 - Orijinal Resim", 600, 450)
cv2.resizeWindow("2 - Laplacian Sonucu", 600, 450)

cv2.imshow("1 - Orijinal Resim", resim)
cv2.imshow("2 - Laplacian Sonucu", sonuc_resmi)

cv2.waitKey(0)
cv2.destroyAllWindows()