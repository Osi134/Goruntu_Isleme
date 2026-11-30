import cv2
import numpy as np

# 1. Resmi gri tonlamalı olarak oku (Kendi resim yolunu buraya yaz)
resim = cv2.imread('kenarliresim.png', cv2.IMREAD_GRAYSCALE)

if resim is None:
    print("HATA: Resim bulunamadı!")
    exit()

# 2. Ön İşleme: Görüntüyü Gauss Filtresi ile hafif yumuşat
yumusatilmis_resim = cv2.GaussianBlur(resim, (3, 3), 0)

# 3. Sobel Çekirdek (Kernel) Matrisleri
# Dikey kenarları bulmak için (Gx)
sobel_x_kernel = np.array([[-1,  0,  1],
                           [-2,  0,  2],
                           [-1,  0,  1]], dtype=np.float32)

# Yatay kenarları bulmak için (Gy)
sobel_y_kernel = np.array([[-1, -2, -1],
                           [ 0,  0,  0],
                           [ 1,  2,  1]], dtype=np.float32)

# 4. Konvolüsyon İşlemleri
# Kenar çizgilerini (negatif çıkan siyah/beyaz farklarını) tam görebilmek için 16-bit (cv2.CV_16S) ile filtreliyoruz
sobel_x_ham = cv2.filter2D(yumusatilmis_resim, cv2.CV_16S, sobel_x_kernel)
sobel_y_ham = cv2.filter2D(yumusatilmis_resim, cv2.CV_16S, sobel_y_kernel)

# 5. Mutlak değerlerini alıp tekrar ekranda gösterilebilir 8-bit (0-255) resim formatına çeviriyoruz
sobel_x_abs = cv2.convertScaleAbs(sobel_x_ham)
sobel_y_abs = cv2.convertScaleAbs(sobel_y_ham)

# 6. Dikey ve Yatay kenarları ağırlıklı (yarı yarıya) toplayarak tek bir resimde birleştir
sonuc_resmi = cv2.addWeighted(sobel_x_abs, 0.5, sobel_y_abs, 0.5, 0)

# 7. Sadece Orijinal ve Final Sonucunu Ekrana Bas (Pencereleri ayarlanabilir yap)
cv2.namedWindow("1 - Orijinal Resim", cv2.WINDOW_NORMAL)
cv2.namedWindow("2 - Sobel (Yatay + Dikey) Final", cv2.WINDOW_NORMAL)

# Pencereler açıldığında ekrana sığması için başlangıç boyutları veriyoruz
cv2.resizeWindow("1 - Orijinal Resim", 600, 450)
cv2.resizeWindow("2 - Sobel (Yatay + Dikey) Final", 600, 450)

cv2.imshow("1 - Orijinal Resim", resim)
cv2.imshow("2 - Sobel (Yatay + Dikey) Final", sonuc_resmi)

cv2.waitKey(0)
cv2.destroyAllWindows()