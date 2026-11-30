import cv2

# 1. Resmi gri tonlamalı olarak oku (Kendi resim yolunu buraya yaz)
resim = cv2.imread('kenarliresim.png', cv2.IMREAD_GRAYSCALE)

if resim is None:
    print("HATA: Resim bulunamadı!")
    exit()

# 2. Canny Kenar Bulma Fonksiyonu
# Alt eşik: 100, Üst eşik: 200 (John Canny'nin 1:2 oran tavsiyesine uygun)
# Not: Canny kendi içinde 5x5 Gauss filtresi barındırdığı için resmi ayrıca yumuşatmamıza gerek yoktur.
canny_sonucu = cv2.Canny(resim, 200, 400)

# 3. Pencereleri Ayarlanabilir (WINDOW_NORMAL) Olarak Oluştur ve Göster
cv2.namedWindow("1 - Orijinal Resim", cv2.WINDOW_NORMAL)
cv2.namedWindow("2 - Canny Sonucu", cv2.WINDOW_NORMAL)

cv2.resizeWindow("1 - Orijinal Resim", 600, 450)
cv2.resizeWindow("2 - Canny Sonucu", 600, 450)

cv2.imshow("1 - Orijinal Resim", resim)
cv2.imshow("2 - Canny Sonucu", canny_sonucu)

cv2.waitKey(0)
cv2.destroyAllWindows()