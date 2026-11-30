import cv2
import numpy as np

# 1. Resmi gri tonlamalı olarak oku
resim = cv2.imread('kenarliresim.png', cv2.IMREAD_GRAYSCALE)

if resim is None:
    print("HATA: Resim bulunamadı!")
    exit()

#GAUSS uygulanmadan ham resme yapılan laplacian
laplacian_ham = cv2.Laplacian(resim, cv2.CV_16S, ksize=3)
laplacian_ham_abs = cv2.convertScaleAbs(laplacian_ham)

# 3. LoG (Laplacian of Gaussian) İşlemi
# 7x7 boyutunda gauss filtresi gezdirilip resmi yumuşatıyoruz(manuel yazsaydık burda kernel olacaktı)
yumusatilmis_resim = cv2.GaussianBlur(resim, (7, 7), 0)

# yumuşayan resme laplacian işlemi uyguluyoruz hazır fonk ile
log_ham = cv2.Laplacian(yumusatilmis_resim, cv2.CV_16S, ksize=3)
log_abs = cv2.convertScaleAbs(log_ham)

# 4. Sonuçları Göster
cv2.namedWindow("1 - Orijinal", cv2.WINDOW_NORMAL)
cv2.namedWindow("2 - Gauss YOK (Sadece Laplacian)", cv2.WINDOW_NORMAL)
cv2.namedWindow("3 - Gauss VAR (7x7 LoG)", cv2.WINDOW_NORMAL)

cv2.resizeWindow("1 - Orijinal", 500, 400)
cv2.resizeWindow("2 - Gauss YOK (Sadece Laplacian)", 500, 400)
cv2.resizeWindow("3 - Gauss VAR (7x7 LoG)", 500, 400)

cv2.imshow("1 - Orijinal", resim)
cv2.imshow("2 - Gauss YOK (Sadece Laplacian)", laplacian_ham_abs)
cv2.imshow("3 - Gauss VAR (7x7 LoG)", log_abs)

cv2.waitKey(0)
cv2.destroyAllWindows()