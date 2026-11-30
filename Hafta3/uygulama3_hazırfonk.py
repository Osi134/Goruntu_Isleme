import cv2

# Resmi gri tonlamalı olarak oku
resim = cv2.imread('dusukkontrast2.jpg', cv2.IMREAD_GRAYSCALE)

if resim is None:
    print("HATA: Resim bulunamadı!")
    exit()

# 1. CLAHE Nesnesini Oluştur
# clipLimit: Kontrast sınırını belirler. (2.0 ile 4.0 arası idealdir, gürültüyü engeller)
# tileGridSize: Resmin bölüneceği kutucukların (ızgaranın) boyutu. (Genelde 8x8 kullanılır)
clahe_olusturucu = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# 2. CLAHE'yi resme uygula
clahe_resim = clahe_olusturucu.apply(resim)

# EKRANDA GÖSTERME (Büyük resimler için boyutlandırılabilir pencereler)
cv2.namedWindow("Orijinal Resim", cv2.WINDOW_NORMAL)
cv2.namedWindow("CLAHE Uygulanmis", cv2.WINDOW_NORMAL)

cv2.resizeWindow("Orijinal Resim", 800, 600)
cv2.resizeWindow("CLAHE Uygulanmis", 800, 600)

cv2.imshow("Orijinal Resim", resim)
cv2.imshow("CLAHE Uygulanmis", clahe_resim)

# Kapatmak için bir tuşa basılmasını bekle
cv2.waitKey(0)
cv2.destroyAllWindows()