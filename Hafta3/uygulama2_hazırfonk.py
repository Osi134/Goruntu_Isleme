import cv2

# Resmi gri tonlamalı olarak oku
resim = cv2.imread('dusukkontrast2.jpg', cv2.IMREAD_GRAYSCALE)

if resim is None:
    print("HATA: Resim bulunamadı!")
    exit()

# HİSTOGRAM EŞİTLEME (Tüm kümülatif hesaplamaları tek satırda saniyeden kısa sürede yapar)
esitlenmis_resim = cv2.equalizeHist(resim)

# EKRANDA GÖSTERME (Büyük resimler için yeniden boyutlandırılabilir pencere)
cv2.namedWindow("Orijinal Resim", cv2.WINDOW_NORMAL)
cv2.namedWindow("Histogram Esitlenmis", cv2.WINDOW_NORMAL)

# Pencereleri ekranına sığacak boyuta getir
cv2.resizeWindow("Orijinal Resim", 800, 600)
cv2.resizeWindow("Histogram Esitlenmis", 800, 600)

# Resimleri göster
cv2.imshow("Orijinal Resim", resim)
cv2.imshow("Histogram Esitlenmis", esitlenmis_resim)

# Kapatmak için bir tuşa basılmasını bekle
cv2.waitKey(0)
cv2.destroyAllWindows()