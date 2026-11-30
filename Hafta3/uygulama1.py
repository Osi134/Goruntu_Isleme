#resmin tamamını gez siyah beyaz bi resimde min max değerini al min 0 max 255 olarak o aralığı büyütücez çünkü aralığımız resimde muhtemelen dar doğrusal kontrast germe 

import cv2
import numpy as np

# Resmi parlaklık (gri tonlamalı) değerleriyle oku
# Not: Uzantısı .jpg veya .png olabilir, kendi dosyanın uzantısına göre düzenleyebilirsin
resim = cv2.imread('dusukkontrast2.jpg', cv2.IMREAD_GRAYSCALE)

# Resmin yükseklik ve genişlik piksel sayılarını al
yukseklik, genislik = resim.shape

# Min ve Max değerleri bulmak için başlangıç değişkenleri
min_parlaklik = 255
max_parlaklik = 0

# 1. ADIM: Tüm pikselleri gezerek resimdeki en düşük ve en yüksek parlaklığı bul
for y in range(yukseklik):
    for x in range(genislik):
        piksel_degeri = resim[y, x]
        if piksel_degeri < min_parlaklik:
            min_parlaklik = piksel_degeri
        if piksel_degeri > max_parlaklik:
            max_parlaklik = piksel_degeri

# İşlenmiş pikselleri kaydetmek için aynı boyutlarda boş (siyah) bir resim oluştur
yeni_resim = np.zeros((yukseklik, genislik), dtype=np.uint8)

# 2. ADIM: Pikselleri tekrar gezerek doğrusal kontrast germe formülünü uygula
for y in range(yukseklik):
    for x in range(genislik):
        eski_piksel = resim[y, x]
        
        # Doğrusal germe formülü: Yeni = ((Eski - Min) / (Max - Min)) * 255
        yeni_piksel = ((eski_piksel - min_parlaklik) / (max_parlaklik - min_parlaklik)) * 255
        
        # Çıkan ondalıklı sayıyı tam sayıya çevirip yeni resme yaz
        yeni_resim[y, x] = int(yeni_piksel)

# Orijinal ve yeni resmi ekranda göster
# Pencereleri yeniden boyutlandırılabilir modda oluştur
cv2.namedWindow("Orijinal Resim", cv2.WINDOW_NORMAL)
cv2.namedWindow("Kontrasti Artirilmis Resim", cv2.WINDOW_NORMAL)

# Pencerelerin başlangıç boyutunu ekranına sığacak şekilde ayarla (Örn: 800x600)
# (En boy oranını korumak için 800x600 orantılı bir değer verebilirsin)
cv2.resizeWindow("Orijinal Resim", 800, 600)
cv2.resizeWindow("Kontrasti Artirilmis Resim", 800, 600)

# Resimleri bu pencerelerin içinde göster
cv2.imshow("Orijinal Resim", resim)
cv2.imshow("Kontrasti Artirilmis Resim", yeni_resim)

# Ekranda kalması için bir tuşa basılmasını bekle
cv2.waitKey(0)
cv2.destroyAllWindows()