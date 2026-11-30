import cv2
import numpy as np

# 1. Gürültülü resmi gri tonlamalı olarak oku
# (Kendi gürültülü resminin adını ve yolunu buraya yaz)
resim = cv2.imread('tuzbiber.png', cv2.IMREAD_GRAYSCALE)

if resim is None:
    print("HATA: Resim bulunamadı!")
    exit()

yukseklik, genislik = resim.shape

# 2. 3x3 Ortalama Alma Filtresi (Kernel) Oluşturma
# Her elemanı 1/9 olan 3x3'lük bir matris oluşturuyoruz.
kernel = np.array([[1/9, 1/9, 1/9],
                   [1/9, 1/9, 1/9],
                   [1/9, 1/9, 1/9]])

# Yeni resmi kaydedeceğimiz boş matris
yeni_resim = np.zeros((yukseklik, genislik), dtype=np.uint8)

# 3. PADDING (Çerçeve Ekleme)
# 3x3 bir filtreyi köşelerdeki piksellere uygularken filtrenin yarısı dışarı taşar.
# Bu taşmayı engellemek için resmin dışına 1 piksellik siyah (0) bir çerçeve ekliyoruz.
cerceveli_resim = np.pad(resim, pad_width=1, mode='constant', constant_values=0)

# 4. KONVOLÜSYON İŞLEMİ (Filtreyi resmin üzerinde gezdirme)
for y in range(yukseklik):
    for x in range(genislik):
        
        # Çerçeveli resim üzerinden 3x3'lük o anki alanı kesip alıyoruz
        # Padding yaptığımız için y ve x'e +3 ekliyoruz
        alan = cerceveli_resim[y : y+3, x : x+3]
        
        # Konvolüsyon: Alandaki pikseller ile kernel'i karşılıklı çarp ve topla
        yeni_piksel = np.sum(alan * kernel)
        
        # Çıkan değeri yeni resme tam sayı olarak yaz
        yeni_resim[y, x] = int(yeni_piksel)

# ================= EKSTRA: HAZIR FONKSİYON İLE =================
# Aynı işlemi OpenCV'nin hazır fonksiyonu ile tek satırda yapmak isteseydin:
# hazir_resim = cv2.filter2D(resim, -1, kernel)
# veya doğrudan: hazir_resim = cv2.blur(resim, (3, 3))
# ===============================================================

# 5. Sonuçları Ekranda Gösterme
cv2.namedWindow("1 - Gurultulu Orijinal", cv2.WINDOW_NORMAL)
cv2.namedWindow("2 - 3x3 Ortalama Filtresi (Manuel)", cv2.WINDOW_NORMAL)

cv2.resizeWindow("1 - Gurultulu Orijinal", 600, 400)
cv2.resizeWindow("2 - 3x3 Ortalama Filtresi (Manuel)", 600, 400)

cv2.imshow("1 - Gurultulu Orijinal", resim)
cv2.imshow("2 - 3x3 Ortalama Filtresi (Manuel)", yeni_resim)

cv2.waitKey(0)
cv2.destroyAllWindows()