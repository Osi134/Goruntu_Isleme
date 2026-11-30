import cv2
import numpy as np

# 1. Resmi gri tonlamalı olarak oku (Kendi resim yolunu buraya yaz)
resim = cv2.imread('kenarliresim.png', cv2.IMREAD_GRAYSCALE)

if resim is None:
    print("HATA: Resim bulunamadı!")
    exit()

# 2. Ön İşleme: Görüntüyü Gauss Filtresi ile hafif yumuşat
# (3, 3) maske boyutu, 0 ise standart sapmadır (OpenCV otomatik hesaplar)
yumusatilmis_resim = cv2.GaussianBlur(resim, (3, 3), 0)

# 3. Çekirdek (Kernel) Matrisi Tanımlama
# KODUN EVRENSEL KISMI: Sadece buradaki sayıları değiştirerek dilediğin 
# 3x3, 5x5 veya farklı boyuttaki matrisi test edebilirsin.
# Aşağıdaki matris: Prewitt Dikey Kenar Bulma Filtresi
kernel = np.array([[-1,  0,  1],
                   [-1,  0,  1],
                   [-1,  0,  1]], dtype=np.float32)

# 4. Hazır Fonksiyon ile Konvolüsyon İşlemi
# filter2D fonksiyonu resimdeki pikselleri taşma hatalarından koruyarak (clipping yaparak) anında hesaplar.
# "-1" parametresi, çıktı resminin giriş resmiyle aynı derinlikte (uint8) kalmasını sağlar.
sonuc_resmi = cv2.filter2D(yumusatilmis_resim, -1, kernel)

# 5. Pencereleri Ayarlanabilir (WINDOW_NORMAL) Olarak Oluştur ve Göster
cv2.namedWindow("1 - Orijinal Resim", cv2.WINDOW_NORMAL)
cv2.namedWindow("2 - Gauss Yumusatma", cv2.WINDOW_NORMAL)
cv2.namedWindow("3 - Prewitt (Ozel Kernel) Sonucu", cv2.WINDOW_NORMAL)

# Pencereler açıldığında ekrana sığması için başlangıç boyutları veriyoruz
cv2.resizeWindow("1 - Orijinal Resim", 500, 400)
cv2.resizeWindow("2 - Gauss Yumusatma", 500, 400)
cv2.resizeWindow("3 - Prewitt (Ozel Kernel) Sonucu", 500, 400)

cv2.imshow("1 - Orijinal Resim", resim)
cv2.imshow("2 - Gauss Yumusatma", yumusatilmis_resim)
cv2.imshow("3 - Prewitt (Ozel Kernel) Sonucu", sonuc_resmi)

cv2.waitKey(0)
cv2.destroyAllWindows()