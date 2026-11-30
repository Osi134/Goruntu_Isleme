import cv2
import numpy as np

def adim1_gauss_gurultu_bastirma(resim):
    """5x5 boyutunda standart bir Gauss çekirdeği oluşturur ve resme uygular."""
    # 5x5 Gaussian Kernel (Standart sapma ~1.4)
    kernel = np.array([[2,  4,  5,  4,  2],
                       [4,  9, 12,  9,  4],
                       [5, 12, 15, 12,  5],
                       [4,  9, 12,  9,  4],
                       [2,  4,  5,  4,  2]], dtype=np.float32) / 159.0
    
    # Sadece matris çarpımını hızlı yapmak için filter2D kullanıyoruz
    yumusatilmis = cv2.filter2D(resim, -1, kernel)
    return yumusatilmis

def adim2_sobel_gradyan_hesaplama(resim):
    """Sobel filtreleri ile kenar şiddetini (büyüklük) ve yönünü (açı) hesaplar."""
    Kx = np.array([[-1, 0, 1], 
                   [-2, 0, 2], 
                   [-1, 0, 1]], dtype=np.float32)
    
    Ky = np.array([[-1, -2, -1], 
                   [ 0,  0,  0], 
                   [ 1,  2,  1]], dtype=np.float32)
    
    Ix = cv2.filter2D(resim, cv2.CV_64F, Kx)
    Iy = cv2.filter2D(resim, cv2.CV_64F, Ky)
    
    # Pisagor ile toplam şiddeti bul: G = kök(Ix^2 + Iy^2)
    gradyan_siddeti = np.hypot(Ix, Iy)
    gradyan_siddeti = gradyan_siddeti / gradyan_siddeti.max() * 255.0
    
    # Arc tanjant ile açıyı (yönü) bul ve radyanı dereceye çevir
    aci = np.arctan2(Iy, Ix)
    aci_derece = np.rad2deg(aci)
    aci_derece[aci_derece < 0] += 180 # Açıları 0-180 arasına sıkıştır
    
    return gradyan_siddeti, aci_derece

def adim3_non_max_suppression(siddet, aci):
    """Kalın kenar çizgilerini tarayıp sadece tepe noktasını koruyarak çizgiyi inceltir."""
    satir, sutun = siddet.shape
    inceltilmis_resim = np.zeros((satir, sutun), dtype=np.float32)
    
    for i in range(1, satir - 1):
        for j in range(1, sutun - 1):
            q = 255
            r = 255
            mevcut_aci = aci[i, j]
            
            # Açı 0 Derece (Yatay kenar, dikey komşulara bakılır)
            if (0 <= mevcut_aci < 22.5) or (157.5 <= mevcut_aci <= 180):
                q = siddet[i, j+1]
                r = siddet[i, j-1]
            # Açı 45 Derece (Çapraz komşulara bakılır)
            elif (22.5 <= mevcut_aci < 67.5):
                q = siddet[i+1, j-1]
                r = siddet[i-1, j+1]
            # Açı 90 Derece (Dikey kenar, yatay komşulara bakılır)
            elif (67.5 <= mevcut_aci < 112.5):
                q = siddet[i+1, j]
                r = siddet[i-1, j]
            # Açı 135 Derece (Diğer çapraz komşulara bakılır)
            elif (112.5 <= mevcut_aci < 157.5):
                q = siddet[i-1, j-1]
                r = siddet[i+1, j+1]

            # Mevcut piksel, komşularından büyük veya eşitse koru, değilse sil (0 yap)
            if (siddet[i, j] >= q) and (siddet[i, j] >= r):
                inceltilmis_resim[i, j] = siddet[i, j]
            else:
                inceltilmis_resim[i, j] = 0
                
    return inceltilmis_resim

def adim4_histerezis_esikleme(resim, alt_esik, ust_esik):
    """Zayıf ve güçlü kenarları tespit eder, zayıf olanları bağlantısına göre tutar veya siler."""
    satir, sutun = resim.shape
    sonuc = np.zeros((satir, sutun), dtype=np.uint8)
    
    zayif_piksel_degeri = 75
    Guclu_piksel_degeri = 255
    
    # Eşik değerlerine göre piksellerin konumlarını bul
    guclu_i, guclu_j = np.where(resim >= ust_esik)
    zayif_i, zayif_j = np.where((resim <= ust_esik) & (resim >= alt_esik))
    
    # Güçlüleri beyaz, zayıfları gri yap
    sonuc[guclu_i, guclu_j] = Guclu_piksel_degeri
    sonuc[zayif_i, zayif_j] = zayif_piksel_degeri
    
    # Zayıf piksellerin etrafında (8 komşusunda) güçlü piksel varsa onu da güçlü (255) yap
    for i in range(1, satir - 1):
        for j in range(1, sutun - 1):
            if sonuc[i, j] == zayif_piksel_degeri:
                if ((sonuc[i+1, j-1] == Guclu_piksel_degeri) or 
                    (sonuc[i+1, j] == Guclu_piksel_degeri) or 
                    (sonuc[i+1, j+1] == Guclu_piksel_degeri) or 
                    (sonuc[i, j-1] == Guclu_piksel_degeri) or 
                    (sonuc[i, j+1] == Guclu_piksel_degeri) or 
                    (sonuc[i-1, j-1] == Guclu_piksel_degeri) or 
                    (sonuc[i-1, j] == Guclu_piksel_degeri) or 
                    (sonuc[i-1, j+1] == Guclu_piksel_degeri)):
                    sonuc[i, j] = Guclu_piksel_degeri
                else:
                    # Hiçbir güçlü piksele bağlı değilse çöpe at
                    sonuc[i, j] = 0
                    
    return sonuc

# ==========================================
# ANA ÇALIŞTIRMA BÖLÜMÜ
# ==========================================
if __name__ == "__main__":
    # Resmi oku (Kendi resim yolunuzu yazın)
    orijinal = cv2.imread("kenarliresim.png", cv2.IMREAD_GRAYSCALE)
    if orijinal is None:
        exit("Resim bulunamadı!")
        
    # Kodun for döngüleri (Adım 3 ve 4) yüzünden donmaması için boyutu makul tutuyoruz
    resim = cv2.resize(orijinal, (400, 300))

    # Canny Adımlarını Sırayla Çalıştır
    adim1 = adim1_gauss_gurultu_bastirma(resim)
    siddet, aci = adim2_sobel_gradyan_hesaplama(adim1)
    adim3 = adim3_non_max_suppression(siddet, aci)
    
    # Alt ve Üst Eşik Değerlerini Ver (Örn: 50 ve 150)
    final_canny = adim4_histerezis_esikleme(adim3, 50, 150)

    # Sonuçları Göster
    cv2.imshow("1. Gauss Filtresi", np.uint8(adim1))
    cv2.imshow("2. Sobel Siddeti (G)", np.uint8(siddet))
    cv2.imshow("3. Non-Max Suppression (Incelmis)", np.uint8(adim3))
    cv2.imshow("4. Histerezis (Final Canny)", final_canny)

    cv2.waitKey(0)
    cv2.destroyAllWindows()