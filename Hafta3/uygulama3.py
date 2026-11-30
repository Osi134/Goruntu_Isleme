import cv2
import numpy as np

# 1. Resmi Oku ve Küçült (Döngüler saatler sürmesin diye test amaçlı küçültüyoruz)
resim = cv2.imread('dusukkontrast2.jpg', cv2.IMREAD_GRAYSCALE)
resim = cv2.resize(resim, (800, 600)) 
yukseklik, genislik = resim.shape

# Izgara (Grid) Ayarları
grid_y, grid_x = 8, 8
kutu_h = yukseklik // grid_y
kutu_w = genislik // grid_x
kirpma_siniri = int((kutu_h * kutu_w) / 256 * 3) # Ortalama pikselin 3 katı

# Her kutunun dönüşüm kurallarını tutacak boş harita
haritalar = np.zeros((grid_y, grid_x, 256))

# ================= 1. ADIM: KUTULARIN HESAPLANMASI =================
for i in range(grid_y):
    for j in range(grid_x):
        
        # Kutuyu resmin içinden kesip al
        kutu = resim[i*kutu_h : (i+1)*kutu_h, j*kutu_w : (j+1)*kutu_w]
        
        # A) Histogram Çıkar (Döngü ile)
        hist = [0] * 256
        for y in range(kutu_h):
            for x in range(kutu_w):
                hist[kutu[y, x]] += 1
                
        # B) Kırpma (Clipping) ve Dağıtma
        tasan_pikseller = 0
        for b in range(256):
            if hist[b] > kirpma_siniri:
                tasan_pikseller += (hist[b] - kirpma_siniri)
                hist[b] = kirpma_siniri
                
        dagitilacak = tasan_pikseller / 256
        
        # C) Kümülatif Toplam (CDF) Hesaplama
        toplam = 0
        for b in range(256):
            hist[b] += dagitilacak
            toplam += hist[b]
            haritalar[i, j, b] = (toplam / (kutu_h * kutu_w)) * 255

# ================= 2. ADIM: YENİ RESMİ ÇİZME (İnterpolasyon) =================
yeni_resim = np.zeros((yukseklik, genislik), dtype=np.uint8)

for y in range(yukseklik):
    for x in range(genislik):
        piksel = resim[y, x]
        
        # Pikselin hangi kutuya düştüğünü bul
        fy = (y - kutu_h / 2) / kutu_h
        fx = (x - kutu_w / 2) / kutu_w
        
        # Kenarlardan taşmayı önlemek için sınırlandır
        i1 = max(0, min(grid_y - 1, int(fy)))
        j1 = max(0, min(grid_x - 1, int(fx)))
        i2 = max(0, min(grid_y - 1, i1 + 1))
        j2 = max(0, min(grid_x - 1, j1 + 1))
        
        # Uzaklık oranları (0.0 ile 1.0 arası)
        ry = fy - int(fy) if fy >= 0 else 0
        rx = fx - int(fx) if fx >= 0 else 0
        
        # En yakın 4 kutunun bu piksel için önerdiği değerleri al
        sol_ust = haritalar[i1, j1, piksel]
        sag_ust = haritalar[i1, j2, piksel]
        sol_alt = haritalar[i2, j1, piksel]
        sag_alt = haritalar[i2, j2, piksel]
        
        # Değerleri mesafeye göre harmanla (Yumuşak Geçiş)
        ust_gecis = sol_ust * (1 - rx) + sag_ust * rx
        alt_gecis = sol_alt * (1 - rx) + sag_alt * rx
        son_deger = ust_gecis * (1 - ry) + alt_gecis * ry
        
        yeni_resim[y, x] = int(son_deger)

# ================= SONUÇ =================
cv2.imshow("Orijinal", resim)
cv2.imshow("Sade Manuel CLAHE", yeni_resim)
cv2.waitKey(0)
cv2.destroyAllWindows()