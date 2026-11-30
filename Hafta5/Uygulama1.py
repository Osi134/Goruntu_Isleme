#renkli bi resimde 3 farklı kanalda histogramını çıkarıcağız

import cv2
import matplotlib.pyplot as plt

# 1. Renkli resmi BGR formatında oku
resim = cv2.imread('renklimanzara.png')

if resim is None:
    print("HATA: Resim bulunamadı!")
    exit()

# 2. Kanal tanımlamaları (OpenCV varsayılan olarak BGR sırasını kullanır)
renkler = ('b', 'g', 'r')
etiketler = ('Mavi Kanal (Blue)', 'Yeşil Kanal (Green)', 'Kırmızı Kanal (Red)')
cizim_renkleri = ('blue', 'green', 'red')

plt.figure(figsize=(10, 6))
plt.title("Renkli Resim 3 Kanal Histogramı")
plt.xlabel("Piksel Parlaklık/Yoğunluk Değeri (0 - 255)")
plt.ylabel("Piksel Sayısı")

# 3. Her kanal için ayrı ayrı histogram hesapla ve grafiğe ekle
for i, (renk_kodu, etiket, cizim_rengi) in enumerate(zip(renkler, etiketler, cizim_renkleri)):
    # cv2.calcHist([resimler], [kanal_indeksi], maske, [bin_sayisi], [deger_araligi])
    hist = cv2.calcHist([resim], [i], None, [256], [0, 256])
    plt.plot(hist, color=cizim_rengi, label=etiket, linewidth=1.5)
    plt.xlim([0, 256])

plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()