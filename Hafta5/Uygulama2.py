import cv2
import matplotlib.pyplot as plt

# 1. Resmi oku
resim = cv2.imread("renklimanzara.png")

if resim is None:
    print("HATA: Resim bulunamadı!")
    exit()

# 2. Her renk kanalı için 256 elemanlı, içi sıfır dolu sayaç listeleri oluşturuyoruz
# (0'dan 255'e kadar olan her parlaklık değeri için bir kutucuk)
mavi_hist = [0] * 256
yesil_hist = [0] * 256
kirmizi_hist = [0] * 256

# 3. İki içi içe for döngüsüyle resmin tüm piksellerini tek tek geziyoruz
for satir in resim:
    for piksel in satir:
        b = piksel[0]  # Mavi değer (0-255)
        g = piksel[1]  # Yeşil değer (0-255)
        r = piksel[2]  # Kırmızı değer (0-255)

        # Okunan değer hangi sayıysa, o sayaç kutusunu 1 artırıyoruz
        mavi_hist[b] += 1
        yesil_hist[g] += 1
        kirmizi_hist[r] += 1

# 4. Hazırladığımız 256'şar elemanlı listeleri grafiğe döküyoruz
plt.figure(figsize=(10, 6))
plt.title("En Sade Mantıkla (For Döngülü) 3 Kanal Histogramı")
plt.xlabel("Piksel Değeri (0 - 255)")
plt.ylabel("Piksel Sayısı")

plt.plot(mavi_hist, color="blue", label="Mavi Kanal")
plt.plot(yesil_hist, color="green", label="Yeşil Kanal")
plt.plot(kirmizi_hist, color="red", label="Kırmızı Kanal")

plt.xlim([0, 256])
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.show()

#bu kod 3 farklı kanal için ayrı ayrı histogram hesaplıyor ama daha rahat
#karşılaştırmak için aynı grafikde gösteriyor