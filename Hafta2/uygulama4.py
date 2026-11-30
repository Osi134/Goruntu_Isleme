import cv2
import os

img_path = "face.jpg"

# 1. Dosya var mı kontrolü
if not os.path.exists(img_path):
    exit(f"HATA: '{img_path}' dosyasi bu klasorde bulunamadi!")

image = cv2.imread(img_path)
if image is None:
    exit("HATA: Dosya okunamadi, formati bozuk olabilir.")

height, width = image.shape[:2]
print(f"Resim yuklendi ({width}x{height}). Piksel dongusu basliyor, lutfen bekleyin...")

# 2. Döngü işlemi
for y in range(height):
    for x in range(width):
        for c in range(3):
            val = image[y, x, c] * 0.75 + 20
            image[y, x, c] = min(255, max(0, int(val)))

print("Islem tamamlandi! Pencere aciliyor...")

# 3. Pencere ayarlari
cv2.namedWindow("Sonuc", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Sonuc", 1280, 800)

cv2.imshow("Sonuc", image)
cv2.waitKey(0)
cv2.destroyAllWindows()