import cv2

image = cv2.imread("face.jpg")
if image is None:
    exit("Resim bulunamadı.")

height, width = image.shape[:2]
processed = image.copy()

for y in range(height):
    for x in range(width):
        processed[y, x] = (processed[y, x] // 32) * 32

# Pencereyi ayarlanabilir yap ve ekrana sığacak makul bir boyut ver
cv2.namedWindow("Sonuc", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Sonuc", 1280, 800)  # İsteğe göre pencere boyutunu değiştirebilir veya köşesinden fareyle çekebilirsiniz

cv2.imshow("Sonuc", processed)
cv2.waitKey(0)
cv2.destroyAllWindows()