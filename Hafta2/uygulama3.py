import cv2
import threading

image = cv2.imread("face.jpg")
if image is None:
    exit("Resim bulunamadı.")

height, width = image.shape[:2]
processed = image.copy()

def process_region(y_start, y_end):
    for y in range(y_start, y_end):
        for x in range(width):
            processed[y, x] = (processed[y, x] // 32) * 32

threads = []
step = height // 4

for i in range(4):
    y_start = i * step
    y_end = height if i == 3 else (i + 1) * step
    t = threading.Thread(target=process_region, args=(y_start, y_end))
    threads.append(t)
    t.start()

for t in threads:
    t.join()

cv2.namedWindow("Sonuc", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Sonuc", 1280, 800)

cv2.imshow("Sonuc", processed)
cv2.waitKey(0)
cv2.destroyAllWindows()