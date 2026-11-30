import cv2

resim = cv2.imread('tuzbiber.png', cv2.IMREAD_GRAYSCALE)

if resim is None:
    print("Hata: Resim bulunamadı.")
    exit()

#5x5 medyan filtresi uygula
temiz_resim = cv2.medianBlur(resim, 5)


cv2.namedWindow("1 - Tuz ve Biber Gurultusu", cv2.WINDOW_NORMAL)
cv2.namedWindow("2 - 5x5 Medyan Filtresi", cv2.WINDOW_NORMAL)

cv2.resizeWindow("1 - Tuz ve Biber Gurultusu", 600, 400)
cv2.resizeWindow("2 - 5x5 Medyan Filtresi", 600, 400)

cv2.imshow("1 - Tuz ve Biber Gurultusu", resim)
cv2.imshow("2 - 5x5 Medyan Filtresi", temiz_resim)

cv2.waitKey(0)
cv2.destroyAllWindows()