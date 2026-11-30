import cv2
import numpy as np

# 1. Resmi yükle
image_path = 'hough_cizgili.jpg' # Kendi resim dosya adınızı yazın
image = cv2.imread(image_path)

if image is None:
    print("Resim bulunamadı.")
else:
    # Gri tonlamaya çevir
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 2. Canny Edge Detection (Eşikler düşürüldü)
    edges = cv2.Canny(gray, threshold1=30, threshold2=100)

    # 3. Median Filter
    # Ince çizgilerin silinmemesi için ksize=3 idealdir
    filtered_edges = cv2.medianBlur(edges, 3)

    img_hough = image.copy()
    img_hough_p = image.copy()

    # 4a. Standart Hough Transform (cv2.HoughLines)
    # Hatalı/çapraz doğruları engellemek için threshold oy sayısı 200'e çıkarıldı
    lines = cv2.HoughLines(filtered_edges, 1, np.pi / 180, 200)

    if lines is not None:
        for line in lines:
            rho, theta = line.flatten() # Güvenli boyut düzleme
            a = np.cos(theta)
            b = np.sin(theta)
            x0 = a * rho
            y0 = b * rho
            
            x1 = int(x0 + 1000 * (-b))
            y1 = int(y0 + 1000 * (a))
            x2 = int(x0 - 1000 * (-b))
            y2 = int(y0 - 1000 * (a))
            
            # Kırmızı renkte çiz
            cv2.line(img_hough, (x1, y1), (x2, y2), (0, 0, 255), 2)

    # 4b. Probabilistic Hough Transform (cv2.HoughLinesP)
    # Parametreler bu desen için optimize edildi
    lines_p = cv2.HoughLinesP(filtered_edges, 1, np.pi / 180, threshold=80, minLineLength=40, maxLineGap=5)

    if lines_p is not None:
        for line in lines_p:
            x1, y1, x2, y2 = line.flatten() # Güvenli boyut düzleme
            # Yeşil renkte çiz
            cv2.line(img_hough_p, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # 5. Pencereleri Gösterme (800x800)
    windows = [
        ('Orijinal Resim', image),
        ('Canny Kenarlar + Median Filtre', filtered_edges),
        ('Standart Hough Transform (Kirmizi)', img_hough),
        ('Probabilistic Hough Transform (Yesil)', img_hough_p)
    ]

    for win_name, img in windows:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 800, 800)
        cv2.imshow(win_name, img)

    cv2.waitKey(0)
    cv2.destroyAllWindows()