import os
import cv2

# --- 1. AYARLAR ---
IMG_PATH = "deneme_foto.jpeg"  # Orijinal resmin adı
SCREEN_W = 2560               # Ekran genişliği
SCREEN_H = 1600               # Ekran yüksekliği

# Orijinal resmi yükle
image = cv2.imread(IMG_PATH)
if image is None:
    print(f"Hata: '{IMG_PATH}' dosyası bulunamadı!")
    exit()

h, w = image.shape[:2]
print(f"Orijinal Boyut: {w}x{h}\n")

# --- 2. BOYUTLANDIRMA VE KAYDETME ---
scales = {
    "0.25x": 0.25,
    "0.5x":  0.5,
    "2x":    2.0,
    "4x":    4.0
}

saved_files = []

for label, scale in scales.items():
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    # Küçültme için INTER_AREA, büyütme için INTER_CUBIC
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
    
    filename = f"resim_{label}.jpg"
    cv2.imwrite(filename, resized)
    saved_files.append(filename)
    print(f"[{label}] -> {filename} ({new_w}x{new_h}) kaydedildi.")

print("\nKaydetme tamamlandı. Tam ekran önizleme başlatılıyor...")
print("- Sıradaki resme geçmek için herhangi bir tuşa (Space/Enter) basın.")
print("- Çıkmak için 'q' veya 'ESC' tuşuna basın.\n")

# --- 3. TAM EKRAN İNCELEME ---
window_name = "Bozulma Inceleme (Tam Ekran)"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

for file in saved_files:
    img = cv2.imread(file)
    
    # Resmi ekran çözünürlüğüne esneterek piksellerdeki bozulmayı görünür kıl
    fullscreen_preview = cv2.resize(img, (SCREEN_W, SCREEN_H), interpolation=cv2.INTER_NEAREST)

    # Üzerine bilgi etiketi ekle
    label_text = f"{file} | Cozunurluk: {img.shape[1]}x{img.shape[0]}"
    cv2.putText(
        fullscreen_preview, label_text, (50, 70),
        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3, cv2.LINE_AA
    )

    cv2.imshow(window_name, fullscreen_preview)
    
    key = cv2.waitKey(0) & 0xFF
    if key == 27 or key == ord('q'):  # ESC veya Q ile çıkış
        break

cv2.destroyAllWindows()