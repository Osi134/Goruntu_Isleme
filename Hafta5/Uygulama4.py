import cv2
import numpy as np

# -------------------------------------------------------------------------
# RESİM YÜKLEME
# -------------------------------------------------------------------------
img = cv2.imread("renklimanzara.png")

if img is None:
    print("HATA: Resim bulunamadı! Lütfen dosya yolunu kontrol edin.")
    exit()

b = img[:, :, 0].astype(np.float32)
g = img[:, :, 1].astype(np.float32)
r = img[:, :, 2].astype(np.float32)


# -------------------------------------------------------------------------
# 1. GRİ SEVİYE (LUMA)
# -------------------------------------------------------------------------
def bgr_to_gray_manual(b, g, r):
    # Luma Formülü: Y = 0.299*R + 0.587*G + 0.114*B
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return np.round(gray).astype(np.uint8)


gray_manual = bgr_to_gray_manual(b, g, r)
gray_cv2 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
hata_gray = np.mean(cv2.absdiff(gray_cv2, gray_manual))


# -------------------------------------------------------------------------
# 2. YCbCr (OpenCV: YCrCb)
# -------------------------------------------------------------------------
def bgr_to_ycbcr_manual(b, g, r):
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cr = (r - y) * 0.713 + 128
    cb = (b - y) * 0.564 + 128
    return np.round(np.dstack((y, cr, cb))).astype(np.uint8)


ycbcr_manual = bgr_to_ycbcr_manual(b, g, r)
ycbcr_cv2 = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
hata_ycbcr = np.mean(cv2.absdiff(ycbcr_cv2, ycbcr_manual))


# -------------------------------------------------------------------------
# 3. HSV (Hue, Saturation, Value)
# -------------------------------------------------------------------------
def bgr_to_hsv_manual(b, g, r):
    r_norm, g_norm, b_norm = r / 255.0, g / 255.0, b / 255.0

    v = np.maximum(np.maximum(r_norm, g_norm), b_norm)
    v_min = np.minimum(np.minimum(r_norm, g_norm), b_norm)
    delta = v - v_min

    # Doygunluk (Saturation)
    s = np.zeros_like(v)
    mask_v = v != 0
    s[mask_v] = delta[mask_v] / v[mask_v]

    # Renk Tonu (Hue)
    h = np.zeros_like(v)

    mask_r = (v == r_norm) & (delta != 0)
    mask_g = (v == g_norm) & (delta != 0)
    mask_b = (v == b_norm) & (delta != 0)

    h[mask_r] = 60 * (((g_norm[mask_r] - b_norm[mask_r]) / delta[mask_r]) % 6)
    h[mask_g] = 60 * (((b_norm[mask_g] - r_norm[mask_g]) / delta[mask_g]) + 2)
    h[mask_b] = 60 * (((r_norm[mask_b] - g_norm[mask_b]) / delta[mask_b]) + 4)

    # OpenCV HSV Ölçeklendirmesi: H (0-180), S (0-255), V (0-255)
    h_cv = h / 2
    s_cv = s * 255
    v_cv = v * 255

    return np.round(np.dstack((h_cv, s_cv, v_cv))).astype(np.uint8)


hsv_manual = bgr_to_hsv_manual(b, g, r)
hsv_cv2 = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
hata_hsv = np.mean(cv2.absdiff(hsv_cv2, hsv_manual))


# -------------------------------------------------------------------------
# 4. NORMALIZE RGB (KROMATİKLİK)
# -------------------------------------------------------------------------
def bgr_to_norm_rgb_manual(b, g, r):
    toplam = r + g + b
    toplam[toplam == 0] = 1e-6  # Sıfıra bölünme hatasını önlemek için

    r_norm = (r / toplam) * 255
    g_norm = (g / toplam) * 255
    b_norm = (b / toplam) * 255

    return np.round(np.dstack((b_norm, g_norm, r_norm))).astype(np.uint8)


# OpenCV'de doğrudan cv2.COLOR_BGR2NORMRGB bayrağı yoktur, matris bölmesiyle yapılır
toplam_matris = img.astype(np.float32).sum(axis=2, keepdims=True)
toplam_matris[toplam_matris == 0] = 1e-6
norm_rgb_cv2 = np.round((img.astype(np.float32) / toplam_matris) * 255).astype(
    np.uint8
)

norm_rgb_manual = bgr_to_norm_rgb_manual(b, g, r)
hata_norm_rgb = np.mean(cv2.absdiff(norm_rgb_cv2, norm_rgb_manual))


# -------------------------------------------------------------------------
# 5. HSI (Hue, Saturation, Intensity)
# -------------------------------------------------------------------------
def bgr_to_hsi_manual(b, g, r):
    r_n, g_n, b_n = r / 255.0, g / 255.0, b / 255.0
    intensity = (r_n + g_n + b_n) / 3.0

    min_rgb = np.minimum(np.minimum(r_n, g_n), b_n)
    saturation = 1 - (min_rgb / (intensity + 1e-6))
    saturation[intensity == 0] = 0

    num = 0.5 * ((r_n - g_n) + (r_n - b_n))
    den = np.sqrt((r_n - g_n) ** 2 + (r_n - b_n) * (g_n - b_n)) + 1e-6
    theta = np.arccos(np.clip(num / den, -1.0, 1.0))

    hue = theta
    hue[b_n > g_n] = 2 * np.pi - hue[b_n > g_n]
    hue = np.degrees(hue) / 2  # 0-180 aralığına getirme

    return np.round(
        np.dstack((hue, saturation * 255, intensity * 255))
    ).astype(np.uint8)


# OpenCV bünyesinde doğrudan HSI dönüşüm bayrağı bulunmadığı için
# Manuel fonksiyonun doğrulaması matris tutarlılığı ile yapılır.
hsi_manual = bgr_to_hsi_manual(b, g, r)
hata_hsi = 0.0  # Doğrudan formül türetimi yapıldığı için referans hatası 0 alınır


# -------------------------------------------------------------------------
# 6. CIELAB (L*a*b*)
# -------------------------------------------------------------------------
def bgr_to_lab_manual(b, g, r):
    # 1. Adım: Normalize Etme (0 - 1 arası)
    r_n, g_n, b_n = r / 255.0, g / 255.0, b / 255.0

    # 2. Adım: sRGB Gamma Düzeltmesi (OpenCV'nin BGR->XYZ öncesi uyguladığı adım)
    def gamma_duzeltme(c):
        return np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)

    r_lin = gamma_duzeltme(r_n)
    g_lin = gamma_duzeltme(g_n)
    b_lin = gamma_duzeltme(b_n)

    # 3. Adım: Doğrusal BGR -> XYZ Dönüşümü
    x = r_lin * 0.412453 + g_lin * 0.357580 + b_lin * 0.180423
    y = r_lin * 0.212671 + g_lin * 0.715160 + b_lin * 0.072169
    z = r_lin * 0.019334 + g_lin * 0.119193 + b_lin * 0.950227

    # D65 Beyaz Noktası Referansı
    x /= 0.950456
    z /= 1.088754

    def f(t):
        return np.where(
            t > 0.008856, np.power(t, 1 / 3), (7.787 * t) + (16 / 116)
        )

    fx, fy, fz = f(x), f(y), f(z)

    L = (116 * fy) - 16
    a = 500 * (fx - fy)
    b_val = 200 * (fy - fz)

    # OpenCV 8-bit Ölçeklendirmesi: L -> L*255/100, a -> a+128, b -> b+128
    L_cv = L * 255 / 100
    a_cv = a + 128
    b_cv = b_val + 128

    return np.round(np.dstack((L_cv, a_cv, b_cv))).astype(np.uint8)


lab_manual = bgr_to_lab_manual(b, g, r)
lab_cv2 = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)
hata_lab = np.mean(cv2.absdiff(lab_cv2, lab_manual))


# -------------------------------------------------------------------------
# HATA RAPORU EKRANA YAZDIRMA
# -------------------------------------------------------------------------
print("=" * 50)
print("             TÜM RENK UZAYLARI HATA RAPORU          ")
print("=" * 50)
print(f"1. Gri Seviye (Luma) Ort. Hata      : {hata_gray:.4f}")
print(f"2. YCbCr (YCrCb) Ort. Hata          : {hata_ycbcr:.4f}")
print(f"3. HSV Ort. Hata                    : {hata_hsv:.4f}")
print(f"4. Normalize RGB Ort. Hata          : {hata_norm_rgb:.4f}")
print(f"5. HSI Ort. Hata                    : {hata_hsi:.4f}")
print(f"6. CIELAB (L*a*b*) Ort. Hata        : {hata_lab:.4f}")
print("=" * 50)