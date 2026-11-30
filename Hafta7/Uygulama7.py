import cv2
import numpy as np
import matplotlib.pyplot as plt

def compute_2d_dft_harmonics(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Girdi olarak verilen resim matrisi üzerinde 2D DFT uygulayarak 
    harmonik genlik matrisini (spektrumunu) hesaplar ve döndürür.
    
    Parametre:
    - image (np.ndarray): Yüklenmiş resim matrisi
    
    Dönüş:
    - harmonics_magnitude (np.ndarray): Merkeze kaydırılmış harmonik genlik matrisi
    - dft_shift (np.ndarray): Karmaşık 2D DFT katsayıları
    """
    # Renkli resim verilmişse gri seviyeye dönüştürülür
    if len(image.shape) == 3:
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray_image = image.copy()

    # 1. 2D DFT (FFT) Hesabı
    dft_2d = np.fft.fft2(gray_image)

    # 2. Alçak frekansları (0 Hz) merkeze kaydırma
    dft_shift = np.fft.fftshift(dft_2d)

    # 3. Harmonik Genlik Matrisinin Hesaplanması
    harmonics_magnitude = np.abs(dft_shift) / gray_image.size

    return harmonics_magnitude, dft_shift


def visualize_2d_dft(image_path: str):
    """
    Belirtilen yoldaki resmi okur, 2D DFT harmonik analizini yapar ve görselleştirir.
    """
    # Resmi gri seviyede okuma
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    if image is None:
        raise FileNotFoundError(f"Resim dosyası bulunamadı veya yüklenemedi: {image_path}")

    # 2D DFT Fonksiyonunu Çağırma
    harmonics, _ = compute_2d_dft_harmonics(image)

    # Frekans detaylarını ekranda daha belirgin göstermek için logaritmik ölçekleme
    log_harmonics = np.log(1 + harmonics)

    # Görselleştirme
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(image, cmap='gray')
    axes[0].set_title("Orijinal Resim (Uzam Uzayı)")
    axes[0].axis('off')

    axes[1].imshow(log_harmonics, cmap='jet')
    axes[1].set_title("2D Harmonik Spektrumu (Frekans Uzayı)")
    axes[1].axis('off')

    plt.tight_layout()
    plt.show()


# --- Çalıştırma ---
if __name__ == "__main__":
    # Test etmek istediğiniz gerçek resminizin dosya yolunu buraya yazın
    resim_yolu = "resim.jpg"
    visualize_2d_dft(resim_yolu)