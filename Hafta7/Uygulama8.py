import cv2
import numpy as np
import matplotlib.pyplot as plt

def add_gaussian_noise(image: np.ndarray, sigma: float = 25.0) -> np.ndarray:
    """
    Görüntüye Gauss gürültüsü ekler.
    
    Parametreler:
    - image: Girdi görüntüsü
    - sigma: Gürültünün standart sapması (gürültü kuvveti)
    """
    gaussian_noise = np.random.normal(0, sigma, image.shape)
    noisy_image = image.astype(np.float32) + gaussian_noise
    return np.clip(noisy_image, 0, 255).astype(np.uint8)


def add_salt_and_pepper_noise(image: np.ndarray, ratio: float = 0.05) -> np.ndarray:
    """
    Görüntüye Tuz-Biber (Salt and Pepper) gürültüsü ekler.
    
    Parametreler:
    - image: Girdi görüntüsü
    - ratio: Toplam bozulacak piksel oranı [0.0, 1.0]
    """
    noisy_image = image.copy()
    random_matrix = np.random.rand(*image.shape[:2])
    
    # Biber (Siyah - 0) pikseller
    noisy_image[random_matrix < (ratio / 2)] = 0
    # Tuz (Beyaz - 255) pikseller
    noisy_image[random_matrix > (1 - ratio / 2)] = 255
    
    return noisy_image


def compute_2d_dft_harmonics(image: np.ndarray) -> np.ndarray:
    """
    2D DFT uygulayarak merkeze kaydırılmış harmonik genlik matrisini döndürür.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    dft_2d = np.fft.fft2(gray)
    dft_shift = np.fft.fftshift(dft_2d)
    harmonics = np.abs(dft_shift) / gray.size
    return harmonics


def compare_noise_and_harmonics(image_path: str):
    # Orijinal görüntüyü gri tonda okuma
    original_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if original_img is None:
        raise FileNotFoundError(f"Resim bulunamadı: {image_path}")

    # Gürültü ekleme
    gaussian_img = add_gaussian_noise(original_img, sigma=30.0)
    sp_img = add_salt_and_pepper_noise(original_img, ratio=0.08)

    # Harmonik matrislerini hesaplama
    orig_harm = compute_2d_dft_harmonics(original_img)
    gauss_harm = compute_2d_dft_harmonics(gaussian_img)
    sp_harm = compute_2d_dft_harmonics(sp_img)

    # Görselleştirme (2x3 Grid)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    # --- 1. Satır: Görüntüler (Uzam Uzayı) ---
    axes[0, 0].imshow(original_img, cmap='gray')
    axes[0, 0].set_title("Orijinal Görüntü")
    axes[0, 0].axis('off')

    axes[0, 1].imshow(gaussian_img, cmap='gray')
    axes[0, 1].set_title("Gauss Gürültülü ($\sigma=30$)")
    axes[0, 1].axis('off')

    axes[0, 2].imshow(sp_img, cmap='gray')
    axes[0, 2].set_title("Salt & Pepper Gürültülü (Oran=%8)")
    axes[0, 2].axis('off')

    # --- 2. Satır: 2D Harmonik Spektrumları (Frekans Uzayı - Log Ölçekli) ---
    axes[1, 0].imshow(np.log(1 + orig_harm), cmap='jet')
    axes[1, 0].set_title("Orijinal Harmonik Matrisi")
    axes[1, 0].axis('off')

    axes[1, 1].imshow(np.log(1 + gauss_harm), cmap='jet')
    axes[1, 1].set_title("Gauss Harmonik Matrisi")
    axes[1, 1].axis('off')

    axes[1, 2].imshow(np.log(1 + sp_harm), cmap='jet')
    axes[1, 2].set_title("Salt & Pepper Harmonik Matrisi")
    axes[1, 2].axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    compare_noise_and_harmonics("resim.jpg")