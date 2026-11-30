import numpy as np
import matplotlib.pyplot as plt

def add_noise_and_plot(vector: np.ndarray, noise_ratio: float) -> np.ndarray:
    """
    Vektördeki maksimum genliğe ve gürültü oranına göre rastgele gürültü ekler ve görselleştirir.
    
    Parametreler:
    - vector (np.ndarray): Girdi vektörü
    - noise_ratio (float): [0, 1] aralığında gürültü oranı
    
    Dönüş:
    - noisy_vector (np.ndarray): Gürültü eklenmiş vektör
    """
    # Gürültü oranı aralık kontrolü
    if not (0.0 <= noise_ratio <= 1.0):
        raise ValueError("Gürültü oranı 0 ile 1 arasında olmalıdır!")

    # Vektörün maksimum genliğini belirleme
    max_amplitude = np.max(np.abs(vector))
    if max_amplitude == 0:
        max_amplitude = 1.0

    # Genlik ve gürültü oranına bağlı standart sapma ile rastgele Gauss gürültüsü üretme
    std_dev = max_amplitude * noise_ratio
    noise = np.random.normal(loc=0.0, scale=std_dev, size=vector.shape)

    # Gürültünün vektöre eklenmesi
    noisy_vector = vector + noise

    # Görselleştirme
    plt.figure(figsize=(10, 5))
    plt.plot(vector, label="Orijinal Vektör", color="blue", linewidth=2, alpha=0.7)
    plt.plot(noisy_vector, label=f"Gürültülü Vektör (Oran: {noise_ratio})", color="red", alpha=0.6)
    plt.title(f"Vektöre Gürültü Ekleme (Gürültü Oranı: {noise_ratio})")
    plt.xlabel("İndeks")
    plt.ylabel("Genlik")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    return noisy_vector


# --- Çalıştırma Örneği ---
if __name__ == "__main__":
    # Örnek sinüs vektörü (256 elemanlı)
    t = np.linspace(0, 2 * np.pi, 256)
    sample_vector = 5.0 * np.sin(t)

    # %20 oranında gürültü ekleme (0.2)
    noisy_result = add_noise_and_plot(sample_vector, noise_ratio=0.2)