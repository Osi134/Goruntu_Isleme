import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d, median_filter

def filter_and_plot_single_window(vector_size=256, amplitude=5.0, noise_ratio=0.3):
    # 1. Temel Sinüs Vektörünü Oluşturma
    t = np.linspace(0, 2 * np.pi, vector_size)
    clean_signal = amplitude * np.sin(t)

    # 2. Vektöre Gauss Gürültüsü Ekleme
    std_dev = amplitude * noise_ratio
    noise = np.random.normal(0, std_dev, vector_size)
    noisy_signal = clean_signal + noise

    # 3. Filtreleme İşlemleri
    # Gauss Filtresi: Sinyal üzerindeki yüksek frekanslı gürültüleri yumuşatır (sigma: pencere genişliği)
    gaussian_cleaned = gaussian_filter1d(noisy_signal, sigma=3)
    
    # Medyan Filtresi: Ani sıçramaları/gürültüleri ortanca değerle değiştirerek temizler (size: pencere boyutu)
    median_cleaned = median_filter(noisy_signal, size=7)

    # 4. Tek Pencerede (Single Window) Subplot ile Görselleştirme
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, sharey=True)
    fig.canvas.manager.set_window_title("Sinyal Filtreleme Karşılaştırması - Tek Pencere")

    # --- Grafik 1: Gürültülü Sinyal ---
    axes[0].plot(noisy_signal, color='red', alpha=0.7, label='Gürültülü Sinyal')
    axes[0].plot(clean_signal, color='black', linestyle='--', alpha=0.6, label='Orijinal Referans')
    axes[0].set_title("1. Gürültülü Sinyal")
    axes[0].grid(True)
    axes[0].legend(loc='upper right')

    # --- Grafik 2: Gauss Filtresi ---
    axes[1].plot(gaussian_cleaned, color='green', linewidth=2, label='Gauss Filtreli')
    axes[1].plot(clean_signal, color='black', linestyle='--', alpha=0.6, label='Orijinal Referans')
    axes[1].set_title("2. Gauss Filtresi ile Temizlenmiş")
    axes[1].grid(True)
    axes[1].legend(loc='upper right')

    # --- Grafik 3: Medyan Filtresi ---
    axes[2].plot(median_cleaned, color='blue', linewidth=2, label='Medyan Filtreli')
    axes[2].plot(clean_signal, color='black', linestyle='--', alpha=0.6, label='Orijinal Referans')
    axes[2].set_title("3. Medyan Filtresi ile Temizlenmiş")
    axes[2].grid(True)
    axes[2].legend(loc='upper right')

    # Genel Eksen Etiketleri
    plt.xlabel("İndeks / Örnek No")
    fig.text(0.04, 0.5, 'Genlik', va='center', rotation='vertical')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    filter_and_plot_single_window(vector_size=256, amplitude=5.0, noise_ratio=0.3)