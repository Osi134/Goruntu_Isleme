import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d, median_filter

# ==========================================
# 1. GÖRSEL: FİLTRELEME ANALİZİ (RESİM 1)
# ==========================================
def plot_filtering_analysis():
    N = 256
    A = 10.0
    f = 8.0  # 8 Hz
    t = np.linspace(0, 1, N)

    # 1. Orijinal Temiz Sinyal
    clean_signal = A * np.sin(2 * np.pi * f * t)

    # 2. Gürültülü Sinyal (Gürültü Oranı: 0.30)
    np.random.seed(42)
    noise = np.random.normal(0, A * 0.30, N)
    noisy_signal = clean_signal + noise

    # 3. Gauss Filtresi (Kernel Size=5, Sigma=1.0)
    gauss_signal = gaussian_filter1d(noisy_signal, sigma=1.0)

    # 4. Medyan Filtresi (Window Size=5)
    median_signal = median_filter(noisy_signal, size=5)

    # Çizim (4 Satır Tek Sütun)
    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(clean_signal, color='blue', linewidth=1.5)
    axes[0].set_title("1. Orijinal Temiz Sinyal (A=10, f=8Hz)", loc='left', fontweight='bold')
    axes[0].grid(True, linestyle=':', alpha=0.6)

    axes[1].plot(noisy_signal, color='red', linewidth=1.5)
    axes[1].set_title("2. Gurultulu Sinyal (Gurultu Orani: 0.30)", loc='left', fontweight='bold')
    axes[1].grid(True, linestyle=':', alpha=0.6)

    axes[2].plot(gauss_signal, color='green', linewidth=1.5)
    axes[2].set_title("3. Gauss Filtresi Uygulanmis Sinyal (Kernel Size=5, Sigma=1.0)", loc='left', fontweight='bold')
    axes[2].grid(True, linestyle=':', alpha=0.6)

    axes[3].plot(median_signal, color='dodgerblue', linewidth=1.5)
    axes[3].set_title("4. Medyan Filtresi Uygulanmis Sinyal (Window Size=5)", loc='left', fontweight='bold')
    axes[3].grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.show()


# ==========================================
# 2. GÖRSEL: DFT VE HARMONİK ANALİZİ (RESİM 2)
# ==========================================
def plot_dft_harmonic_analysis():
    N = 256
    A = 50.0
    k_freq = 4  # Sinüsün tekrarlama sayısı (k=4)
    x = np.arange(N)

    # 1. Gürültüsüz Sinyal ve DFT
    clean_signal = A * np.sin(2 * np.pi * k_freq * x / N)
    clean_harmonics = np.abs(np.fft.fft(clean_signal)[:N // 2]) / N

    # 2. Gürültülü Sinyal ve DFT
    np.random.seed(42)
    noisy_signal = clean_signal + np.random.normal(0, 10.0, N)
    noisy_harmonics = np.abs(np.fft.fft(noisy_signal)[:N // 2]) / N

    k_indices = np.arange(N // 2)

    # Çizim (2x2 Grid)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))

    # Sol Üst: Zaman/Uzam Uzayı Gürültüsüz
    axes[0, 0].plot(x, clean_signal, color='darkblue')
    axes[0, 0].set_title("Zaman/Uzam Uzayı: Gürültüsüz Sinyal (Frekans=4)")
    axes[0, 0].grid(True, linestyle=':', alpha=0.7)

    # Sağ Üst: Frekans Uzayı Gürültüsüz Harmonik
    axes[0, 1].plot(k_indices, clean_harmonics, color='blue', marker='o', markersize=3, linewidth=1)
    axes[0, 1].set_title("Frekans Uzayı: Gürültüsüz Harmonik Vektör")
    axes[0, 1].set_xlabel("Frekans (k)")
    axes[0, 1].set_ylabel("Genlik (Büyüklük)")
    axes[0, 1].grid(True, linestyle=':', alpha=0.7)

    # Sol Alt: Zaman/Uzam Uzayı Gürültülü
    axes[1, 0].plot(x, noisy_signal, color='brown')
    axes[1, 0].set_title("Zaman/Uzam Uzayı: Gürültülü Sinyal")
    axes[1, 0].grid(True, linestyle=':', alpha=0.7)

    # Sağ Alt: Frekans Uzayı Gürültülü Harmonik
    axes[1, 1].plot(k_indices, noisy_harmonics, color='firebrick', marker='o', markersize=3, linewidth=1)
    axes[1, 1].set_title("Frekans Uzayı: Gürültülü Harmonik Vektör")
    axes[1, 1].set_xlabel("Frekans (k)")
    axes[1, 1].set_ylabel("Genlik (Büyüklük)")
    axes[1, 1].grid(True, linestyle=':', alpha=0.7)

    plt.tight_layout()
    plt.show()


# Çalıştırma
if __name__ == "__main__":
    plot_filtering_analysis()      # 1. Resimdeki çıktıyı verir
    plot_dft_harmonic_analysis()   # 2. Resimdeki çıktıyı verir