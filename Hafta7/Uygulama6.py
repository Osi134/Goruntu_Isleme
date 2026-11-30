import numpy as np
import matplotlib.pyplot as plt

def frequency_filter(vector: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Belirli bir eşik değerin altında kalan harmonikleri filtreler ve 
    Ters DFT (IFFT) ile zaman uzayındaki temizlenmiş sinyali geri döndürür.
    
    Parametreler:
    - vector (np.ndarray): Girdi sinyali (Gürültülü)
    - threshold (float): Harmonik genliği eşik değeri (Bu değerin altı sıfırlanır)
    
    Dönüş:
    - filtered_signal (np.ndarray): Zaman uzayında filtrelenmiş sinyal
    - original_harmonics (np.ndarray): Orijinal harmonik genlikleri
    - filtered_harmonics (np.ndarray): Filtrelenmiş harmonik genlikleri
    """
    N = len(vector)
    
    # 1. DFT ile Frekans Uzayına Geçiş (Karmaşık Fourier Katsayıları)
    dft_coeffs = np.fft.fft(vector)
    
    # Harmonik genliklerinin hesaplanması (Normalize edilmiş tek taraflı spektrum)
    original_harmonics = np.abs(dft_coeffs[:N // 2]) / N
    original_harmonics[1:] *= 2

    # 2. Eşik Değerine Göre Filtreleme (Maskeleme)
    # Eşik değerini karmaşık katsayılar ölçeğine uyarlama
    threshold_scaled = (threshold * N) / 2
    
    dft_filtered = dft_coeffs.copy()
    # Eşik değerinin altında kalan tüm frekans bileşenlerini sıfırla
    dft_filtered[np.abs(dft_coeffs) < threshold_scaled] = 0

    # Filtrelenmiş harmoniklerin hesaplanması
    filtered_harmonics = np.abs(dft_filtered[:N // 2]) / N
    filtered_harmonics[1:] *= 2

    # 3. Ters DFT (IFFT) ile Zaman Uzayına Geri Dönüş
    filtered_signal = np.fft.ifft(dft_filtered).real

    return filtered_signal, original_harmonics, filtered_harmonics


# --- TEST SENARYOSU ---
if __name__ == "__main__":
    # Parametreler
    N = 512               # Vektör boyutu (2^9)
    sample_rate = 500.0   # Örnekleme frekansı (Hz)
    t = np.arange(N) / sample_rate
    freqs = np.fft.fftfreq(N, d=1.0 / sample_rate)[:N // 2]

    # Sinyal 1: f = 50 Hz, A = 12
    # Sinyal 2: f = 30 Hz, A = 5
    # Gürültü Eklenmiş Toplam Sinyal
    np.random.seed(42)
    clean_signal = 12.0 * np.sin(2 * np.pi * 50 * t) + 5.0 * np.sin(2 * np.pi * 30 * t)
    noise = np.random.normal(0, 3.5, N)
    noisy_signal = clean_signal + noise

    # Frekans Filtresinin Uygulanması
    # Eşik Değeri = 3.0 (Genliği 3'ün altında kalan tüm gürültü harmonikleri sıfırlanır)
    threshold_value = 3.0
    reconstructed_signal, orig_harm, filt_harm = frequency_filter(noisy_signal, threshold=threshold_value)

    # --- Görselleştirme ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    # 1. Sol Üst: Gürültülü Sinyal (Zaman Uzayı)
    axes[0, 0].plot(t, noisy_signal, color='red', alpha=0.7, label='Gürültülü Sinyal')
    axes[0, 0].plot(t, clean_signal, color='black', linestyle='--', alpha=0.5, label='Orijinal Referans')
    axes[0, 0].set_title("1. Gürültülü Girdi Sinyali (Zaman Uzayı)")
    axes[0, 0].set_ylabel("Genlik")
    axes[0, 0].grid(True, linestyle=':', alpha=0.7)
    axes[0, 0].legend(loc='upper right')

    # 2. Sağ Üst: Filtrelenmemiş Harmonik Spektrumu
    axes[0, 1].plot(freqs, orig_harm, color='red', linewidth=1.2)
    axes[0, 1].axhline(y=threshold_value, color='black', linestyle='--', label=f'Eşik = {threshold_value}')
    axes[0, 1].set_title("2. Orijinal Harmonik Vektörü (Frekans Uzayı)")
    axes[0, 1].set_ylabel("Genlik")
    axes[0, 1].grid(True, linestyle=':', alpha=0.7)
    axes[0, 1].legend(loc='upper right')

    # 3. Sol Alt: Filtrelenmiş ve Yeniden Üretilmiş Sinyal (Zaman Uzayı)
    axes[1, 0].plot(t, reconstructed_signal, color='blue', linewidth=1.5, label='Filtrelenmiş Sinyal (IFFT)')
    axes[1, 0].plot(t, clean_signal, color='black', linestyle='--', alpha=0.5, label='Orijinal Referans')
    axes[1, 0].set_title("3. Frekans Filtresinden Geçen Sinyal (Yeniden Üretilmiş)")
    axes[1, 0].set_xlabel("Zaman (saniye)")
    axes[1, 0].set_ylabel("Genlik")
    axes[1, 0].grid(True, linestyle=':', alpha=0.7)
    axes[1, 0].legend(loc='upper right')

    # 4. Sağ Alt: Temizlenmiş Harmonik Spektrumu
    axes[1, 1].plot(freqs, filt_harm, color='blue', linewidth=1.2)
    axes[1, 1].set_title("4. Filtrelenmiş Harmonik Vektörü (Eşik Altı Sıfırlandı)")
    axes[1, 1].set_xlabel("Frekans (Hz)")
    axes[1, 1].set_ylabel("Genlik")
    axes[1, 1].grid(True, linestyle=':', alpha=0.7)

    plt.tight_layout()
    plt.show()