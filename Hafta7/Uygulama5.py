import numpy as np
import matplotlib.pyplot as plt

def compute_harmonics(vector: np.ndarray) -> np.ndarray:
    """
    2'nin kuvveti uzunluğundaki bir vektörün DFT'sini hesaplar
    ve tek taraflı harmonik genlik vektörünü döndürür.
    """
    N = len(vector)
    if (N & (N - 1)) != 0 or N <= 0:
        raise ValueError("Vektör boyutu 2'nin bir kuvveti olmalıdır!")
    
    dft_res = np.fft.fft(vector)
    harmonics = np.abs(dft_res[:N // 2]) / N
    harmonics[1:] *= 2  # DC dışındaki frekans bileşenlerinin genliğini ölçekleme
    return harmonics


# --- Parametreler ---
N = 512               # Vektör boyutu (2^9)
sample_rate = 500.0   # Örnekleme frekansı (Hz)
t = np.arange(N) / sample_rate
freqs = np.fft.fftfreq(N, d=1.0 / sample_rate)[:N // 2]

# 1. Sinyal: Frekans = 50 Hz, Genlik = 12 + Gauss Gürültüsü
np.random.seed(42)
signal1_clean = 12.0 * np.sin(2 * np.pi * 50 * t)
noise1 = np.random.normal(0, 3.0, N)
signal1 = signal1_clean + noise1

# 2. Sinyal: Frekans = 30 Hz, Genlik = 5 + Gauss Gürültüsü
signal2_clean = 5.0 * np.sin(2 * np.pi * 30 * t)
noise2 = np.random.normal(0, 2.0, N)
signal2 = signal2_clean + noise2

# 3. İki Sinyalin Toplanması
total_signal = signal1 + signal2

# --- DFT Analizleri ve Harmonik Vektörleri ---
harmonics1 = compute_harmonics(signal1)
harmonics2 = compute_harmonics(signal2)
total_harmonics = compute_harmonics(total_signal)

# --- Görselleştirme (3x2 Görsel Çerçeve) ---
fig, axes = plt.subplots(3, 2, figsize=(12, 9))

# 1. Sinyal (Zaman ve Frekans Uzayı)
axes[0, 0].plot(t, signal1, color='blue', linewidth=1)
axes[0, 0].set_title("1. Sinyal (f=50 Hz, A=12 + Gürültü)")
axes[0, 0].set_ylabel("Genlik")
axes[0, 0].grid(True, linestyle=':', alpha=0.7)

axes[0, 1].plot(freqs, harmonics1, color='blue', linewidth=1.2)
axes[0, 1].set_title("1. Sinyal DFT Analizi (Harmonikler)")
axes[0, 1].set_ylabel("Genlik")
axes[0, 1].grid(True, linestyle=':', alpha=0.7)

# 2. Sinyal (Zaman ve Frekans Uzayı)
axes[1, 0].plot(t, signal2, color='green', linewidth=1)
axes[1, 0].set_title("2. Sinyal (f=30 Hz, A=5 + Gürültü)")
axes[1, 0].set_ylabel("Genlik")
axes[1, 0].grid(True, linestyle=':', alpha=0.7)

axes[1, 1].plot(freqs, harmonics2, color='green', linewidth=1.2)
axes[1, 1].set_title("2. Sinyal DFT Analizi (Harmonikler)")
axes[1, 1].set_ylabel("Genlik")
axes[1, 1].grid(True, linestyle=':', alpha=0.7)

# Toplam Sinyal (Zaman ve Frekans Uzayı)
axes[2, 0].plot(t, total_signal, color='purple', linewidth=1)
axes[2, 0].set_title("Toplam Sinyal (Sinyal 1 + Sinyal 2)")
axes[2, 0].set_xlabel("Zaman (saniye)")
axes[2, 0].set_ylabel("Genlik")
axes[2, 0].grid(True, linestyle=':', alpha=0.7)

axes[2, 1].plot(freqs, total_harmonics, color='purple', linewidth=1.2)
axes[2, 1].set_title("Toplam Sinyal DFT Analizi (Harmonik Vektörü)")
axes[2, 1].set_xlabel("Frekans (Hz)")
axes[2, 1].set_ylabel("Genlik")
axes[2, 1].grid(True, linestyle=':', alpha=0.7)

plt.tight_layout()
plt.show()