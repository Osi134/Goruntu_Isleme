import cv2
import numpy as np
import matplotlib.pyplot as plt

def generate_and_fill_sine_vector(vector_size, amplitude, frequency, phase, sample_rate=1000):
    """
    Parametre olarak verilen boyutlarda (2'nin kuvveti) sinüs dalgası vektörü oluşturur.
    
    Parametreler:
    - vector_size (int): Vektör boyutu (2'nin kuvveti olmalıdır: 64, 128, 256, 512, vb.)
    - amplitude (float): Genlik (A)
    - frequency (float): Frekans (Hz)
    - phase (float): Faz (Radyan cinsinden)
    - sample_rate (float): Örnekleme frekansı (Varsayılan: 1000 Hz)
    
    Dönüş:
    - vector (np.ndarray): Sinüs değerleriyle doldurulmuş vektör
    """
    # Vektör boyutunun 2'nin kuvveti olup olmadığını kontrol etme
    if (vector_size & (vector_size - 1)) != 0 or vector_size <= 0:
        raise ValueError("Vektör boyutu 2'nin bir kuvveti olmalıdır! (örn: 64, 128, 256, 512, 1024)")

    # Zaman aralığı (t) hesabı
    t = np.arange(vector_size) / sample_rate
    
    # Sinüs formülü: y(t) = A * sin(2 * pi * f * t + phi)
    vector = amplitude * np.sin(2 * np.pi * frequency * t + phase)
    
    return t, vector

def visualize_sine_wave(t, vector, amplitude):
    """
    Oluşturulan sinüs dalgasını Matplotlib ve OpenCV kullanarak görselleştirir.
    """
    # 1. Matplotlib ile Görselleştirme
    plt.figure(figsize=(10, 4))
    plt.plot(t, vector, label=f'Sinüs Dalgası', color='b')
    plt.title("Sinüzoidal Dalga (Matplotlib)")
    plt.xlabel("Zaman (saniye)")
    plt.ylabel("Genlik")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 2. OpenCV Canvas Üzerinde Görselleştirme
    height, width = 400, len(vector) * 2 if len(vector) * 2 < 1200 else 1024
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Ekseni ve sınırları ölçeklendirme
    mid_y = height // 2
    scale_y = (height // 2 - 20) / (amplitude if amplitude != 0 else 1)
    scale_x = width / len(vector)

    # Merkez eksen çizgisi (Gri)
    cv2.line(canvas, (0, mid_y), (width, mid_y), (100, 100, 100), 1)

    # Vektör noktalarını OpenCV üzerinde çizme
    points = []
    for i, val in enumerate(vector):
        x = int(i * scale_x)
        y = int(mid_y - (val * scale_y))
        points.append((x, y))

    # Noktaları çizgilerle birleştirme (Yeşil dalga)
    for i in range(len(points) - 1):
        cv2.line(canvas, points[i], points[i + 1], (0, 255, 0), 2)

    # OpenCV Penceresini Gösterme
    cv2.imshow("Sinusoid Wave - OpenCV Canvas", canvas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# --- Çalıştırma Örneği ---
if __name__ == "__main__":
    # Parametreler
    N = 256         # Vektör boyutu (2^8 = 256)
    A = 5.0         # Genlik
    f = 10.0        # Frekans (10 Hz)
    phi = np.pi / 4 # Faz (pi/4 radyan = 45 derece)

    # Vektörü Doldurma
    t_vec, sine_vec = generate_and_fill_sine_vector(
        vector_size=N, 
        amplitude=A, 
        frequency=f, 
        phase=phi
    )

    print(f"Oluşturulan Vektör Boyutu: {sine_vec.shape[0]}")
    print("Vektörün ilk 5 elemanı:", sine_vec[:5])

    # Görselleştirme
    visualize_sine_wave(t_vec, sine_vec, A)