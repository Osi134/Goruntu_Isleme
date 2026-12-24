import cv2
import numpy as np
from pathlib import Path

# ---------------- AYARLAR ----------------
# Bu dosya Hafta14 klasörünün içindeyse parent.parent -> "Görüntü isleme" klasörüdür
VERI = Path(__file__).resolve().parent.parent / "veri_seti"
BOYUT = (128, 128)
UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
EPS = np.float32(1e-7)
# -----------------------------------------

hog = cv2.HOGDescriptor(
    _winSize=BOYUT,
    _blockSize=(16, 16),
    _blockStride=(8, 8),
    _cellSize=(8, 8),
    _nbins=9,
)


def l2_norm(v):
    v = v.astype(np.float32, copy=False)
    return (v / (np.linalg.norm(v) + EPS)).astype(np.float32, copy=False)


def resim_oku(yol):
    # cv2.imread Türkçe karakterli yollarda sorun çıkarabildiği için imdecode kullanıyoruz
    veri = np.fromfile(str(yol), dtype=np.uint8)
    if veri.size == 0:
        raise ValueError("Boş dosya")
    bgr = cv2.imdecode(veri, cv2.IMREAD_COLOR)  # her zaman 3 kanallı BGR
    if bgr is None:
        raise ValueError("Resim okunamadı")
    return bgr


def renk_histogrami(bgr, bins=(8, 8, 8)):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, list(bins), [0, 180, 0, 256, 0, 256])
    return l2_norm(h.flatten())  # 512 boyut


def lbp_ozniteligi(gri):
    # Temel LBP: yarıçap 1, 8 komşu -> 256 binlik histogram
    g = gri.astype(np.int16)
    merkez = g[1:-1, 1:-1]
    komsular = [
        g[:-2, :-2], g[:-2, 1:-1], g[:-2, 2:], g[1:-1, 2:],
        g[2:, 2:], g[2:, 1:-1], g[2:, :-2], g[1:-1, :-2],
    ]
    kod = np.zeros_like(merkez, dtype=np.uint8)
    for i, k in enumerate(komsular):
        kod |= ((k >= merkez).astype(np.uint8) << i)
    h = np.bincount(kod.ravel(), minlength=256).astype(np.float32)
    return l2_norm(h)  # 256 boyut


def hog_ozniteligi(gri):
    return l2_norm(hog.compute(gri).flatten())  # 8100 boyut


def oznitelik_cikar(yol):
    bgr = resim_oku(yol)
    bgr = cv2.resize(bgr, BOYUT, interpolation=cv2.INTER_AREA)  # sabit boyut
    gri = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return np.concatenate([
        renk_histogrami(bgr),
        lbp_ozniteligi(gri),
        hog_ozniteligi(gri),
    ]).astype(np.float32, copy=False)


def veri_seti_yukle(klasor, sinif_adlari):
    X, y = [], []
    atlanan_bozuk, atlanan_uzanti = 0, 0

    for etiket, ad in enumerate(sinif_adlari):
        sinif_klasoru = klasor / ad
        if not sinif_klasoru.is_dir():
            raise FileNotFoundError(f"Sınıf klasörü bulunamadı: {sinif_klasoru}")

        for f in sorted(sinif_klasoru.iterdir()):
            if not f.is_file():
                continue
            if f.suffix.lower() not in UZANTILAR:
                atlanan_uzanti += 1
                continue
            try:
                X.append(oznitelik_cikar(f))
                y.append(etiket)
            except Exception as e:
                atlanan_bozuk += 1
                print(f"Uyarı: atlandı -> {f.name} ({e})")

    if not X:
        raise ValueError(f"Klasörde işlenecek resim bulunamadı: {klasor}")

    if atlanan_uzanti:
        print(f"Uyarı: {klasor.name} içinde desteklenmeyen uzantılı {atlanan_uzanti} dosya atlandı.")
    if atlanan_bozuk:
        print(f"Uyarı: {klasor.name} içinde okunamayan {atlanan_bozuk} resim atlandı.")

    X = np.array(X, dtype=np.float32)               # CV_32F
    y = np.array(y, dtype=np.int32).reshape(-1, 1)  # CV_32S (sütun vektörü)
    return X, y


def yaml_kaydet(yol, **veriler):
    # Türkçe karakterli yollarda FileStorage dosya açamayabilir:
    # önce bellekte yaz, sonra Python ile dosyaya kaydet.
    fs = cv2.FileStorage(".yml", cv2.FILE_STORAGE_WRITE | cv2.FILE_STORAGE_MEMORY)
    for ad, deger in veriler.items():
        fs.write(ad, deger)
    icerik = fs.releaseAndGetString()
    Path(yol).write_text(icerik, encoding="utf-8")


if __name__ == "__main__":
    if not (VERI / "egitim").is_dir() or not (VERI / "test").is_dir():
        raise FileNotFoundError(
            f"'egitim' veya 'test' klasörü bulunamadı: {VERI}\n"
            "Scriptin Hafta14 klasörünün içinde olduğundan veya VERI yolunun doğru olduğundan emin olun."
        )

    # Etiketler her iki küme için aynı olsun diye sınıf adları yalnızca eğitim klasöründen alınır
    sinif_adlari = sorted(
        (p.name for p in (VERI / "egitim").iterdir() if p.is_dir()),
        key=str.lower,
    )
    if not sinif_adlari:
        raise ValueError(f"Eğitim klasöründe sınıf alt klasörü bulunamadı: {VERI / 'egitim'}")

    test_siniflari = {p.name for p in (VERI / "test").iterdir() if p.is_dir()}
    if test_siniflari != set(sinif_adlari):
        print("Uyarı: eğitim ve test sınıfları farklı!", test_siniflari ^ set(sinif_adlari))

    print("Sınıf -> etiket:", {ad: i for i, ad in enumerate(sinif_adlari)})

    X_egitim, y_egitim = veri_seti_yukle(VERI / "egitim", sinif_adlari)
    X_test, y_test = veri_seti_yukle(VERI / "test", sinif_adlari)

    print("X_egitim:", X_egitim.shape, X_egitim.dtype, "| y_egitim:", y_egitim.shape, y_egitim.dtype)
    print("X_test  :", X_test.shape, X_test.dtype, "| y_test  :", y_test.shape, y_test.dtype)

    # NumPy formatı
    npz_yolu = VERI / "oznitelikler.npz"
    np.savez(
        npz_yolu,
        X_egitim=X_egitim, y_egitim=y_egitim,
        X_test=X_test, y_test=y_test,
        siniflar=np.array(sinif_adlari),
    )
    print("Kaydedildi (NumPy):", npz_yolu)

    # OpenCV YAML formatı
    yml_yolu = VERI / "oznitelikler.yml"
    yaml_kaydet(
        yml_yolu,
        X_egitim=X_egitim, y_egitim=y_egitim,
        X_test=X_test, y_test=y_test,
        siniflar=",".join(sinif_adlari),
    )
    print("Kaydedildi (YAML):", yml_yolu)