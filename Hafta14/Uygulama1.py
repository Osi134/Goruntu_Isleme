import random
import shutil
from pathlib import Path

# ---------------- AYARLAR ----------------
KAYNAK = Path(r"C:\Users\Çontar\Desktop\Görüntü isleme\Hafta14")  
HEDEF = KAYNAK.parent / "veri_seti"
SEED = 42
MAX_RESIM = 100
EGITIM_ORANI = 0.70
UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff"}
# -----------------------------------------

rng = random.Random(SEED)  # sabit tohum -> her çalıştırmada aynı ayrım

# Eski çıktı varsa temizle (aksi halde eski dosyalar karışabilir)
if HEDEF.exists():
    shutil.rmtree(HEDEF)

siniflar = sorted(p for p in KAYNAK.iterdir() if p.is_dir())
ozet = {}

for sinif in siniflar:
    resimler = sorted(f for f in sinif.iterdir() if f.suffix.lower() in UZANTILAR)

    # En fazla 100 resmi rastgele seç
    secilen = rng.sample(resimler, min(MAX_RESIM, len(resimler)))

    # Karıştır ve %70 / %30 böl (her sınıfta aynı oran korunur)
    rng.shuffle(secilen)
    n_egitim = round(len(secilen) * EGITIM_ORANI)
    egitim, test = secilen[:n_egitim], secilen[n_egitim:]

    for ad, liste in (("egitim", egitim), ("test", test)):
        klasor = HEDEF / ad / sinif.name
        klasor.mkdir(parents=True, exist_ok=True)
        for f in liste:
            shutil.copy2(f, klasor / f.name)

    ozet[sinif.name] = (len(egitim), len(test))

print(f"{'Sınıf':<12}{'Eğitim':>8}{'Test':>8}")
for ad, (e, t) in ozet.items():
    print(f"{ad:<12}{e:>8}{t:>8}")
print(f"\nToplam eğitim: {sum(e for e, _ in ozet.values())}, "
      f"toplam test: {sum(t for _, t in ozet.values())}")