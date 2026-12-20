import json
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def nms_tespitler(res, tw, th, min_esik=0.50, nms_esik=0.3):
    """
    Tek bir düşük eşikte (min_esik) NMS uygulayıp aday kutuları döndürür.
    cv2.dnn.NMSBoxes skorları azalan sırada elediği için daha yüksek bir eşikteki
    sonuç, bu listedeki score >= eşik alt kümesiyle matematiksel olarak özdeştir.
    """
    ys, xs = np.where(res >= min_esik)
    if len(xs) == 0:
        return []

    kutular = [[int(x), int(y), int(tw), int(th)] for x, y in zip(xs, ys)]
    skorlar = [float(res[y, x]) for x, y in zip(xs, ys)]

    indeksler = cv2.dnn.NMSBoxes(kutular, skorlar, min_esik, nms_esik)
    if len(indeksler) == 0:
        return []

    sonuc = []
    for idx in np.array(indeksler).flatten():
        x, y, w, h = kutular[idx]
        sonuc.append({
            "cx": x + w / 2.0,
            "cy": y + h / 2.0,
            "score": skorlar[idx],
        })
    return sonuc


def cizgi_gecislerini_say(kare_tespitleri, esik, sayim_x=480):
    """Merkez takibiyle x = 480 çizgisini soldan sağa geçen her parçayı bir kez sayar."""
    nesneler = {}
    sonraki_id = 0
    gecis_kareleri = []

    for kare_no, tespitler in enumerate(kare_tespitleri):
        aktif = [(t["cx"], t["cy"]) for t in tespitler if t["score"] >= esik]
        eslesen_id = set()
        eslesen_idx = set()

        adaylar = []
        for obj_id, veri in nesneler.items():
            # Kayıp kare sayısına göre izin verilen maksimum yatay ilerleme (bant hızı ~6 px/kare)
            maks_dx = min(40.0, 18.0 + 8.0 * veri["kayip"])
            for t_idx, (cx, cy) in enumerate(aktif):
                dx = cx - veri["cx"]
                dy = abs(cy - veri["cy"])
                if -5.0 <= dx <= maks_dx and dy <= 25.0:
                    adaylar.append((np.hypot(dx, dy), obj_id, t_idx))

        adaylar.sort(key=lambda item: item[0])

        for _, obj_id, t_idx in adaylar:
            if obj_id in eslesen_id or t_idx in eslesen_idx:
                continue
            eslesen_id.add(obj_id)
            eslesen_idx.add(t_idx)

            onceki_x = nesneler[obj_id]["cx"]
            yeni_x, yeni_y = aktif[t_idx]
            if not nesneler[obj_id]["sayildi"] and onceki_x < sayim_x <= yeni_x:
                nesneler[obj_id]["sayildi"] = True
                gecis_kareleri.append(kare_no)

            nesneler[obj_id]["cx"] = yeni_x
            nesneler[obj_id]["cy"] = yeni_y
            nesneler[obj_id]["kayip"] = 0

        silinecekler = []
        for obj_id in nesneler:
            if obj_id not in eslesen_id:
                nesneler[obj_id]["kayip"] += 1
                if nesneler[obj_id]["kayip"] > 4:
                    silinecekler.append(obj_id)
        for obj_id in silinecekler:
            del nesneler[obj_id]

        for t_idx, (cx, cy) in enumerate(aktif):
            if t_idx not in eslesen_idx:
                nesneler[sonraki_id] = {
                    "cx": cx,
                    "cy": cy,
                    "sayildi": cx >= sayim_x,
                    "kayip": 0,
                }
                sonraki_id += 1

    return gecis_kareleri


def gecisleri_siniflandir(bulunan_kareler, gt_gecisler, tolerans=5):
    """Bulunan geçiş karelerini JSON yer gerçeğiyle birebir eşleştirip türlerine ayırır."""
    sayim = {"hedef": 0, "square": 0, "hex": 0, "diger_fp": 0}
    adaylar = []
    for b_idx, bk in enumerate(bulunan_kareler):
        for g_idx, g in enumerate(gt_gecisler):
            fark = abs(bk - g["kare"])
            if fark <= tolerans:
                adaylar.append((fark, b_idx, g_idx))

    adaylar.sort(key=lambda item: item[0])
    eslesen_b = set()
    eslesen_g = set()

    for _, b_idx, g_idx in adaylar:
        if b_idx in eslesen_b or g_idx in eslesen_g:
            continue
        eslesen_b.add(b_idx)
        eslesen_g.add(g_idx)
        sayim[gt_gecisler[g_idx]["tur"]] += 1

    sayim["diger_fp"] = len(bulunan_kareler) - len(eslesen_b)
    return sayim


def videoyu_sablonla_tara(video_yolu, sablon_yolu, gt_data, min_esik=0.50):
    """Videoyu tek geçişte tarar; NMS listesini ve her geçişin gerçek tepe skorunu döndürür."""
    tmpl = cv2.imread(sablon_yolu, cv2.IMREAD_GRAYSCALE)
    if tmpl is None:
        raise FileNotFoundError(f"Şablon bulunamadı: {sablon_yolu}")
    th, tw = tmpl.shape

    sayim_x = gt_data["sayim_cizgisi_x"]
    gt_harita = {}
    for g in gt_data["gecisler"]:
        gt_harita.setdefault(g["kare"], []).append(g["tur"])

    cap = cv2.VideoCapture(video_yolu)
    yukseklik = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Yabancı ray tepelerinin skor ölçümünü bozmaması için geçiş skorunu bant şeridinde ölç
    y1 = max(0, int(yukseklik * 0.25))
    y2 = max(y1 + 1, int(yukseklik * 0.75) - th)
    x_hedef = sayim_x - tw // 2
    x1 = max(0, x_hedef - 12)
    x2 = max(x1 + 1, x_hedef + 13)

    kare_tespitleri = []
    sinif_skorlari = {"hedef": [], "square": [], "hex": []}
    ornek_hedef_kirpma = None
    kare_no = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED)
        kare_tespitleri.append(nms_tespitler(res, tw, th, min_esik=min_esik))

        if kare_no in gt_harita:
            bant_bolgesi = res[y1:min(y2, res.shape[0]), x1:min(x2, res.shape[1])]
            if bant_bolgesi.size > 0:
                maks_skor = float(np.max(bant_bolgesi))
                for tur in gt_harita[kare_no]:
                    sinif_skorlari[tur].append(maks_skor)
                    if tur == "hedef" and ornek_hedef_kirpma is None:
                        _, _, _, max_loc = cv2.minMaxLoc(bant_bolgesi)
                        ox = x1 + max_loc[0]
                        oy = y1 + max_loc[1]
                        ornek_hedef_kirpma = gray[oy:oy + th, ox:ox + tw].copy()

        kare_no += 1

    cap.release()
    return kare_tespitleri, sinif_skorlari, tmpl, ornek_hedef_kirpma


def esik_raporu_olustur(baslik, kare_tespitleri, sinif_skorlari, gt_data):
    gt_gecisler = gt_data["gecisler"]
    sayim_x = gt_data["sayim_cizgisi_x"]
    gt_hedef_n = gt_data["cizgiyi_gecen_hedef_parca"]

    # 1) 0.50 -> 0.90 (adım 0.05) Markdown tablosu
    esikler_tablo = [round(e, 2) for e in np.arange(0.50, 0.901, 0.05)]
    satirlar = []

    print(f"\n{'=' * 78}")
    print(baslik)
    print(f"{'=' * 78}")
    print("| Eşik | Toplam Sayım | Hedef (TP/14) | Kaçırılan (FN) | Kare Pul (FP/4) | Somun (FP/3) | Diğer FP |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for esik in esikler_tablo:
        kareler = cizgi_gecislerini_say(kare_tespitleri, esik, sayim_x)
        s = gecisleri_siniflandir(kareler, gt_gecisler)
        fn = gt_hedef_n - s["hedef"]
        satirlar.append((esik, len(kareler), s["hedef"], fn, s["square"], s["hex"], s["diger_fp"]))
        print(
            f"| {esik:.2f} | {len(kareler)} | {s['hedef']} | {fn} | "
            f"{s['square']} | {s['hex']} | {s['diger_fp']} |"
        )

    # 2) 0.01 adımla kritik kırılma eşikleri
    ince_esikler = [round(e, 2) for e in np.arange(0.50, 0.901, 0.01)]
    hedef_kacma = None
    kare_giris = None
    somun_giris = None
    kusursuz_aralik = []

    for esik in ince_esikler:
        kareler = cizgi_gecislerini_say(kare_tespitleri, esik, sayim_x)
        s = gecisleri_siniflandir(kareler, gt_gecisler)
        if hedef_kacma is None and s["hedef"] < gt_hedef_n:
            hedef_kacma = esik
        if s["square"] > 0:
            kare_giris = esik
        if s["hex"] > 0:
            somun_giris = esik
        if s["hedef"] == gt_hedef_n and s["square"] == 0 and s["hex"] == 0 and s["diger_fp"] == 0:
            kusursuz_aralik.append(esik)

    print("\n--- Geçiş Karelerindeki Gerçek Tepe TM_CCOEFF_NORMED Skorları ---")
    for tur, etiket in [("hedef", "Hedef"), ("square", "Kare Pul"), ("hex", "Somun")]:
        vals = sinif_skorlari[tur]
        if vals:
            print(f"{etiket:<10}: min={min(vals):.3f}, ort={np.mean(vals):.3f}, maks={max(vals):.3f}")

    print("\n--- Kritik Eşik Noktaları (0.01 Hassasiyetle) ---")
    print(f"Hedef parçaların kaçmaya başladığı ilk eşik : {hedef_kacma}")
    print(f"Kare pulun yanlış sayıldığı en yüksek eşik  : {kare_giris if kare_giris is not None else '0.50-0.90 aralığında sayılmadı'}")
    print(f"Somunun yanlış sayıldığı en yüksek eşik     : {somun_giris if somun_giris is not None else '0.50-0.90 aralığında sayılmadı'}")
    if kusursuz_aralik:
        print(f"Hatasız (14/14, 0 FP) çalışma aralığı       : {kusursuz_aralik[0]:.2f} - {kusursuz_aralik[-1]:.2f}")
    else:
        print("Hatasız (14/14, 0 FP) çalışma aralığı       : Yok")

    return satirlar


if __name__ == "__main__":
    video_yolu = "konveyor_zor.mp4"
    json_yolu = "konveyor_zor_dogru_cevap.json"
    konv_sablon = "sablon_konveyor.png"
    fikstur_sablon = "sablon_parca.png"

    for dosya in (video_yolu, json_yolu, konv_sablon, fikstur_sablon):
        if not os.path.exists(dosya):
            raise FileNotFoundError(f"Gerekli dosya bulunamadı: {dosya}")

    with open(json_yolu, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    konv_t, konv_skor, tmpl_konv, ornek_konv = videoyu_sablonla_tara(video_yolu, konv_sablon, gt_data)
    fiks_t, fiks_skor, tmpl_fiks, _ = videoyu_sablonla_tara(video_yolu, fikstur_sablon, gt_data)

    konv_tablo = esik_raporu_olustur("1) sablon_konveyor.png (Konveyör Şablonu)", konv_t, konv_skor, gt_data)
    fiks_tablo = esik_raporu_olustur("2) sablon_parca.png (Fikstür Şablonu)", fiks_t, fiks_skor, gt_data)

    # --- Görselleştirme ---
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # 1. Konveyör şablonu eşik eğrisi
    esikler = [r[0] for r in konv_tablo]
    axes[0].plot(esikler, [r[2] for r in konv_tablo], "g-o", label="Hedef (TP / 14)")
    axes[0].plot(esikler, [r[4] for r in konv_tablo], "r-s", label="Kare Pul (FP / 4)")
    axes[0].plot(esikler, [r[5] for r in konv_tablo], "m-^", label="Somun (FP / 3)")
    axes[0].axhline(14, color="g", linestyle="--", alpha=0.35)
    axes[0].set_title("sablon_konveyor.png: Eşik vs Sayım")
    axes[0].set_xlabel("TM_CCOEFF_NORMED Eşiği")
    axes[0].set_ylabel("Sayılan Parça")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    # 2. İki şablonun geçiş skor dağılımları
    kategoriler = ["Hedef", "Kare Pul", "Somun"]
    x_pos = np.arange(len(kategoriler))
    gen = 0.34
    konv_ort = [np.mean(konv_skor[k]) for k in ("hedef", "square", "hex")]
    fiks_ort = [np.mean(fiks_skor[k]) for k in ("hedef", "square", "hex")]
    axes[1].bar(x_pos - gen / 2, konv_ort, gen, label="sablon_konveyor.png", color="#2a9d8f")
    axes[1].bar(x_pos + gen / 2, fiks_ort, gen, label="sablon_parca.png", color="#e76f51")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(kategoriler)
    axes[1].set_ylim(-0.2, 1.05)
    axes[1].set_ylabel("Ort. Tepe Korelasyon Skoru")
    axes[1].set_title("İki Şablonun Geçiş Skor Karşılaştırması")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend()

    # 3. İki şablonun yan yana arka plan / kırpma farkı
    birlestir_h = max(tmpl_konv.shape[0], tmpl_fiks.shape[0])
    k_pad = cv2.copyMakeBorder(tmpl_konv, 0, birlestir_h - tmpl_konv.shape[0], 0, 12, cv2.BORDER_CONSTANT, value=255)
    f_pad = cv2.copyMakeBorder(tmpl_fiks, 0, birlestir_h - tmpl_fiks.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=255)
    axes[2].imshow(np.hstack([k_pad, f_pad]), cmap="gray", vmin=0, vmax=255)
    axes[2].set_title("Sol: sablon_konveyor | Sağ: sablon_parca")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig("esik_ve_sablon_analizi.png", dpi=150)
    plt.show()