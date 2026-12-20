import json
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def dosya_bul(ad):
    """Uzantı farkı (.png / .jpg) varsa mevcut dosyayı bulur."""
    if os.path.exists(ad):
        return ad
    kok = os.path.splitext(ad)[0]
    for ext in (".png", ".jpg", ".jpeg"):
        if os.path.exists(kok + ext):
            return kok + ext
    raise FileNotFoundError(f"Dosya bulunamadı: {ad}")


def nms_ile_parca_bul(res_map, w, h, score_thresh, nms_thresh=0.3):
    """TM_CCOEFF_NORMED haritasına eşik ve cv2.dnn.NMSBoxes uygular."""
    ys, xs = np.where(res_map >= score_thresh)
    boxes = [[int(x), int(y), int(w), int(h)] for x, y in zip(xs, ys)]
    scores = [float(res_map[y, x]) for x, y in zip(xs, ys)]

    if not boxes:
        return []

    indices = cv2.dnn.NMSBoxes(boxes, scores, score_thresh, nms_thresh)
    if len(indices) == 0:
        return []

    indices = np.array(indices).flatten().tolist()
    tespitler = []
    for idx in indices:
        x, y, bw, bh = boxes[idx]
        tespitler.append({
            "box": (x, y, bw, bh),
            "center": (x + bw / 2.0, y + bh / 2.0),
            "score": scores[idx],
        })
    return tespitler


def dondurulmus_maks_skor(roi, template, acilar=range(-180, 180, 5)):
    """Şablonu farklı açılarda döndürerek en yüksek korelasyon skorunu bulur."""
    th, tw = template.shape
    en_iyi_skor = -1.0
    en_iyi_aci = 0
    for aci in acilar:
        M = cv2.getRotationMatrix2D((tw / 2.0, th / 2.0), aci, 1.0)
        rot_tmpl = cv2.warpAffine(template, M, (tw, th), borderMode=cv2.BORDER_REPLICATE)
        res = cv2.matchTemplate(roi, rot_tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(res)
        if max_val > en_iyi_skor:
            en_iyi_skor = float(max_val)
            en_iyi_aci = aci
    return en_iyi_skor, en_iyi_aci


def fikstur_analiz_et(goruntu_adi, json_adi, template, ana_esik=0.8):
    img_path = dosya_bul(goruntu_adi)
    img_gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    img_rgb = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    th, tw = template.shape

    with open(json_adi, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    # 1. Korelasyon haritası ve iki farklı eşik (0.6 ve 0.8) için NMS tespitleri
    res_map = cv2.matchTemplate(img_gray, template, cv2.TM_CCOEFF_NORMED)
    tespit_06 = nms_ile_parca_bul(res_map, tw, th, score_thresh=0.6)
    tespit_08 = nms_ile_parca_bul(res_map, tw, th, score_thresh=0.8)
    aktif_tespitler = tespit_08 if ana_esik == 0.8 else tespit_06

    rapor = []
    dogru_tahmin = 0

    print(f"\n{'='*78}")
    print(f"FİKSTÜR RAPORU: {goruntu_adi} (Ana Eşik: {ana_esik})")
    print(f"{'='*78}")
    print(f"{'Cep (S,S)':<10} {'Skor':<8} {'Tahmin':<13} {'JSON Gerçek':<18} {'Sonuç'}")
    print("-" * 78)

    for cep in gt_data["cepler"]:
        satir, sutun = cep["satir"], cep["sutun"]
        cx, cy = cep["merkez_xy"]

        # NMS tespitlerinden bu cebe karşılık gelen var mı? (Merkez mesafesi < 25 px)
        eslesen = None
        for t in aktif_tespitler:
            dist = np.hypot(t["center"][0] - cx, t["center"][1] - cy)
            if dist < 25:
                eslesen = t
                break

        # Cep çevresindeki yerel pencereyi incele
        yaricap = max(th, tw) // 2 + 12
        y1, y2 = max(0, cy - yaricap), min(img_gray.shape[0], cy + yaricap)
        x1, x2 = max(0, cx - yaricap), min(img_gray.shape[1], cx + yaricap)
        roi = img_gray[y1:y2, x1:x2]

        local_res = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
        _, yerel_skor, _, _ = cv2.minMaxLoc(local_res)

        # 4 Sınıflı Karar Mantığı: doğru, boş, ters/eğik, kusurlu
        if eslesen is not None:
            tahmin = "doğru"
            skor_goster = eslesen["score"]
        else:
            skor_goster = float(yerel_skor)
            # Boş cepler koyu gri homojen dairedir (kontrast / standart sapma çok düşüktür)
            ic_kutu = img_gray[cy - 22:cy + 22, cx - 22:cx + 22]
            if np.std(ic_kutu) < 20:
                tahmin = "boş"
            else:
                rot_skor, _ = dondurulmus_maks_skor(roi, template)
                if rot_skor >= 0.78:
                    tahmin = "ters/eğik"
                else:
                    tahmin = "kusurlu"

        # JSON'daki yer gerçeğini 4 sınıfa eşle
        gt_durum = cep["durum"]
        gt_aci = cep.get("aci_derece", 0)
        if gt_durum == "bos":
            gt_etiket = "boş"
            gt_aciklama = "boş"
        elif gt_durum == "kusurlu":
            gt_etiket = "kusurlu"
            gt_aciklama = "kusurlu"
        elif gt_aci > 0:
            gt_etiket = "ters/eğik"
            gt_aciklama = f"ters/eğik ({gt_aci}°)"
        else:
            gt_etiket = "doğru"
            gt_aciklama = "doğru"

        eslesti_mi = tahmin == gt_etiket
        if eslesti_mi:
            dogru_tahmin += 1

        print(
            f"({satir},{sutun})      "
            f"{skor_goster:<8.3f} "
            f"{tahmin:<13} "
            f"{gt_aciklama:<18} "
            f"{'✓' if eslesti_mi else '✗'}"
        )

        rapor.append({
            "satir": satir,
            "sutun": sutun,
            "center": (cx, cy),
            "tahmin": tahmin,
            "skor": skor_goster,
            "gt": gt_aciklama,
        })

    print("-" * 78)
    print(
        f"Eşik=0.6 NMS Tespit Sayısı: {len(tespit_06)} | "
        f"Eşik=0.8 NMS Tespit Sayısı: {len(tespit_08)} | "
        f"JSON Dolu (Doğru Yönlü): {gt_data['dolu_dogru_yonlu']}"
    )
    print(f"Genel Sınıflandırma Doğruluğu: {dogru_tahmin}/{len(gt_data['cepler'])}")

    return img_rgb, tespit_06, tespit_08, rapor, (tw, th)


# --- ANA ÇALIŞTIRMA VE GÖRSELLEŞTİRME ---
template = cv2.imread(dosya_bul("sablon_parca.png"), cv2.IMREAD_GRAYSCALE)

res_A = fikstur_analiz_et("fikstur_A.png", "fikstur_A_dogru_cevap.json", template, ana_esik=0.8)
res_B = fikstur_analiz_et("fikstur_B.png", "fikstur_B_dogru_cevap.json", template, ana_esik=0.8)

renkler = {
    "doğru": (0, 200, 0),       # Yeşil
    "boş": (140, 140, 140),     # Gri
    "ters/eğik": (255, 165, 0), # Turuncu
    "kusurlu": (220, 20, 60),   # Kırmızı
}

fig, axes = plt.subplots(2, 3, figsize=(19, 10))
for row_idx, (ad, (img_rgb, t06, t08, rapor, (tw, th))) in enumerate([
    ("fikstur_A", res_A),
    ("fikstur_B", res_B),
]):
    # Sütun 0: Eşik = 0.6 NMS sonuçları
    vis_06 = img_rgb.copy()
    for t in t06:
        x, y, w, h = t["box"]
        cv2.rectangle(vis_06, (x, y), (x + w, y + h), (0, 220, 0), 2)
        cv2.putText(vis_06, f"{t['score']:.2f}", (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)
    axes[row_idx, 0].imshow(vis_06)
    axes[row_idx, 0].set_title(f"{ad} — Eşik = 0.6 (Tespit: {len(t06)})")
    axes[row_idx, 0].axis("off")

    # Sütun 1: Eşik = 0.8 NMS sonuçları
    vis_08 = img_rgb.copy()
    for t in t08:
        x, y, w, h = t["box"]
        cv2.rectangle(vis_08, (x, y), (x + w, y + h), (0, 220, 0), 2)
        cv2.putText(vis_08, f"{t['score']:.2f}", (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)
    axes[row_idx, 1].imshow(vis_08)
    axes[row_idx, 1].set_title(f"{ad} — Eşik = 0.8 (Tespit: {len(t08)})")
    axes[row_idx, 1].axis("off")

    # Sütun 2: 4 Sınıflı Nihai Cep Raporu
    vis_cls = img_rgb.copy()
    for r in rapor:
        cx, cy = r["center"]
        c = renkler[r["tahmin"]]
        cv2.rectangle(vis_cls, (cx - tw // 2, cy - th // 2), (cx + tw // 2, cy + th // 2), c, 3)
        cv2.putText(vis_cls, r["tahmin"], (cx - 35, cy + th // 2 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, c, 2)
    axes[row_idx, 2].imshow(vis_cls)
    axes[row_idx, 2].set_title(f"{ad} — 4 Sınıflı Rapor")
    axes[row_idx, 2].axis("off")

plt.tight_layout()
plt.show()