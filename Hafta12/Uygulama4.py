import json
import os
import cv2
import numpy as np


def dondurulmus_sablonlar_olustur(template, acilar=(-15, 0, 15)):
    """
    konveyor_zor.mp4 içerisindeki hafif açılı hedef parçaları da yakalayabilmek için
    şablonun belirli açılarda döndürülmüş kopyalarını üretir.
    """
    th, tw = template.shape
    merkez = (tw / 2.0, th / 2.0)
    sablonlar = []
    for aci in acilar:
        if aci == 0:
            sablonlar.append(template)
        else:
            M = cv2.getRotationMatrix2D(merkez, aci, 1.0)
            rot = cv2.warpAffine(
                template, M, (tw, th), borderMode=cv2.BORDER_REPLICATE
            )
            sablonlar.append(rot)
    return sablonlar


def karede_parca_bul(gray_frame, sablonlar, skor_esigi=0.72, nms_esigi=0.3):
    """
    Her karede şablon eşleştirme (TM_CCOEFF_NORMED) ve NMS uygulayarak
    yalnızca hedef parçaların konumlarını döndürür.
    """
    th, tw = sablonlar[0].shape
    tum_kutular = []
    tum_skorlar = []

    for tmpl in sablonlar:
        res = cv2.matchTemplate(gray_frame, tmpl, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(res >= skor_esigi)
        for x, y in zip(xs, ys):
            tum_kutular.append([int(x), int(y), int(tw), int(th)])
            tum_skorlar.append(float(res[y, x]))

    if not tum_kutular:
        return []

    indeksler = cv2.dnn.NMSBoxes(tum_kutular, tum_skorlar, skor_esigi, nms_esigi)
    if len(indeksler) == 0:
        return []

    tespitler = []
    for idx in np.array(indeksler).flatten():
        x, y, w, h = tum_kutular[idx]
        cx = x + w / 2.0
        cy = y + h / 2.0
        tespitler.append({
            "box": (x, y, w, h),
            "center": (cx, cy),
            "score": tum_skorlar[idx],
        })
    return tespitler


class KonveyorTakipci:
    """
    Kareler arası merkez takibi (centroid tracking) yaparak x = 480 çizgisini
    soldan sağa geçen her hedef parçayı tam olarak bir kez sayar.
    """

    def __init__(self, sayim_cizgisi_x=480, maks_mesafe=30.0):
        self.cizgi_x = sayim_cizgisi_x
        self.maks_mesafe = maks_mesafe
        self.nesneler = {}  # id -> {"cx", "cy", "sayildi", "kayip"}
        self.sonraki_id = 0
        self.toplam_sayac = 0
        self.gecis_kareleri = []

    def guncelle(self, tespitler, kare_no):
        aktif_merkezler = [t["center"] for t in tespitler]
        eslesen_nesne_idleri = set()
        eslesen_tespit_indeksleri = set()

        # Mevcut takip edilen nesneleri en yakın yeni tespitlerle eşleştir
        aday_ciftler = []
        for obj_id, veri in self.nesneler.items():
            for t_idx, (cx, cy) in enumerate(aktif_merkezler):
                # Bant soldan sağa aktığı için geriye büyük sıçrama olamaz
                dx = cx - veri["cx"]
                dy = abs(cy - veri["cy"])
                if -5 <= dx <= self.maks_mesafe and dy <= 20:
                    mesafe = np.hypot(dx, dy)
                    aday_ciftler.append((mesafe, obj_id, t_idx))

        aday_ciftler.sort(key=lambda item: item[0])

        for _, obj_id, t_idx in aday_ciftler:
            if obj_id in eslesen_nesne_idleri or t_idx in eslesen_tespit_indeksleri:
                continue

            eslesen_nesne_idleri.add(obj_id)
            eslesen_tespit_indeksleri.add(t_idx)

            onceki_x = self.nesneler[obj_id]["cx"]
            yeni_x, yeni_y = aktif_merkezler[t_idx]

            # Soldan sağa çizgi geçişi kontrolü (prev_x < 480 <= curr_x)
            if (
                not self.nesneler[obj_id]["sayildi"]
                and onceki_x < self.cizgi_x <= yeni_x
            ):
                self.nesneler[obj_id]["sayildi"] = True
                self.toplam_sayac += 1
                self.gecis_kareleri.append(kare_no)

            self.nesneler[obj_id]["cx"] = yeni_x
            self.nesneler[obj_id]["cy"] = yeni_y
            self.nesneler[obj_id]["kayip"] = 0

        # Eşleşmeyen eski nesnelerin kayıp sayacını artır
        silinecekler = []
        for obj_id in self.nesneler:
            if obj_id not in eslesen_nesne_idleri:
                self.nesneler[obj_id]["kayip"] += 1
                if self.nesneler[obj_id]["kayip"] > 5:
                    silinecekler.append(obj_id)
        for obj_id in silinecekler:
            del self.nesneler[obj_id]

        # Eşleşmeyen yeni tespitleri yeni nesne olarak kaydet
        for t_idx, (cx, cy) in enumerate(aktif_merkezler):
            if t_idx not in eslesen_tespit_indeksleri:
                self.nesneler[self.sonraki_id] = {
                    "cx": cx,
                    "cy": cy,
                    "sayildi": cx >= self.cizgi_x,
                    "kayip": 0,
                }
                self.sonraki_id += 1


def video_isle_ve_karsilastir(video_yolu, cikti_yolu, json_yolu, sablonlar, skor_esigi=0.72):
    if not os.path.exists(video_yolu):
        raise FileNotFoundError(f"Video bulunamadı: {video_yolu}")

    with open(json_yolu, "r", encoding="utf-8") as f:
        gt = json.load(f)

    sayim_x = gt.get("sayim_cizgisi_x", 480)
    cap = cv2.VideoCapture(video_yolu)
    genislik = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    yukseklik = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(cikti_yolu, fourcc, fps, (genislik, yukseklik))

    takipci = KonveyorTakipci(sayim_cizgisi_x=sayim_x, maks_mesafe=30.0)
    kare_no = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        tespitler = karede_parca_bul(gray, sablonlar, skor_esigi=skor_esigi)
        takipci.guncelle(tespitler, kare_no)

        # --- Çıktı karesi üzerine görselleştirme ---
        # Sayım çizgisi (x = 480)
        cv2.line(frame, (sayim_x, 0), (sayim_x, yukseklik), (0, 0, 255), 2)
        cv2.putText(
            frame,
            f"x = {sayim_x}",
            (sayim_x + 8, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
        )

        # Tespit edilen hedef parçaları kutu ve merkez noktası ile işaretle
        for t in tespitler:
            x, y, w, h = t["box"]
            cx, cy = int(round(t["center"][0])), int(round(t["center"][1]))
            renk = (0, 220, 0) if cx >= sayim_x else (255, 200, 0)
            cv2.rectangle(frame, (x, y), (x + w, y + h), renk, 2)
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
            cv2.putText(
                frame,
                f"{t['score']:.2f}",
                (x, max(15, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                renk,
                1,
            )

        # Üst sol köşeye canlı sayaç paneli çiz
        cv2.rectangle(frame, (15, 15), (330, 90), (20, 20, 20), -1)
        cv2.putText(
            frame,
            f"Sayilan Hedef Parca: {takipci.toplam_sayac}",
            (25, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"Kare: {kare_no}",
            (25, 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (220, 220, 220),
            1,
        )

        writer.write(frame)
        kare_no += 1

    cap.release()
    writer.release()

    # --- Doğru cevap JSON dosyası ile karşılaştırma ---
    gt_hedef = gt["cizgiyi_gecen_hedef_parca"]
    gt_diger = gt["cizgiyi_gecen_diger_parca"]
    gt_kareler = [g["kare"] for g in gt["gecisler"] if g["tur"] == "hedef"]

    print("=" * 72)
    print(f"VİDEO: {video_yolu}  ->  Çıktı Kaydedildi: {cikti_yolu}")
    print("=" * 72)
    print(f"Bulunan Hedef Parça Sayısı : {takipci.toplam_sayac}")
    print(f"JSON Doğru Hedef Sayısı    : {gt_hedef} (Diğer Parça: {gt_diger})")
    print(f"Fark                       : {takipci.toplam_sayac - gt_hedef}")
    print(f"Tespit Geçiş Kareleri      : {takipci.gecis_kareleri}")
    print(f"JSON Geçiş Kareleri        : {gt_kareler}")
    print()


if __name__ == "__main__":
    template = cv2.imread("sablon_konveyor.png", cv2.IMREAD_GRAYSCALE)
    if template is None:
        raise FileNotFoundError("sablon_konveyor.png bulunamadı.")

    sablon_seti = dondurulmus_sablonlar_olustur(template, acilar=(-15, 0, 15))

    gorevler = [
        ("konveyor_kolay.mp4", "konveyor_kolay_cikti.mp4", "konveyor_kolay_dogru_cevap.json"),
        ("konveyor_zor.mp4", "konveyor_zor_cikti.mp4", "konveyor_zor_dogru_cevap.json"),
    ]

    for video_dosyasi, cikti_dosyasi, json_dosyasi in gorevler:
        video_isle_ve_karsilastir(
            video_dosyasi, cikti_dosyasi, json_dosyasi, sablon_seti, skor_esigi=0.72
        )