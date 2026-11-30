"""
deneyler.py - Tum deneyleri kosar; tablo (CSV) ve grafikleri (PNG) 'sonuclar' klasorune yazar.

Deney 1: Mutasyon orani      Deney 2: Populasyon buyuklugu      Deney 3: Gizli noron sayisi
Deney 4: Avci sayisi (canlilar avcidan kacmayi ogreniyor mu?)
Her kosul 10 farkli seed ile tekrarlanir. Calistirma:  python deneyler.py
Biten kosular 'sonuclar/onbellek' klasorune kaydedilir; yarida kesilirse kaldigi yerden surer.
Her seyi bastan kosmak icin 'sonuclar/onbellek' klasorunu silin.
"""
import csv
import os
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evrim_sim import Ayar, beyin, evrimles, nesil_kos, referans, DONUS

SEEDLER = range(10)
KLASOR = "sonuclar"
DENEYLER = {  
    "mutasyon": ("mut_oran", [0.0, 0.01, 0.1, 0.5], "Mutasyon oranı"),
    "populasyon": ("pop", [20, 50, 100], "Popülasyon büyüklüğü"),
    "gizli_noron": ("n_gizli", [0, 2, 6, 16], "Gizli nöron sayısı"),
    "avci": ("avci", [0, 2, 4], "Avcı sayısı"),
}


def tek_kosu(gorev):
    """Bir (ayar, deger, seed) ucglusu icin evrimi kosar. Paralel calisir."""
    alan, deger, seed = gorev
    dosya = f"{KLASOR}/onbellek/{alan}_{deger}_{seed}.npy"
    if os.path.exists(dosya):          
        return alan, deger, seed, np.load(dosya)
    gecmis, _, _ = evrimles(Ayar(**{alan: deger}), seed)
    np.save(dosya, gecmis)
    return alan, deger, seed, gecmis


def esik_nesli(ortalama, esik):
    """Ortalama puanin esigi ilk gectigi nesil (hic gecmediyse NaN)."""
    gecen = np.where(ortalama >= esik)[0]
    return float(gecen[0]) if len(gecen) else np.nan


def main():
    os.makedirs(f"{KLASOR}/onbellek", exist_ok=True)
    varsayilan = Ayar()

    rastgele = [referans(varsayilan, s, "rastgele") for s in SEEDLER]
    kural = [referans(varsayilan, s, "kural") for s in SEEDLER]
    esik = 0.8 * np.mean(kural)   
    print(f"Rastgele {np.mean(rastgele):.2f}   Kural {np.mean(kural):.2f}   Esik {esik:.2f}")

    gorevler = sorted({(alan, d, s) for alan, degerler, _ in DENEYLER.values()
                       for d in degerler for s in SEEDLER})
    with Pool() as havuz:
        sonuc = {(a, d, s): g for a, d, s, g in havuz.imap_unordered(tek_kosu, gorevler)}
    print(f"{len(sonuc)} kosu tamamlandi")

    with open(f"{KLASOR}/ham_veri.csv", "w", newline="") as f:
        y = csv.writer(f)
        y.writerow(["ayar", "deger", "seed", "nesil", "ortalama_puan", "en_iyi_puan", "hayatta_orani"])
        for (a, d, s), g in sorted(sonuc.items()):
            for n, (ort, eniyi, hayatta) in enumerate(g):
                y.writerow([a, d, s, n, f"{ort:.3f}", f"{eniyi:.0f}", f"{hayatta:.3f}"])

    with open(f"{KLASOR}/ozet_tablo.csv", "w", newline="") as f:
        y = csv.writer(f)
        y.writerow(["deney", "deger", "son10_ortalama", "son10_std", "en_iyi_ortalama",
                    "esik_nesli_ortalama", "esik_nesli_std", "esige_ulasan_kosu", "son10_hayatta_yuzde"])
        y.writerow(["referans", "rastgele", f"{np.mean(rastgele):.2f}", f"{np.std(rastgele):.2f}", "", "", "", "", ""])
        y.writerow(["referans", "kural", f"{np.mean(kural):.2f}", f"{np.std(kural):.2f}", "", "", "", "", ""])
        for ad, (alan, degerler, _) in DENEYLER.items():
            for d in degerler:
                kosular = [sonuc[(alan, d, s)] for s in SEEDLER]
                son = [g[-10:, 0].mean() for g in kosular]     
                eniyi = [g[-10:, 1].mean() for g in kosular]  
                en = np.array([esik_nesli(g[:, 0], esik) for g in kosular])
                ulasan = int(np.sum(~np.isnan(en)))
                y.writerow([ad, d, f"{np.mean(son):.2f}", f"{np.std(son):.2f}", f"{np.mean(eniyi):.2f}",
                            f"{np.nanmean(en):.1f}" if ulasan else "", f"{np.nanstd(en):.1f}" if ulasan else "",
                            f"{ulasan}/{len(kosular)}",
                            f"{100 * np.mean([g[-10:, 2].mean() for g in kosular]):.1f}"])

    temel = np.array([sonuc[("mut_oran", 0.1, s)] for s in SEEDLER])   
    x = np.arange(temel.shape[1])
    plt.figure(figsize=(7, 4.2))
    for sutun, etiket, renk in [(0, "Popülasyon ortalaması", "tab:blue"), (1, "En iyi canlı", "tab:green")]:
        ort, std = temel[:, :, sutun].mean(0), temel[:, :, sutun].std(0)
        plt.plot(x, ort, color=renk, label=etiket)
        plt.fill_between(x, ort - std, ort + std, color=renk, alpha=0.2)
    plt.axhline(np.mean(kural), color="k", ls="--", label="Elle yazılmış kural")
    plt.axhline(np.mean(rastgele), color="gray", ls=":", label="Rastgele hareket")
    plt.xlabel("Nesil"); plt.ylabel("Puan (yenen yiyecek)")
    plt.title("Temel koşu: nesiller boyunca öğrenme (10 seed, ortalama ± std)")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(f"{KLASOR}/1_ogrenme_egrisi.png", dpi=150); plt.close()

    for no, (ad, (alan, degerler, etiket)) in enumerate(DENEYLER.items(), start=2):
        if ad == "avci":                                      
            continue
        fig, (sol, sag) = plt.subplots(1, 2, figsize=(11, 4.2))
        son_ort, son_std = [], []
        for d in degerler:
            veri = np.array([sonuc[(alan, d, s)][:, 0] for s in SEEDLER])
            ort, std = veri.mean(0), veri.std(0)
            cizgi, = sol.plot(x, ort, label=f"{d}")
            sol.fill_between(x, ort - std, ort + std, color=cizgi.get_color(), alpha=0.15)
            son = veri[:, -10:].mean(1)
            son_ort.append(son.mean()); son_std.append(son.std())
        sol.axhline(np.mean(kural), color="k", ls="--", lw=1)
        sol.set_xlabel("Nesil"); sol.set_ylabel("Popülasyon ortalama puanı")
        sol.set_title("Öğrenme eğrileri"); sol.legend(title=etiket); sol.grid(alpha=0.3)
        sag.bar([str(d) for d in degerler], son_ort, yerr=son_std, capsize=5, color="tab:blue", alpha=0.8)
        sag.axhline(np.mean(kural), color="k", ls="--", lw=1, label="Kural")
        sag.set_xlabel(etiket); sag.set_ylabel("Son 10 neslin ortalama puanı")
        sag.set_title("Son performans"); sag.legend(); sag.grid(alpha=0.3, axis="y")
        fig.suptitle(f"Deney {no - 1}: {etiket} (10 seed, ortalama ± std)")
        fig.tight_layout(); fig.savefig(f"{KLASOR}/{no}_{ad}.png", dpi=150); plt.close(fig)

    _, ilk, son = evrimles(varsayilan, seed=0)
    fig, eksenler = plt.subplots(1, 2, figsize=(10, 5))
    for eksen, genomlar, baslik in [(eksenler[0], ilk, "İlk nesil (rastgele beyinler)"),
                                    (eksenler[1], son, f"{varsayilan.nesil}. nesil (evrimleşmiş)")]:
        puan, _, yollar = nesil_kos(genomlar, varsayilan, np.random.default_rng(1), iz=True)
        for c in range(8):                                
            yol = yollar[:, c, :].copy()
            atlama = np.abs(np.diff(yol, axis=0)).max(1) > varsayilan.kenar / 2
            yol[1:][atlama] = np.nan                     
            eksen.plot(yol[:, 0], yol[:, 1], lw=1)
        eksen.set_xlim(0, varsayilan.kenar); eksen.set_ylim(0, varsayilan.kenar)
        eksen.set_aspect("equal"); eksen.set_xticks([]); eksen.set_yticks([])
        eksen.set_title(f"{baslik}\nortalama puan {puan.mean():.1f}")
    fig.suptitle("Sekiz canlının bir ömür boyunca izlediği yollar")
    fig.tight_layout(); fig.savefig(f"{KLASOR}/5_yollar.png", dpi=150); plt.close(fig)

    puan = np.mean([nesil_kos(son, varsayilan, np.random.default_rng(s))[0] for s in range(5)], axis=0)
    en_iyi = son[[np.argmax(puan)]]                       
    aci = np.linspace(-1, 1, 201)                         
    fig, (sol, sag) = plt.subplots(1, 2, figsize=(11, 4.2))
    for yakinlik in [0.2, 0.5, 0.9]:
        girdi = np.stack([aci, np.full_like(aci, yakinlik)], 1)
        cikti = np.vstack([beyin(en_iyi, g[None], varsayilan.n_gizli) for g in girdi])
        sol.plot(aci * 180, cikti[:, 0], label=f"yakınlık {yakinlik}")
        sag.plot(aci * 180, (cikti[:, 1] + 1) / 2, label=f"yakınlık {yakinlik}")
    sol.plot(aci * 180, np.clip(aci * np.pi / DONUS, -1, 1), "k--", label="Kural")
    sag.plot(aci * 180, np.ones_like(aci), "k--", label="Kural")
    sol.set_ylabel("Dönüş çıktısı (-1 sağ, +1 sol)"); sag.set_ylabel("Hız oranı (0–1)")
    for e in (sol, sag):
        e.set_xlabel("Yiyeceğin açısı (derece)"); e.legend(); e.grid(alpha=0.3)
    fig.suptitle("Evrimleşmiş en iyi beynin davranışı (seed 0)")
    fig.tight_layout(); fig.savefig(f"{KLASOR}/6_beyin_davranisi.png", dpi=150); plt.close(fig)
    np.save(f"{KLASOR}/en_iyi_beyin.npy", en_iyi)

    alan, degerler, etiket = DENEYLER["avci"]
    fig, (sol, sag) = plt.subplots(1, 2, figsize=(11, 4.2))
    for d in degerler:
        veri = np.array([sonuc[(alan, d, s)] for s in SEEDLER])
        for eksen, v in [(sol, veri[:, :, 0]), (sag, 100 * veri[:, :, 2])]:
            ort, std = v.mean(0), v.std(0)
            cizgi, = eksen.plot(x, ort, label=f"{d}")
            eksen.fill_between(x, ort - std, ort + std, color=cizgi.get_color(), alpha=0.15)

        ayar_d, bos = Ayar(avci=d), np.zeros((varsayilan.pop, Ayar(avci=d).n_gen))
        kural_d = [nesil_kos(bos, ayar_d, np.random.default_rng(s), "kural") for s in range(50)]
        sol.axhline(np.mean([p.mean() for p, _ in kural_d]), color=cizgi.get_color(), ls="--", lw=1)
        sag.axhline(100 * np.mean([h.mean() for _, h in kural_d]), color=cizgi.get_color(), ls="--", lw=1)
    sol.set_ylabel("Popülasyon ortalama puanı"); sol.set_title("Öğrenme eğrileri")
    sag.set_ylabel("Ömür sonunda hayatta kalan (%)"); sag.set_title("Hayatta kalma")
    for eksen in (sol, sag):
        eksen.set_xlabel("Nesil"); eksen.legend(title=etiket); eksen.grid(alpha=0.3)
    fig.suptitle("Deney 4: Avcı sayısı (10 seed, ortalama ± std; kesikli çizgi: avcıyı umursamayan kural)")
    fig.tight_layout(); fig.savefig(f"{KLASOR}/7_avci.png", dpi=150); plt.close(fig)
    print("Tablo ve grafikler 'sonuclar' klasorune yazildi.")


if __name__ == "__main__":
    main()
