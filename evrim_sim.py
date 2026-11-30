"""
evrim_sim.py - Sinir agi tabanli evrimsel simulasyon (cekirdek)

Dunya : Kenarlari birbirine bagli (torus) kare bir alan. Icinde yiyecekler ve
        (istenirse) avcilar var.
Canli : Kucuk bir sinir agi (beyin) ile hareket eder. Beyin en yakin yiyecegin
        acisini ve yakinligini girdi alir; avci varsa en yakin avcinin acisi ve
        yakinligi da eklenir. 2 cikti verir (donus, hiz).
Avci  : Evrimlesmez; sabit bir kuralla gorus alanindaki en yakin canliyi kovalar.
        Yakaladigi canli olur, yani omrunun kalaninda yiyecek yiyemez.
Evrim : Her nesil sabit sure yasar. Puan = yenen yiyecek sayisi.
        Yuksek puanlilar secilir; caprazlama ve mutasyonla yeni nesil olusur.
        Geri yayilim (backpropagation) YOKTUR; agirliklar yalnizca evrimle degisir.
"""
from dataclasses import dataclass
import numpy as np

GORUS = 25.0         
HIZ = 2.0           
DONUS = 0.3          
YEME = 2.0           
N_CIKTI = 2          
AVCI_GORUS = 30.0    
AVCI_HIZ = 1.9       
YAKALAMA = 4.0       
AVCI_DINLENME = 15   


@dataclass
class Ayar:
    """Deneylerde degistirilen ayarlar."""
    pop: int = 50               
    nesil: int = 60             
    omur: int = 300             
    n_gizli: int = 6            
    mut_oran: float = 0.1       
    mut_siddet: float = 0.3     
    elit: int = 2               
    turnuva: int = 3            
    yiyecek_orani: float = 0.5  
    alan_orani: float = 400.0   
    avci: int = 0               
    @property
    def kenar(self):            
        return float(np.sqrt(self.pop * self.alan_orani))

    @property
    def n_yiyecek(self):
        return int(self.pop * self.yiyecek_orani)

    @property
    def n_girdi(self):          
        return 4 if self.avci else 2

    @property
    def n_gen(self):            
        if self.n_gizli == 0:
            return self.n_girdi * N_CIKTI + N_CIKTI
        return self.n_girdi * self.n_gizli + self.n_gizli + self.n_gizli * N_CIKTI + N_CIKTI



def beyin(genomlar, girdi, n_gizli):
    """Tum canlilarin beyinlerini ayni anda calistirir.
    genomlar: (pop, n_gen) agirliklar   girdi: (pop, n_girdi)   donus: (pop, 2), -1..1
    """
    n_girdi = girdi.shape[1]
    if n_gizli == 0:  
        k = n_girdi * N_CIKTI
        W = genomlar[:, :k].reshape(-1, n_girdi, N_CIKTI)
        b = genomlar[:, k:]
        return np.tanh(np.einsum("pi,pio->po", girdi, W) + b)
    a = n_girdi * n_gizli           
    b_ = a + n_gizli               
    c = b_ + n_gizli * N_CIKTI      
    W1 = genomlar[:, :a].reshape(-1, n_girdi, n_gizli)
    b1 = genomlar[:, a:b_]
    W2 = genomlar[:, b_:c].reshape(-1, n_gizli, N_CIKTI)
    b2 = genomlar[:, c:]
    gizli = np.tanh(np.einsum("pi,pih->ph", girdi, W1) + b1)
    return np.tanh(np.einsum("ph,pho->po", gizli, W2) + b2)



def en_yakin(konum, hedef, kenar, gecerli=None):
    """'konum'daki her nokta icin en yakin hedefin sirasi, mesafesi ve yon vektoru.
    gecerli verilirse yalnizca gecerli[j] dogru olan hedefler sayilir.
    """
    fark = hedef[None, :, :] - konum[:, None, :]        
    fark = (fark + kenar / 2) % kenar - kenar / 2       
    mesafe = np.hypot(fark[..., 0], fark[..., 1])
    if gecerli is not None:
        mesafe[:, ~gecerli] = np.inf
    sira = np.argmin(mesafe, axis=1)
    i = np.arange(len(konum))
    return sira, mesafe[i, sira], fark[i, sira]


def algila(konum, yon, hedef, kenar):
    """En yakin hedef icin 2 girdi uretir: [aci / pi, yakinlik]. Gorus disiysa ikisi de 0."""
    _, mesafe, fark = en_yakin(konum, hedef, kenar)
    aci = np.arctan2(fark[:, 1], fark[:, 0]) - yon      
    aci = (aci + np.pi) % (2 * np.pi) - np.pi           
    goruyor = mesafe < GORUS
    girdi = np.zeros((len(konum), 2))
    girdi[:, 0] = np.where(goruyor, aci / np.pi, 0.0)
    girdi[:, 1] = np.where(goruyor, 1 - mesafe / GORUS, 0.0)
    return girdi


class Dunya:
    """Bir neslin yasadigi dunya: canlilar, yiyecekler ve avcilar.
    Her 'adim' cagrisi dunyayi bir adim ilerletir. goster.py de bu sinifi kullanir.
    """

    def __init__(self, n, ayar, rng):
        self.ayar, self.rng = ayar, rng
        kenar = ayar.kenar
        self.konum = rng.random((n, 2)) * kenar
        self.yon = rng.random(n) * 2 * np.pi
        self.yiyecek = rng.random((ayar.n_yiyecek, 2)) * kenar
        self.puan = np.zeros(n)                          
        self.hayatta = np.ones(n, dtype=bool)            
        self.avci = rng.random((ayar.avci, 2)) * kenar
        self.avci_yon = rng.random(ayar.avci) * 2 * np.pi
        self.avci_bekleme = np.full(ayar.avci, AVCI_DINLENME)
        self.girdi = self.algila()
        self.yiyen = self.olen = np.array([], dtype=int) 

    def algila(self):
        """Tum canlilar icin beyin girdileri: yiyecek (2) + varsa avci (2)."""
        kenar = self.ayar.kenar
        girdi = algila(self.konum, self.yon, self.yiyecek, kenar)
        if self.ayar.avci:
            girdi = np.hstack([girdi, algila(self.konum, self.yon, self.avci, kenar)])
        return girdi

    def adim(self, genomlar, politika="beyin"):
        """politika: 'beyin' (sinir agi), 'rastgele' (alt sinir), 'kural' (elle yazilmis)."""
        rng, kenar, n = self.rng, self.ayar.kenar, len(self.konum)

        
        sira, mesafe, _ = en_yakin(self.konum, self.yiyecek, kenar)
        yiyen = np.where((mesafe < YEME) & self.hayatta)[0]
        yiyen = yiyen[np.argsort(mesafe[yiyen])]
        _, ilk = np.unique(sira[yiyen], return_index=True)
        self.yiyen = yiyen = yiyen[ilk]
        self.puan[yiyen] += 1
        self.yiyecek[sira[yiyen]] = rng.random((len(yiyen), 2)) * kenar

       
        self.girdi = girdi = self.algila()
        if politika == "beyin":
            cikti = beyin(genomlar, girdi, self.ayar.n_gizli)
        elif politika == "rastgele":
            cikti = rng.uniform(-1, 1, (n, N_CIKTI))
        else:  
            cikti = np.ones((n, N_CIKTI))
            cikti[:, 0] = np.clip(girdi[:, 0] * np.pi / DONUS, -1, 1)


        self.yon = self.yon + cikti[:, 0] * DONUS * self.hayatta
        hiz = (cikti[:, 1] + 1) / 2 * HIZ * self.hayatta    # -1..1 -> 0..HIZ
        yon_vektoru = np.stack([np.cos(self.yon), np.sin(self.yon)], 1)
        self.konum = (self.konum + hiz[:, None] * yon_vektoru) % kenar

    
        self.olen = np.array([], dtype=int)
        if self.ayar.avci:
            self.avcilari_oynat()

    def avcilari_oynat(self):
        """Avcilar: yakindakini yakala, gorduklerini kovala, kimseyi gormuyorsan dolas."""
        rng, kenar = self.rng, self.ayar.kenar
        sira, mesafe, fark = en_yakin(self.avci, self.konum, kenar, self.hayatta)

        yakalayan = (self.avci_bekleme == 0) & (mesafe < YAKALAMA)
        self.olen = np.unique(sira[yakalayan])
        self.hayatta[self.olen] = False
        self.avci_bekleme[yakalayan] = AVCI_DINLENME

        goruyor = mesafe < AVCI_GORUS
        dolasma = self.avci_yon + rng.normal(0, 0.2, len(self.avci))
        self.avci_yon = np.where(goruyor, np.arctan2(fark[:, 1], fark[:, 0]), dolasma)
        hiz = AVCI_HIZ * (self.avci_bekleme == 0)           
        yon_vektoru = np.stack([np.cos(self.avci_yon), np.sin(self.avci_yon)], 1)
        self.avci = (self.avci + hiz[:, None] * yon_vektoru) % kenar
        self.avci_bekleme = np.maximum(self.avci_bekleme - 1, 0)


def nesil_kos(genomlar, ayar, rng, politika="beyin", iz=False):
    """Bir nesli 'omur' adim yasatir.
    Donus: her canlinin puani (yedigi yiyecek) ve omur sonunda hayatta olup olmadigi.
    iz=True ise canlilarin izledigi yollar da dondurulur (cizim icin).
    """
    dunya = Dunya(len(genomlar), ayar, rng)
    yollar = [dunya.konum.copy()] if iz else None
    for _ in range(ayar.omur):
        dunya.adim(genomlar, politika)
        if iz:
            yollar.append(dunya.konum.copy())
    if iz:
        return dunya.puan, dunya.hayatta, np.array(yollar)
    return dunya.puan, dunya.hayatta


def yeni_nesil(genomlar, puan, ayar, rng):
    """Secilim + caprazlama + mutasyon ile bir sonraki nesli uretir."""
    pop, n_gen = genomlar.shape
    yeni = np.empty_like(genomlar)

    en_iyiler = np.argsort(-puan)[: ayar.elit]
    yeni[: ayar.elit] = genomlar[en_iyiler]
    n = pop - ayar.elit

    def sec():
        aday = rng.integers(0, pop, (n, ayar.turnuva))
        return aday[np.arange(n), np.argmax(puan[aday], axis=1)]

    anne, baba = genomlar[sec()], genomlar[sec()]

    cocuk = np.where(rng.random((n, n_gen)) < 0.5, anne, baba)

    degisen = rng.random((n, n_gen)) < ayar.mut_oran
    cocuk = cocuk + degisen * rng.normal(0, ayar.mut_siddet, (n, n_gen))

    yeni[ayar.elit:] = cocuk
    return yeni


def evrimles(ayar, seed, bilgi=False):
    """Bastan sona bir evrim kosusu.
    Donus: gecmis (nesil, 3) -> [ortalama puan, en iyi puan, hayatta kalma orani];
           ilk ve son genomlar.
    """
    rng = np.random.default_rng(seed)
    genomlar = rng.normal(0, 1, (ayar.pop, ayar.n_gen))   
    ilk = genomlar.copy()
    gecmis = np.zeros((ayar.nesil, 3))
    for g in range(ayar.nesil):
        puan, hayatta = nesil_kos(genomlar, ayar, rng)
        gecmis[g] = puan.mean(), puan.max(), hayatta.mean()
        if bilgi and g % 10 == 0:
            print(f"nesil {g:3d}  ortalama {puan.mean():5.2f}  en iyi {puan.max():3.0f}"
                  f"  hayatta %{100 * hayatta.mean():3.0f}")
        if g < ayar.nesil - 1:
            genomlar = yeni_nesil(genomlar, puan, ayar, rng)
    return gecmis, ilk, genomlar


def referans(ayar, seed, politika, tekrar=10):
    """Rastgele ya da kural politikasinin ortalama puani (karsilastirma icin)."""
    rng = np.random.default_rng(seed)
    bos = np.zeros((ayar.pop, ayar.n_gen))
    return float(np.mean([nesil_kos(bos, ayar, rng, politika)[0].mean() for _ in range(tekrar)]))


if __name__ == "__main__":
    for ayar in (Ayar(), Ayar(avci=3)):
        print(f"\n--- {ayar.avci} avci ---")
        print(f"Dunya kenari {ayar.kenar:.0f}, yiyecek {ayar.n_yiyecek}, gen sayisi {ayar.n_gen}")
        gecmis, _, _ = evrimles(ayar, seed=0, bilgi=True)
        print(f"Son 10 nesil ortalamasi : {gecmis[-10:, 0].mean():.2f}"
              f"   hayatta kalma %{100 * gecmis[-10:, 2].mean():.0f}")
        print(f"Rastgele hareket        : {referans(ayar, 0, 'rastgele'):.2f}")
        print(f"Elle yazilmis kural     : {referans(ayar, 0, 'kural'):.2f}")
