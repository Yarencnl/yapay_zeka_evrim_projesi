"""
goster.py - Evrimi canli izlemek icin gorsellestirme (sunum demosu).


Solda dunya (mavi canlilar, yesil yiyecekler, kirmizi ucgen avcilar), sagda panel vardir:
  - Nesiller boyunca ortalama / en iyi puan ve hayatta kalma orani grafigi
    (kural ve rastgele referans cizgileriyle)
  - O anki liderin beyni: baglantilar (mavi = pozitif, kirmizi = negatif agirlik) ve
    noronlarin anlik etkinligi

Tuslar:
  BOSLUK = hizli mod (cizmeden nesil atlar)     P = duraklat / devam
  YUKARI / ASAGI = izleme hizi                  G = liderin gorus alanini ac / kapa
  A = avcilari ac / kapa (evrim bastan baslar)  R = evrimi bastan baslat
  ESC = cikis
"""
from collections import deque

import numpy as np
import pygame

from evrim_sim import Ayar, Dunya, GORUS, N_CIKTI, en_yakin, referans, yeni_nesil

PENCERE, PANEL, ALT = 700, 320, 40     
IZ = 25                                 
HIZLAR = [15, 30, 60, 120, 240]         
N_AVCI = 3                             

ZEMIN, KOYU, ACIK, SOLUK = (245, 245, 240), (30, 30, 35), (235, 235, 235), (140, 140, 150)
MAVI, YESIL, KIRMIZI, TURUNCU = (90, 160, 255), (90, 210, 120), (230, 70, 70), (240, 150, 30)
MOR, AVCI_RENK = (190, 140, 255), (200, 40, 40)

rng = np.random.default_rng(0)

pygame.init()
ekran = pygame.display.set_mode((PENCERE + PANEL, PENCERE + ALT))
pygame.display.set_caption("Sinir ağı tabanlı evrimsel simülasyon")
yazi = pygame.font.SysFont("arial", 18)
kucuk = pygame.font.SysFont("arial", 14)
baslik = pygame.font.SysFont("arial", 22, bold=True)
saat = pygame.time.Clock()


def yaz(metin, x, y, font=kucuk, renk=ACIK, sag=False):
    resim = font.render(metin, True, renk)
    ekran.blit(resim, (x - resim.get_width() if sag else x, y))


def kesikli(renk, x0, x1, y):
    for x in range(x0, x1, 10):
        pygame.draw.line(ekran, renk, (x, y), (min(x + 5, x1), y), 1)


def beyin_ici(genom, girdi):
    """Tek bir beynin agirlik matrisleri ve noron etkinlikleri (cizim icin)."""
    g, n_girdi = ayar.n_gizli, ayar.n_girdi
    if g == 0:
        k = n_girdi * N_CIKTI
        W = genom[:k].reshape(n_girdi, N_CIKTI)
        return [W], [girdi, np.tanh(girdi @ W + genom[k:])]
    a = n_girdi * g
    b = a + g
    c = b + g * N_CIKTI
    W1, W2 = genom[:a].reshape(n_girdi, g), genom[b:c].reshape(g, N_CIKTI)
    gizli = np.tanh(girdi @ W1 + genom[a:b])
    return [W1, W2], [girdi, gizli, np.tanh(gizli @ W2 + genom[c:])]


def dunya_ciz(lider):
    ekran.set_clip(pygame.Rect(0, 0, PENCERE, PENCERE))
    ekran.fill(ZEMIN)
    for eski in izler:                                        
        for x, y in eski * olcek:
            ekran.set_at((int(x), int(y)), (185, 190, 205))
    for x, y in dunya.yiyecek * olcek:
        pygame.draw.circle(ekran, (60, 170, 70), (int(x), int(y)), 4)
    for x, y, yas, renk in efektler:                          
        pygame.draw.circle(ekran, renk, (int(x), int(y)), 5 + 2 * yas, 1)

    lx, ly = dunya.konum[lider] * olcek
    if gorus:                                                
        pygame.draw.circle(ekran, (200, 200, 210), (int(lx), int(ly)), int(GORUS * olcek), 1)
        _, mesafe, fark = en_yakin(dunya.konum[[lider]], dunya.yiyecek, ayar.kenar)
        if mesafe[0] < GORUS:
            hx, hy = (dunya.konum[lider] + fark[0]) * olcek
            pygame.draw.line(ekran, (60, 170, 70), (lx, ly), (hx, hy), 1)

    en_cok = max(dunya.puan.max(), 1)
    for i, ((x, y), a, p) in enumerate(zip(dunya.konum * olcek, dunya.yon, dunya.puan)):
        if not dunya.hayatta[i]:                              
            pygame.draw.line(ekran, SOLUK, (x - 4, y - 4), (x + 4, y + 4), 2)
            pygame.draw.line(ekran, SOLUK, (x - 4, y + 4), (x + 4, y - 4), 2)
            continue
        renk = (40, 80, int(90 + 165 * p / en_cok))           
        pygame.draw.circle(ekran, renk, (int(x), int(y)), 6)
        pygame.draw.line(ekran, (20, 20, 20), (int(x), int(y)),
                         (int(x + 10 * np.cos(a)), int(y + 10 * np.sin(a))), 2)
        if nesil > 0 and i < ayar.elit:                      
            pygame.draw.circle(ekran, TURUNCU, (int(x), int(y)), 8, 2)
    if dunya.hayatta[lider]:
        pygame.draw.circle(ekran, KIRMIZI, (int(lx), int(ly)), 11, 2)

    for (x, y), a, bekleme in zip(dunya.avci * olcek, dunya.avci_yon, dunya.avci_bekleme):
        renk = (150, 110, 110) if bekleme else AVCI_RENK      
        koseler = [(x + 13 * np.cos(a + da), y + 13 * np.sin(a + da)) for da in (0, 2.5, -2.5)]
        pygame.draw.polygon(ekran, renk, koseler)
        pygame.draw.polygon(ekran, (60, 10, 10), koseler, 2)
    ekran.set_clip(None)


def grafik_ciz(x0, y0, w, h):
    ust = max(12.0, 1.1 * max([v[1] for v in gecmis], default=0))
    n = max(20, len(gecmis))
    px = lambda g: x0 + int(w * g / (n - 1))
    py = lambda v: y0 + h - int(h * v / ust)
    pygame.draw.rect(ekran, (45, 45, 52), (x0, y0, w, h))
    kesikli(ACIK, x0, x0 + w, py(kural_puani))
    kesikli(SOLUK, x0, x0 + w, py(rastgele_puani))
    yaz("kural", x0 + w - 4, py(kural_puani) + 2, renk=ACIK, sag=True)
    yaz("rastgele", x0 + w - 4, py(rastgele_puani) - 16, renk=SOLUK, sag=True)
    egriler = [(1, YESIL, 1), (0, MAVI, 1)] + ([(2, MOR, ust)] if ayar.avci else [])
    for sutun, renk, carpan in egriler:                       
        noktalar = [(px(g), py(v[sutun] * carpan)) for g, v in enumerate(gecmis)]
        if len(noktalar) > 1:
            pygame.draw.lines(ekran, renk, False, noktalar, 2)
        elif noktalar:
            pygame.draw.circle(ekran, renk, noktalar[0], 3)
    yaz(f"{ust:.0f}", x0 - 6, y0 - 6, renk=SOLUK, sag=True)
    yaz("0", x0 - 6, y0 + h - 10, renk=SOLUK, sag=True)
    yaz("0", x0, y0 + h + 4, renk=SOLUK)
    yaz(f"nesil {n - 1}", x0 + w, y0 + h + 4, renk=SOLUK, sag=True)
    if ayar.avci:
        yaz("%100", x0 + w + 2, y0 - 6, renk=MOR)


def beyin_ciz(lider, x0, y0, w, h):
    agirliklar, etkinlik = beyin_ici(genomlar[lider], dunya.girdi[lider])
    sutun = np.linspace(x0, x0 + w, len(etkinlik)).astype(int)
    yer = [[(int(x), int(y0 + h * (j + 1) / (len(k) + 1))) for j in range(len(k))]
           for x, k in zip(sutun, etkinlik)]
    for W, sol, sag in zip(agirliklar, yer, yer[1:]):         
        for i, a in enumerate(sol):
            for j, b in enumerate(sag):
                kalinlik = 1 + int(min(3, abs(W[i, j]) * 1.5))
                pygame.draw.line(ekran, MAVI if W[i, j] > 0 else KIRMIZI, a, b, kalinlik)
    for noktalar, degerler in zip(yer, etkinlik):             
        for nokta, v in zip(noktalar, np.clip(degerler, -1, 1)):
            acik = int(255 * (1 - abs(v)))
            renk = (acik, acik, 255) if v > 0 else (255, acik, acik)
            pygame.draw.circle(ekran, renk, nokta, 10)
            pygame.draw.circle(ekran, KOYU, nokta, 10, 2)
    for nokta, ad in zip(yer[0], ["yiyecek açı", "yiyecek yakın", "avcı açı", "avcı yakın"]):
        yaz(ad, nokta[0] - 16, nokta[1] - 8, sag=True)
    for nokta, ad in zip(yer[-1], ["dönüş", "hız"]):
        yaz(ad, nokta[0] + 16, nokta[1] - 8)


def ciz():
    puan, hayatta = dunya.puan, dunya.hayatta
    lider = int(np.argmax(np.where(hayatta, puan, -1)))       
    dunya_ciz(lider)

    x = PENCERE + 16                                          
    pygame.draw.rect(ekran, KOYU, (PENCERE, 0, PANEL, PENCERE))
    yaz(f"Nesil {nesil}", x, 12, baslik)
    yaz(f"Adım {adim}/{ayar.omur}", PENCERE + PANEL - 16, 18, renk=SOLUK, sag=True)
    sag_kalan = f"   hayatta {hayatta.sum()}/{ayar.pop}" if ayar.avci else ""
    yaz(f"Bu nesil:  ort. {puan.mean():.1f}   en iyi {puan.max():.0f}{sag_kalan}", x, 46)
    onceki = "-"
    if gecmis:
        ort, eniyi, oran = gecmis[-1]
        onceki = f"ort. {ort:.1f}   en iyi {eniyi:.0f}" + (f"   hayatta %{100 * oran:.0f}" if ayar.avci else "")
    yaz(f"Önceki nesil:  {onceki}", x, 66, renk=SOLUK)

    yaz("Puan (yenen yiyecek)", x, 100, yazi)
    pygame.draw.line(ekran, MAVI, (x, 132), (x + 18, 132), 2)
    yaz("ortalama", x + 24, 124)
    pygame.draw.line(ekran, YESIL, (x + 96, 132), (x + 114, 132), 2)
    yaz("en iyi", x + 120, 124)
    if ayar.avci:
        pygame.draw.line(ekran, MOR, (x + 172, 132), (x + 190, 132), 2)
        yaz("hayatta %", x + 196, 124)
    grafik_ciz(PENCERE + 40, 152, PANEL - 80, 180)

    yaz("Liderin beyni", x, 370, yazi)
    yaz("mavi: pozitif   kırmızı: negatif", x, 394, renk=SOLUK)
    beyin_ciz(lider, PENCERE + 112, 415, PANEL - 176, 235)
    pygame.draw.circle(ekran, KIRMIZI, (x + 6, 668), 6, 2)
    yaz("lider", x + 18, 660)
    pygame.draw.circle(ekran, TURUNCU, (x + 76, 668), 6, 2)
    yaz("geçen neslin en iyileri", x + 88, 660)

    pygame.draw.rect(ekran, (20, 20, 22), (0, PENCERE, PENCERE + PANEL, ALT))  
    durum = "HIZLI MOD" if hizli else "DURAKLATILDI" if durak else f"{HIZLAR[hiz_i]} kare/sn"
    yaz(f"{durum}    BOŞLUK: hızlı mod   P: duraklat   ↑↓: hız   G: görüş   "
        f"A: avcılar {'açık' if ayar.avci else 'kapalı'}   R: baştan   ESC: çıkış", 10, PENCERE + 10, yazi)
    pygame.display.flip()


def kur(n_avci):
    """Verilen avci sayisiyla evrimi sifirdan kurar: ayar, referans puanlari, ilk beyinler."""
    global ayar, olcek, kural_puani, rastgele_puani, genomlar, nesil, gecmis
    ayar = Ayar(avci=n_avci)
    olcek = PENCERE / ayar.kenar                              
    kural_puani = referans(ayar, 0, "kural")                  
    rastgele_puani = referans(ayar, 0, "rastgele")
    genomlar = rng.normal(0, 1, (ayar.pop, ayar.n_gen))
    nesil, gecmis = 0, []              


kur(N_AVCI)
hizli, durak, gorus, hiz_i, calisiyor = False, False, True, 2, True

while calisiyor:
    dunya = Dunya(ayar.pop, ayar, rng)                        
    izler, efektler = deque(maxlen=IZ), []
    adim, sifirla = 0, None                                   

    while adim < ayar.omur and calisiyor and sifirla is None:
        for olay in pygame.event.get():
            if olay.type == pygame.QUIT:
                calisiyor = False
            elif olay.type == pygame.KEYDOWN:
                if olay.key == pygame.K_ESCAPE:
                    calisiyor = False
                elif olay.key == pygame.K_SPACE:
                    hizli = not hizli
                elif olay.key == pygame.K_p:
                    durak = not durak
                elif olay.key == pygame.K_g:
                    gorus = not gorus
                elif olay.key == pygame.K_r:
                    sifirla = ayar.avci
                elif olay.key == pygame.K_a:
                    sifirla = 0 if ayar.avci else N_AVCI
                elif olay.key == pygame.K_UP:
                    hiz_i = min(hiz_i + 1, len(HIZLAR) - 1)
                elif olay.key == pygame.K_DOWN:
                    hiz_i = max(hiz_i - 1, 0)
        if durak and not hizli:                               
            ciz()
            saat.tick(30)
            continue

        dunya.adim(genomlar)                                  
        adim += 1

        if hizli:
            continue
        izler.append(dunya.konum.copy())
        efektler = [[x, y, yas + 1, renk] for x, y, yas, renk in efektler if yas < 4]
        efektler += [[x, y, 0, (60, 170, 70)] for x, y in dunya.konum[dunya.yiyen] * olcek]
        efektler += [[x, y, 0, AVCI_RENK] for x, y in dunya.konum[dunya.olen] * olcek]
        ciz()
        saat.tick(HIZLAR[hiz_i])

    if not calisiyor:
        break
    if sifirla is not None:                                   
        kur(sifirla)
        continue
    gecmis.append((dunya.puan.mean(), dunya.puan.max(), dunya.hayatta.mean()))
    if hizli:                                                 
        izler.clear()
        efektler = []
        ciz()
    genomlar = yeni_nesil(genomlar, dunya.puan, ayar, rng)
    nesil += 1

pygame.quit()
