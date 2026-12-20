"""Digits üzerinde A, B ve B0 deneylerini CPU'da yeniden üretir."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
cikti = Path('ciktilar')
cikti.mkdir(exist_ok=True)
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, ConfusionMatrixDisplay
from threadpoolctl import threadpool_limits

veri = load_digits()
x = veri.images / 16.
y = veri.target
eg, test = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=42)
# 6×6 konumun her birinde 9 piksel
pencere = np.lib.stride_tricks.sliding_window_view(x, (3,3), axis=(1,2)).reshape(len(x),36,9).copy()
# Çakışmayan 2×2 alanları ortala
kucuk = x.reshape(-1,4,2,4,2).mean(axis=(2,4)).reshape(-1,16)
print('Eğitim',len(eg),'Test',len(test))
i = eg[0]
fig, axes = plt.subplots(1,3,figsize=(8,3))
for ax, resim, ad in zip(axes,[x[i],x[i,2:5,2:5],kucuk[i].reshape(4,4)],
                          ['Giriş • 8×8','Bir yerel alan • 3×3','Genel görünüm • 4×4']):
    ax.imshow(resim, cmap='gray', vmin=0, vmax=1)
    ax.set_title(ad)
    ax.axis('off')
plt.savefig(cikti / 'ornek.png',bbox_inches='tight')
plt.close()

def baslat(tur, tohum):
    rng = np.random.default_rng(tohum)
    boyutlar = {'yerel':(9,8)}
    if tur == 'A':
        boyutlar.update(ikinci=(72,16), gizli=(16,32), cikis=(32,10))
    else:
        boyutlar.update(global_kol=(16,16), gizli=(88,12), cikis=(12,10))
    w = {}
    for ad,(giris,cikis) in boyutlar.items():
        w[ad] = rng.normal(size=(giris,cikis))*np.sqrt(2/giris)
        w[ad+'_b'] = np.zeros(cikis)
    return w

sayilar = {}
for tur in 'AB':
    w = baslat(tur,0)
    sayilar[tur] = sum(a.size for a in w.values())
    print(tur, {k:v.size+w[k+'_b'].size for k,v in w.items() if not k.endswith('_b')}, 'Toplam',sayilar[tur])
print('Azalma (%)', round(100*(1-sayilar['B']/sayilar['A']),2))

def ileri(w, ids, kapali=False):
    n = len(ids)
    def katman(a, ad):
        return np.maximum(0, a @ w[ad] + w[ad+'_b'])
    yerel = katman(pencere[ids].reshape(-1,9),'yerel')
    havuz = yerel.reshape(n,3,2,3,2,8).mean(axis=(2,4)).reshape(n,72)
    if 'ikinci' in w:
        oz = katman(havuz,'ikinci')
    else:
        genel = katman(kucuk[ids],'global_kol')
        if kapali:
            genel = np.zeros_like(genel)  # Sıfır çıktı geri yayılımda da global gradyanı keser.
        oz = np.concatenate([havuz,genel],axis=1)
    h = katman(oz,'gizli')
    skor = h @ w['cikis'] + w['cikis_b']
    e = np.exp(skor-skor.max(axis=1,keepdims=True))
    return e/e.sum(axis=1,keepdims=True), (yerel,havuz,oz,h)

def geri(w, ids, p, ara):
    yerel,havuz,oz,h = ara
    g = {}
    def geri_katman(a, ad, d):
        g[ad] = a.T @ d
        g[ad+'_b'] = d.sum(axis=0)
        return d @ w[ad].T
    d = (p-np.eye(10)[y[ids]])/len(ids)
    dh = geri_katman(h,'cikis',d)
    doz = geri_katman(oz,'gizli',dh*(h>0))
    if 'ikinci' in w:
        dhavuz = geri_katman(havuz,'ikinci',doz*(oz>0))
    else:
        dhavuz = doz[:,:72]
        geri_katman(kucuk[ids],'global_kol',doz[:,72:]*(oz[:,72:]>0))
    dyerel = dhavuz.reshape(-1,3,3,8).repeat(2,1).repeat(2,2).reshape(-1,8)/4
    geri_katman(pencere[ids].reshape(-1,9),'yerel',dyerel*(yerel>0))
    return g

def egit(tur, tohum, epoch=40, lr=.003, kapali=False):
    w = baslat(tur,tohum)
    rng = np.random.default_rng(100+tohum)
    m, v = ({k:np.zeros_like(a) for k,a in w.items()} for _ in range(2))
    kayiplar = []
    t = 0
    for _ in range(epoch):
        sira = rng.permutation(eg)
        toplam = 0
        for j in range(0,len(eg),64):
            ids = sira[j:j+64]
            p, ara = ileri(w,ids,kapali)
            toplam -= np.log(p[np.arange(len(ids)),y[ids]]+1e-15).sum()
            g = geri(w,ids,p,ara)
            t += 1
            for k in w:
                m[k] = .9*m[k]+.1*g[k]
                v[k] = .999*v[k]+.001*g[k]**2
                w[k] -= lr*(m[k]/(1-.9**t))/(np.sqrt(v[k]/(1-.999**t))+1e-8)
        kayiplar.append(toplam/len(eg))
    return w,kayiplar

import csv
assert not set(eg).intersection(test)
assert len(eg)+len(test)==len(x)
puanlar, kayiplar, tahminler = {}, {}, {}
with threadpool_limits(limits=1):
    for ad in ('A','B','B0'):
        kapali = ad == 'B0'
        puanlar[ad], kayiplar[ad] = [], []
        for tohum in range(5):
            w, kayip = egit(ad[0],tohum,kapali=kapali)
            p, ara = ileri(w,test,kapali)
            assert np.allclose(p.sum(axis=1),1) and np.isfinite(kayip).all()
            if kapali:
                assert not ara[2][:,72:].any()
            tahmin = p.argmax(axis=1)
            tahminler[ad,tohum] = tahmin
            puanlar[ad].append([accuracy_score(y[test],tahmin),f1_score(y[test],tahmin,average='macro')])
            kayiplar[ad].append(kayip)
            if tohum == 0 and not kapali:
                np.savez(cikti / ('model_'+ad+'.npz'),**w)
        a = puanlar[ad] = 100*np.array(puanlar[ad])
        print(ad, 'Doğruluk (%)',a[:,0].round(2))
        print(f'Ortalama %{a[:,0].mean():.2f} ± {a[:,0].std():.2f} puan | Makro F1 %{a[:,1].mean():.2f}')
        plt.plot(range(1,41),np.mean(kayiplar[ad],axis=0),label={'A':'A • Seri','B':'B • Paralel','B0':'B0 • Global kol kapalı'}[ad])
fark = puanlar['B'][:,0]-puanlar['B0'][:,0]
print('B − B0 farkları (yüzde puan)',fark.round(2), 'Ortalama',fark.mean().round(2))
plt.xlabel('Epoch')
plt.ylabel('Ortalama eğitim kaybı')
plt.legend()
plt.savefig(cikti / 'kayip.png',bbox_inches='tight')
plt.close()

fig, axes = plt.subplots(1,2,figsize=(12,5))
for ad,ax in zip('AB',axes):
    with np.load(cikti / ('model_'+ad+'.npz')) as dosya:
        agirlik = dict(dosya)
    tahmin = ileri(agirlik,test)[0].argmax(axis=1)
    assert np.array_equal(tahmin,tahminler[ad,0])
    print(ad,'doğru sayısı',sum(tahmin==y[test]),'/',len(test))
    ConfusionMatrixDisplay.from_predictions(y[test],tahmin,ax=ax,cmap='Blues',colorbar=False)
    ax.set(xlabel='Tahmin',ylabel='Gerçek rakam',title=ad+' • İlk eğitim')
plt.tight_layout()
plt.savefig(cikti / 'matris.png',bbox_inches='tight')
plt.close()
hata = np.flatnonzero(tahmin != y[test])
fig, axes = plt.subplots(1,4,figsize=(10,3))
for ax, j in zip(axes,hata[:4]):
    ax.imshow(x[test[j]],cmap='gray',interpolation='nearest')
    ax.set_title(f'Gerçek {y[test[j]]} / Tahmin {tahmin[j]}')
    ax.axis('off')
plt.suptitle('Paralel modelin yanlış sınıflandırdığı örnekler')
plt.tight_layout()
plt.savefig(cikti / 'hatalar.png',bbox_inches='tight')
plt.close()

with open(cikti / 'sonuclar.csv','w',newline='',encoding='utf-8') as f:
    yaz = csv.writer(f)
    yaz.writerow(['model','tohum','dogruluk_yuzde','makro_f1_yuzde','dogru','test_sayisi'])
    for ad,a in puanlar.items():
        for t,(d,m) in enumerate(a):
            yaz.writerow([ad,t,round(d,6),round(m,6),sum(tahminler[ad,t]==y[test]),len(test)])
with open(cikti / 'tahminler.csv','w',newline='',encoding='utf-8') as f:
    yaz = csv.writer(f)
    yaz.writerow(['indeks','gercek']+[f'{ad}_{t}' for ad,t in tahminler])
    yaz.writerows(zip(test,y[test],*tahminler.values()))
print('İki modelin kayıtlı ağırlıkları doğrulandı. Sonuç ve tahmin tabloları hazır.')