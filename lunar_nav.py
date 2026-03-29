"""
Ay Rover Otonom Navigasyon Sistemi

Detaylı açıklama, özellikler, veri dosyalarının indirilmesi 
ve kurulum talimatları için lütfen README.md dosyasına bakınız.
"""

import numpy as np
import heapq
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.ndimage import gaussian_filter, sobel
import argparse
import json
import os

# ─────────────────────────────────────────────────────────────────────────────
# 1. SIMÜLE AY TERRAIN ÜRETİCİ
#    (Gerçek NASA verisi olmadan test için — aşağıda gerçek veri bölümü var)
# ─────────────────────────────────────────────────────────────────────────────

def generate_simulated_terrain(size=200, seed=42):
    """
    Gerçekçi Ay yüzeyi simülasyonu:
    - Kraterler (parabolik çukurlar + yüksek kenar)
    - Kaya alanları (rastgele kümelenmeler)
    - Düz regolit bölgeleri (düşük termal inersiya tuzakları)
    """
    rng = np.random.default_rng(seed)

    # ── DEM (Dijital Yükseklik Modeli) ───────────────────────────────────────
    # Fraktal gürültü: birden fazla frekans katmanı
    dem = np.zeros((size, size))
    for freq, amp in [(4, 80), (8, 40), (16, 20), (32, 10), (64, 5)]:
        phase_x = rng.uniform(0, 2*np.pi)
        phase_y = rng.uniform(0, 2*np.pi)
        xs = np.linspace(0, freq*np.pi + phase_x, size)
        ys = np.linspace(0, freq*np.pi + phase_y, size)
        X, Y = np.meshgrid(xs, ys)
        dem += amp * np.sin(X) * np.cos(Y)

    # Kraterler ekle
    craters = [
        (size//4,     size//4,     25, 60),   # (row, col, radius, depth)
        (size//2,     size//3,     18, 45),
        (3*size//4,   2*size//3,   30, 75),
        (size//5,     3*size//4,   15, 35),
        (2*size//3,   size//5,     12, 30),
    ]
    for cr, cc, r, d in craters:
        Y_g, X_g = np.ogrid[:size, :size]
        dist = np.sqrt((Y_g - cr)**2 + (X_g - cc)**2)
        # Krater içi çukur
        bowl = np.where(dist < r, -d * (1 - (dist/r)**2), 0)
        # Krater kenar yükselmesi
        rim  = np.where((dist >= r) & (dist < r*1.3),
                        d * 0.3 * np.exp(-(dist-r)**2 / (2*(r*0.15)**2)), 0)
        dem += bowl + rim

    # ── CPR (Circular Polarization Ratio) ────────────────────────────────────
    # Krater kenarları ve kaya alanları yüksek CPR
    cpr = rng.uniform(0.2, 0.6, (size, size))
    # Krater kenarlarına yüksek CPR (kaya parçacıkları)
    for cr, cc, r, _ in craters:
        Y_g, X_g = np.ogrid[:size, :size]
        dist = np.sqrt((Y_g - cr)**2 + (X_g - cc)**2)
        rim_mask = (dist >= r*0.9) & (dist < r*1.4)
        cpr[rim_mask] = rng.uniform(0.8, 1.2, np.sum(rim_mask))
    # Krater içi düşük CPR (ince toz birikimi)
    for cr, cc, r, _ in craters:
        Y_g, X_g = np.ogrid[:size, :size]
        dist = np.sqrt((Y_g - cr)**2 + (X_g - cc)**2)
        floor_mask = dist < r * 0.5
        cpr[floor_mask] = rng.uniform(0.1, 0.3, np.sum(floor_mask))
    cpr = gaussian_filter(cpr, sigma=2)

    # ── THERMAL INERTIA (TI) ──────────────────────────────────────────────────
    # Düşük TI = ince toz = BATMA RİSKİ (Yutu problemi!)
    ti = rng.uniform(30, 120, (size, size))  # J m⁻² K⁻¹ s⁻½
    # Krater dipleri: çok düşük TI (ince toz birikimi — tehlike bölgesi)
    for cr, cc, r, _ in craters:
        Y_g, X_g = np.ogrid[:size, :size]
        dist = np.sqrt((Y_g - cr)**2 + (X_g - cc)**2)
        floor_mask = dist < r * 0.6
        ti[floor_mask] = rng.uniform(15, 35, np.sum(floor_mask))
    # Kaya yamaçları: yüksek TI
    ti = gaussian_filter(ti, sigma=3)

    # ── ROCK ABUNDANCE (RA) ───────────────────────────────────────────────────
    ra = rng.uniform(0.01, 0.08, (size, size))
    # Krater kenarları: yüksek kaya yoğunluğu
    for cr, cc, r, _ in craters:
        Y_g, X_g = np.ogrid[:size, :size]
        dist = np.sqrt((Y_g - cr)**2 + (X_g - cc)**2)
        rim_mask = (dist >= r*0.8) & (dist < r*1.5)
        ra[rim_mask] = rng.uniform(0.15, 0.35, np.sum(rim_mask))
    ra = gaussian_filter(ra, sigma=2)

    return dem, cpr, ti, ra


# ─────────────────────────────────────────────────────────────────────────────
# 2. GERÇEK NASA VERİSİ YÜKLEME
# ─────────────────────────────────────────────────────────────────────────────

def load_real_raster(filepath, target_size=200, zoom_factor=15, bounds=None):
    """
    Gerçek NASA GeoTIFF verisini yükle.
    bounds (Left, Bottom, Right, Top): Varsa, veriyi sadece bu coğrafi koordinatlardan okur.
    Böylece tüm katmanlar (DEM, TI, CPR, RA) pikseli pikseline aynı yere hizalanır.
    """
    if not filepath:
        return None, None
        
    try:
        import rasterio
        from rasterio.windows import Window, from_bounds
        from rasterio.enums import Resampling as RioResampling
        import random

        with rasterio.open(filepath) as src:
            w, h = src.width, src.height
            actual_read_size = int(target_size * zoom_factor)
            
            if bounds is not None:
                # DEM'den alınan coğrafi sınırları (bbox) kullanarak tam aynı noktayı okuyoruz
                window = from_bounds(*bounds, transform=src.transform)
            else:
                # Eğer ilk harita (DEM) ise, rastgele bir alan seç ve sonrasında bunun BOUNDS'unu dön
                if w > actual_read_size and h > actual_read_size:
                    col_off = random.randint(0, w - actual_read_size)
                    row_off = random.randint(0, h - actual_read_size)
                    window = Window(col_off, row_off, actual_read_size, actual_read_size)
                else:
                    window = Window(0, 0, w, h)
                # Rastgele seçilen pencerenin COĞRAFİ KOORDİNATLARINI hesapla
                bounds = src.window_bounds(window)
                
            # Okuma ve otomatik boyutlandırma (scipy zoom'a gerek kalmadan rasterio halleder)
            data = src.read(
                1, 
                window=window, 
                out_shape=(target_size, target_size),
                resampling=RioResampling.bilinear
            ).astype(np.float32)
                
            nodata = src.nodata

        if nodata is not None:
            data[data == nodata] = np.nan
            from scipy.ndimage import gaussian_filter
            nan_mask = np.isnan(data)
            data[nan_mask] = np.nanmin(data) if not np.isnan(np.nanmin(data)) else 0
            data = gaussian_filter(data, sigma=1)

        print(f"Yüklendi: {filepath} → Boyut: {data.shape}")
        return data, bounds

    except ImportError:
        print("UYARI: rasterio bulunamadı. Simüle veri kullanılıyor.")
        print("Gerçek veri için: pip install rasterio")
        return None, None
    except Exception as e:
        print(f"HATA: {filepath} okunamadı: {e}")
        return None, None


# ─────────────────────────────────────────────────────────────────────────────
# 3. SERTLIK / TRAVERSABİLİTY RİSK HARİTASI
# ─────────────────────────────────────────────────────────────────────────────

def normalize_robust(arr, p_low=2, p_high=98):
    """Percentile tabanlı normalize — outlier'lara dayanıklı."""
    valid = arr[~np.isnan(arr)]
    lo = np.percentile(valid, p_low)
    hi = np.percentile(valid, p_high)
    out = np.clip((arr - lo) / (hi - lo + 1e-8), 0, 1)
    return out

def compute_slope_degrees(dem, resolution_m=250):
    """
    Sobel gradyanından eğim açısı (derece).
    resolution_m: her pikselin metre cinsinden boyutu.
    """
    dx = sobel(dem, axis=1) / (8 * resolution_m)
    dy = sobel(dem, axis=0) / (8 * resolution_m)
    slope_rad = np.arctan(np.sqrt(dx**2 + dy**2))
    return np.degrees(slope_rad)

def build_risk_map(dem, cpr, thermal_inertia, rock_abundance,
                   w_slope=0.35, w_cpr=0.25, w_ti=0.25, w_ra=0.15,
                   max_safe_slope=45.0, smooth_sigma=1.5):
    """
    4 katmanlı traversability risk haritası.

    Risk 0 = tamamen güvenli zemin
    Risk 1 = geçilemez / yüksek tehlike

    Parametreler:
        w_slope  : eğim ağırlığı
        w_cpr    : CPR radar ağırlığı (yüksek = pürüzlü)
        w_ti     : termal inersiya ağırlığı (düşük TI = batma riski)
        w_ra     : kaya yoğunluğu ağırlığı
        max_safe_slope : bu açının üstü otomatik geçilemez (derece)
        smooth_sigma   : Gaussian smoothing kernel boyutu
    """
    assert abs(w_slope + w_cpr + w_ti + w_ra - 1.0) < 1e-6, \
        "Ağırlıklar toplamı 1.0 olmalı!"

    slope = compute_slope_degrees(dem)

    # Her katmanı [0,1]'e normalize et
    s_slope = normalize_robust(slope)
    s_cpr   = normalize_robust(cpr)
    s_ti    = 1.0 - normalize_robust(thermal_inertia)   # ters: düşük TI = yüksek risk
    s_ra    = normalize_robust(rock_abundance)

    # Ağırlıklı toplam
    risk = (w_slope * s_slope +
            w_cpr   * s_cpr   +
            w_ti    * s_ti    +
            w_ra    * s_ra)

    # Çok dik eğimler → mutlak geçilemez (risk=1)
    risk[slope > max_safe_slope] = 1.0

    # Hafif düzleştirme — piksel gürültüsünü azaltır
    risk = gaussian_filter(risk, sigma=smooth_sigma)
    risk = np.clip(risk, 0, 1)

    return risk, {
        "slope": slope,
        "s_slope": s_slope,
        "s_cpr": s_cpr,
        "s_ti": s_ti,
        "s_ra": s_ra
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. A* ROTA OPTİMİZASYONU
# ─────────────────────────────────────────────────────────────────────────────

def astar_lunar(risk_map, start, goal,
                risk_weight=6.0,
                impassable_threshold=0.98):
    """
    Risk haritası üzerinde A* yol bulma.

    risk_weight:
        Düşük (1-2)  → kısa ama riskli rota
        Orta  (4-6)  → denge
        Yüksek (10+) → çok güvenli ama uzun rota

    impassable_threshold:
        Bu risk değerinin üstü kesinlikle engel sayılır.
    """
    rows, cols = risk_map.shape

    def heuristic(a, b):
        # Octile mesafe: 8-yönlü hareket için optimal heuristic
        dr = abs(a[0] - b[0])
        dc = abs(a[1] - b[1])
        return max(dr, dc) + (np.sqrt(2) - 1) * min(dr, dc)

    def move_cost(curr, nxt):
        r = risk_map[nxt[0], nxt[1]]
        if r >= impassable_threshold:
            return np.inf  # geçilemez

        # Çapraz hareket biraz daha pahalı
        is_diagonal = (curr[0] != nxt[0]) and (curr[1] != nxt[1])
        base_dist = np.sqrt(2) if is_diagonal else 1.0

        # Risk cezası: karesel — yüksek riskli bölgelerden çok kaçınır
        penalty = 1.0 + risk_weight * (r ** 2)
        return base_dist * penalty

    # 8 yönlü hareket
    directions = [
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1,-1), (-1, 1), (1,-1), (1, 1)
    ]

    open_heap = [(0.0, start)]
    came_from = {}
    g_score   = {start: 0.0}
    visited   = set()

    while open_heap:
        f_val, curr = heapq.heappop(open_heap)

        if curr in visited:
            continue
        visited.add(curr)

        if curr == goal:
            # Geri iz sürme
            path = []
            node = curr
            while node in came_from:
                path.append(node)
                node = came_from[node]
            path.append(start)
            return path[::-1], g_score[goal]

        for dr, dc in directions:
            nxt = (curr[0] + dr, curr[1] + dc)
            if not (0 <= nxt[0] < rows and 0 <= nxt[1] < cols):
                continue
            if nxt in visited:
                continue

            mc = move_cost(curr, nxt)
            if mc == np.inf:
                continue

            new_g = g_score[curr] + mc
            if new_g < g_score.get(nxt, np.inf):
                came_from[nxt] = curr
                g_score[nxt]   = new_g
                f               = new_g + heuristic(nxt, goal)
                heapq.heappush(open_heap, (f, nxt))

    return [], np.inf  # Yol bulunamadı


def path_stats(path, risk_map, dem, resolution_m=250):
    """Bulunan rotanın istatistikleri."""
    if not path:
        return {}

    risks  = [risk_map[r, c] for r, c in path]
    slopes = []
    total_dist = 0.0
    for i in range(1, len(path)):
        dr = path[i][0] - path[i-1][0]
        dc = path[i][1] - path[i-1][1]
        dist = np.sqrt(dr**2 + dc**2) * resolution_m
        total_dist += dist
        dh = abs(dem[path[i]] - dem[path[i-1]])
        slopes.append(np.degrees(np.arctan(dh / dist)) if dist > 0 else 0)

    return {
        "toplam_mesafe_m":     round(total_dist),
        "adim_sayisi":         len(path),
        "ort_risk":            round(float(np.mean(risks)), 3),
        "max_risk":            round(float(np.max(risks)), 3),
        "max_egim_derece":     round(float(np.max(slopes)) if slopes else 0, 1),
        "guvenli_adim_orani":  round(float(np.mean([r < 0.3 for r in risks])), 3),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. GÖRSELLEŞTİRME
# ─────────────────────────────────────────────────────────────────────────────

def visualize(dem, risk_map, layers, path_safe,
              start, goal, stats_safe, save_path="result.png"):
    """
    6 panel: DEM, 4 katman, risk haritası + rotalar, istatistikler.
    Daha derli toplu, profesyonel ve GitHub Readme için ideal boyut/font.
    """
    fig = plt.figure(figsize=(14, 8))  # Boyutlar biraz küçültüldü, çok yayvan olmaması için
    fig.patch.set_facecolor('#0d1117') # GitHub Dark Theme arka planı

    titles = [
        "DEM — Yükseklik", "CPR (Radar: Yüzey Pürüzlülüğü)", "Termal İnersiya (Isı/Yoğunluk)",
        "Kaya Yoğunluğu", "Multimodal Risk Haritası ve Otonom Navigasyon", "Navigasyon Verimi Karşılaştırması"
    ]
    cmaps = ['gray', 'plasma', 'coolwarm_r', 'YlOrRd', None, None]
    datas = [dem, layers["s_cpr"], layers["s_ti"], layers["s_ra"], None, None]

    axes = []
    # GridSpec ile son paneli (haritalar) daha büyük yapabiliriz ama şimdilik standart 2x3 kalalım:
    for i in range(6):
        ax = fig.add_subplot(2, 3, i+1)
        ax.set_facecolor('#0d1117')
        ax.tick_params(colors='#8b949e', labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor('#30363d')
        # Title daha belirgin, font boyutları ayarlandı
        ax.set_title(titles[i], color='#e6edf3', fontsize=11, fontweight='bold', pad=8)
        axes.append(ax)

    # Panel 1-4: katman görüntüleri
    for i, (ax, data, cmap) in enumerate(zip(axes[:4], datas[:4], cmaps[:4])):
        im = ax.imshow(data, cmap=cmap, origin='upper')
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(colors='#8b949e', labelsize=8)
        cbar.outline.set_edgecolor('#30363d')
        if i == 2:  # TI: düşük = tehlike notunu ekle (kırmızımsı uyarı)
            ax.text(0.03, 0.03, "⚠️ Düşük TI = İnce Toz / Batma Riski", transform=ax.transAxes,
                    color='#ff7b72', fontsize=8, fontweight='bold', va='bottom',
                    bbox=dict(facecolor='#0d1117', alpha=0.6, edgecolor='none', pad=1))

    # Panel 5: risk haritası + her iki rota
    ax5 = axes[4]
    # Özel colormap: yeşil=güvenli → sarı → kırmızı=tehlikeli
    cmap_risk = mcolors.LinearSegmentedColormap.from_list(
        "lunar_risk", ["#238636", "#d29922", "#f85149"], N=256
    )
    im5 = ax5.imshow(risk_map, cmap=cmap_risk, vmin=0, vmax=1, origin='upper')
    cbar5 = plt.colorbar(im5, ax=ax5, fraction=0.046, pad=0.04, label='Kompozit Risk Skoru')
    cbar5.ax.tick_params(colors='#8b949e', labelsize=8)
    cbar5.set_label('Geçiş Risk Skoru', color='#8b949e', fontsize=9)
    cbar5.outline.set_edgecolor('#30363d')

    # Güvenli rota (mavi)
    if path_safe:
        ys_s, xs_s = zip(*path_safe)
        ax5.plot(xs_s, ys_s, '-', color='#58a6ff', lw=2.5,
                 label='Akıllı Rota (4 Katmanlı Füzyon)')

    ax5.plot(start[1], start[0], 'o', color='#3fb950', ms=8, zorder=5, label='Mission Start')
    ax5.plot(goal[1],  goal[0],  '*', color='#d29922', ms=12, zorder=5, label='Mission Target')
    ax5.legend(loc='lower left', fontsize=8, facecolor='#161b22', edgecolor='#30363d', labelcolor='#e6edf3')

    # Panel 6: İstatistik Karşılaştırma - GUI arayüzü gibi bir görünüm 
    ax6 = axes[5]
    ax6.set_xlim(0, 1)
    ax6.set_ylim(0, 1)
    ax6.axis('off')

    def fmt_stats(stats, label, color):
        if stats:
            return (
                f"{label}\n"
                f"{'—'*30}\n"
                f"Toplam Mesafe    : {stats['toplam_mesafe_m']:,.0f} m\n"
                f"Ortalama Risk    : {stats['ort_risk']:.3f}\n"
                f"Maksimum Risk    : {stats['max_risk']:.3f}\n"
                f"Maks. Eğim (°)   : {stats['max_egim_derece']}°\n"
                f"Güvenli Adım     : %{stats['guvenli_adim_orani']*100:.0f}"
            )
        else:
            return f"{label}\n{'—'*30}\n[ ROTADA AŞILMAZ ENGEL / YOL BULUNAMADI ]"

    # Sadece Akıllı Sistem verisini bas, Panelin ortasına daha büyük ve vurgulu yerleştir
    ax6.text(0.05, 0.70, fmt_stats(stats_safe, "🔵 OTONOM NAVİGASYON İSTATİSTİKLERİ", '#58a6ff'),
             transform=ax6.transAxes, color='#58a6ff', fontsize=10.5, fontfamily='monospace', linespacing=1.8,
             va='top', bbox=dict(boxstyle="round,pad=0.8", facecolor='#161b22', edgecolor='#58a6ff', alpha=0.9))

    # İnovasyon notu
    fig.text(0.5, 0.02,
             "TUA Ay Rover Konsepti | Multi-Sensor Traversability | LOLA + Mini-RF + Diviner Data Fusion",
             ha='center', color='#8b949e', fontsize=9, fontweight='bold')

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.subplots_adjust(wspace=0.2, hspace=0.25) # Aradaki boşlukları azalttım.
    plt.savefig(save_path, dpi=200, bbox_inches='tight',
                facecolor='#0d1117')
    print(f"\nGörsel kaydedildi: {save_path}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 6. ANA FONKSİYON
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Ay Rover Otonom Navigasyon Sistemi"
    )
    parser.add_argument("--size",       type=int,   default=200,
                        help="Grid boyutu (piksel)")
    parser.add_argument("--risk-weight",type=float, default=6.0,
                        help="A* risk ağırlığı (1=kısa, 10=güvenli)")
    parser.add_argument("--seed",       type=int,   default=42,
                        help="Simülasyon rastgelelik tohumu")
    parser.add_argument("--no-show",    action="store_true",
                        help="Görseli ekranda açma, sadece kaydet")
    parser.add_argument("--real-data",  action="store_true",
                        help="Gerçek NASA verisini yüklemeye çalış")
    parser.add_argument("--dem",        type=str, default=None,
                        help="Gerçek DEM GeoTIFF dosya yolu")
    parser.add_argument("--cpr",        type=str, default=None)
    parser.add_argument("--ti",         type=str, default=None)
    parser.add_argument("--ra",         type=str, default=None)
    parser.add_argument("--start",      type=str, default=None,
                        help="Başlangıç noktası (örnek: '50,150')")
    parser.add_argument("--goal",       type=str, default=None,
                        help="Bitiş noktası (örnek: '350,350')")
    parser.add_argument("--interactive",action="store_true",
                        help="Harita üzerinden mouse ile başlangıç ve hedef seçimi yap")
    args = parser.parse_args()

    size = args.size
    print(f"\n{'='*55}")
    print("  AY ROVER OTONOM NAVİGASYON SİSTEMİ")
    print(f"{'='*55}")

    # ── Veri yükle ─────────────────────────────────────────────────────────
    if args.real_data and args.dem:
        print("\n[1/4] Gerçek NASA verisi yükleniyor...")
        
        # DEM önce okunur ve coğrafi koordinatları 'dem_bounds' olarak alınır.
        dem, dem_bounds = load_real_raster(args.dem, size)
        
        if dem is not None:
            # DEM üzerinden eğim hesapla
            slope = compute_slope_degrees(dem)
            
            # Diğer haritalar, tam olarak DEM'in coğrafi sınırlarına (dem_bounds) göre kırpılır!
            cpr_layer, _ = load_real_raster(args.cpr, size, bounds=dem_bounds)
            ti_layer, _  = load_real_raster(args.ti,  size, bounds=dem_bounds)
            ra_layer, _  = load_real_raster(args.ra,  size, bounds=dem_bounds)
            
            # Eksik katman varsa proxy (yapay mantıksal türetme) ile tamamla
            cpr = cpr_layer if cpr_layer is not None else normalize_robust(slope) * np.random.uniform(0.5, 1.0, dem.shape)
            ti  = ti_layer  if ti_layer  is not None else 100 - (normalize_robust(slope) * 60)
            ra  = ra_layer  if ra_layer  is not None else normalize_robust(slope) * 0.4
            
        else:
            dem, cpr, ti, ra = generate_simulated_terrain(size, args.seed)
    else:
        print("\n[1/4] Simüle Ay terrain'i üretiliyor...")
        print("      (Gerçek veri için: --real-data --dem ldem.tif)")
        dem, cpr, ti, ra = generate_simulated_terrain(size, args.seed)
        print_data_sources()

    print(f"      Grid boyutu: {size}×{size} piksel")

    # ── Risk haritası ───────────────────────────────────────────────────────
    print("[2/4] 4 katmanlı risk haritası hesaplanıyor...")
    risk_map, layers = build_risk_map(dem, cpr, ti, ra)
    impassable = np.sum(risk_map >= 0.85)
    print(f"      Geçilemez piksel: {impassable} ({impassable/size**2*100:.1f}%)")
    print(f"      Ort. risk skoru : {risk_map.mean():.3f}")

    # ── Başlangıç / Hedef ───────────────────────────────────────────────────
    # Eğer kullanıcı --interactive girmişse, matplotlib ile ekranda haritayı aç ve tıklattır.
    if args.interactive:
        print("\n>>> LÜTFEN AÇILAN HARİTADA ÖNCE BAŞLANGIÇ NOKTASINA (1. TIK), SONRA HEDEF NOKTASINA (2. TIK) TIKLAYIN VE PENCEREYİ KAPATIN. <<<")
        plt.figure(figsize=(8,8))
        plt.title("AŞAMA 1: Başlangıç (1. Tık) ve Bitişi (2. Tık) Seçin\n(Tıkladıktan sonra bu pencereyi kapatın)", color="red", fontsize=12)
        plt.imshow(risk_map, cmap='RdYlGn_r')
        plt.colorbar(label='Tehlike Skoru')
        coords = plt.ginput(2, timeout=0) # Sınırsız süre ile 2 tık bekle
        plt.close()
        
        if len(coords) == 2:
            start = (int(coords[0][1]), int(coords[0][0]))  # (y, x) formatı
            goal  = (int(coords[1][1]), int(coords[1][0]))
            print(f"Fare ile seçtikleriniz - Başlangıç: {start} | Hedef: {goal}")
        else:
            print("2 nokta seçmediniz, otomatik bulucuya geçiliyor...")
            margin = size // 10
            start = (margin, margin)
            goal = (size-margin, size-margin)

    # Eğer kullanıcı terminalden manuel olarak `--start` ve `--goal` girdiyse onu kullan.
    elif args.start and args.goal:
        try:
            sy, sx = map(int, args.start.split(','))
            gy, gx = map(int, args.goal.split(','))
            start = (sy, sx)
            goal = (gy, gx)
        except:
            print("HATA: --start ve --goal formatı 'y,x' şeklinde olmalıdır (Örn: --start 50,50)")
            return
    else:
        # Aksi takdirde, otomatik olarak en güvenli düzlükleri tespit et
        margin = size // 10
        top_left_risk = risk_map[margin:margin*3, margin:margin*3]
        sy, sx = np.unravel_index(np.argmin(top_left_risk), top_left_risk.shape)
        start = (margin + sy, margin + sx)
        
        bottom_right_risk = risk_map[size-margin*3:size-margin, size-margin*3:size-margin]
        gy, gx = np.unravel_index(np.argmin(bottom_right_risk), bottom_right_risk.shape)
        goal  = (size - margin*3 + gy, size - margin*3 + gx)
    
    print(f"\n      Başlangıç: {start} | Hedef: {goal}")

    # ── A* — 4 katmanlı (inovatif) ─────────────────────────────────────────
    print(f"\n[3/4] A* rota hesaplanıyor (risk_weight={args.risk_weight})...")
    path_safe, cost_safe = astar_lunar(
        risk_map, start, goal,
        risk_weight=args.risk_weight
    )
    stats_safe = path_stats(path_safe, risk_map, dem)

    # ── Sonuçları yazdır ────────────────────────────────────────────────────
    print(f"\n{'─'*45}")
    print(f"  OTONOM NAVİGASYON (Sistemimiz):")
    if stats_safe:
        for k, v in stats_safe.items():
            print(f"    {k:<25}: {v}")
    else:
        print("    YOL BULUNAMADI")

    # ── Görselleştir ────────────────────────────────────────────────────────
    print(f"\n[4/4] Görsel üretiliyor...")
    fig = visualize(dem, risk_map, layers,
                    path_safe, 
                    start, goal,
                    stats_safe, 
                    save_path="lunar_nav_result.png")

    # JSON çıktı
    result = {
        "grid_boyutu": size,
        "risk_weight": args.risk_weight,
        "otonom_rota": stats_safe
    }
    with open("stats.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("İstatistikler kaydedildi: stats.json")

    if not args.no_show:
        plt.show()

    print(f"\n{'='*55}")
    print("  TAMAMLANDI")
    print(f"{'='*55}\n")
    return risk_map, path_safe, stats_safe


if __name__ == "__main__":
    main()
