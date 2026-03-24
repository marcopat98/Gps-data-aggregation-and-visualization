"""
╔══════════════════════════════════════════════════════════════════╗
║             CITIZEN TWIN — GeoLife GPS Trajectory Analyzer       ║
║  Stay Point Detection · POI Classification · Habit Profiling     ║
╚══════════════════════════════════════════════════════════════════╝

Basato su: GeoLife GPS Trajectories Dataset (Microsoft Research Asia)
Algoritmo di stay-point: Zheng et al. (WWW 2009)

Utilizzo:
    python citizen_twin.py --data_dir ./Data --user 000 --output ./output
    python citizen_twin.py --data_dir ./Data --user all --output ./output
"""

import os
import math
import time
import json
import argparse
import warnings
import requests
import numpy as np
import pandas as pd
import folium
import folium.plugins as plugins
from datetime import datetime, timedelta
from collections import defaultdict, Counter
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  COSTANTI CONFIGURABILI
# ─────────────────────────────────────────────
STAY_DIST_THRESHOLD_M   = 200    # raggio massimo per definire uno stay point (metri)
STAY_TIME_THRESHOLD_MIN = 20     # tempo minimo di sosta (minuti)
CLUSTER_EPS_M           = 150    # DBSCAN: raggio di vicinanza tra cluster (metri)
CLUSTER_MIN_SAMPLES     = 2      # DBSCAN: minimo punti per formare un cluster
OVERPASS_RADIUS_M       = 5      # raggio query Overpass attorno al POI
OVERPASS_TIMEOUT        = 25     # secondi di timeout per Overpass
EARTH_RADIUS_M          = 6_371_000

# Categorie OSM rilevanti per il profilo utente
OSM_CATEGORY_MAP = {
    "amenity": {
        "restaurant": "🍽️ Ristorante",
        "cafe": "☕ Caffè",
        "fast_food": "🍔 Fast Food",
        "bar": "🍺 Bar",
        "pub": "🍻 Pub",
        "school": "🏫 Scuola",
        "university": "🎓 Università",
        "hospital": "🏥 Ospedale",
        "pharmacy": "💊 Farmacia",
        "bank": "🏦 Banca",
        "marketplace": "🛒 Mercato",
        "place_of_worship": "⛪ Luogo di culto",
        "gym": "💪 Palestra",
        "cinema": "🎬 Cinema",
        "theatre": "🎭 Teatro",
        "library": "📚 Libreria",
        "parking": "🅿️ Parcheggio",
        "bus_station": "🚌 Stazione Bus",
        "train_station": "🚉 Stazione Treni",
        "fuel": "⛽ Distributore",
        "office": "🏢 Ufficio",
        "kindergarten": "👶 Asilo",
        "post_office": "📮 Posta",
        "swimming_pool": "🏊 Piscina",
        "atm": "🏧 ATM",
    },
    "shop": {
        "supermarket": "🛒 Supermercato",
        "convenience": "🏪 Minimarket",
        "mall": "🏬 Centro Commerciale",
        "clothes": "👗 Abbigliamento",
        "electronics": "💻 Elettronica",
        "bakery": "🥖 Panetteria",
        "butcher": "🥩 Macelleria",
        "hairdresser": "💈 Parrucchiere",
        "sports": "🏅 Negozio Sport",
        "books": "📖 Libreria",
        "florist": "💐 Fioraio",
    },
    "leisure": {
        "park": "🌳 Parco",
        "playground": "🎠 Parco Giochi",
        "sports_centre": "🏟️ Centro Sportivo",
        "stadium": "🏟️ Stadio",
        "garden": "🌺 Giardino",
        "golf_course": "⛳ Golf",
        "swimming_pool": "🏊 Piscina",
        "fitness_centre": "💪 Fitness",
        "museum": "🏛️ Museo",
    },
    "tourism": {
        "hotel": "🏨 Hotel",
        "attraction": "🎡 Attrazione",
        "viewpoint": "🔭 Punto Panoramico",
        "museum": "🏛️ Museo",
        "zoo": "🦁 Zoo",
        "theme_park": "🎢 Parco Divertimenti",
    },
    "public_transport": {
        "station": "🚉 Stazione",
        "stop_position": "🚏 Fermata",
        "platform": "🚉 Banchina",
    },
    "railway": {
        "station": "🚉 Stazione Ferroviaria",
        "halt": "🚉 Fermata Ferroviaria",
    },
    "office": {
        "company": "🏢 Azienda",
        "government": "🏛️ Ufficio Governativo",
    }
}

# Orari per classificazione temporale
TIME_SLOTS = {
    "🌙 Notte (0-6)":    (0, 6),
    "🌅 Mattina (6-12)": (6, 12),
    "☀️ Pomeriggio (12-18)": (12, 18),
    "🌆 Sera (18-24)":   (18, 24),
}


# ═══════════════════════════════════════════════════════
#  1. PARSING FILE PLT
# ═══════════════════════════════════════════════════════

def parse_plt_file(filepath: str) -> pd.DataFrame:
    """Legge un file PLT e restituisce un DataFrame con lat/lon/time."""
    try:
        df = pd.read_csv(
            filepath,
            skiprows=6,
            header=None,
            names=["lat", "lon", "zero", "alt_feet", "days", "date", "time_str"],
            dtype={"lat": float, "lon": float, "alt_feet": float, "days": float}
        )
        df["datetime"] = pd.to_datetime(df["date"] + " " + df["time_str"],
                                        format="%Y-%m-%d %H:%M:%S", errors="coerce")
        df = df.dropna(subset=["datetime", "lat", "lon"])
        df = df[["lat", "lon", "alt_feet", "datetime"]].reset_index(drop=True)
        return df
    except Exception as e:
        return pd.DataFrame()


def load_user_trajectories(user_dir: str) -> pd.DataFrame:
    """Carica tutti i file PLT di un utente con progress bar."""
    traj_dir = os.path.join(user_dir, "Trajectory")
    if not os.path.isdir(traj_dir):
        return pd.DataFrame()

    plt_files = sorted([f for f in os.listdir(traj_dir) if f.endswith(".plt")])
    if not plt_files:
        return pd.DataFrame()

    all_dfs = []
    for fname in tqdm(plt_files, desc="   📂 Carico PLT", unit="file",
                      bar_format="{l_bar}{bar:25}{r_bar}", ncols=72,
                      colour="cyan", leave=False):
        fpath = os.path.join(traj_dir, fname)
        df = parse_plt_file(fpath)
        if not df.empty:
            df["file"] = fname
            all_dfs.append(df)

    if not all_dfs:
        return pd.DataFrame()

    full = pd.concat(all_dfs, ignore_index=True)
    full.sort_values("datetime", inplace=True)
    full.reset_index(drop=True, inplace=True)
    return full


# ═══════════════════════════════════════════════════════
#  2. HAVERSINE DISTANCE
# ═══════════════════════════════════════════════════════

def haversine_m(lat1, lon1, lat2, lon2) -> float:
    """Distanza in metri tra due coordinate WGS84."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


# ═══════════════════════════════════════════════════════
#  3. STAY POINT DETECTION — versione vettorizzata NumPy
#     Logica identica a Zheng et al. 2009, ~10-20x più veloce
# ═══════════════════════════════════════════════════════

def _haversine_vec(lat0: float, lon0: float,
                   lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Distanza in metri da un punto fisso a un array di punti (vettorizzata)."""
    phi0  = math.radians(lat0)
    phi   = np.radians(lats)
    dphi  = phi - phi0
    dlam  = np.radians(lons - lon0)
    a = np.sin(dphi / 2)**2 + math.cos(phi0) * np.cos(phi) * np.sin(dlam / 2)**2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def detect_stay_points(traj: pd.DataFrame,
                       dist_thresh_m: float = STAY_DIST_THRESHOLD_M,
                       time_thresh_min: float = STAY_TIME_THRESHOLD_MIN) -> pd.DataFrame:
    """
    Stay-point detection vettorizzata con NumPy + finestra adattiva.
    Logica identica a Zheng et al. 2009.

    Ottimizzazione chiave: invece di cercare su TUTTI i punti successivi,
    usa una finestra che cresce in chunk (512 punti alla volta) finché
    non trova il primo punto oltre la soglia di distanza.
    Questo evita di allocare array enormi su traiettorie con lunghe soste.
    """
    if traj.empty:
        return pd.DataFrame()

    lats    = traj["lat"].to_numpy(dtype=np.float64)
    lons    = traj["lon"].to_numpy(dtype=np.float64)
    times   = traj["datetime"].to_numpy()
    n       = len(lats)
    times_s = times.astype("datetime64[s]").astype(np.float64)

    CHUNK   = 512   # cerca in finestre di 512 punti alla volta

    stay_points = []
    i = 0

    while i < n - 1:
        # Cerca il primo punto oltre la soglia a finestre crescenti
        j = None
        start = i + 1
        while start < n:
            end   = min(start + CHUNK, n)
            chunk_dists = _haversine_vec(lats[i], lons[i],
                                         lats[start:end], lons[start:end])
            beyond = np.argmax(chunk_dists > dist_thresh_m)
            if chunk_dists[beyond] > dist_thresh_m:
                j = start + int(beyond)
                break
            start = end

        if j is None:
            # Nessun punto oltre la soglia fino alla fine: esci
            break

        # Controlla la condizione temporale
        delta_min = (times_s[j] - times_s[i]) / 60.0

        if delta_min >= time_thresh_min:
            stay_points.append({
                "lat":          float(np.mean(lats[i:j])),
                "lon":          float(np.mean(lons[i:j])),
                "arrival":      pd.Timestamp(times[i]),
                "departure":    pd.Timestamp(times[j]),
                "duration_min": float(delta_min),
                "n_points":     j - i,
            })

        i = j

    return pd.DataFrame(stay_points)


# ═══════════════════════════════════════════════════════
#  4. CLUSTERING DEGLI STAY POINTS (DBSCAN)
# ═══════════════════════════════════════════════════════

def cluster_stay_points(sp_df: pd.DataFrame,
                        eps_m: float = CLUSTER_EPS_M,
                        min_samples: int = CLUSTER_MIN_SAMPLES) -> pd.DataFrame:
    """
    Raggruppa gli stay-point vicini tramite DBSCAN su coordinate geografiche.
    Restituisce il DataFrame arricchito con colonna 'cluster_id' e centroide del cluster.
    """
    if sp_df.empty or len(sp_df) < min_samples:
        sp_df = sp_df.copy()
        sp_df["cluster_id"] = -1
        return sp_df

    # Converti in radianti per DBSCAN con metrica haversine
    coords_rad = np.radians(sp_df[["lat", "lon"]].values)
    eps_rad = eps_m / EARTH_RADIUS_M

    db = DBSCAN(eps=eps_rad, min_samples=min_samples, algorithm="ball_tree",
                metric="haversine")
    labels = db.fit_predict(coords_rad)

    sp_df = sp_df.copy()
    sp_df["cluster_id"] = labels

    # Calcola centroide per ogni cluster
    cluster_centers = {}
    for cid in set(labels):
        if cid == -1:
            continue
        mask = labels == cid
        cluster_centers[cid] = {
            "clat": float(np.median(sp_df.loc[mask, "lat"].values)),
            "clon": float(np.median(sp_df.loc[mask, "lon"].values)),
            "total_duration_min": sp_df.loc[mask, "duration_min"].sum(),
            "visit_count": mask.sum(),
        }

    sp_df["clat"] = sp_df["cluster_id"].map(
        lambda x: cluster_centers[x]["clat"] if x != -1 else sp_df.loc[sp_df["cluster_id"]==x, "lat"].mean())
    sp_df["clon"] = sp_df["cluster_id"].map(
        lambda x: cluster_centers[x]["clon"] if x != -1 else sp_df.loc[sp_df["cluster_id"]==x, "lon"].mean())

    return sp_df


def get_cluster_summary(sp_df: pd.DataFrame) -> pd.DataFrame:
    """Riassume ogni cluster: posizione, visite, durata totale, fasce orarie."""
    if sp_df.empty:
        return pd.DataFrame()

    rows = []
    for cid, grp in sp_df.groupby("cluster_id"):
        if cid == -1:
            # Stay points isolati: includili singolarmente
            for _, row in grp.iterrows():
                rows.append({
                    "cluster_id": -1,
                    "lat": row["lat"],
                    "lon": row["lon"],
                    "visit_count": 1,
                    "total_duration_min": row["duration_min"],
                    "avg_duration_min": row["duration_min"],
                    "first_visit": row["arrival"],
                    "last_visit": row["departure"],
                    "arrivals": [row["arrival"]],
                })
        else:
            arrivals = grp["arrival"].tolist()
            rows.append({
                "cluster_id": cid,
                "lat": float(np.median(grp["lat"].values)),
                "lon": float(np.median(grp["lon"].values)),
                "visit_count": len(grp),
                "total_duration_min": grp["duration_min"].sum(),
                "avg_duration_min": grp["duration_min"].mean(),
                "first_visit": grp["arrival"].min(),
                "last_visit": grp["departure"].max(),
                "arrivals": arrivals,
            })

    summary = pd.DataFrame(rows)
    if not summary.empty:
        # Filtro minimo: scarta solo i cluster a visita singola con durata
        # appena sopra la soglia minima (rumore quasi certo, impatto minimo).
        noise_thresh = STAY_TIME_THRESHOLD_MIN * 1.05
        summary = summary[
            ~((summary["visit_count"] == 1) & (summary["total_duration_min"] < noise_thresh))
        ].copy()
        summary.sort_values("total_duration_min", ascending=False, inplace=True)
        summary.reset_index(drop=True, inplace=True)
    return summary


# ═══════════════════════════════════════════════════════
#  5. QUERY OVERPASS / OPENSTREETMAP
# ═══════════════════════════════════════════════════════

_overpass_cache = {}


# Raggi di fallback progressivi
OVERPASS_FALLBACK_RADII = [OVERPASS_RADIUS_M, 20, 40]


def _overpass_single_query(lat: float, lon: float, radius_m: int) -> dict:
    q = (
        "[out:json][timeout:" + str(OVERPASS_TIMEOUT) + "];"
        "(node(around:" + str(radius_m) + "," + str(lat) + "," + str(lon) + ");"
        "way(around:" + str(radius_m) + "," + str(lat) + "," + str(lon) + "););"
        "out body center;"
    )
    try:
        resp = requests.post(
            "https://overpass-api.de/api/interpreter",
            data={"data": q},
            timeout=OVERPASS_TIMEOUT + 5
        )
        if resp.status_code != 200:
            return {}
        return resp.json()
    except Exception:
        return {}


def query_overpass_poi(lat: float, lon: float, radius_m: int = OVERPASS_RADIUS_M) -> dict:
    """
    Interroga Overpass con fallback automatico sul raggio.
    Tenta 30m -> 60m -> 100m, si ferma al primo risultato valido.
    Cache in memoria per evitare query duplicate.
    """
    cache_key = (round(lat, 4), round(lon, 4))
    if cache_key in _overpass_cache:
        return _overpass_cache[cache_key]

    best = {}
    for r in OVERPASS_FALLBACK_RADII:
        data = _overpass_single_query(lat, lon, r)
        elements = data.get("elements", [])
        if elements:
            result = _parse_overpass_elements(elements, ref_lat=lat, ref_lon=lon)
            if result:
                best = result
                break
        time.sleep(0.3)

    _overpass_cache[cache_key] = best
    return best


def _parse_overpass_elements(elements: list, ref_lat: float = None, ref_lon: float = None) -> dict:
    """
    Estrae la categoria più rilevante dagli elementi Overpass.
    Se ref_lat/ref_lon sono forniti, tra tutti i candidati validi sceglie
    quello geograficamente più vicino al centroide del cluster.
    """
    candidates = []

    for elem in elements:
        tags = elem.get("tags", {})
        if not tags:
            continue
        # Recupera coordinate dell'elemento OSM se disponibili
        e_lat = elem.get("lat") or elem.get("center", {}).get("lat")
        e_lon = elem.get("lon") or elem.get("center", {}).get("lon")
        dist = haversine_m(ref_lat, ref_lon, float(e_lat), float(e_lon))                if (ref_lat and ref_lon and e_lat and e_lon) else 9999

        for osm_key, osm_vals in OSM_CATEGORY_MAP.items():
            val = tags.get(osm_key, "")
            if val in osm_vals:
                candidates.append({
                    "dist": dist,
                    "category_key": osm_key,
                    "category_val": val,
                    "label": osm_vals[val],
                    "name": tags.get("name", tags.get("name:en", "—")),
                    "tags": tags,
                })
                break

    # Ordina per distanza e restituisce il più vicino
    if candidates:
        candidates.sort(key=lambda x: x["dist"])
        best = candidates[0]
        return {k: best[k] for k in ["category_key","category_val","label","name","tags"]}

    # Fallback: elemento con tag rilevante più vicino
    fallback = []
    for elem in elements:
        tags = elem.get("tags", {})
        e_lat = elem.get("lat") or elem.get("center", {}).get("lat")
        e_lon = elem.get("lon") or elem.get("center", {}).get("lon")
        dist = haversine_m(ref_lat, ref_lon, float(e_lat), float(e_lon))                if (ref_lat and ref_lon and e_lat and e_lon) else 9999
        for k in ["amenity", "shop", "leisure", "tourism", "railway", "public_transport"]:
            if k in tags:
                fallback.append({
                    "dist": dist,
                    "category_key": k,
                    "category_val": tags[k],
                    "label": f"\U0001f4cd {tags[k].replace('_', ' ').title()}",
                    "name": tags.get("name", "—"),
                    "tags": tags,
                })
                break
    if fallback:
        fallback.sort(key=lambda x: x["dist"])
        best = fallback[0]
        return {k: best[k] for k in ["category_key","category_val","label","name","tags"]}

    return {}


def enrich_with_pois(cluster_df: pd.DataFrame, delay: float = 1.0) -> pd.DataFrame:
    """Aggiunge info POI a ogni cluster tramite Overpass. Delay per evitare rate-limit."""
    poi_labels, poi_names, poi_keys = [], [], []
    total = len(cluster_df)
    print(f"\n🗺️  Interrogo OpenStreetMap per {total} location...")

    for i, row in cluster_df.iterrows():
        print(f"   [{i+1}/{total}] ({row['lat']:.4f}, {row['lon']:.4f})", end="\r")
        poi = query_overpass_poi(row["lat"], row["lon"])
        poi_labels.append(poi.get("label", "❓ Sconosciuto"))
        poi_names.append(poi.get("name", "—"))
        poi_keys.append(poi.get("category_val", "unknown"))
        time.sleep(delay)

    cluster_df = cluster_df.copy()
    cluster_df["poi_label"] = poi_labels
    cluster_df["poi_name"] = poi_names
    cluster_df["poi_key"] = poi_keys
    print(f"\n   ✅ Arricchimento POI completato.")
    return cluster_df


# ═══════════════════════════════════════════════════════
#  6. ANALISI TEMPORALE E CITIZEN TWIN PROFILE
# ═══════════════════════════════════════════════════════

def analyze_temporal_patterns(cluster_df: pd.DataFrame) -> dict:
    """Analizza le abitudini temporali dell'utente."""
    all_arrivals = []
    for _, row in cluster_df.iterrows():
        arrivals = row.get("arrivals", [])
        if isinstance(arrivals, list):
            all_arrivals.extend(arrivals)
        elif isinstance(arrivals, str):
            try:
                arrivals = json.loads(arrivals)
                all_arrivals.extend([datetime.fromisoformat(a) for a in arrivals])
            except Exception:
                pass

    if not all_arrivals:
        return {}

    hours = [a.hour for a in all_arrivals if hasattr(a, "hour")]
    days  = [a.strftime("%A") for a in all_arrivals if hasattr(a, "strftime")]

    slot_counts = defaultdict(int)
    for h in hours:
        for slot_name, (s, e) in TIME_SLOTS.items():
            if s <= h < e:
                slot_counts[slot_name] += 1

    day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    day_counts = Counter(days)
    sorted_days = [(d, day_counts.get(d, 0)) for d in day_order]

    return {
        "time_slots": dict(slot_counts),
        "day_of_week": dict(sorted_days),
        "hour_distribution": Counter(hours),
        "total_visits": len(all_arrivals),
    }


def build_citizen_twin_profile(user_id: str,
                               traj_df: pd.DataFrame,
                               stay_df: pd.DataFrame,
                               cluster_df: pd.DataFrame) -> dict:
    """Costruisce il profilo completo del Citizen Twin."""
    if traj_df.empty:
        return {}

    # Statistiche traiettoria
    total_points   = len(traj_df)
    date_range     = (traj_df["datetime"].min(), traj_df["datetime"].max())
    active_days    = traj_df["datetime"].dt.date.nunique()

    # POI preferiti
    poi_counts = Counter()
    if not cluster_df.empty and "poi_label" in cluster_df.columns:
        for _, row in cluster_df.iterrows():
            poi_counts[row["poi_label"]] += row["visit_count"]

    # Top locations
    top_locations = []
    if not cluster_df.empty:
        for _, row in cluster_df.head(10).iterrows():
            top_locations.append({
                "lat": row["lat"],
                "lon": row["lon"],
                "visits": row["visit_count"],
                "total_hours": round(row["total_duration_min"] / 60, 1),
                "poi": row.get("poi_label", "❓"),
                "name": row.get("poi_name", "—"),
            })

    temporal = analyze_temporal_patterns(cluster_df)

    return {
        "user_id": user_id,
        "total_gps_points": total_points,
        "active_days": active_days,
        "date_range": [str(date_range[0]), str(date_range[1])],
        "total_stay_points": len(stay_df),
        "unique_locations": len(cluster_df),
        "top_pois": dict(poi_counts.most_common(10)),
        "top_locations": top_locations,
        "temporal_patterns": temporal,
    }


# ═══════════════════════════════════════════════════════
#  7. VISUALIZZAZIONE FOLIUM
# ═══════════════════════════════════════════════════════

# Colori per categoria POI
POI_COLORS = {
    "restaurant": "red", "cafe": "orange", "fast_food": "red",
    "bar": "purple", "pub": "purple",
    "school": "blue", "university": "blue",
    "hospital": "white", "pharmacy": "green",
    "bank": "darkblue", "supermarket": "darkgreen",
    "park": "green", "sports_centre": "lightred",
    "hotel": "cadetblue", "attraction": "pink",
    "station": "black", "bus_station": "black",
    "office": "gray", "company": "gray",
    "unknown": "lightgray",
}

POI_ICONS = {
    "restaurant": "cutlery", "cafe": "coffee", "school": "graduation-cap",
    "university": "graduation-cap", "hospital": "plus-sign",
    "pharmacy": "plus-sign", "bank": "usd",
    "park": "tree-conifer", "hotel": "home",
    "station": "train", "bus_station": "bus",
    "supermarket": "shopping-cart", "office": "briefcase",
    "bar": "glass", "pub": "glass",
    "sports_centre": "certificate", "attraction": "camera",
}


def create_citizen_twin_map(profile: dict,
                            cluster_df: pd.DataFrame,
                            traj_df: pd.DataFrame,
                            output_path: str):
    """Crea la mappa Folium interattiva del Citizen Twin."""
    if cluster_df.empty:
        print("⚠️  Nessun cluster da visualizzare.")
        return

    center_lat = cluster_df["lat"].mean()
    center_lon = cluster_df["lon"].mean()

    # Mappa base
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=13,
        tiles="CartoDB positron",
        control_scale=True
    )

    # ── Layer 1: Heatmap delle traiettorie ─────────────────
    if not traj_df.empty:
        heat_data = traj_df[["lat","lon"]].dropna().values.tolist()
        # Campiona per performance
        if len(heat_data) > 50_000:
            idx = np.random.choice(len(heat_data), 50_000, replace=False)
            heat_data = [heat_data[i] for i in idx]

        heat_layer = plugins.HeatMap(
            heat_data,
            name="🌡️ Densità GPS",
            min_opacity=0.3,
            max_zoom=16,
            radius=10,
            blur=12,
            gradient={0.2: "blue", 0.4: "lime", 0.6: "yellow", 0.8: "orange", 1.0: "red"}
        )
        heat_layer.add_to(m)

    # ── Layer 2: Cluster dei POI (marker) ──────────────────
    poi_group = folium.FeatureGroup(name="📍 Points of Interest", show=True)

    for rank, (_, row) in enumerate(cluster_df.iterrows()):
        poi_key = row.get("poi_key", "unknown")
        poi_label = row.get("poi_label", "❓ Sconosciuto")
        poi_name  = row.get("poi_name", "—")
        color  = POI_COLORS.get(poi_key, "lightgray")
        icon_n = POI_ICONS.get(poi_key, "map-marker")

        # Dimensione proporzionale alle visite
        visits = row["visit_count"]
        dur_h  = round(row["total_duration_min"] / 60, 1)

        popup_html = f"""
        <div style="font-family:Arial;min-width:220px;">
          <h4 style="margin:0;color:#2c3e50;">{poi_label}</h4>
          <p style="margin:2px 0;color:#7f8c8d;font-size:12px;">📛 {poi_name}</p>
          <hr style="margin:6px 0;border:1px solid #eee;">
          <table style="width:100%;font-size:12px;">
            <tr><td>🔁 Visite</td><td><b>{visits}</b></td></tr>
            <tr><td>⏱️ Durata totale</td><td><b>{dur_h} h</b></td></tr>
            <tr><td>⏱️ Media per visita</td><td><b>{round(row['avg_duration_min'],1)} min</b></td></tr>
            <tr><td>📅 Prima visita</td><td><b>{str(row['first_visit'])[:16]}</b></td></tr>
            <tr><td>📅 Ultima visita</td><td><b>{str(row['last_visit'])[:16]}</b></td></tr>
            <tr><td>🌍 Coord</td><td><b>{row['lat']:.5f}, {row['lon']:.5f}</b></td></tr>
          </table>
        </div>
        """

        folium.Marker(
            location=[row["lat"], row["lon"]],
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"#{rank+1} {poi_label} ({visits} visite, {dur_h}h)",
            icon=folium.Icon(color=color, icon=icon_n, prefix="glyphicon")
        ).add_to(poi_group)

    poi_group.add_to(m)

    # ── Layer 3: CircleMarker proporzionale al tempo ────────
    time_group = folium.FeatureGroup(name="⏱️ Intensità sosta", show=False)
    max_dur = cluster_df["total_duration_min"].max() if not cluster_df.empty else 1

    for _, row in cluster_df.iterrows():
        radius = max(8, min(40, 8 + 32 * (row["total_duration_min"] / max_dur)))
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=radius,
            color="#e74c3c",
            fill=True,
            fill_color="#e74c3c",
            fill_opacity=0.4,
            weight=2,
            tooltip=f"{row.get('poi_label','?')} — {round(row['total_duration_min']/60,1)}h totale"
        ).add_to(time_group)
    time_group.add_to(m)

    # ── Pannello profilo utente (HTML overlay) ──────────────
    temporal = profile.get("temporal_patterns", {})
    top_pois = profile.get("top_pois", {})
    top_pois_html = "".join(
        f"<tr><td>{k}</td><td style='text-align:right'><b>{v}</b></td></tr>"
        for k, v in list(top_pois.items())[:6]
    )
    slots_html = ""
    if "time_slots" in temporal:
        total_v = sum(temporal["time_slots"].values()) or 1
        for slot, cnt in temporal["time_slots"].items():
            pct = round(100 * cnt / total_v)
            slots_html += f"""
            <div style="margin:3px 0;">
              <span style="font-size:11px">{slot}</span>
              <div style="background:#eee;border-radius:4px;height:10px;margin-top:2px;">
                <div style="width:{pct}%;background:#3498db;height:10px;border-radius:4px;"></div>
              </div>
              <span style="font-size:10px;color:#888">{pct}% ({cnt} visite)</span>
            </div>"""

    info_html = f"""
    <div id="info-panel" style="
      position:fixed; bottom:20px; right:10px; z-index:9999;
      background:white; border-radius:10px; padding:14px;
      box-shadow:0 2px 12px rgba(0,0,0,0.25);
      width:260px; font-family:Arial; font-size:12px;
      max-height:85vh; overflow-y:auto;">
      <h3 style="margin:0 0 8px;color:#2c3e50;font-size:14px;">
        👤 Citizen Twin — Utente {profile.get('user_id','?')}
      </h3>
      <table style="width:100%;border-collapse:collapse;font-size:11px;">
        <tr><td>📍 GPS points</td><td style="text-align:right"><b>{profile.get('total_gps_points',0):,}</b></td></tr>
        <tr><td>📅 Giorni attivi</td><td style="text-align:right"><b>{profile.get('active_days',0)}</b></td></tr>
        <tr><td>🛑 Stay points</td><td style="text-align:right"><b>{profile.get('total_stay_points',0)}</b></td></tr>
        <tr><td>📌 Location uniche</td><td style="text-align:right"><b>{profile.get('unique_locations',0)}</b></td></tr>
      </table>
      <hr style="margin:8px 0;border:1px solid #eee;">
      <b style="font-size:11px;">🏆 POI più frequentati:</b>
      <table style="width:100%;font-size:11px;margin-top:4px;">{top_pois_html}</table>
      <hr style="margin:8px 0;border:1px solid #eee;">
      <b style="font-size:11px;">🕐 Pattern temporale:</b>
      <div style="margin-top:4px;">{slots_html}</div>
      <hr style="margin:8px 0;border:1px solid #eee;">
      <span style="font-size:10px;color:#aaa;">
        Dal {str(profile.get('date_range',['',''])[0])[:10]}<br>
        al  {str(profile.get('date_range',['',''])[1])[:10]}
      </span>
    </div>
    """
    m.get_root().html.add_child(folium.Element(info_html))

    # ── Controllo layer ─────────────────────────────────────
    folium.LayerControl(collapsed=False).add_to(m)

    # ── Salva ───────────────────────────────────────────────
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    m.save(output_path)
    print(f"\n🗺️  Mappa salvata in: {output_path}")


# ═══════════════════════════════════════════════════════
#  8. PIPELINE PRINCIPALE
# ═══════════════════════════════════════════════════════

def run_pipeline(data_dir: str,
                 user_id: str,
                 output_dir: str,
                 skip_overpass: bool = False,
                 max_plt_files: int = None):
    """
    Pipeline completa per un singolo utente.
    """
    os.makedirs(output_dir, exist_ok=True)
    user_dir = os.path.join(data_dir, user_id)

    print(f"\n{'═'*60}")
    print(f" 👤  Analisi utente: {user_id}")
    print(f"{'═'*60}")

    # 1. Carica traiettorie
    print("📂  Caricamento file PLT...")
    traj_df = load_user_trajectories(user_dir)

    if traj_df.empty:
        print(f"⚠️  Nessun dato per l'utente {user_id}. Skip.")
        return None

    # Limita per performance in test
    if max_plt_files:
        files = traj_df["file"].unique()[:max_plt_files]
        traj_df = traj_df[traj_df["file"].isin(files)]

    print(f"   ✅  {len(traj_df):,} punti GPS caricati "
          f"da {traj_df['file'].nunique()} file")
    print(f"   📅  Periodo: {traj_df['datetime'].min().date()} → "
          f"{traj_df['datetime'].max().date()}")

    # 2. Stay point detection
    print("\n🔍  Rilevamento stay-points...")
    stay_df = detect_stay_points(traj_df)
    print(f"   ✅  {len(stay_df)} stay-point rilevati")

    # 2b. Campione GPS — salvato su disco (file leggero ~80KB) e tenuto in memoria
    gps_sample = []
    if not traj_df.empty:
        sample_size = min(8000, len(traj_df))
        idx = np.random.choice(len(traj_df), sample_size, replace=False)
        sample = traj_df.iloc[sorted(idx)][['lat','lon']].round(5)
        gps_sample = sample.values.tolist()
        gps_path = os.path.join(output_dir, f"gps_{user_id}.json")
        with open(gps_path, "w") as gf:
            json.dump(gps_sample, gf, separators=(",",":"))

    if stay_df.empty:
        print("⚠️  Nessuno stay-point trovato. Prova ad abbassare i parametri.")
        return None

    # 3. Clustering DBSCAN
    print("\n🔗  Clustering DBSCAN...")
    stay_df = cluster_stay_points(stay_df)
    cluster_df = get_cluster_summary(stay_df)
    print(f"   ✅  {len(cluster_df)} location uniche identificate "
          f"({(stay_df['cluster_id'] == -1).sum()} punti isolati)")

    # 4. Arricchimento POI via Overpass (opzionale)
    if not skip_overpass and not cluster_df.empty:
        cluster_df = enrich_with_pois(cluster_df)
    else:
        cluster_df["poi_label"] = "❓ Sconosciuto"
        cluster_df["poi_name"]  = "—"
        cluster_df["poi_key"]   = "unknown"

    # 5. Profilo Citizen Twin
    print("\n🧠  Costruzione profilo Citizen Twin...")
    profile = build_citizen_twin_profile(user_id, traj_df, stay_df, cluster_df)

    # 6. Stampa sommario
    print_profile_summary(profile)

    # 7. Salva JSON del profilo
    profile_path = os.path.join(output_dir, f"citizen_twin_{user_id}.json")
    with open(profile_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n💾  Profilo JSON salvato: {profile_path}")

    # 8. Mappa Folium
    map_path = os.path.join(output_dir, f"map_{user_id}.html")
    create_citizen_twin_map(profile, cluster_df, traj_df, map_path)

    return profile, cluster_df, gps_sample



# ═══════════════════════════════════════════════════════
#  8b. DASHBOARD COMBINATA (generata in memoria a fine --user all)
# ═══════════════════════════════════════════════════════

def _gen_colors(n: int) -> list:
    import colorsys
    colors = []
    for i in range(n):
        r, g, b = colorsys.hls_to_rgb(i / max(n, 1), 0.55, 0.80)
        colors.append("#{:02x}{:02x}{:02x}".format(int(r*255), int(g*255), int(b*255)))
    return colors


def generate_combined_dashboard(profiles: dict, clusters: dict, gps_samples: dict, output_path: str):
    """Dashboard multi-utente — tutto OFF all'avvio, un utente alla volta."""

    uids = sorted(profiles.keys())

    users_js = []
    for uid in uids:
        p   = profiles.get(uid, {})
        df  = clusters.get(uid)
        gps = gps_samples.get(uid, [])

        cl_rows = []
        if df is not None and not df.empty:
            for _, row in df.iterrows():
                try:
                    cl_rows.append({
                        "lat":     round(float(row["lat"]), 6),
                        "lon":     round(float(row["lon"]), 6),
                        "visits":  int(row.get("visit_count", 1)),
                        "dur_h":   round(float(row.get("total_duration_min", 0)) / 60, 1),
                        "avg_min": round(float(row.get("avg_duration_min", 0)), 0),
                        "poi":     str(row.get("poi_label", "?")).replace("'","").replace('"',""),
                        "name":    str(row.get("poi_name",  "")).replace("'","").replace('"',""),
                    })
                except Exception:
                    pass

        if len(gps) > 5000:
            idx = sorted(np.random.choice(len(gps), 5000, replace=False).tolist())
            gps = [gps[j] for j in idx]

        tp      = p.get("temporal_patterns", {})
        slots   = tp.get("time_slots", {})
        total_v = sum(slots.values()) or 1
        slot_data = [{"label": k.encode('ascii','ignore').decode('ascii').strip() or k,
                      "pct": round(100*v/total_v), "cnt": v}
                     for k, v in slots.items()]
        dow      = tp.get("day_of_week", {})
        top_pois = [[kk.encode('ascii','ignore').decode('ascii').strip() or kk, vv]
                    for kk, vv in list(p.get("top_pois", {}).items())[:6]]

        users_js.append({
            "uid":         uid,
            "gps_points":  p.get("total_gps_points", 0),
            "active_days": p.get("active_days", 0),
            "stay_points": p.get("total_stay_points", 0),
            "locations":   p.get("unique_locations", 0),
            "date_from":   str(p.get("date_range", ["",""])[0])[:10],
            "date_to":     str(p.get("date_range", ["",""])[1])[:10],

            "clusters":    cl_rows,
            "gps":         gps,
            "slots":       slot_data,
            "dow":         dow,
            "top_pois":    top_pois,
        })

    users_json = json.dumps(users_js, ensure_ascii=True, separators=(",",":"), default=str)
    n_users    = len(users_js)
    total_pts  = sum(u.get("gps_points",0) for u in users_js)
    total_days = sum(u.get("active_days",0) for u in users_js)

    css = """
:root{
  --bg:#080c14; --panel:#0d1420; --border:#1a2840;
  --accent:#00d4ff; --text:#c8d8e8; --dim:#4a6a8a;
  --green:#00ff88; --orange:#ff8c00; --red:#ff3355;
  --font:'Rajdhani',sans-serif; --mono:'JetBrains Mono',monospace;
}
*{margin:0;padding:0;box-sizing:border-box}
html,body{width:100%;height:100%;overflow:hidden;background:var(--bg);color:var(--text);font-family:var(--font)}
#map{position:absolute;inset:0;z-index:1}

/* TOPBAR */
#topbar{
  position:absolute;top:0;left:0;right:0;z-index:100;height:48px;
  background:rgba(8,12,20,.96);backdrop-filter:blur(12px);
  border-bottom:1px solid var(--border);
  display:flex;align-items:center;gap:18px;padding:0 16px;
}
.logo{font-size:16px;font-weight:700;letter-spacing:3px;color:var(--accent);text-transform:uppercase}
.logo span{color:var(--dim);font-weight:300}
.sep{width:1px;height:20px;background:var(--border)}
.chip{font-size:11px;font-family:var(--mono);color:var(--dim)}
.chip b{color:var(--text)}
.pulse{display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--green);
  box-shadow:0 0 6px var(--green);animation:pulse 2s ease-in-out infinite;margin-right:5px}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.2}}

/* LEFT PANEL */
#left-panel{
  position:absolute;top:48px;left:0;bottom:0;z-index:50;width:240px;
  background:rgba(10,16,26,.97);backdrop-filter:blur(16px);
  border-right:1px solid var(--border);
  display:flex;flex-direction:column;
  transition:transform .3s cubic-bezier(.4,0,.2,1);
}
#left-panel.collapsed{transform:translateX(-240px)}
#panel-tog{
  position:absolute;top:48px;left:240px;z-index:51;
  width:18px;height:40px;
  background:rgba(10,16,26,.97);border:1px solid var(--border);
  border-left:none;border-radius:0 4px 4px 0;
  cursor:pointer;display:flex;align-items:center;justify-content:center;
  color:var(--dim);font-size:9px;transition:all .3s;
}
#panel-tog:hover{color:var(--accent)}
#left-panel.collapsed ~ #panel-tog{left:0}

.ph{padding:12px 14px 8px;border-bottom:1px solid var(--border);flex-shrink:0}
.ph h2{font-size:9px;letter-spacing:2px;text-transform:uppercase;color:var(--dim);font-weight:500}
#user-search{
  width:100%;margin-top:6px;padding:5px 8px;
  background:var(--bg);border:1px solid var(--border);border-radius:3px;
  color:var(--text);font-family:var(--mono);font-size:11px;outline:none;
  transition:border-color .2s;
}
#user-search:focus{border-color:var(--accent)}
#user-search::placeholder{color:var(--dim)}
.pctrl{display:flex;gap:5px;margin-top:6px}
.cbtn{
  flex:1;padding:4px 0;font-size:9px;letter-spacing:1px;
  font-family:var(--font);text-transform:uppercase;
  background:transparent;border:1px solid var(--border);
  color:var(--dim);cursor:pointer;border-radius:2px;transition:all .15s;
}
.cbtn:hover{border-color:var(--accent);color:var(--accent)}

#user-list{flex:1;overflow-y:auto;padding:4px 0}
#user-list::-webkit-scrollbar{width:2px}
#user-list::-webkit-scrollbar-thumb{background:var(--border)}

.ui{
  display:flex;align-items:center;gap:8px;padding:7px 14px;cursor:pointer;
  transition:background .12s;border-left:2px solid transparent;
}
.ui:hover{background:rgba(0,212,255,.04)}
.ui.selected{background:rgba(0,212,255,.1);border-left-color:var(--accent)}

.ucheck{
  width:14px;height:14px;border-radius:2px;flex-shrink:0;
  border:1.5px solid var(--border);cursor:pointer;
  display:flex;align-items:center;justify-content:center;
  transition:all .12s;
}
.ucheck.on{border-color:var(--accent);background:var(--accent)}
.ucheck.on::after{content:"v";font-size:8px;color:#000;font-weight:900}
.uname{flex:1;font-size:11px;font-family:var(--mono);color:var(--text)}
.ubadge{font-size:9px;font-family:var(--mono);color:var(--dim);
  background:var(--bg);padding:1px 4px;border-radius:2px}

/* CT CARD — bottom right */
#ct-card{
  position:fixed;bottom:22px;right:14px;z-index:200;width:340px;
  background:rgba(8,12,20,.98);backdrop-filter:blur(20px);
  border:1px solid var(--border);border-top:2px solid var(--accent);
  border-radius:2px;
  transform:translateY(115%);
  transition:transform .3s cubic-bezier(.4,0,.2,1),opacity .3s;
  opacity:0;pointer-events:none;
}
#ct-card.visible{transform:translateY(0);opacity:1;pointer-events:all}
#ct-head{
  display:flex;align-items:center;justify-content:space-between;
  padding:10px 12px 8px;border-bottom:1px solid var(--border);
}
#ct-label{font-size:9px;letter-spacing:2px;text-transform:uppercase;color:var(--accent);font-weight:600}
#ct-uid{font-family:var(--mono);font-size:14px;color:var(--text);margin-top:2px}
#ct-close{
  width:20px;height:20px;border-radius:50%;
  background:var(--bg);border:1px solid var(--border);
  color:var(--dim);cursor:pointer;display:flex;align-items:center;
  justify-content:center;font-size:9px;transition:all .15s;flex-shrink:0;
}
#ct-close:hover{border-color:var(--red);color:var(--red)}
#ct-body{padding:12px 14px;max-height:78vh;overflow-y:auto}
#ct-body::-webkit-scrollbar{width:2px}
#ct-body::-webkit-scrollbar-thumb{background:var(--border)}

.sg{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:10px}
.sc{background:var(--bg);border:1px solid var(--border);border-radius:2px;padding:6px 8px}
.sl{font-size:9px;letter-spacing:1.5px;text-transform:uppercase;color:var(--dim);margin-bottom:3px}
.sv{font-size:17px;font-family:var(--mono);font-weight:600;color:var(--accent)}
.sv.g{color:var(--green)}.sv.o{color:var(--orange)}
.st{font-size:9px;letter-spacing:2px;text-transform:uppercase;color:var(--dim);margin:10px 0 5px}
.tbr{display:flex;align-items:center;gap:6px;margin-bottom:4px}
.tbl{font-size:10px;color:var(--dim);width:105px;flex-shrink:0;white-space:nowrap;overflow:hidden}
.tbt{flex:1;height:4px;background:var(--border);border-radius:2px;overflow:hidden}
.tbf{height:100%;border-radius:2px;transition:width .5s ease}
.tbp{font-size:10px;font-family:var(--mono);color:var(--dim);width:30px;text-align:right}
.dg{display:flex;gap:2px}
.di{flex:1;display:flex;flex-direction:column;align-items:center;gap:2px}
.dbw{width:100%;height:26px;display:flex;flex-direction:column;justify-content:flex-end}
.db{width:100%;border-radius:1px 1px 0 0;min-height:2px}
.dl{font-size:7px;font-family:var(--mono);color:var(--dim)}
.pi{display:flex;justify-content:space-between;align-items:center;
  padding:3px 0;border-bottom:1px solid var(--border)}
.pi:last-child{border:none}
.pi span{font-size:11px;color:var(--text)}
.pi b{font-size:9px;font-family:var(--mono);color:var(--accent)}
.dr{display:flex;justify-content:space-between;padding:6px 0 0;
  font-size:9px;font-family:var(--mono);color:var(--dim)}

/* LOADING */
#loading{
  position:fixed;inset:0;z-index:999;background:var(--bg);
  display:flex;flex-direction:column;align-items:center;justify-content:center;
  gap:16px;transition:opacity .5s;
}
#loading.hidden{opacity:0;pointer-events:none}
.ll{font-size:24px;font-weight:700;letter-spacing:6px;color:var(--accent);text-transform:uppercase}
.ll span{color:var(--dim);font-weight:300}
.ls{font-size:10px;letter-spacing:3px;color:var(--dim)}
.lsg{display:flex;gap:32px}
.lst{text-align:center}
.lsn{font-size:18px;font-weight:700;font-family:var(--mono);color:var(--text)}
.lsl{font-size:8px;letter-spacing:2px;text-transform:uppercase;color:var(--dim)}
#lbt{width:260px;height:2px;background:var(--border);border-radius:1px;overflow:hidden}
#lbf{height:100%;background:var(--accent);width:0%;transition:width .2s ease;box-shadow:0 0 6px var(--accent)}
#lbs{font-size:10px;font-family:var(--mono);color:var(--dim);min-height:14px;text-align:center}

/* MODAL mappa individuale */
#map-modal{
  display:none;position:fixed;inset:0;z-index:500;
  background:rgba(4,8,14,.85);backdrop-filter:blur(6px);
  align-items:center;justify-content:center;
}
#map-modal.open{display:flex}
#map-modal-inner{
  position:relative;width:88vw;height:82vh;
  background:var(--bg);border:1px solid var(--border);
  border-top:2px solid var(--accent);border-radius:2px;
  overflow:hidden;box-shadow:0 20px 60px rgba(0,0,0,.8);
}
#map-modal-bar{
  position:absolute;top:0;left:0;right:0;z-index:10;height:36px;
  background:rgba(8,12,20,.96);border-bottom:1px solid var(--border);
  display:flex;align-items:center;padding:0 12px;gap:10px;
}
#map-modal-title{font-size:10px;letter-spacing:2px;text-transform:uppercase;color:var(--accent);font-family:var(--mono);flex:1}
#map-modal-close{
  width:22px;height:22px;border-radius:50%;
  background:var(--bg);border:1px solid var(--border);
  color:var(--dim);cursor:pointer;display:flex;align-items:center;
  justify-content:center;font-size:10px;transition:all .15s;
}
#map-modal-close:hover{border-color:var(--red);color:var(--red)}
#map-modal-frame{
  position:absolute;top:36px;left:0;right:0;bottom:0;
  width:100%;height:calc(100% - 36px);border:none;
}

/* Pulsante apri mappa nella card */
#btn-open-map{
  display:flex;align-items:center;justify-content:center;gap:6px;
  width:100%;margin-top:10px;padding:7px 0;
  background:transparent;border:1px solid var(--accent);
  color:var(--accent);font-family:var(--font);font-size:11px;
  letter-spacing:1.5px;text-transform:uppercase;
  cursor:pointer;border-radius:2px;transition:all .2s;
}
#btn-open-map:hover{background:var(--accent);color:var(--bg);font-weight:700}
#btn-open-map svg{width:13px;height:13px;fill:currentColor}

/* Leaflet overrides */
.leaflet-popup-content-wrapper{background:rgba(8,12,20,.97)!important;border:1px solid #1a2840!important;border-radius:2px!important;color:#c8d8e8!important;font-family:'Rajdhani',sans-serif!important}
.leaflet-popup-tip{background:#1a2840!important}
.leaflet-popup-close-button{color:#4a6a8a!important}
.leaflet-control-attribution{background:rgba(8,12,20,.8)!important;color:#4a6a8a!important;font-size:9px!important}
.leaflet-control-attribution a{color:#00d4ff!important}
"""

    js = r"""
var USERS = __USERS_JSON__;
var COLOR = '#00d4ff';
var currentUid = null;
var heatLayer  = null;
var markLayer  = null;
var map        = null;

// Prebuilt layers per utente (costruiti al caricamento, non mostrati)
var userHeat    = {};
var userMarkers = {};

function buildPopup(uid, cl) {
  var nameRow = cl.name && cl.name.length > 0
    ? '<tr><td style="color:#4a6a8a">Luogo</td><td style="text-align:right;color:#c8d8e8">' + cl.name + '</td></tr>'
    : '';
  return '<div style="font-family:Rajdhani,sans-serif;min-width:160px;padding:2px 0">'
    + '<div style="font-size:9px;letter-spacing:2px;text-transform:uppercase;color:#00d4ff;margin-bottom:4px">Utente ' + uid + '</div>'
    + '<div style="font-size:13px;font-weight:600;color:#c8d8e8;margin-bottom:6px">' + cl.poi + '</div>'
    + '<table style="width:100%;font-size:10px;border-collapse:collapse">'
    + nameRow
    + '<tr><td style="color:#4a6a8a;padding:1px 0">Visite</td><td style="text-align:right;color:#c8d8e8"><b>' + cl.visits + '</b></td></tr>'
    + '<tr><td style="color:#4a6a8a">Totale</td><td style="text-align:right;color:#00d4ff"><b>' + cl.dur_h + 'h</b></td></tr>'
    + '<tr><td style="color:#4a6a8a">Media</td><td style="text-align:right;color:#c8d8e8"><b>' + cl.avg_min + ' min</b></td></tr>'
    + '</table></div>';
}

function initMap() {
  map = L.map('map', {center:[35,105], zoom:4, zoomControl:false});
  L.tileLayer('https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png', {
    attribution:'© OpenStreetMap © CARTO', subdomains:'abcd', maxZoom:19
  }).addTo(map);
  L.control.zoom({position:'bottomleft'}).addTo(map);
}

async function preloadUsers() {
  var bar = document.getElementById('lbf');
  var st  = document.getElementById('lbs');
  var lu  = document.getElementById('ls-u');
  var lp  = document.getElementById('ls-p');
  var ld  = document.getElementById('ls-d');
  var tp = 0, td = 0;

  for (var i = 0; i < USERS.length; i++) {
    var u = USERS[i];
    var pct = Math.round((i+1)/USERS.length*100);
    bar.style.width = pct + '%';
    st.textContent = 'Preparo utente ' + u.uid + ' (' + (i+1) + '/' + USERS.length + ')...';
    lu.textContent = i+1;
    tp += u.gps_points || 0;
    td += u.active_days || 0;
    lp.textContent = tp.toLocaleString('it-IT');
    ld.textContent = td.toLocaleString('it-IT');

    // Build heatmap layer (not added to map)
    if (u.gps && u.gps.length > 0) {
      userHeat[u.uid] = L.heatLayer(u.gps, {
        radius:10, blur:14, maxZoom:17,
        gradient:{0.3:'blue', 0.6:COLOR, 1.0:'white'}, max:0.8
      });
    }

    // Build marker layer (not added to map)
    var grp = L.layerGroup();
    var mv  = 1;
    for (var k=0; k<u.clusters.length; k++) { if(u.clusters[k].visits > mv) mv = u.clusters[k].visits; }

    for (var k=0; k<u.clusters.length; k++) {
      var cl = u.clusters[k];
      var r  = Math.max(5, Math.min(22, 5 + 17*(cl.visits/mv)));
      var cm = L.circleMarker([cl.lat, cl.lon], {
        radius:r, color:COLOR, fillColor:COLOR,
        fillOpacity:0.45, weight:1.5, opacity:0.9
      });
      cm.bindPopup(buildPopup(u.uid, cl), {maxWidth:230});
      (function(uu){ cm.on('click', function(){ showCard(uu); }); })(u);
      grp.addLayer(cm);
    }


    userMarkers[u.uid] = grp;
    // NON aggiungo nulla alla mappa — tutto parte spento

    if (i % 5 === 0) await new Promise(function(r){ setTimeout(r,1); });
  }

  st.textContent = 'Pronto. Seleziona un utente dal pannello.';
  bar.style.width = '100%';
  await new Promise(function(r){ setTimeout(r,600); });
  document.getElementById('loading').classList.add('hidden');
}

function selectUser(uid) {
  // Rimuovi layers del precedente utente
  if (currentUid !== null) {
    if (userHeat[currentUid])    map.removeLayer(userHeat[currentUid]);
    if (userMarkers[currentUid]) map.removeLayer(userMarkers[currentUid]);
    var oldItem = document.getElementById('ui-' + currentUid);
    if (oldItem) { oldItem.classList.remove('selected'); }
    var oldCheck = document.getElementById('uc-' + currentUid);
    if (oldCheck) { oldCheck.classList.remove('on'); }
  }

  // Stesso utente cliccato di nuovo → deseleziona
  if (currentUid === uid) {
    currentUid = null;
    closeCard();
    updateChip();
    return;
  }

  currentUid = uid;

  // Mostra layers nuovo utente
  if (userHeat[uid])    userHeat[uid].addTo(map);
  if (userMarkers[uid]) userMarkers[uid].addTo(map);

  // Centra mappa
  var u = USERS.find(function(x){ return x.uid === uid; });
  if (u && u.clusters.length > 0) {
    var lats = u.clusters.map(function(c){ return c.lat; });
    var lons = u.clusters.map(function(c){ return c.lon; });
    var minLat = Math.min.apply(null,lats), maxLat = Math.max.apply(null,lats);
    var minLon = Math.min.apply(null,lons), maxLon = Math.max.apply(null,lons);
    map.fitBounds([[minLat-0.2, minLon-0.2],[maxLat+0.2, maxLon+0.2]], {padding:[40,40]});
  }

  // Aggiorna UI lista
  var item  = document.getElementById('ui-' + uid);
  var check = document.getElementById('uc-' + uid);
  if (item)  item.classList.add('selected');
  if (check) check.classList.add('on');

  showCard(u);
  updateChip();
}

function updateChip() {
  var el = document.getElementById('s-active');
  if (el) el.textContent = currentUid ? '1' : '0';
}

function buildUserList(filter) {
  var el = document.getElementById('user-list');
  el.innerHTML = '';
  var q = (filter || '').toLowerCase();
  var filtered = USERS.filter(function(u){ return !q || u.uid.indexOf(q) >= 0; });

  filtered.forEach(function(u) {
    var row = document.createElement('div');
    row.className = 'ui' + (currentUid === u.uid ? ' selected' : '');
    row.id = 'ui-' + u.uid;

    var chk = document.createElement('div');
    chk.className = 'ucheck' + (currentUid === u.uid ? ' on' : '');
    chk.id = 'uc-' + u.uid;

    var nm = document.createElement('div');
    nm.className = 'uname';
    nm.textContent = u.uid;

    var bd = document.createElement('div');
    bd.className = 'ubadge';
    bd.textContent = u.locations + ' loc';

    row.appendChild(chk);
    row.appendChild(nm);
    row.appendChild(bd);

    row.addEventListener('click', function(){ selectUser(u.uid); });
    el.appendChild(row);
  });
}

// DOW bar builder
function buildDowBar(u) {
  var labels = {Monday:'Lun',Tuesday:'Mar',Wednesday:'Mer',
                Thursday:'Gio',Friday:'Ven',Saturday:'Sab',Sunday:'Dom'};
  var order  = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'];
  var vals   = order.map(function(d){ return u.dow[d]||0; });
  var dm     = Math.max.apply(null, vals.concat([1]));
  var wrap   = document.createElement('div'); wrap.className = 'dg';
  order.forEach(function(d,i){
    var cnt = u.dow[d]||0;
    var h   = Math.round(24*cnt/dm);
    var col = i<5 ? COLOR : '#ff8c00';
    var di  = document.createElement('div'); di.className='di';
    var dbw = document.createElement('div'); dbw.className='dbw';
    var db  = document.createElement('div'); db.className='db';
    db.style.height=h+'px'; db.style.background=col;
    dbw.appendChild(db);
    var dl=document.createElement('div'); dl.className='dl'; dl.textContent=labels[d];
    di.appendChild(dbw); di.appendChild(dl);
    wrap.appendChild(di);
  });
  return wrap;
}

function showCard(u) {
  if (!u) return;
  document.getElementById('ct-uid').textContent = 'Utente ' + u.uid;

  var sc = ['#4466ff','#ffaa00','#ff6644','#9944ff'];
  var body = document.getElementById('ct-body');
  body.innerHTML = '';

  // Stats
  var sg = document.createElement('div'); sg.className='sg';
  [{l:'GPS Points',v:(u.gps_points||0).toLocaleString('it-IT'),c:'sv'},
   {l:'Giorni attivi',v:u.active_days,c:'sv g'},
   {l:'Stay points',v:u.stay_points,c:'sv o'},
   {l:'Locations',v:u.locations,c:'sv'}
  ].forEach(function(s){
    var sc2=document.createElement('div'); sc2.className='sc';
    var sl=document.createElement('div');  sl.className='sl'; sl.textContent=s.l;
    var sv=document.createElement('div');  sv.className=s.c;  sv.textContent=s.v;
    sc2.appendChild(sl); sc2.appendChild(sv); sg.appendChild(sc2);
  });
  body.appendChild(sg);

  // Time slots
  var t1=document.createElement('div'); t1.className='st'; t1.textContent='Pattern temporale';
  body.appendChild(t1);
  (u.slots||[]).forEach(function(s,i){
    var row=document.createElement('div'); row.className='tbr';
    var lb=document.createElement('div');  lb.className='tbl'; lb.textContent=s.label;
    var tr=document.createElement('div');  tr.className='tbt';
    var fi=document.createElement('div');  fi.className='tbf';
    fi.style.width=s.pct+'%'; fi.style.background=sc[i%4];
    var pc=document.createElement('div');  pc.className='tbp'; pc.textContent=s.pct+'%';
    tr.appendChild(fi);
    row.appendChild(lb); row.appendChild(tr); row.appendChild(pc);
    body.appendChild(row);
  });

  // DOW
  var t2=document.createElement('div'); t2.className='st'; t2.textContent='Giorno settimana';
  body.appendChild(t2);
  body.appendChild(buildDowBar(u));

  // POI
  var t3=document.createElement('div'); t3.className='st'; t3.textContent='POI frequentati';
  body.appendChild(t3);
  if (u.top_pois && u.top_pois.length>0) {
    u.top_pois.forEach(function(kv){
      var pi=document.createElement('div'); pi.className='pi';
      var sp=document.createElement('span'); sp.textContent=kv[0];
      var b=document.createElement('b');     b.textContent=kv[1]+'x';
      pi.appendChild(sp); pi.appendChild(b); body.appendChild(pi);
    });
  } else {
    var nd=document.createElement('div');
    nd.style.cssText='font-size:10px;color:var(--dim)';
    nd.textContent='Nessun dato POI disponibile';
    body.appendChild(nd);
  }

  // Date
  var dr=document.createElement('div'); dr.className='dr';
  dr.innerHTML='<span>Dal '+u.date_from+'</span><span>al '+u.date_to+'</span>';
  body.appendChild(dr);

  // Pulsante apri mappa individuale
  var existing = document.getElementById('btn-open-map');
  if (existing) existing.remove();
  var btn = document.createElement('button');
  btn.id = 'btn-open-map';
  btn.innerHTML = '<svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path d="M15.5 14h-.79l-.28-.27A6.471 6.471 0 0 0 16 9.5 6.5 6.5 0 1 0 9.5 16c1.61 0 3.09-.59 4.23-1.57l.27.28v.79l5 4.99L20.49 19l-4.99-5zm-6 0C7.01 14 5 11.99 5 9.5S7.01 5 9.5 5 14 7.01 14 9.5 11.99 14 9.5 14z"/></svg>Apri Mappa Dettagliata';
  btn.onclick = function() { openMapModal(u.uid); };
  body.appendChild(btn);

  document.getElementById('ct-card').classList.add('visible');
}

function closeCard() {
  document.getElementById('ct-card').classList.remove('visible');
}

function openMapModal(uid) {
  var modal = document.getElementById('map-modal');
  var frame = document.getElementById('map-modal-frame');
  var title = document.getElementById('map-modal-title');
  title.textContent = 'Mappa individuale — Utente ' + uid;
  frame.src = 'map_' + uid + '.html';
  modal.classList.add('open');
}

function closeMapModal() {
  var modal = document.getElementById('map-modal');
  var frame = document.getElementById('map-modal-frame');
  modal.classList.remove('open');
  frame.src = '';  // stop loading
}

var panelOpen = true;
function togglePanel() {
  panelOpen = !panelOpen;
  document.getElementById('left-panel').classList.toggle('collapsed', !panelOpen);
  document.getElementById('panel-tog').textContent = panelOpen ? '<' : '>';
}

document.addEventListener('DOMContentLoaded', function(){
  document.getElementById('user-search').addEventListener('input', function(e){
    buildUserList(e.target.value);
  });
});

(async function(){
  initMap();
  buildUserList();
  await preloadUsers();
})();
"""

    js = js.replace('__USERS_JSON__', users_json)

    n_str  = str(n_users)
    tp_str = "{:,}".format(total_pts).replace(",",".")
    td_str = "{:,}".format(total_days).replace(",",".")

    html = (
        '<!DOCTYPE html>\n<html lang="it">\n<head>\n'
        '<meta charset="UTF-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1.0">\n'
        '<title>Citizen Twin - Dashboard GPS</title>\n'
        '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
        '<link href="https://fonts.googleapis.com/css2?family=Rajdhani:wght@300;400;500;600;700'
        '&family=JetBrains+Mono:wght@300;400;500&display=swap" rel="stylesheet">\n'
        '<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>\n'
        '<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>\n'
        '<script src="https://unpkg.com/leaflet.heat@0.2.0/dist/leaflet-heat.js"></script>\n'
        '<style>' + css + '</style>\n</head>\n<body>\n'

        '<div id="loading">\n'
        '  <div class="ll">Citizen<span>Twin</span></div>\n'
        '  <div class="ls">GPS Intelligence Platform</div>\n'
        '  <div class="lsg">\n'
        '    <div class="lst"><div class="lsn" id="ls-u">0</div><div class="lsl">Utenti</div></div>\n'
        '    <div class="lst"><div class="lsn" id="ls-p">0</div><div class="lsl">GPS Points</div></div>\n'
        '    <div class="lst"><div class="lsn" id="ls-d">0</div><div class="lsl">Giorni attivi</div></div>\n'
        '  </div>\n'
        '  <div id="lbt"><div id="lbf"></div></div>\n'
        '  <div id="lbs">Inizializzazione...</div>\n'
        '</div>\n'

        '<div id="map"></div>\n'
        '<div id="map-modal">\n'
        '  <div id="map-modal-inner">\n'
        '    <div id="map-modal-bar">\n'
        '      <div id="map-modal-title"></div>\n'
        '      <div id="map-modal-close" onclick="closeMapModal()">&#x2715;</div>\n'
        '    </div>\n'
        '    <iframe id="map-modal-frame" src=""></iframe>\n'
        '  </div>\n'
        '</div>\n'

        '<div id="topbar">\n'
        '  <div class="logo">Citizen<span>Twin</span></div>\n'
        '  <div class="sep"></div>\n'
        '  <div class="chip"><span class="pulse"></span><b>' + n_str + '</b> utenti nel dataset</div>\n'
        '  <div class="chip">Visibili: <b id="s-active">0</b></div>\n'
        '  <div class="chip">Punti GPS totali: <b>' + tp_str + '</b></div>\n'
        '  <div class="chip">Giorni-uomo: <b>' + td_str + '</b></div>\n'
        '</div>\n'

        '<div id="left-panel">\n'
        '  <div class="ph">\n'
        '    <h2>Seleziona Utente</h2>\n'
        '    <input type="text" id="user-search" placeholder="Cerca ID utente...">\n'
        '    <div class="pctrl">\n'
        '      <button class="cbtn" onclick="if(currentUid)selectUser(currentUid)">Deseleziona</button>\n'
        '    </div>\n'
        '  </div>\n'
        '  <div id="user-list"></div>\n'
        '</div>\n'
        '<div id="panel-tog" onclick="togglePanel()"><</div>\n'

        '<div id="ct-card">\n'
        '  <div id="ct-head">\n'
        '    <div>\n'
        '      <div id="ct-label">Citizen Twin</div>\n'
        '      <div id="ct-uid">Nessun utente selezionato</div>\n'
        '    </div>\n'
        '    <div id="ct-close" onclick="closeCard()">X</div>\n'
        '  </div>\n'
        '  <div id="ct-body"></div>\n'
        '</div>\n'

        '<script>\n' + js + '\n</script>\n'
        '</body>\n</html>'
    )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    size_mb = os.path.getsize(output_path) / 1_048_576
    print(f"   \U0001f4c4  {output_path}  ({size_mb:.1f} MB)")


def print_profile_summary(profile: dict):
    """Stampa un sommario leggibile del profilo."""
    print("\n" + "─"*60)
    print(f"  📋  CITIZEN TWIN PROFILE — User {profile.get('user_id','?')}")
    print("─"*60)
    print(f"  GPS Points    : {profile.get('total_gps_points',0):,}")
    print(f"  Giorni attivi : {profile.get('active_days',0)}")
    print(f"  Stay points   : {profile.get('total_stay_points',0)}")
    print(f"  Location uniche: {profile.get('unique_locations',0)}")
    print()
    print("  🏆 Top POI visitati:")
    for poi, cnt in list(profile.get("top_pois", {}).items())[:5]:
        print(f"     {poi}: {cnt} visita/e")
    print()
    tp = profile.get("temporal_patterns", {})
    if "time_slots" in tp:
        print("  🕐 Pattern temporale:")
        total_v = sum(tp["time_slots"].values()) or 1
        for slot, cnt in tp["time_slots"].items():
            bar = "█" * int(20 * cnt / total_v)
            print(f"     {slot:<28} {bar} {cnt}")
    print("─"*60)


# ═══════════════════════════════════════════════════════
#  9. ENTRY POINT
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Citizen Twin — GeoLife GPS Trajectory Analyzer"
    )
    parser.add_argument("--data_dir",  default="./Data",
                        help="Cartella root del dataset (es. ./Data)")
    parser.add_argument("--user",      default="000",
                        help="ID utente (es. 000, 010) oppure 'all' per tutti")
    parser.add_argument("--output",    default="./output",
                        help="Cartella di output")
    parser.add_argument("--no_overpass", action="store_true",
                        help="Salta la query Overpass (più veloce, niente categorie POI)")
    parser.add_argument("--max_files", type=int, default=None,
                        help="Limita il numero di file PLT per utente (per test rapidi)")
    parser.add_argument("--dist_thresh", type=float, default=STAY_DIST_THRESHOLD_M,
                        help=f"Raggio stay-point in m (default: {STAY_DIST_THRESHOLD_M})")
    parser.add_argument("--time_thresh", type=float, default=STAY_TIME_THRESHOLD_MIN,
                        help=f"Tempo minimo sosta in min (default: {STAY_TIME_THRESHOLD_MIN})")
    parser.add_argument("--resume", action="store_true",
                        help="Salta gli utenti già elaborati (citizen_twin_XXX.json esistente)")

    args = parser.parse_args()

    # Override globali parametri
    STAY_DIST_THRESHOLD_M   = args.dist_thresh
    STAY_TIME_THRESHOLD_MIN = args.time_thresh

    # ── Modalità dashboard-only: rigenera HTML dai JSON esistenti ──
    if args.user.lower() == "dashboard":
        import glob
        json_files = sorted(glob.glob(os.path.join(args.output, "citizen_twin_*.json")))
        if not json_files:
            print(f"❌  Nessun JSON trovato in {args.output}. Esegui prima --user all")
            sys.exit(1)
        print(f"\n{'═'*60}")
        print(f"  🎨  DASHBOARD ONLY — {len(json_files)} profili trovati")
        print(f"{'═'*60}\n")
        mem_profiles, mem_clusters, mem_gps = {}, {}, {}
        for jpath in tqdm(json_files, desc="📋 Carico JSON", unit="file",
                          bar_format="{l_bar}{bar:25}{r_bar}", ncols=72, colour="cyan"):
            uid = os.path.basename(jpath).replace("citizen_twin_","").replace(".json","")
            with open(jpath, encoding="utf-8") as f:
                p = json.load(f)
            mem_profiles[uid] = p
            # Ricostruisci cluster_df dai top_locations nel profilo
            locs = p.get("top_locations", [])
            if locs:
                rows = []
                for loc in locs:
                    rows.append({
                        "lat": loc["lat"], "lon": loc["lon"],
                        "visit_count": loc["visits"],
                        "total_duration_min": loc["total_hours"] * 60,
                        "avg_duration_min": loc["total_hours"] * 60 / max(loc["visits"], 1),
                        "first_visit": p.get("date_range", ["",""])[0],
                        "last_visit":  p.get("date_range", ["",""])[1],
                        "arrivals": [],
                        "poi_label": loc.get("poi", "❓"),
                        "poi_name":  loc.get("name", "—"),
                        "poi_key":   "unknown",
                    })
                mem_clusters[uid] = pd.DataFrame(rows)
            gps_path = os.path.join(args.output, f"gps_{uid}.json")
            if os.path.exists(gps_path):
                with open(gps_path) as gf:
                    mem_gps[uid] = json.load(gf)
            else:
                mem_gps[uid] = []
        dash_path = os.path.join(args.output, "dashboard.html")
        generate_combined_dashboard(mem_profiles, mem_clusters, mem_gps, dash_path)
        print(f"\n  ✅  Dashboard pronta: {dash_path}\n")
        import sys as _sys; _sys.exit(0)

    if args.user.lower() == "all":
        users = sorted([d for d in os.listdir(args.data_dir)
                        if os.path.isdir(os.path.join(args.data_dir, d))])
        print(f"\n{'═'*60}")
        print(f"  🌍  CITIZEN TWIN — Analisi dataset completo")
        print(f"  👥  Utenti trovati: {len(users)}")
        print(f"{'═'*60}\n")

        # Dati aggregati tenuti in RAM — nessun file intermedio CSV/GPS
        mem_profiles   = {}   # uid → profile dict
        mem_clusters   = {}   # uid → cluster_df
        mem_gps        = {}   # uid → [[lat,lon], ...]

        user_bar = tqdm(users, desc="🔄 Utenti", unit="utente",
                        bar_format="{l_bar}{bar:30}{r_bar}", ncols=72,
                        colour="green")
        skipped = 0
        for uid in user_bar:
            user_bar.set_postfix_str(f"→ {uid}")

            # ── Resume: se il JSON esiste già, carica da disco e salta l'analisi ──
            json_path = os.path.join(args.output, f"citizen_twin_{uid}.json")
            if args.resume and os.path.exists(json_path):
                try:
                    with open(json_path, encoding="utf-8") as f:
                        profile = json.load(f)
                    gps_path = os.path.join(args.output, f"gps_{uid}.json")
                    gps_sample = json.load(open(gps_path)) if os.path.exists(gps_path) else []
                    # Ricostruisci cluster_df dai top_locations nel profilo
                    locs = profile.get("top_locations", [])
                    if locs:
                        import pandas as _pd
                        cluster_df = _pd.DataFrame([{
                            "lat": l["lat"], "lon": l["lon"],
                            "visit_count": l["visits"],
                            "total_duration_min": l["total_hours"] * 60,
                            "avg_duration_min": l["total_hours"] * 60 / max(l["visits"], 1),
                            "first_visit": profile.get("date_range", ["",""])[0],
                            "last_visit":  profile.get("date_range", ["",""])[1],
                            "arrivals": [],
                            "poi_label": l.get("poi", "❓"),
                            "poi_name":  l.get("name", "—"),
                            "poi_key":   "unknown",
                        } for l in locs])
                    else:
                        cluster_df = _pd.DataFrame()
                    mem_profiles[uid] = profile
                    mem_clusters[uid] = cluster_df
                    mem_gps[uid]      = gps_sample
                    skipped += 1
                    user_bar.set_postfix_str(f"→ {uid} (skip)")
                    continue
                except Exception:
                    pass  # se il JSON è corrotto, rielabora normalmente

            result = run_pipeline(
                data_dir=args.data_dir,
                user_id=uid,
                output_dir=args.output,
                skip_overpass=args.no_overpass,
                max_plt_files=args.max_files,
            )
            if result:
                profile, cluster_df, gps_sample = result
                mem_profiles[uid]  = profile
                mem_clusters[uid]  = cluster_df
                mem_gps[uid]       = gps_sample

        if args.resume and skipped > 0:
            print(f"\n  ⏭️   Saltati {skipped} già elaborati, rielaborati {len(mem_profiles)-skipped}.")

        # ── Genera dashboard combinata in memoria ──────────────
        if mem_profiles:
            print(f"\n{'─'*60}")
            print(f"  🎨  Generazione dashboard combinata ({len(mem_profiles)} utenti)…")
            dash_path = os.path.join(args.output, "dashboard.html")
            generate_combined_dashboard(mem_profiles, mem_clusters, mem_gps, dash_path)
            print(f"  ✅  Dashboard pronta: {dash_path}")
            print(f"{'─'*60}\n")

    else:
        result = run_pipeline(
            data_dir=args.data_dir,
            user_id=args.user,
            output_dir=args.output,
            skip_overpass=args.no_overpass,
            max_plt_files=args.max_files,
        )