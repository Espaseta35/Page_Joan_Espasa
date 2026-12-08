"""
Ingesta: export de TrainingPeaks (zip de archivos .fit / .fit.gz) -> tablas limpias.

    python analysis/ingest.py <export.zip> <carpeta_salida>

Salida (NUNCA se publica, contiene datos personales):
    sessions.pkl  una fila por entrenamiento (resumen + calidad del dato)
    records.pkl   serie temporal 1 Hz por entrenamiento, SIN coordenadas GPS

Decisiones:
- Las coordenadas GPS se descartan en la ingesta: el análisis no las necesita
  y así no pueden filtrarse a nada que se publique.
- Un mismo entrenamiento puede llegar por dos vías (Apple Health y Garmin).
  Si dos sesiones del mismo deporte se solapan >50 % en el tiempo, se queda la
  que tiene más señales (pulso, potencia, cadencia) y, a igualdad, la de Garmin.
- Los archivos truncados se leen hasta donde se puede y se marcan.
"""
import gzip
import io
import sys
import zipfile
from pathlib import Path

import fitdecode
import numpy as np
import pandas as pd

SESSION_FIELDS = ["start_time", "sport", "sub_sport", "total_elapsed_time", "total_timer_time",
                  "total_distance", "avg_heart_rate", "max_heart_rate", "total_ascent",
                  "total_calories", "pool_length", "num_lengths"]
RECORD_FIELDS = ["timestamp", "heart_rate", "enhanced_speed", "speed", "power", "cadence",
                 "distance", "enhanced_altitude", "altitude"]


def read_fit(raw: bytes):
    sessions, records, truncated = [], [], False
    manufacturer = None
    try:
        with fitdecode.FitReader(io.BytesIO(raw), check_crc=fitdecode.CrcCheck.DISABLED) as fr:
            for fm in fr:
                if fm.frame_type != fitdecode.FIT_FRAME_DATA:
                    continue
                if fm.name == "record":
                    records.append({k: fm.get_value(k) for k in RECORD_FIELDS if fm.has_field(k)})
                elif fm.name == "session":
                    sessions.append({k: fm.get_value(k) for k in SESSION_FIELDS if fm.has_field(k)})
                elif fm.name == "file_id" and manufacturer is None and fm.has_field("manufacturer"):
                    manufacturer = fm.get_value("manufacturer")
    except Exception:
        truncated = True
    return sessions, records, manufacturer, truncated


def tidy_records(records):
    r = pd.DataFrame(records)
    if r.empty or "timestamp" not in r:
        return pd.DataFrame()
    out = pd.DataFrame({"t": pd.to_datetime(r["timestamp"], utc=True)})
    pick = lambda a, b: r[a] if a in r else (r[b] if b in r else np.nan)
    out["hr"] = r.get("heart_rate", np.nan)
    out["speed"] = pick("enhanced_speed", "speed")
    out["power"] = r.get("power", np.nan)
    out["cadence"] = r.get("cadence", np.nan)
    out["dist"] = r.get("distance", np.nan)
    out["alt"] = pick("enhanced_altitude", "altitude")
    out = out.dropna(subset=["t"]).sort_values("t").drop_duplicates("t")
    for c in ["hr", "speed", "power", "cadence", "dist", "alt"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out.loc[(out.hr < 35) | (out.hr > 230), "hr"] = np.nan  # lecturas imposibles

    # Rejilla común de 1 Hz. Apple Health muestrea el pulso cada ~5 s y la velocidad
    # de forma irregular: se interpolan huecos cortos (<=10 s), nunca pausas largas.
    g = out.set_index("t").resample("1s").mean()
    for c in ["hr", "dist", "alt", "power", "cadence", "speed"]:
        g[c] = g[c].interpolate(limit=10, limit_area="inside")
    # Velocidad derivada de la distancia (más fiable que el campo speed en Apple Health)
    v_dist = g["dist"].diff().rolling(5, center=True, min_periods=3).mean()
    g["speed"] = g["speed"].fillna(v_dist.where(v_dist.between(0, 30)))
    g = g.dropna(how="all").reset_index()
    return g


def main(zip_path, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sessions, recs = [], {}
    with zipfile.ZipFile(zip_path) as z:
        for name in dict.fromkeys(z.namelist()):  # TrainingPeaks repite el archivo multideporte una vez por tramo
            raw = z.read(name)
            if name.lower().endswith(".gz"):
                raw = gzip.decompress(raw)
            ss, rr, manu, trunc = read_fit(raw)
            rec = tidy_records(rr)
            source = "garmin" if manu == "garmin" else "apple_health"
            # Los multideporte de Apple Health repiten cada tramo varias veces en el mismo archivo
            uniq = {}
            for s in ss:
                uniq.setdefault((str(s.get("start_time")), s.get("sport")), s)
            ss = list(uniq.values())
            for i, s in enumerate(ss or [{}]):
                sid = f"{Path(name).stem[:40]}#{i}"
                s = dict(s, sid=sid, file=name, source=source, truncated=trunc, n_records=len(rec))
                if not s.get("start_time") and len(rec):
                    s["start_time"] = rec.t.iloc[0]
                    s["total_timer_time"] = (rec.t.iloc[-1] - rec.t.iloc[0]).total_seconds()
                if s.get("start_time") is None:
                    continue
                st = pd.Timestamp(s["start_time"])
                st = st.tz_localize("UTC") if st.tzinfo is None else st
                end = st + pd.Timedelta(seconds=s.get("total_elapsed_time") or s.get("total_timer_time") or 0)
                part = rec[(rec.t >= st) & (rec.t <= end)] if len(ss) > 1 else rec
                s["start_time"] = st
                s["has_hr"] = bool(len(part) and part.hr.notna().mean() > .5)
                s["has_power"] = bool(len(part) and part.power.notna().mean() > .5)
                s["has_cadence"] = bool(len(part) and part.cadence.notna().mean() > .5)
                sessions.append(s)
                recs[sid] = part.reset_index(drop=True)

    df = pd.DataFrame(sessions).sort_values("start_time").reset_index(drop=True)
    df["end_time"] = df.start_time + pd.to_timedelta(df.total_elapsed_time.fillna(df.total_timer_time), unit="s")

    # --- deduplicación entre fuentes ---
    df["signals"] = df[["has_hr", "has_power", "has_cadence"]].sum(axis=1) + (df.source == "garmin") * .5
    drop = set()
    for i in range(len(df)):
        for j in range(i + 1, len(df)):
            a, b = df.iloc[i], df.iloc[j]
            if b.start_time >= a.end_time:
                break
            if a.sport != b.sport or a.sid in drop or b.sid in drop:
                continue
            inter = (min(a.end_time, b.end_time) - b.start_time).total_seconds()
            shorter = min((a.end_time - a.start_time).total_seconds(), (b.end_time - b.start_time).total_seconds()) or 1
            if inter / shorter > .5:
                drop.add(a.sid if a.signals < b.signals else b.sid)
    df["duplicate"] = df.sid.isin(drop)

    df.to_pickle(out_dir / "sessions.pkl")
    pd.to_pickle(recs, out_dir / "records.pkl")
    print(f"{len(df)} sesiones · {df.duplicate.sum()} duplicadas · {df.truncated.sum()} truncadas · "
          f"{sum(len(r) for r in recs.values()):,} registros")


if __name__ == "__main__":
    main(*sys.argv[1:3])
