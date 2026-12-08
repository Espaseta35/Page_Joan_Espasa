"""
Análisis: tablas limpias (ingest.py) -> data/caso-practico.json, solo con agregados
publicables (sin GPS, sin horas exactas, sin series en bruto).

    python analysis/analyze.py <carpeta_ingesta> data/caso-practico.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
TZ = "Europe/Madrid"
GROUP = {"running": "Carrera", "cycling": "Bici", "swimming": "Natación"}  # el resto -> "Otros"


def load(src):
    s = pd.read_pickle(Path(src) / "sessions.pkl")
    R = pd.read_pickle(Path(src) / "records.pkl")
    s = s[~s.duplicate & (s.sport != "transition")].copy()
    s["local"] = s.start_time.dt.tz_convert(TZ)
    s["day"] = s.local.dt.tz_localize(None).dt.normalize()
    s["group"] = s.sport.map(GROUP).fillna("Otros")
    s["hours"] = s.total_timer_time / 3600
    return s.reset_index(drop=True), R


def moving(r, min_speed=None):
    """Registros en movimiento con un tiempo acumulado que ignora las pausas."""
    r = r.copy()
    dt = r.t.diff().dt.total_seconds().fillna(1).clip(upper=5)
    r["tm"] = dt.cumsum()
    if min_speed is not None:
        r = r[r.speed > min_speed]
    return r


# ---------------------------------------------------------------- umbrales
def thresholds(s, R):
    runs = s[s.sport == "running"]
    # Robusto: mediana de los 5 mejores (un solo artefacto del pulsómetro óptico no mueve el umbral)
    best30 = sorted((v for i in runs.sid if len(R[i]) > 1800
                     if (v := R[i].hr.rolling(1800, min_periods=1500).mean().max()) == v), reverse=True)
    best30s = sorted((v for i in s.sid if len(R[i]) > 30
                      if (v := R[i].hr.rolling(30, min_periods=25).mean().max()) == v), reverse=True)
    return {"lthr": round(float(np.median(best30[:5]))), "hrmax": round(float(np.median(best30s[:5]))),
            "hrmax_raw": round(float(best30s[0]))}


# ---------------------------------------------------------------- carga
def session_load(s, R, lthr):
    """hrTSS por segundo: 100 puntos = 1 h a pulso de umbral. Sin pulso -> imputado."""
    tss, z = [], []
    for sid in s.sid:
        hr = R[sid].hr.dropna() if len(R[sid]) else pd.Series(dtype=float)
        if len(hr) > 300:
            tss.append(float(((hr / lthr) ** 2).sum() / 36))
            z.append([(hr < .89 * lthr).sum(), ((hr >= .89 * lthr) & (hr <= lthr)).sum(), (hr > lthr).sum()])
        else:
            tss.append(np.nan); z.append([np.nan] * 3)
    s["tss"] = tss
    s[["z1", "z2", "z3"]] = np.array(z, dtype=float)
    rate = (s.tss / s.hours).groupby(s.sport).median()
    s["imputed"] = s.tss.isna()
    s.loc[s.imputed, "tss"] = s.loc[s.imputed, "hours"] * s.loc[s.imputed, "sport"].map(rate).fillna(rate.median())
    return s


def pmc(s):
    days = pd.date_range(s.day.min(), s.day.max(), freq="D")
    daily = s.groupby("day").tss.sum().reindex(days, fill_value=0)
    seed = daily.iloc[:28].mean()  # evita arrancar la forma en cero
    ctl, atl, c, a = [], [], seed, seed
    for v in daily:
        c += (v - c) / 42; a += (v - a) / 7
        ctl.append(c); atl.append(a)
    df = pd.DataFrame({"tss": daily, "ctl": ctl, "atl": atl}, index=days)
    df["tsb"] = (df.ctl - df.atl).shift(1)
    a7 = daily.ewm(alpha=2 / 8, adjust=False).mean()
    a28 = daily.ewm(alpha=2 / 29, adjust=False).mean()
    df["acwr"] = (a7 / a28).where(np.arange(len(df)) >= 28)
    return df


# ---------------------------------------------------------------- carrera a pie
def run_blocks(s, R):
    """Bloques de 1 min de carrera estable (sin los 10 primeros minutos, en los que el pulso aún sube)."""
    rows = []
    for _, x in s[s.sport == "running"].iterrows():
        r = moving(R[x.sid], 1.8)
        if len(r) < 1200:
            continue
        r = r.iloc[600:]  # fuera los 10 primeros minutos (el pulso aún sube)
        b = r.groupby((r.tm // 60).astype(int)).agg(hr=("hr", "mean"), v=("speed", "mean"), n=("hr", "size"))
        b = b[(b.n > 45) & b.hr.between(120, 185)]
        b["month"] = x.local.strftime("%Y-%m"); b["source"] = x.source; b["day"] = x.day
        rows.append(b)
    return pd.concat(rows)


def pace_at_hr(B, ref_hr):
    """Ritmo a pulso fijo por mes: regresión speed ~ hr con IC 90 % por bootstrap."""
    out = []
    for m, g in B.groupby("month"):
        if len(g) < 60:
            continue
        boot = []
        for _ in range(300):
            k = g.sample(len(g), replace=True, random_state=RNG.integers(1e9))
            slope, icpt = np.polyfit(k.hr, k.v, 1)
            boot.append(icpt + slope * ref_hr)
        lo, mid, hi = np.percentile(boot, [5, 50, 95])
        out.append({"month": m, "pace": 1000 / 60 / mid, "lo": 1000 / 60 / hi, "hi": 1000 / 60 / lo, "n": int(len(g)),
                    "garmin_share": round(float((g.source == "garmin").mean()), 2)})
    return out


def device_check(B, month, ref_hr):
    """Sesgo de dispositivo: mismo mes, Apple Watch (óptico) frente a Garmin."""
    out = {}
    for src, g in B[B.month == month].groupby("source"):
        slope, icpt = np.polyfit(g.hr, g.v, 1)
        out[src] = 1000 / 60 / (icpt + slope * ref_hr)
    return dict(out, month=month)


def decoupling(s, R):
    """Pa:HR: cuánto cae la eficiencia (velocidad/pulso) de la 1.ª a la 2.ª mitad en tiradas >= 60 min."""
    out = []
    for _, x in s[(s.sport == "running") & (s.hours >= 1)].iterrows():
        r = moving(R[x.sid], 1.8).dropna(subset=["hr", "speed"])
        if len(r) < 3000:
            continue
        r = r.iloc[600:]
        h = len(r) // 2
        ef1, ef2 = r.speed.iloc[:h].mean() / r.hr.iloc[:h].mean(), r.speed.iloc[h:].mean() / r.hr.iloc[h:].mean()
        out.append({"date": x.day.strftime("%Y-%m-%d"), "km": round(x.total_distance / 1000, 1),
                    "dec": round((ef1 / ef2 - 1) * 100, 1)})
    return out


def best_distance(r, D):
    if r.dist.isna().all() or r.dist.max() - r.dist.min() < D:
        return np.nan
    r = r.dropna(subset=["dist"])
    d, t = r.dist.values, r.tm.values
    j = np.searchsorted(d, d + D)
    ok = j < len(d)
    return float((t[j[ok]] - t[ok]).min()) if ok.any() else np.nan


DISTS = {"1 km": 1000, "5 km": 5000, "10 km": 10000, "21,1 km": 21097, "30 km": 30000}


def run_bests(s, R):
    periods = [("may–jul", "2026-05-01", "2026-08-01"), ("ago–oct", "2026-08-01", "2026-11-01"),
               ("nov–dic", "2026-11-01", "2027-01-01")]
    res = []
    for name, a, b in periods:
        sub = s[(s.sport == "running") & (s.day >= a) & (s.day < b)]
        row = {"period": name}
        for lab, D in DISTS.items():
            ts = [best_distance(moving(R[i]), D) for i in sub.sid if len(R[i])]
            ts = [t for t in ts if t == t]
            row[lab] = min(ts) if ts else None
        res.append(row)
    return res


def riegel_backtest(s, R, B, race_day):
    """Predice la maratón con lo que había ANTES de la carrera: Riegel con exponente personal."""
    pre = s[(s.sport == "running") & (s.day < race_day)]
    pts = []
    for lab, D in [("5 km", 5000), ("10 km", 10000), ("21,1 km", 21097)]:
        ts = [best_distance(moving(R[i]), D) for i in pre.sid if len(R[i])]
        ts = [t for t in ts if t == t]
        if ts:
            pts.append((D, min(ts)))
    D, T = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
    k, c = np.polyfit(D, T, 1)
    pred_personal = float(np.exp(c + k * np.log(42195)))
    d0, t0 = pts[-1]
    pred_classic = float(t0 * (42195 / d0) ** 1.06)
    # Modelo fisiológico: velocidad que sostienes al pulso de tu última media de competición,
    # ajustado con las 6 semanas previas a la maratón.
    g = B[(B.day < race_day) & (B.day >= race_day - pd.Timedelta(days=42))]
    slope, icpt = np.polyfit(g.hr, g.v, 1)
    hr_ref = float(s[(s.sport == "running") & (s.day == pd.Timestamp("2026-10-17"))].avg_heart_rate.iloc[0])
    pred_hr = float(42195 / (icpt + slope * hr_ref))
    return {"exponent": round(float(k), 3), "pred_personal": pred_personal, "pred_classic": pred_classic,
            "pred_hr": pred_hr, "hr_ref": hr_ref,
            "inputs": [{"d": d, "t": t} for d, t in pts]}


def critical_speed(s, R):
    """Modelo de 2 parámetros (d = CS·t + D') con las mejores marcas de 3 a 20 min."""
    durs = [180, 300, 600, 1200]
    best = {}
    for _, x in s[s.sport == "running"].iterrows():
        r = moving(R[x.sid])
        if len(r) < 1300:
            continue
        for d in durs:
            v = r.speed.rolling(d, min_periods=int(d * .9)).mean().max()
            if v == v:
                best[d] = max(best.get(d, 0), v)
    t = np.array(durs, float); dist = np.array([best[d] * d for d in durs])
    cs, dprime = np.polyfit(t, dist, 1)
    return {"cs_pace": 1000 / 60 / cs, "dprime": float(dprime),
            "points": [{"t": int(d), "pace": 1000 / 60 / best[d]} for d in durs]}


# ---------------------------------------------------------------- bici y natación
def bike_power(s, R):
    rides = s[(s.sport == "cycling")]
    curve = {}
    for i in rides.sid:
        p = R[i].power if len(R[i]) and "power" in R[i] else None
        if p is None or p.notna().mean() < .5:
            continue
        for d in [5, 60, 300, 1200, 3600]:
            v = p.rolling(d, min_periods=int(d * .9)).mean().max()
            if v == v:
                curve[d] = max(curve.get(d, 0), float(v))
    ftp = .95 * curve.get(1200, np.nan)
    return {"curve": [{"t": d, "w": round(w)} for d, w in sorted(curve.items())], "ftp": round(ftp)}


def swim_trend(s):
    sw = s[(s.sub_sport == "lap_swimming") & (s.total_distance > 800)].copy()
    sw["pace100"] = sw.total_timer_time / (sw.total_distance / 100)
    m = sw.groupby(sw.local.dt.strftime("%Y-%m")).agg(pace=("pace100", "median"), km=("total_distance", "sum"), n=("sid", "count"))
    return [{"month": k, "pace": round(float(v.pace)), "km": round(v.km / 1000, 1), "n": int(v.n)} for k, v in m.iterrows()]


# ---------------------------------------------------------------- carreras
def race_legs(s_all, day):
    d = s_all[(s_all.start_time.dt.tz_convert(TZ).dt.strftime("%Y-%m-%d") == day) & ~s_all.duplicate].sort_values("start_time")
    names = {"swimming": "Natación", "cycling": "Bici", "running": "Carrera", "transition": "Transición"}
    legs = [{"leg": names.get(x.sport, x.sport), "sec": float(x.total_timer_time), "km": round(x.total_distance / 1000, 2),
             "hr": None if pd.isna(x.avg_heart_rate) else int(x.avg_heart_rate)} for _, x in d.iterrows()]
    return legs


def marathon_splits(s, R, day):
    x = s[(s.sport == "running") & (s.day == day)].sort_values("total_distance").iloc[-1]
    r = moving(R[x.sid]).dropna(subset=["dist"])
    r["km"] = (r.dist // 1000).astype(int)
    k = r.groupby("km").agg(t0=("tm", "min"), t1=("tm", "max"), hr=("hr", "mean"), cad=("cadence", "mean"), n=("tm", "size"))
    k = k[k.index < 42]
    k["pace"] = (k.t1 - k.t0) / 60
    half = int(len(r) / 2)
    return {"total": float(r.tm.iloc[-1]), "km": [{"km": int(i + 1), "pace": round(v.pace, 3), "hr": round(v.hr, 1),
                                                   "cad": None if pd.isna(v.cad) else round(v.cad * (2 if v.cad < 120 else 1))}
                                                  for i, v in k.iterrows()],
            "first_half": float(r[r.dist <= 21097.5].tm.max()), "second_half": float(r.tm.max() - r[r.dist <= 21097.5].tm.max())}


# ---------------------------------------------------------------- IRONMAN
def ironman_mc(gandia, marathon_sec, n=20000):
    leg = {l["leg"]: l for l in gandia}
    swim_half = leg["Natación"]["sec"]
    # Velocidad MEDIDA en Gandia (81,1 km, sin cortes de señal): coherente con tu potencia; los 90 km nominales no.
    bike_kmh = leg["Bici"]["km"] / (leg["Bici"]["sec"] / 3600)
    # Supuestos (documentados en la página):
    swim = swim_half * 2 * RNG.uniform(1.00, 1.08, n)                 # doble distancia, 0–8 % más lento
    bike = 180 / (bike_kmh * RNG.uniform(.92, .99, n)) * 3600         # menor intensidad y más desnivel
    run = marathon_sec * RNG.lognormal(np.log(1.25), .07, n)          # maratón tras 180 km: ~+25 %
    trans = RNG.uniform(360, 720, n)                                  # T1 + T2
    total = swim + bike + run + trans
    q = lambda a: [float(v) for v in np.percentile(a, [5, 25, 50, 75, 95])]
    hist, edges = np.histogram(total / 3600, bins=np.arange(9.75, 13.01, .125))
    var = {k: float(np.var(v)) for k, v in {"Natación": swim, "Bici": bike, "Carrera": run, "Transiciones": trans}.items()}
    tot = sum(var.values())
    return {"p_sub11": float((total < 11 * 3600).mean()), "q_total": q(total), "q_swim": q(swim), "q_bike": q(bike),
            "q_run": q(run), "hist": [{"h": round(float(e), 3), "share": round(float(c) / n, 4)} for e, c in zip(edges[:-1], hist)],
            "variance_share": {k: round(v / tot, 3) for k, v in var.items()}, "bike_kmh": round(bike_kmh, 1)}


# ---------------------------------------------------------------- main
def main(src, out):
    s, R = load(src)
    s_all = pd.read_pickle(Path(src) / "sessions.pkl")
    th = thresholds(s, R)
    s = session_load(s, R, th["lthr"])
    P = pmc(s)

    dayh = s.groupby(["day", "group"]).hours.sum().unstack(fill_value=0)
    week = s.groupby([pd.Grouper(key="day", freq="W-MON", label="left", closed="left"), "group"]).hours.sum().unstack(fill_value=0)
    zones = s.dropna(subset=["z1"]).groupby("group")[["z1", "z2", "z3"]].sum()
    zones = zones.div(zones.sum(axis=1), axis=0)
    zone_month = s[s.group == "Carrera"].dropna(subset=["z1"]).groupby(s.local.dt.strftime("%Y-%m"))[["z1", "z2", "z3"]].sum()
    zone_month = zone_month.div(zone_month.sum(axis=1), axis=0)
    wd = s.groupby([s.local.dt.dayofweek, "group"]).hours.sum().unstack(fill_value=0) / s.day.dt.to_period("W").nunique()

    marathon_day = s[(s.sport == "running") & (s.total_distance > 40000)].day.max()
    mar = marathon_splits(s, R, marathon_day)
    B = run_blocks(s, R)
    gandia = race_legs(s_all, "2026-10-17")
    sep = race_legs(s_all, "2026-09-05")
    races = {"marathon": dict(mar, date=marathon_day.strftime("%Y-%m-%d"), backtest=riegel_backtest(s, R, B, marathon_day),
                              tsb=round(float(P.tsb.get(marathon_day)), 1)),
             "gandia": {"legs": gandia, "tsb": round(float(P.tsb.get(pd.Timestamp("2026-10-17"))), 1)},
             "sep": {"legs": sep, "tsb": round(float(P.tsb.get(pd.Timestamp("2026-09-05"))), 1)}}

    data = {
        "meta": {"from": s.day.min().strftime("%Y-%m-%d"), "to": s.day.max().strftime("%Y-%m-%d"),
                 "files": int(s_all.file.nunique()), "sessions_raw": int(len(s_all)), "duplicates": int(s_all.duplicate.sum()),
                 "sessions": int(len(s)), "hours": round(float(s.hours.sum()), 1),
                 "records": int(sum(len(R[i]) for i in s.sid)),
                 "km": {g: round(float(v), 0) for g, v in (s.groupby("group").total_distance.sum() / 1000).items()},
                 "hours_by_group": {g: round(float(v), 1) for g, v in s.groupby("group").hours.sum().items()},
                 "imputed": int(s.imputed.sum()), "imputed_hours": round(float(s[s.imputed].hours.sum()), 1),
                 "sources": {k: int(v) for k, v in s.source.value_counts().items()},
                 "garmin_from": s[s.source == "garmin"].day.min().strftime("%Y-%m-%d"), **th},
        "weekly": [{"week": d.strftime("%Y-%m-%d"), **{g: round(float(v.get(g, 0)), 2) for g in ["Natación", "Bici", "Carrera", "Otros"]}}
                   for d, v in week.iterrows()],
        "pmc": [{"d": d.strftime("%Y-%m-%d"), "tss": round(float(v.tss)),
                 "h": {g: round(float(x), 2) for g, x in (dayh.loc[d] if d in dayh.index else pd.Series(dtype=float)).items() if x > 0}, "ctl": round(float(v.ctl), 1), "atl": round(float(v.atl), 1),
                 "tsb": None if pd.isna(v.tsb) else round(float(v.tsb), 1), "acwr": None if pd.isna(v.acwr) else round(float(v.acwr), 2)}
                for d, v in P.iterrows()],
        "zones": {g: [round(float(x), 3) for x in v] for g, v in zones.iterrows()},
        "zones_month": [{"month": m, "z": [round(float(x), 3) for x in v],
                         "n": int((s[s.group == "Carrera"].local.dt.strftime("%Y-%m") == m).sum())} for m, v in zone_month.iterrows()],
        "weekday": [{"dow": int(d), **{g: round(float(v.get(g, 0)), 2) for g in ["Natación", "Bici", "Carrera", "Otros"]}} for d, v in wd.iterrows()],
        "pace_at_hr": {"ref_hr": 165, "months": pace_at_hr(B, 165), "device_check": device_check(B, "2026-10", 165)},
        "decoupling": decoupling(s, R),
        "bests": run_bests(s, R),
        "cs": critical_speed(s, R),
        "bike": bike_power(s, R),
        "swim": swim_trend(s),
        "races": races,
        "ironman": ironman_mc(gandia, mar["total"]),
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    # JSON estricto: el navegador no acepta NaN/Infinity, así que pasan a null
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return float(o) if np.isfinite(o) else None
        if isinstance(o, np.integer):
            return int(o)
        return o
    Path(out).write_text(json.dumps(clean(data), ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    print(json.dumps({k: data[k] for k in ["meta", "races", "ironman", "cs", "bike", "swim", "bests", "zones", "pace_at_hr"]},
                     ensure_ascii=False, indent=1, default=float)[:7000])


if __name__ == "__main__":
    main(*sys.argv[1:3])
