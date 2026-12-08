# Análisis de entrenamiento

Código del [caso práctico](../caso-practico.html). Convierte un export de TrainingPeaks en el JSON de agregados que pinta la página.

```bash
python -m venv .venv && .venv/bin/pip install -r analysis/requirements.txt
.venv/bin/python analysis/ingest.py  <export.zip> data_raw/        # FIT -> tablas limpias (privadas)
.venv/bin/python analysis/analyze.py data_raw/ data/caso-practico.json   # modelos -> JSON público
```

| Paso | Qué hace |
|---|---|
| `ingest.py` | Decodifica los FIT, los lleva a una rejilla de 1 Hz, descarta el GPS, deduplica Apple Health/Garmin y marca la calidad de cada sesión. |
| `analyze.py` | Umbrales robustos (LTHR, FCmáx), carga hrTSS y modelo CTL/ATL/TSB, ACWR, zonas, ritmo a pulso fijo con bootstrap, desacople, mejores marcas, velocidad crítica, curva de potencia, backtest de la maratón y Monte Carlo del IRONMAN. |

**Privacidad:** los archivos FIT, el zip y `data_raw/` están en `.gitignore`. Solo se publica `data/caso-practico.json`, que contiene agregados sin coordenadas ni horas exactas.
