#.....................................................#
# AUTOR: Rubén Sahuquillo Redondo
# ASIGNATURA: Python para ingenieros introductorio
# DESCRIPCIÓN: Script de análisis de datos para una línea de embotellado.
#.....................................................#

#.....................................................#
# NOTA IMPORTANTE: secciones marcadas con ** fueron realizadas con ayuda de IA
# NOTA IMPORTANTE: algunas funcionalidades no se han implementado por falta de conocimiento
#.....................................................#

#.....................................................#
# LIBRERIAS
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
#.....................................................#


#.....................................................#
# RANGOS Y UMBRALES: Constantes usadas para la validación y el etiquetado de datos.
RANGO_TEMP = (18.0, 35.0)    # Rango de temperatura
RANGO_VEL = (0.0, 0.5)       # Rango de velocidad válido
RANGO_CAUDAL = (0.0, 12.0)   # Rango de caudal válido
VEL_RUN_UMBRAL = 0.05        # Umbral mínimo de velocidad
#.....................................................#


def cargar_datos(directorio):
    """
    Carga los DataFrames desde archivos CSV, aplicando tipos de datos (dtypes)
    explícitos, convirtiendo columnas de tiempo a datetime UTC,
    ordenando por tiempo y eliminando duplicados.
    """
    # Carga de datos de Telemetría (datos de sensores)
    df_telemetria = pd.read_csv(directorio + "/telemetria.csv",
                                dtype={"temp_prod": "float64",
                                       "vel_cinta": "float64",
                                       "caudal": "float64",
                                       "energia_kwh": "float64"})

    # Carga de datos de Eventos (paradas, cambios de formato, etc.)
    df_eventos = pd.read_csv(directorio + "/eventos.csv",
                             dtype={"tipo": "category",
                                    "detalle": "string"})

    # Carga de datos de Botellas (ciclos de llenado, calidad, peso)
    df_botellas = pd.read_csv(directorio + "/botellas.csv",
                              dtype={"id_botella": "string",
                                     "formato_ml": "Int64",
                                     "tiempo_ciclo_s": "float64",
                                     "peso_lleno_g": "float64",
                                     "ok_ng": "category"})

    # Conversión de columnas de tiempo a datetime con UTC
    df_telemetria["ts"] = pd.to_datetime(df_telemetria["ts"], utc=True)
    df_telemetria.set_index("ts", inplace=True)
    df_eventos["ts_ini"] = pd.to_datetime(df_eventos["ts_ini"], utc=True)
    df_eventos["ts_fin"] = pd.to_datetime(df_eventos["ts_fin"], utc=True)
    df_botellas["ts_ciclo"] = pd.to_datetime(df_botellas["ts_ciclo"], utc=True)

    # Ordenar y eliminar duplicados
    df_telemetria.sort_index(inplace=True)
    df_eventos.sort_values(by="ts_ini", inplace=True)
    df_botellas.sort_values(by="ts_ciclo", inplace=True)
    df_telemetria = df_telemetria[~df_telemetria.index.duplicated(keep='first')]
    df_eventos = df_eventos.drop_duplicates()
    df_botellas = df_botellas.drop_duplicates()

    return df_telemetria, df_eventos, df_botellas


def comprobaciones_telemetria(df_telemetria, df_eventos, df_botellas):
    """
    Verifica la monotonía temporal y marca los valores de telemetría
    que están fuera de los rangos
    """
    # Comprobación de monotonía
    if not df_telemetria.index.is_monotonic_increasing:
        print("Índice telemetria no monótono creciente")
    if not df_eventos["ts_ini"].is_monotonic_increasing:
        print("ts_ini eventos no monótono creciente")
    if not df_botellas["ts_ciclo"].is_monotonic_increasing:
        print("ts_ciclo botellas no monótono creciente")

    # Marcado de valores fuera de rango
    df_telemetria["temp_fuera_rango"] = ~df_telemetria["temp_prod"].between(RANGO_TEMP[0], RANGO_TEMP[1])
    df_telemetria["vel_fuera_rango"] = ~df_telemetria["vel_cinta"].between(RANGO_VEL[0], RANGO_VEL[1])
    df_telemetria["caudal_fuera_rango"] = ~df_telemetria["caudal"].between(RANGO_CAUDAL[0], RANGO_CAUDAL[1])
    
    # Conteo total de puntos fuera de rango
    telemetria_out_of_range = df_telemetria["temp_fuera_rango"].sum()
    telemetria_out_of_range += df_telemetria["vel_fuera_rango"].sum()
    telemetria_out_of_range += df_telemetria["caudal_fuera_rango"].sum()

    return telemetria_out_of_range


def correccion_energia(df_telemetria):
    """
    Corrige la lectura de energía acumulada ('energia_kwh') forzándola a ser no decreciente
    Calcula la potencia instantánea ('P_kW') a partir de la diferencia de energía corregida.
    """
    energia = df_telemetria["energia_kwh"].to_numpy(dtype=float)
    delta_energia = np.diff(energia, prepend=energia[0])                        # Diferencia entre lecturas
    negativos = int((delta_energia < 0).sum())                                  # Cuenta las caídas (errores)
    delta_energia_recortada = np.clip(delta_energia, 0.0, None)                 # Fija los deltas negativos a 0
    energia_corregida = np.cumsum(delta_energia_recortada)                      # Recalcula el acumulado
    energia_corregida = energia_corregida + (energia[0] - energia_corregida[0]) # Ajusta al valor inicial (offset)
    df_telemetria["energia_kwh_fix"] = energia_corregida

    # Cálculo de Potencia (P)
    df_telemetria["energia_delta"] = df_telemetria["energia_kwh_fix"].diff().clip(lower=0)
    df_telemetria["P_kW"] = df_telemetria["energia_delta"] * 3600 / 1

    print(f"Número de correcciones en energia_kwh: {negativos}")

    return df_telemetria, negativos


def reindexado(df_telemetria, freq='1S'):
    """
    Reindexa el DataFrame a una frecuencia fija de 1 segundo
    Interpola los huecos pequeños (hasta 10s) y marca los huecos largos que no se pueden rellenar.
    """
    # Crea un índice de tiempo y reindexa a 1S
    idx_min = df_telemetria.index.min()
    idx_max = df_telemetria.index.max()
    nuevo_indice = pd.date_range(start=idx_min, end=idx_max, freq='S', tz='UTC')
    df = df_telemetria.reindex(nuevo_indice).copy()

    # Marca inicialmente todos los nuevos NaN como huecos
    df["es_hueco"] = df[["temp_prod", "vel_cinta", "caudal"]].isna().any(axis=1)

    # Interpolación (relleno de huecos)
    df["temp_prod"] = df["temp_prod"].interpolate(method="time", limit=10)
    df["caudal"] = df["caudal"].interpolate(method="time", limit=10)
    df["vel_cinta"] = df["vel_cinta"].fillna(method="ffill", limit=10)

    # Marca los huecos largos
    df["hueco_largo"] = df[["temp_prod", "vel_cinta", "caudal"]].isna().any(axis=1)

    huecos = df["es_hueco"].sum()
    return df, huecos


def marcar_atipicos(df_telemetria):
    """
    Detecta y marca valores atipicos en 'temp_prod' y 'caudal'
    utilizando el Rango Intercuartílico (IQR)
    """
    df = df_telemetria.copy()

    # Recorre columnas temp_prod y caudal
    for col in ["temp_prod", "caudal"]:
        s = df[col].dropna()
        if s.size >= 4: # Solo si hay suficientes datos para calcular IQR
            q1 = s.quantile(0.25)
            q3 = s.quantile(0.75)
            iqr = q3 - q1
            # Marca True si valor fuera de rango [Q1-1.5*IQR, Q3+1.5*IQR]
            df[f"atipico_{col}"] = ~df[col].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        else:
            df[f"atipico_{col}"] = False

    atipicos = df["atipico_temp_prod"].sum() + df["atipico_caudal"].sum()
    return df, atipicos

#**
def etiquetar_RUN(df_telemetria, df_eventos):
    """
    Etiqueta cada instante de tiempo con el estado de la máquina: "RUN" o "STOP".
    """
    df = df_telemetria.copy()
    # Máscara de STOP por eventos
    stop_mask = pd.Series(False, index=df.index)
    # Recorre todas las filas de los eventos para marcar los intervalos de parada
    for _, fila in df_eventos.iterrows():
        ini = pd.to_datetime(fila["ts_ini"], utc=True)
        fin = pd.to_datetime(fila["ts_fin"], utc=True)
        # Marca como True todos los instantes entre inicio y fin del evento
        stop_mask.loc[ini:fin - pd.Timedelta(seconds=1)] = True

    # Máscara de RUN por velocidad
    run_mask = (df["vel_cinta"] >= VEL_RUN_UMBRAL)
    
    # Estado: RUN solo si (velocidad > umbral) Y (no evento registrado)
    estado = np.where(run_mask & ~stop_mask, "RUN", "STOP")
    df["estado"] = estado
    return df


def p95(s):
    """ Función auxiliar para calcular el percentil 95"""
    s = s.dropna()
    return np.nanpercentile(s, 95) if s.size > 0 else np.nan


def agregacion_1min(df_telemetria):
    """
    Agrega los datos de telemetría a una resolución de 1 minuto.
    Calcula medias, percentil 95, segundos en RUN/STOP, y delta de energía.
    """

    df_min = df_telemetria.resample("1min").agg(
        temp_mean=("temp_prod", "mean"),
        temp_p95=("temp_prod", lambda s: p95(s)),
        caudal_mean=("caudal", "mean"),
        stop_seg=("estado", lambda s: (s == "STOP").sum()),
        run_seg=("estado", lambda s: (s == "RUN").sum()),
        energia_kwh_delta=("energia_kwh_fix", lambda s: s.max() - s.min() if s.dropna().size > 0 else np.nan),
        P_kW_mean=("P_kW", "mean")
    )
    # Porcentaje de tiempo en STOP
    df_min["pct_stop"] = 100.0 * df_min["stop_seg"] / 60.0
    return df_min


def turno(ts):
    """
    Función para asignar el turno (M: Mañana 6-14h, T: Tarde 14-22h, N: Noche 22-6h)
    a una marca de tiempo.
    """
    h = ts.hour
    if 6 <= h < 14: return "M"
    if 14 <= h < 22: return "T"
    return "N"


def savefig(fig, target_basename):
    """
    Guarda PNG y SVG
    target_basename: ruta sin extensión (ej: 'fig/fig1_temp_caudal')
    """
    png_path = target_basename + ".png"
    svg_path = target_basename + ".svg"

    fig.savefig(png_path, dpi=140, bbox_inches="tight")
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    plt.close(fig)



#----- FUNCIONES PRINCIPALES -----#
# Fase 1: Ingesta, Limpieza y Transformación
def ingesta_datos(directorio):
    """ Orquesta las funciones de carga, validación, corrección y etiquetado. """
    print("\n========== FASE 1: INGESTA DE DATOS ==========")
    # 1. Carga y limpieza inicial
    df_telemetria, df_eventos, df_botellas = cargar_datos(directorio)
    # 2. Comprobaciones de rangos
    telemetria_out_of_range = comprobaciones_telemetria(df_telemetria, df_eventos, df_botellas)
    # 3. Corrección de energía y cálculo de potencia
    df_telemetria, correcciones_energia = correccion_energia(df_telemetria)
    # 4. Reindexado e interpolación
    df_telemetria, huecos = reindexado(df_telemetria, freq='1S')
    # 5. Marcado de atípicos (outliers)
    df_telemetria, atipicos = marcar_atipicos(df_telemetria)
    # 6. Etiquetado de estado RUN/STOP
    df_telemetria = etiquetar_RUN(df_telemetria, df_eventos)
    
    print("\n========== TELEMETRIA ==========")
    print(df_telemetria.head(10).to_string())
    print("Telemetría (filas / columnas):", df_telemetria.shape)
    print(f"Número de valores fuera de rango en telemetría: {telemetria_out_of_range}")
    print(f"Número de correcciones en energia_kwh: {correcciones_energia}")
    print(f"Número de huecos en telemetría tras reindexado: {huecos}")
    print(f"Número de datos atipicos: {atipicos}")
    print("\n========== EVENTOS ==========")
    print(df_eventos.head(10).to_string(index=False))
    print("Eventos (filas / columnas):", df_eventos.shape)
    print("\n========== BOTELLAS ==========")
    print(df_botellas.head(10).to_string(index=False))
    print("Botellas (filas / columnas):", df_botellas.shape)

    return df_telemetria, df_eventos, df_botellas


# Fase 2: Cálculo de Indicadores (KPIs)
def calculo_indicadores(df_telemetria, df_eventos, df_botellas):
    """
    Calcula KPIs: (Scrap, Tolerancia, Wh/ud, Throughput) y OEE (Availability, Performance, Quality) (por minuto, hora y turno)
    """
    print("\n========== FASE 2: INDICADORES ==========")

    df_min = agregacion_1min(df_telemetria)

    # Cálculo de métricas de Botellas por minuto
    bot_min = df_botellas.set_index("ts_ciclo").resample("1min")["id_botella"].count()
    ng_min = df_botellas[df_botellas["ok_ng"]=="NG"].set_index("ts_ciclo").resample("1min")["ok_ng"].count()
    df_min["botellas"] = bot_min
    df_min["NG"] = ng_min
    df_min["scrap_pct"] = 100 * (ng_min / bot_min.replace(0, pd.NA))

    # Cálculo de Porcentaje de Tolerancia (error de llenado <= 2% del formato)
    df_botellas["m_obj"] = df_botellas["formato_ml"]
    df_botellas["dentro_tol"] = ((df_botellas["peso_lleno_g"] - df_botellas["m_obj"]).abs() <= 0.02 * df_botellas["m_obj"])
    tol_min = df_botellas.set_index("ts_ciclo").resample("1min")["dentro_tol"].mean() * 100
    df_min["pct_tolerancia"] = tol_min

    #**
    # Tiempo Nominal de Ciclo (TNOM) a partir de valor de referencia
    TNOM = {250: 1.8, 500: 2.2}
    df_botellas["tnom"] = df_botellas["formato_ml"].map(TNOM)

    #**
    # Dataframe con nº de botellas producidas por hora (agrupadas por hora)
    bot_format_hour = (df_botellas
                       .set_index("ts_ciclo")
                       .groupby([pd.Grouper(freq="1H"), "formato_ml"])
                       .size()
                       .unstack(fill_value=0))
    #**
    #Recorremos TNOM
    for f in TNOM:
        #Si no aparece el formato definido en TNOM, se rellena con 0
        if f not in bot_format_hour.columns:
            bot_format_hour[f] = 0

    #**
    #Calculo TNOM medio por hora, ponderando por botellas producidas
    tnom_avg_hour = (
        bot_format_hour.apply(lambda row: sum(row[f]*TNOM[f] for f in TNOM), axis=1)
        / bot_format_hour.sum(axis=1).replace(0, pd.NA)
    )

    # KPIs por HORA
    kpis_hour = df_min.resample("1H").agg(
        temp_mean=("temp_mean", "mean"),
        caudal_mean=("caudal_mean", "mean"),
        P_kW_mean=("P_kW_mean", "mean"),
        pct_stop=("pct_stop", "mean"),
        energia_kwh=("energia_kwh_delta", "sum"),
        botellas=("botellas", "sum"),
        NG=("NG", "sum"),
        scrap_pct=("scrap_pct", "mean"),
        pct_tolerancia=("pct_tolerancia", "mean")
    )

    # Cálculo del OEE por hora
    kpis_hour["tplan_h"] = 1.0
    kpis_hour["tRUN_h"] = (1 - kpis_hour["pct_stop"]/100) * kpis_hour["tplan_h"]
    kpis_hour["Availability"] = kpis_hour["tRUN_h"] / kpis_hour["tplan_h"]                              # Disponibilidad = RUN / Planeado

    kpis_hour["tmedio_RUN_s"] = (kpis_hour["tRUN_h"] * 3600) / kpis_hour["botellas"].replace(0, pd.NA)
    kpis_hour["tnom_avg_s"] = tnom_avg_hour
    kpis_hour["Performance"] = (kpis_hour["tnom_avg_s"] / kpis_hour["tmedio_RUN_s"]).clip(upper=1.0)    # Rendimiento = Nominal / Real

    kpis_hour["Quality"] = (kpis_hour["botellas"] - kpis_hour["NG"]) / kpis_hour["botellas"].replace(0, pd.NA) # Calidad = OK / Total

    kpis_hour["OEE"] = kpis_hour["Availability"] * kpis_hour["Performance"] * kpis_hour["Quality"]

    kpis_hour["throughput"] = kpis_hour["botellas"]
    kpis_hour["Wh_ud"] = (kpis_hour["energia_kwh"] * 1000) / kpis_hour["botellas"].replace(0, pd.NA) # Consumo específico (Wh/unidad)

    # KPIs por TURNO (agrupando las métricas por hora)
    df_min["turno"] = df_min.index.map(turno)
    kpis_turno = df_min.groupby("turno").agg(
        temp_mean=("temp_mean", "mean"), caudal_mean=("caudal_mean", "mean"),
        P_kW_mean=("P_kW_mean", "mean"), pct_stop=("pct_stop", "mean"),
        energia_kwh=("energia_kwh_delta", "sum"), botellas=("botellas", "sum"),
        NG=("NG", "sum"), scrap_pct=("scrap_pct", "mean"),
        pct_tolerancia=("pct_tolerancia", "mean")
    )

    #**
    # Cálculo del TNOM y OEE por Turno de 8h
    # Dataframe con nº de botellas producidas por turno
    bot_format_turno = df_botellas.groupby([df_botellas["ts_ciclo"].map(turno), "formato_ml"]).size().unstack(fill_value=0)

    #**
    #Recorremos TNOM
    for f in TNOM:
        #Si no aparece el formato definido en TNOM, se rellena con 0
        if f not in bot_format_turno.columns:
            bot_format_turno[f] = 0

    #**
    #Calculo TNOM medio por turno, ponderando por botellas producidas
    tnom_avg_turno = (
        bot_format_turno.apply(lambda row: sum(row[f]*TNOM[f] for f in TNOM), axis=1)
        / bot_format_turno.sum(axis=1).replace(0, pd.NA)
    )

    kpis_turno["tplan_h"] = 8.0
    kpis_turno["tRUN_h"] = (1 - kpis_turno["pct_stop"]/100) * kpis_turno["tplan_h"]
    kpis_turno["Availability"] = kpis_turno["tRUN_h"] / kpis_turno["tplan_h"]

    kpis_turno["tmedio_RUN_s"] = (kpis_turno["tRUN_h"] * 3600) / kpis_turno["botellas"].replace(0, pd.NA)
    kpis_turno["tnom_avg_s"] = tnom_avg_turno
    kpis_turno["Performance"] = (kpis_turno["tnom_avg_s"] / kpis_turno["tmedio_RUN_s"]).clip(upper=1.0)

    kpis_turno["Quality"] = (kpis_turno["botellas"] - kpis_turno["NG"]) / kpis_turno["botellas"].replace(0, pd.NA)
    kpis_turno["OEE"] = kpis_turno["Availability"] * kpis_turno["Performance"] * kpis_turno["Quality"]
    kpis_turno["throughput"] = kpis_turno["botellas"] / 8
    kpis_turno["Wh_ud"] = (kpis_turno["energia_kwh"] * 1000) / kpis_turno["botellas"].replace(0, pd.NA)

    print("\nKPIs por MINUTO:")
    print(df_min.head())
    print("\nKPIs por HORA:")
    print(kpis_hour.head())
    print("\nKPIs por TURNO:")
    print(kpis_turno.head())

    return df_min, kpis_hour, kpis_turno

#**
# Fase 3: Análisis Numérico
def analisis_numerico(df_telemetria, df_eventos, df_botellas, kpis_hour):
    """
    Realiza correlaciones , detección de subllenado sostenido e identificación de ineficiencia energética
    """
    print("\n========== FASE 3: ANÁLISIS NUMÉRICO ==========")

    # Alineación de telemetría (T, q, P) con ciclos de botella
    df_cycle = df_botellas.copy()
    tel = df_telemetria[["temp_prod","caudal","P_kW"]]

    # Se usa el valor de telemetría más cercano (nearest) a la hora del ciclo, con 5s de tolerancia
    tel_nearest = tel.reindex(df_cycle["ts_ciclo"], method="nearest", tolerance=pd.Timedelta("5s"))
    df_cycle = pd.concat([df_cycle.reset_index(drop=True),
                          tel_nearest.reset_index(drop=True)], axis=1)

    # Error de llenado (e)
    df_cycle["e"] = df_cycle["peso_lleno_g"] - df_cycle["formato_ml"]

    # Matriz de Correlaciones
    X = df_cycle[["temp_prod","caudal","P_kW","tiempo_ciclo_s","e"]].astype(float)
    X_clean = X.dropna()
    M = X_clean.to_numpy()
    corr = np.corrcoef(M, rowvar=False)
    corr_df = pd.DataFrame(corr, columns=["T","q","P","tc","e"], index=["T","q","P","tc","e"])
    print("\nCorrelaciones:")
    print(corr_df)

    # Subllenado (e < -5g durante >= 3 botellas seguidas)
    df_cycle["sub"] = df_cycle["e"] < -5
    anom = []
    run_start = None

    # Recorre la columna "sub" para detectar subllenado sostenido
    for i, v in enumerate(df_cycle["sub"]):
        if v and run_start is None:
            run_start = i

        if not v and run_start is not None:
            if i - run_start >= 3:  # Si dura >= 3 botellas
                anom.append((df_cycle.iloc[run_start]["ts_ciclo"],
                              df_cycle.iloc[i-1]["ts_ciclo"]))
            run_start = None    # Reinicia contador
        
    anomalias_subllenado = pd.DataFrame(anom, columns=["inicio","fin"])
    print("\nSubllenado sostenido:")
    print(anomalias_subllenado)

    # Horas Ineficientes (Wh/ud > P95)
    thr = kpis_hour["Wh_ud"]
    p95_val = thr.quantile(0.95)
    horas_inef = kpis_hour[thr > p95_val]
    print("\nHoras ineficientes (Wh/ud > P95):")
    print(horas_inef)

    return corr_df, anomalias_subllenado, horas_inef


# Fase 4: Visualización
def visualizacion(df_telemetria, df_eventos, df_botellas, kpis_hour, kpis_turno, directorio=""):
    """
    Genera y guarda gráficos clave en formato PNG.
    """
    # --- Figura 1: Serie temporal Temp y Caudal ---
    #se toman todas las filas entre el primer y último timesamp
    seg = df_telemetria.loc[df_telemetria.index.min():df_telemetria.index.max()]
    #Media y desviacion tipica móviles con ventana de 10 min de temperatura
    temp_mean = seg["temp_prod"].rolling("600s", center=True).mean()
    temp_std = seg["temp_prod"].rolling("600s", center=True).std()
    #Figura
    fig, ax = plt.subplots(figsize=(14,4))
    #Graficar
    ax.plot(seg.index, seg["temp_prod"], label="Temp (°C)")
    ax.plot(seg.index, temp_mean, "--", label="Media 10min")
    ax.fill_between(seg.index, temp_mean-temp_std, temp_mean+temp_std, alpha=0.25, label="±1σ")
    #Eje para caudal
    ax2 = ax.twinx()
    ax2.plot(seg.index, seg["caudal"], color="green", label="Caudal (L/min)")
    ax.set_ylabel("Temp (°C)")
    ax2.set_ylabel("Caudal (L/min)")
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    savefig(fig, "fig/fig1_temp_caudal")
    

    # --- Figura 2: Histograma error de llenado por formato ---
    #Columna nueva con error de llenado
    df_botellas["error"] = df_botellas["peso_lleno_g"] - df_botellas["formato_ml"]
    #Lista de formatos presentes en dataframe ordenados sin dupplicados
    formats = sorted(df_botellas["formato_ml"].dropna().unique())
    #Crear grafica
    fig, axes = plt.subplots(1, len(formats), figsize=(14,4), sharey=True)
    
    #Hacer axes iterable si solo hubiera un formato
    if len(formats)==1:
        axes=[axes]
    #**
    #Bucle para generar cada histograma con el formato seleccionado
    for ax, fmt in zip(axes, formats):
        e_fmt = df_botellas[df_botellas["formato_ml"]==fmt]["error"].dropna()
        ax.hist(e_fmt, bins=20, alpha=0.7)
        ax.axvspan(-0.02*fmt, 0.02*fmt, color="green", alpha=0.12, label="±2% Tolerancia")
        mean_val = e_fmt.mean()
        ax.axvline(mean_val, color="red", linestyle="--", label=f"Media={mean_val:.2f}")
        ax.set_title(f"{int(fmt)} ml"); ax.set_xlabel("Error (g)")
        ax.legend()
    fig.suptitle("Error de llenado")
    savefig(fig, "fig/fig3_hist_error")
    
    
    # --- Figura 3: Wh/ud por hora ---
    kpis_plot = kpis_hour[kpis_hour["botellas"]>0]
    fig, ax = plt.subplots(figsize=(14,4))
    ax.bar(kpis_plot.index, kpis_plot["Wh_ud"], width=0.03)
    ax.axhline(kpis_plot["Wh_ud"].quantile(0.95), color="red", linestyle="--", label="P95")
    ax.set_ylabel("Wh/ud")
    ax.set_xlabel("Hora")
    ax.set_title("Consumo específico")
    ax.legend()
    savefig(fig, "fig/fig5_whud")

    #--Algunos elementos pedidos no se han implementado--#
    #--Figuras faltantes no se han realizado--#
    


# Fase 5: Informe
def informe(df_telemetria, df_eventos, df_botellas, kpis_hour, kpis_turno):
    """
    Genera un informe resumido en formato **Markdown (informe.md)** con los
    indicadores clave del análisis.
    """
    # Cálculo de métricas para el informe
    period = f"{df_telemetria.index.min()} — {df_telemetria.index.max()}"
    scrap = 100 * df_botellas[df_botellas['ok_ng']=="NG"].shape[0] / max(df_botellas.shape[0], 1)
    wh_p95 = kpis_hour["Wh_ud"].quantile(0.95)
    total_botellas = df_botellas.shape[0]
    total_ng = df_botellas[df_botellas['ok_ng']=="NG"].shape[0]

    #Lista con contenido del informe
    lines = [
        "# Informe resumido — KPIs clave",
        f"Periodo analizado: {period}",
        f"Botellas totales: {total_botellas}",
        f"Botellas NG (Not Good): {total_ng} ({100*total_ng/total_botellas:.2f} %)",
        f"Scrap total: **{scrap:.2f} %**",
        f"Wh/ud p95 (Umbral de ineficiencia): **{wh_p95:.2f}**",
        "## OEE por turno"
    ]

    # Resumen del OEE (Availability, Performance, Quality) por turno
    # Se recorren los 3 turnos
    for t in ["M", "T", "N"]:
        #Si el turno aparece en kpis_turno
        if t in kpis_turno.index:
            #Extraer fila y convertir a %
            fila = kpis_turno.loc[t]
            A = 100 * fila["Availability"]
            P = 100 * fila["Performance"]
            Q = 100 * fila["Quality"]
            OEE = 100 * fila["OEE"]
            #Se agrega al informe datos obtenidos de OEE
            lines.append(f"Turno **{t}**: OEE={OEE:.1f}% (A={A:.1f}%, P={P:.1f}%, Q={Q:.1f}%)")
    
    #Añadir nombre de figuras generadas
    lines.append("## Figuras generadas")
    figures = ["fig1_temp_caudal.png", "fig3_hist_error.png", "fig5_whud.png"]
    lines.extend(figures)
    
    #Grabar lines en fichero informe.md
    with open("informe.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))