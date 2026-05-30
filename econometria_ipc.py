#Poster econometría 2#
#Metodología Box Jenkins

# 1. IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
from scipy.stats import jarque_bera, probplot
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import acf, pacf, adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import seaborn as sns
from scipy import stats
import warnings
import itertools 
warnings.filterwarnings('ignore')

# ===============================

# 2. Base de datos
def cargar_datos():
    BASE_DIR = Path(__file__).resolve().parent
    DATA_DIR = BASE_DIR / "datos"
    data_path = DATA_DIR / "GDPC1.csv"  # ← Verifica que el nombre exacto del archivo sea este
    df = pd.read_csv(data_path, parse_dates=['observation_date'])
    df.set_index('observation_date', inplace=True)
    df.columns = ['Valor']
    print(df.head())
    return df
# %%==============================
# índice de precios al consumidor- USA

# IDENTIFICACIÓN DEL MODELO ======================================
# 3. Gráfico de la serie original
def graficar_serie(df_GDPC1):
    BASE_DIR = Path(__file__).resolve().parent
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")
    plt.figure(figsize=(12, 6))
    plt.plot(df_GDPC1.index, df_GDPC1['Valor'], label='GDPC1', color='steelblue')
    plt.xlabel('Año', fontsize=11)
    plt.ylabel('Miles de millones de dólares en  precios de 2017', fontsize=11)
    plt.title('Producto Interno Bruto Real - EE.UU. (GDPC1)', fontsize=14, fontweight='bold')
    import matplotlib.ticker as ticker
    plt.gca().yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
    start_year = "1950-01-01"
    end_year = f"{df_GDPC1.index.max().year + 1}-01-01"
    ticks_fechas = pd.date_range(start=start_year, end=end_year, freq='10YS')
    plt.xticks(ticks_fechas, labels=ticks_fechas.year, rotation=45)
    plt.xlim(df_GDPC1.index.min(), df_GDPC1.index.max())
    plt.legend(loc='upper left')
    plt.tight_layout() 
    plt.savefig(BASE_DIR / "serie_original.png", dpi=300)
    plt.close()


#  Gráficos FAC y FACP de la serie original 
def graficar_fac_facp(serie, sufijo="", archivo="fac_facp.png"):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    BASE_DIR = Path(__file__).resolve().parent
    plot_acf(serie, ax=axes[0], lags=40, title="Función de Autocorrelación (FAC)")
    plot_pacf(serie, ax=axes[1], lags=40, title="Función de Autocorrelación Parcial (FACP)")
    plt.tight_layout()
    plt.savefig(BASE_DIR / archivo)
    plt.close()
    print(f"Guardada: {archivo}")

# 4. Prueba de estacionariedad (ADF)
#Se ajusta la prueba ADF para incluir tendencia y constante (regresión 'ct') ya que la serie muestra una clara tendencia ascendente a lo largo del tiempo. 
# Esto permite evaluar si la serie es estacionaria alrededor de una tendencia determinista, lo cual es más apropiado para datos económicos como el PIB real.
def prueba_adf(serie, nombre="Serie"):
    result = adfuller(serie.dropna(), regression='ct')
    print(f"\n── ADF: {nombre} ──")
    print(f"Estadístico: {result[0]:.4f}")
    print(f"p-valor:     {result[1]:.4f}")
    print(f"Lags:        {result[2]}")
    print("Valores críticos:")
    for key, val in result[4].items():
        print(f"  {key}: {val:.4f}")

# Prueba de estacionariedad (KPSS)
def prueba_kpss(serie, nombre="Serie"):
    kpss_result = kpss(serie, regression='c', nlags='auto')
    print(f"\n=== Test KPSS: {nombre} ===")
    print("Estadístico KPSS:", kpss_result[0])
    print("p-valor:", kpss_result[1])
    print("Rezagos usados:", kpss_result[2])
    print("Valores críticos:")
    for nivel, valor in kpss_result[3].items():
        print(f"{nivel}: {valor}")

        
#  Logaritmo de la serie
def logaritmo_y_graficar(df_GDPC1):
    # Elimina ceros antes de aplicar logaritmo
    df_sin_ceros = df_GDPC1[df_GDPC1['Valor'] > 0]
    GDPC1_serie_log = np.log(df_sin_ceros['Valor'])
    return GDPC1_serie_log

 # Diferenciando la serie logarítmica para eliminar tendencia
def diferenciar_serie_logaritmica(GDPC1_serie_log):
    serie_log_diff = GDPC1_serie_log.diff().dropna()
    return serie_log_diff

    
    # Gráfica de la serie con logarítmica y diferenciada
# # Gráfica de la serie con logarítmica y diferenciada
def graficar_serie_diferenciada(serie_log_diff):
    BASE_DIR = Path(__file__).resolve().parent
    
    plt.figure(figsize=(12, 6))
    plt.plot(serie_log_diff.index, serie_log_diff, label='Serie Logarítmica Diferenciada', color='mediumpurple')
    plt.xlabel('Año')
    plt.ylabel('Valor (log diferenciado)')
    plt.title('Serie Temporal Logarítmica Diferenciada')
    plt.legend(loc='upper left')
    plt.tight_layout()
    
    # Esto guardará el archivo "serie_log_diferenciada.png" en tu carpeta
    plt.savefig(BASE_DIR / "serie_log_diferenciada.png", dpi=300)
    plt.close()
    # FAC, FACP de la serie logarítmica diferenciada
    graficar_fac_facp(serie_log_diff.dropna().reset_index(drop=True), "Log Diferenciada", "fac_facp_log_diferenciada.png")
    return serie_log_diff

# Prueba de estacionariedad (ADF) para la serie logarítmica diferenciada
def prueba_adf_log_diferenciada(serie_log_diff, nombre="Serie Logarítmica Diferenciada"):
    result = adfuller(serie_log_diff.dropna(), regression='c')
    print(f"\n── ADF: {nombre} ──")
    print(f"Estadístico: {result[0]:.4f}")
    print(f"p-valor:     {result[1]:.4f}")
    print(f"Lags:        {result[2]}")
    print("Valores críticos:")
    for key, val in result[4].items():
        print(f"  {key}: {val:.4f}")




# ESTIMACIÓN DE PARAMETROS =======================================
# 5.Selección de orden ARMA (p, q) mediante AIC y BIC

def tabla_aic_bic(df_resultados):
    BASE_DIR = Path(__file__).resolve().parent
    
    df_tabla = df_resultados.copy().reset_index(drop=True)
    df_tabla.index += 1
    df_tabla['Modelo'] = df_tabla.apply(lambda r: f"ARMA({int(r['p'])},{int(r['q'])})", axis=1)
    df_tabla['AIC'] = df_tabla['AIC'].round(4)
    df_tabla['BIC'] = df_tabla['BIC'].round(4)
    df_tabla = df_tabla[['Modelo', 'AIC', 'BIC']]

    fig, ax = plt.subplots(figsize=(6, len(df_tabla) * 0.4 + 1))
    ax.axis('off')
    tabla = ax.table(
        cellText=df_tabla.values,
        colLabels=df_tabla.columns,
        cellLoc='center',
        loc='center'
    )
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(9)
    tabla.auto_set_column_width(col=list(range(len(df_tabla.columns))))

    for j in range(len(df_tabla.columns)):
        tabla[0, j].set_facecolor('#2c7bb6')
        tabla[0, j].set_text_props(color='white', fontweight='bold')

    for j in range(len(df_tabla.columns)):
        tabla[1, j].set_facecolor('#d4edda')

    plt.title('Criterios AIC y BIC - Modelos ARMA', fontweight='bold', pad=10)
    plt.tight_layout()
    plt.savefig(BASE_DIR / "tabla_aic_bic.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Guardada: tabla_aic_bic.png")
def seleccionar_orden_arma(serie, max_p=5, max_q=5):
    BASE_DIR = Path(__file__).resolve().parent
    resultados = []
    for p, q in itertools.product(range(max_p + 1), range(max_q + 1)):
        if p == 0 and q == 0:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                modelo = ARIMA(serie, order=(p, 0, q)).fit()
                resultados.append({
                    'p': p,
                    'q': q,
                    'AIC': modelo.aic,
                    'BIC': modelo.bic
                })
        except:
            continue

    df_resultados = pd.DataFrame(resultados).sort_values('BIC')
    df_resultados.to_csv(BASE_DIR / "orden_arma.csv", index=False)

    mejor = df_resultados.iloc[0]
    print(f"\nMejor modelo según BIC: ARMA({int(mejor['p'])}, {int(mejor['q'])})")
    print(f"AIC: {mejor['AIC']:.4f} | BIC: {mejor['BIC']:.4f}")
    print("\nTop 5 modelos:")
    print(df_resultados.head())

    return int(mejor['p']), int(mejor['q'])

# Estimación del modelo ARMA

def estimar_arma(serie, p, q):
    BASE_DIR = Path(__file__).resolve().parent
    modelo_ipc_log = ARIMA(serie, order=(p, 0, q)).fit()
    
    print(modelo_ipc_log.summary())
    
    # Gráfica de residuos
    residuos = modelo_ipc_log.resid
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Residuos en el tiempo
    axes[0, 0].plot(residuos)
    axes[0, 0].set_title('Residuos')
    
    # Histograma
    axes[0, 1].hist(residuos, bins=30)
    axes[0, 1].set_title('Distribución de Residuos')
    
    # FAC de residuos
    plot_acf(residuos, ax=axes[1, 0], lags=40, title='FAC Residuos')
    # FACP de residuos
    plot_pacf(residuos, ax=axes[1, 1], lags=40, title='FACP Residuos')
    
    plt.tight_layout()
    plt.savefig(BASE_DIR / "diagnostico_arma.png")
    plt.close()
    print("Guardada: diagnostico_arma.png")
    
    return modelo_ipc_log   

def tabla_estimacion(modelo):
    BASE_DIR = Path(__file__).resolve().parent
    
    params = modelo.params
    std_err = modelo.bse
    pvalues = modelo.pvalues
    
    # Construir filas: parámetro y error estándar debajo
    filas = []
    for i, (nombre, coef, se, pval) in enumerate(zip(params.index, params, std_err, pvalues)):
        estrellas = '***' if pval < 0.01 else '**' if pval < 0.05 else '*' if pval < 0.1 else ''
        aic_str = f"AIC: {modelo.aic:.4f}" if i == 0 else ''
        bic_str = f"BIC: {modelo.bic:.4f}" if i == 1 else ''
        criterio = aic_str or bic_str
        filas.append([nombre, f"{coef:.4f}{estrellas}", criterio])
        filas.append(['', f"({se:.4f})", ''])
    df_tabla = pd.DataFrame(filas, columns=['Parámetro', 'Coeficiente', 'Criterios'])

    fig, ax = plt.subplots(figsize=(7, len(filas) * 0.4 + 1.5))
    ax.axis('off')
    tabla = ax.table(
        cellText=df_tabla.values,
        colLabels=df_tabla.columns,
        cellLoc='center',
        loc='center'
    )
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(10)
    tabla.auto_set_column_width(col=list(range(len(df_tabla.columns))))

    # Encabezado azul
    for j in range(len(df_tabla.columns)):
        tabla[0, j].set_facecolor('#2c7bb6')
        tabla[0, j].set_text_props(color='white', fontweight='bold')

    # Filas de errores estándar en gris claro
    for i in range(1, len(filas) + 1):
        if filas[i-1][0] == '':  # fila de error estándar
            for j in range(len(df_tabla.columns)):
                tabla[i, j].set_facecolor('#f2f2f2')
                tabla[i, j].set_text_props(color='gray')

    plt.title(f'Estimación ARMA({int(modelo.model.order[0])},{int(modelo.model.order[2])})',
              fontweight='bold', pad=10)
    plt.tight_layout()
    plt.savefig(BASE_DIR / "tabla_estimacion.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Guardada: tabla_estimacion.png")

# USO DEL MODELO =========================================

# Pronóstico a 12 meses
def pronostico_arma(modelo, ipc_serie_original, pasos=12):
    BASE_DIR = Path(__file__).resolve().parent

    # Pronóstico 12 pasos adelante
    pronostico_log = modelo.get_forecast(steps=pasos)

    # Pronóstico puntual e intervalos en escala logarítmica
    pronostico_puntual_log = pronostico_log.predicted_mean
    varianza_pronostico_log = pronostico_log.var_pred_mean
    intervalos_log = pronostico_log.conf_int()

    # Retransformación a niveles con corrección por sesgo
    # E[y] = exp(mu + 0.5 * sigma^2)
    pronostico_nivel = np.exp(pronostico_puntual_log + 0.5 * varianza_pronostico_log)
    intervalos_nivel = np.exp(intervalos_log)

    # Tabla de resultados
    tabla_pronostico = pd.DataFrame({
        "pronostico": pronostico_nivel,
        "limite_inferior": intervalos_nivel.iloc[:, 0],
        "limite_superior": intervalos_nivel.iloc[:, 1]
    })
    print("\nPronóstico IPC (12 meses adelante):")
    print(tabla_pronostico)
    tabla_pronostico.to_csv(BASE_DIR / "pronostico_ipc.csv", index=True)

    # Gráfica
    plt.figure(figsize=(12, 6))
    plt.plot(ipc_serie_original['Valor'], label="Datos históricos", color="steelblue")
    plt.plot(pronostico_nivel, label="Pronóstico", color="orange")
    plt.fill_between(
        pronostico_nivel.index,
        intervalos_nivel.iloc[:, 0],
        intervalos_nivel.iloc[:, 1],
        color="orange",
        alpha=0.3,
        label="Intervalo de confianza 95%"
    )
    plt.xlabel("Año")
    plt.ylabel("Variación Mensual del IPC (%)")
    plt.title("Pronóstico ARMA(1,2) - IPC EE.UU")
    plt.legend()
    plt.tight_layout()
    plt.savefig(BASE_DIR / "pronostico_ipc.png")
    plt.close()
    print("Guardada: pronostico_ipc.png")
    
if  __name__ == "__main__":
    df_GDPC1 = cargar_datos()
    graficar_serie(df_GDPC1)
    graficar_fac_facp(df_GDPC1['Valor'], "Original", "fac_facp_original.png")
    prueba_adf(df_GDPC1['Valor'], "Original")
    prueba_kpss(df_GDPC1['Valor'], "Original")
    GDPC1_serie_log = logaritmo_y_graficar(df_GDPC1)
    pib_diferenciado = diferenciar_serie_logaritmica(GDPC1_serie_log)
    graficar_serie_diferenciada(pib_diferenciado)
    graficar_fac_facp(
        pib_diferenciado.dropna().reset_index(drop=True), 
        "Log Diferenciada", 
        "fac_facp_log_diferenciada.png"
    )
    prueba_adf_log_diferenciada(serie_log_diff=pib_diferenciado.dropna(), nombre="PIB Real EE.UU. (Log + 1ra Dif)")  
    p, q = seleccionar_orden_arma(GDPC1_serie_log.dropna().reset_index(drop=True))
    modelo = estimar_arma(GDPC1_serie_log.dropna().reset_index(drop=True), p, q)
    pronostico_arma(modelo, df_GDPC1, pasos=12)
    tabla_estimacion(modelo)




