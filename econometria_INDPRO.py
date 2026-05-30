# Poster econometría 2
# Metodología Box Jenkins

# 1. IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as ticker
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
    data_path = DATA_DIR / "INDPRO.csv"
    df = pd.read_csv(data_path, parse_dates=['observation_date'])
    df.set_index('observation_date', inplace=True)
    df.columns = ['Valor']
    print(df.head())
    return df

# 3. Gráfico de la serie original
def graficar_serie(df_INDPRO):
    BASE_DIR = Path(__file__).resolve().parent
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")
    plt.figure(figsize=(12, 6))
    plt.plot(df_INDPRO.index, df_INDPRO['Valor'], label='Indice de producción total industrial', color='steelblue')
    plt.xlabel('Año', fontsize=11)
    plt.ylabel('índice de producción año base 2017', fontsize=11)
    plt.title('Índice de Producción Total Industrial', fontsize=14, fontweight='bold')
    plt.gca().yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
    start_year = "1950-01-01"
    end_year = f"{df_INDPRO.index.max().year + 1}-01-01"
    ticks_fechas = pd.date_range(start=start_year, end=end_year, freq='10YS')
    plt.xticks(ticks_fechas, labels=ticks_fechas.year, rotation=45)
    plt.xlim(df_INDPRO.index.min(), df_INDPRO.index.max())
    plt.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig(BASE_DIR / "serie_original_INDPRO.png", dpi=300)
    plt.close()

# Gráficos FAC y FACP
def graficar_fac_facp(serie, sufijo="", archivo="fac_facp_INDPRO.png"):
    BASE_DIR = Path(__file__).resolve().parent
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    plot_acf(serie, ax=axes[0], lags=40, title="Función de Autocorrelación (FAC)")
    plot_pacf(serie, ax=axes[1], lags=min(40, len(serie)//2 - 1), title="Función de Autocorrelación Parcial (FACP)")
    plt.tight_layout()
    plt.savefig(BASE_DIR / archivo)
    plt.close()
    print(f"Guardada: {archivo}")

# 4. Prueba ADF
def prueba_adf(serie, nombre="Serie"):
    result = adfuller(serie.dropna(), regression='ct')
    print(f"\n── ADF: {nombre} ──")
    print(f"Estadístico: {result[0]:.4f}")
    print(f"p-valor:     {result[1]:.4f}")
    print(f"Lags:        {result[2]}")
    print("Valores críticos:")
    for key, val in result[4].items():
        print(f"  {key}: {val:.4f}")

# Prueba KPSS
def prueba_kpss(serie, nombre="Serie"):
    kpss_result = kpss(serie, regression='c', nlags='auto')
    print(f"\n=== Test KPSS: {nombre} ===")
    print("Estadístico KPSS:", kpss_result[0])
    print("p-valor:", kpss_result[1])
    print("Rezagos usados:", kpss_result[2])
    print("Valores críticos:")
    for nivel, valor in kpss_result[3].items():
        print(f"{nivel}: {valor}")

# BIC Y AIC PARA SELECCIÓN DE MODELO ARIMA
def evaluar_criterios_arima(serie_diff, p_max=3, q_max=3, d=1):
    warnings.filterwarnings("ignore")
    resultados = []
    print("\nEvaluando modelos ARIMA...")
    for p in range(p_max + 1):
        for q in range(q_max + 1):
            try:
                modelo = ARIMA(serie_diff, order=(p, d, q))
                resultado_modelo = modelo.fit(method='innovations_mle')  # ← más rápido
                resultados.append({
                    'Modelo': f'ARIMA({p},{d},{q})',
                    'AIC': resultado_modelo.aic,
                    'BIC': resultado_modelo.bic
                })
            except:
                continue

    df_resultados = pd.DataFrame(resultados)

    print("\n--- TOP 5 MODELOS SEGÚN AIC (Menor es mejor) ---")
    print(df_resultados.sort_values(by='AIC').head(5).to_string(index=False))
    print("\n--- TOP 5 MODELOS SEGÚN BIC (Menor es mejor) ---")
    print(df_resultados.sort_values(by='BIC').head(5).to_string(index=False))

    # Tabla imagen
    df_aic = df_resultados.sort_values(by='AIC').head(5).reset_index(drop=True)
    df_bic = df_resultados.sort_values(by='BIC').head(5).reset_index(drop=True)
    df_aic.index += 1
    df_bic.index += 1
    df_aic['AIC'] = df_aic['AIC'].round(4)
    df_aic['BIC'] = df_aic['BIC'].round(4)
    df_bic['AIC'] = df_bic['AIC'].round(4)
    df_bic['BIC'] = df_bic['BIC'].round(4)

    fig, axes = plt.subplots(1, 2, figsize=(12, 3))
    for ax, df_tab, titulo in zip(axes, [df_aic, df_bic], ['Top 5 según AIC', 'Top 5 según BIC']):
        ax.axis('off')
        tabla = ax.table(
            cellText=df_tab.values,
            colLabels=df_tab.columns,
            cellLoc='center',
            loc='center'
        )
        tabla.auto_set_font_size(False)
        tabla.set_fontsize(9)
        tabla.auto_set_column_width(col=list(range(len(df_tab.columns))))
        for j in range(len(df_tab.columns)):
            tabla[0, j].set_facecolor('#2c7bb6')
            tabla[0, j].set_text_props(color='white', fontweight='bold')
        for j in range(len(df_tab.columns)):
            tabla[1, j].set_facecolor('#d4edda')
        ax.set_title(titulo, fontweight='bold', pad=10)

    BASE_DIR = Path(__file__).resolve().parent
    plt.tight_layout()
    plt.savefig(BASE_DIR / "tabla_aic_bic_arima.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Guardada: tabla_aic_bic_arima.png")

# Modelo 1: ARIMA(0,1,1)
def modelo_1(df_INDPRO):
    modelo = ARIMA(df_INDPRO, order=(0, 1, 1))
    resultado_modelo = modelo.fit()
    print(resultado_modelo.summary())
    return resultado_modelo

# Gráfico residuos modelo 1
def graficar_residuos(residuos, sufijo="", archivo="fac_residuos_modelo_1.png"):
    BASE_DIR = Path(__file__).resolve().parent
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    plot_acf(residuos, ax=axes[0], lags=40, title="FAC residuos modelo 1")
    plot_pacf(residuos, ax=axes[1], lags=min(40, len(residuos)//2 - 1), title="FACP residuos modelo 1")
    plt.tight_layout()
    plt.savefig(BASE_DIR / archivo)
    plt.close()
    print(f"Guardada: {archivo}")

# Modelo 2: ARIMA(2,1,3)
def modelo_2(df_INDPRO):
    modelo = ARIMA(df_INDPRO, order=(2, 1, 3))
    resultado_modelo = modelo.fit()
    print(resultado_modelo.summary())
    return resultado_modelo

# Gráfico residuos modelo 2
def graficar_residuos_2(residuos_2, sufijo="", archivo="fac_residuos_modelo_2.png"):
    BASE_DIR = Path(__file__).resolve().parent
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    plot_acf(residuos_2, ax=axes[0], lags=40, title="FAC residuos modelo 2")
    plot_pacf(residuos_2, ax=axes[1], lags=min(40, len(residuos_2)//2 - 1), title="FACP residuos modelo 2")
    plt.tight_layout()
    plt.savefig(BASE_DIR / archivo)
    plt.close()
    print(f"Guardada: {archivo}")

# Tabla de resultados modelo 2
def graficar_tabla_resultados(resultado_modelo, archivo="tabla_resultados_modelo_2.png"):
    BASE_DIR = Path(__file__).resolve().parent
    tabla_resultados = pd.DataFrame({
        'Coeficiente': resultado_modelo.params,
        'Error_Estandar': resultado_modelo.bse,
        'z_value': resultado_modelo.tvalues,
        'p_value': resultado_modelo.pvalues
    }).round(4)

    fig, ax = plt.subplots(figsize=(8, len(tabla_resultados) * 0.6 + 1))
    ax.axis('off')
    tabla = ax.table(
        cellText=tabla_resultados.reset_index().values,
        colLabels=['Parámetro'] + list(tabla_resultados.columns),
        cellLoc='center',
        loc='center'
    )
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(9)
    tabla.auto_set_column_width(col=list(range(len(tabla_resultados.columns) + 1)))
    for j in range(len(tabla_resultados.columns) + 1):
        tabla[0, j].set_facecolor('#2c7bb6')
        tabla[0, j].set_text_props(color='white', fontweight='bold')
    plt.tight_layout()
    plt.savefig(BASE_DIR / archivo, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Guardada: {archivo}")

#Residuos al cuadrado modelo 2
def graficar_residuos_22(residuos_2, sufijo="", archivo="fac_residuos_cuadrado_modelo_22.png"):
    residuos_cuadrado = residuos_2**2
    BASE_DIR = Path(__file__).resolve().parent
    plt.figure(figsize=(10, 5))
    plot_acf(residuos_cuadrado, lags=30)
    plt.title('FAC de los residuos al cuadrado')
    plt.tight_layout()  # ← agrega esta línea
    plt.savefig(BASE_DIR / archivo)
    plt.close()
    print(f"Guardada: {archivo}")
 
 # Pronóstico
def pronostico_arima(resultado_modelo, df_INDPRO, pasos=10):
    BASE_DIR = Path(__file__).resolve().parent
    pronostico = resultado_modelo.get_forecast(steps=pasos)
    pronostico_puntual = pronostico.predicted_mean
    intervalos = pronostico.conf_int()

    # Tabla de resultados
    df_tabla = pd.DataFrame({
        'Período': [f"t+{i+1}" for i in range(pasos)],
        'Pronóstico': pronostico_puntual.values.round(4),
        'Límite Inferior': intervalos.iloc[:, 0].values.round(4),
        'Límite Superior': intervalos.iloc[:, 1].values.round(4)
    })

    print("\nPronóstico 10 períodos adelante:")
    print(df_tabla.to_string(index=False))

    # Tabla imagen
    fig, ax = plt.subplots(figsize=(9, pasos * 0.5 + 1.5))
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

    for j in range(len(df_tabla.columns)):
        tabla[0, j].set_facecolor('#2c7bb6')
        tabla[0, j].set_text_props(color='white', fontweight='bold')
    for i in range(1, pasos + 1):
        color = '#f7f7f7' if i % 2 == 0 else 'white'
        for j in range(len(df_tabla.columns)):
            tabla[i, j].set_facecolor(color)

    plt.title('Pronóstico ARIMA(2,1,3) - 10 períodos', fontweight='bold', pad=10)
    plt.tight_layout()
    plt.savefig(BASE_DIR / "tabla_pronostico.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Guardada: tabla_pronostico.png")

    # Gráfica del pronóstico
    plt.figure(figsize=(12, 6))
    plt.plot(df_INDPRO.index, df_INDPRO['Valor'], label='Datos históricos', color='steelblue')
    plt.plot(pronostico_puntual.index, pronostico_puntual, label='Pronóstico', color='orange')
    plt.fill_between(
        pronostico_puntual.index,
        intervalos.iloc[:, 0],
        intervalos.iloc[:, 1],
        color='orange', alpha=0.3, label='Intervalo de confianza 95%'
    )
    plt.xlabel('Año')
    plt.ylabel('Índice de producción')
    plt.title('Pronóstico ARIMA(2,1,3) - INDPRO')
    plt.legend()
    plt.tight_layout()
    plt.savefig(BASE_DIR / "grafico_pronostico.png", dpi=300)
    plt.close()
    print("Guardada: grafico_pronostico.png")

# ===============================
if __name__ == "__main__":
    df_INDPRO = cargar_datos()
    graficar_serie(df_INDPRO)
    graficar_fac_facp(df_INDPRO['Valor'], "Original", "fac_facp_INDPRO.png")
    prueba_adf(df_INDPRO['Valor'], "Original")
    prueba_kpss(df_INDPRO['Valor'], "Original")
    serie_diff = df_INDPRO['Valor'].diff().dropna()
    graficar_fac_facp(serie_diff, "Diferenciada", "fac_facp_diferenciada.png")
    prueba_adf(serie_diff, "Serie Diferenciada")
    prueba_kpss(serie_diff, "Serie Diferenciada")
    evaluar_criterios_arima(df_INDPRO['Valor'], p_max=3, q_max=3, d=1)
    residuos_1 = modelo_1(df_INDPRO).resid
    graficar_residuos(residuos_1)
    residuos_2 = modelo_2(df_INDPRO).resid
    graficar_residuos_2(residuos_2)
    graficar_tabla_resultados(modelo_2(df_INDPRO))
    graficar_residuos_22(residuos_2)
    resultado_m2 = modelo_2(df_INDPRO)
    pronostico_arima(resultado_m2, df_INDPRO)
    