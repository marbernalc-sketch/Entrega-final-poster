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
    data_path = DATA_DIR / "INDPRO.csv"  # ← Verifica que el nombre exacto del archivo sea este
    df = pd.read_csv(data_path, parse_dates=['observation_date'])
    df.set_index('observation_date', inplace=True)
    df.columns = ['Valor']
    print(df.head())
    return df
# %%==============================
# índice de precios al consumidor- USA

# IDENTIFICACIÓN DEL MODELO ======================================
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
    import matplotlib.ticker as ticker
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


#  Gráficos FAC y FACP de la serie original 
def graficar_fac_facp(serie, sufijo="", archivo="fac_facp_INDPRO.png"):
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

# Diferenciando la serie original
# Diferenciando la serie original

df_INDPRO = cargar_datos()
serie_diff = df_INDPRO ['Valor'].diff().dropna()

plt.figure(figsize=(12, 6))
plt.plot(serie_diff, color='blue', linewidth=1)

plt.title('Serie Diferenciada de INDPRO')
plt.xlabel('Fecha')
plt.ylabel('Primera Diferencia')
plt.grid(True)

# Guardar en la misma carpeta del script
plt.savefig(
    'serie_diferenciada_INDPRO.png',
    dpi=300,
    bbox_inches='tight'
)

print("Gráfico guardado como: serie_diferenciada_INDPRO.png")

plt.show()

# Graficos FAC y FACP de la serie diferenciada
graficar_fac_facp(
    serie_diff,
    "Diferenciada",
    "fac_facp_diferenciada.png"
)

# Pruebas de estacionariedad
prueba_adf(serie_diff, "Serie Diferenciada")
prueba_kpss(serie_diff, "Serie Diferenciada")
adf_result = prueba_adf(serie_diff, "Serie Diferenciada")
kpss_result = prueba_kpss(serie_diff, "Serie Diferenciada")

# BIC Y AIC PARA SELECCIÓN DE MODELO ARIMA
def evaluar_criterios_arima(serie_diff, p_max=3, q_max=3, d=1):
    warnings.filterwarnings("ignore")
    resultados = []

    print("\nEvaluando modelos ARIMA...")
    for p in range(p_max + 1):
        for q in range(q_max + 1):
            try:
                # Nota que cambiamos df_INDPRO['Valor'] por 'serie_original'
                # para que la función sea reutilizable y limpia
                modelo = ARIMA(serie_diff, order=(p, d, q))
                resultado_modelo = modelo.fit()
                
                resultados.append({
                    'Modelo': f'ARIMA({p},{d},{q})',
                    'AIC': resultado_modelo.aic,
                    'BIC': resultado_modelo.bic
                })
            except:
                continue

    # Convertir a DataFrame para ordenar y comparar
    df_resultados = pd.DataFrame(resultados)

    # Mostrar los 5 mejores modelos según AIC
    print("\n--- TOP 5 MODELOS SEGÚN AIC (Menor es mejor) ---")
    print(df_resultados.sort_values(by='AIC').head(5).to_string(index=False))

    # Mostrar los 5 mejores modelos según BIC
    print("\n--- TOP 5 MODELOS SEGÚN BIC (Menor es mejor) ---")
    print(df_resultados.sort_values(by='BIC').head(5).to_string(index=False))
        
# Tabla AIC
    df_aic = df_resultados.sort_values(by='AIC').head(5).reset_index(drop=True)
    df_aic.index += 1
    df_aic['AIC'] = df_aic['AIC'].round(4)
    df_aic['BIC'] = df_aic['BIC'].round(4)

    fig, axes = plt.subplots(1, 2, figsize=(12, 3))

    for ax, df_tab, titulo in zip(axes, 
                                   [df_aic, df_resultados.sort_values(by='BIC').head(5).reset_index(drop=True)],
                                   ['Top 5 según AIC', 'Top 5 según BIC']):
        df_tab.index += 1
        df_tab['AIC'] = df_tab['AIC'].round(4)
        df_tab['BIC'] = df_tab['BIC'].round(4)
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

# Seleccionando el modelo  ARIMA (0,1,1) opción 1
def modelo_1(df_INDPRO):
    modelo = ARIMA(df_INDPRO, order=(0, 1, 1))
    resultado_modelo = modelo.fit()
    print(resultado_modelo.summary())
    return resultado_modelo

residuos=modelo_1(df_INDPRO).resid

def graficar_residuos(residuos, sufijo="", archivo="fac_residuos_modelo_1.png"):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    BASE_DIR = Path(__file__).resolve().parent
    plot_acf(residuos, ax=axes[0], lags=40, title="FAC residuos modelo 1")
    plot_pacf(residuos, ax=axes[1], lags=40, title="FACP residuos modelo 1")
    plt.title(f"FAC de los residuos - Modelo {sufijo}")
    plt.tight_layout()
    plt.savefig(BASE_DIR / archivo)
    plt.close()
    print(f"Guardada: {archivo}")


# Seleccionando el modelo  ARIMA (2,1,3) opción 2
def modelo_2(df_INDPRO):
    modelo = ARIMA(df_INDPRO, order=(2, 1, 3))
    resultado_modelo = modelo.fit()
    print(resultado_modelo.summary())
    return resultado_modelo
residuos_2 =modelo_2(df_INDPRO).resid

def graficar_residuos_2(residuos_2, sufijo="", archivo="fac_residuos_modelo_2.png"):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    BASE_DIR = Path(__file__).resolve().parent
    plot_acf(residuos_2, ax=axes[0], lags=40, title="FAC residuos modelo 2")
    plot_pacf(residuos_2, ax=axes[1], lags=40, title="FACP residuos modelo 2")
    plt.title(f"FAC de los residuos - Modelo {sufijo}")
    plt.tight_layout()
    plt.savefig(BASE_DIR / archivo)
    plt.close()
    print(f"Guardada: {archivo}")

#opción 2, se hace la tabla con estimadores del modelo escogido y se grafican los residuos al cuadrado
#  para evaluar la idoneidad del modelo.

def graficar_tabla_resultados(resultado_modelo, archivo="tabla_resultados_modelo_2.png"):
    BASE_DIR = Path(__file__).resolve().parent
    def modelo_2(df_INDPRO):
        modelo_2 = ARIMA(df_INDPRO, order=(2, 1, 3))
    resultado_modelo = modelo_2.fit()
    print(resultado_modelo.summary())
    tabla_resultados = pd.DataFrame({
    'Coeficiente': resultado_modelo.params,
    'Error_Estandar': resultado_modelo.bse,
    'z_value': resultado_modelo.tvalues,
    'p_value': resultado_modelo.pvalues
})
    print(tabla_resultados)
    plt.savefig(BASE_DIR / archivo)
    plt.close()
    print(f"Guardada: {archivo}")
    return resultado_modelo
residuos_2 =modelo_2(df_INDPRO).resid





if  __name__ == "__main__":
    df_INDPRO = cargar_datos()
    graficar_serie(df_INDPRO)
    graficar_fac_facp(df_INDPRO['Valor'], "Original", "fac_facp_INDPRO.png")
    prueba_adf(df_INDPRO['Valor'], "Original")
    prueba_kpss(df_INDPRO['Valor'], "Original")
    serie_diff = df_INDPRO['Valor'].diff().dropna()
    graficar_fac_facp(
        serie_diff,
        "Diferenciada",
        "fac_facp_diferenciada.png"
    )
    prueba_adf(serie_diff, "Serie Diferenciada")
    prueba_kpss(serie_diff, "Serie Diferenciada")
    evaluar_criterios_arima(df_INDPRO['Valor'], p_max=3, q_max=3, d=1)
    residuos_1 = modelo_1(df_INDPRO).resid
    graficar_residuos(residuos_1)
    residuos_2 = modelo_2(df_INDPRO).resid
    graficar_residuos_2(residuos_2)
    graficar_tabla_resultados(modelo_2(df_INDPRO))


