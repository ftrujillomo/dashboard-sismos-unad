import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Configuración inicial de la página
st.set_page_config(page_title="Dashboard Sísmico Global (USGS)", layout="wide")

# Título descriptivo
st.title("🌍 Monitoreo Histórico de Actividad Sísmica Global (1965 - 2016)")
st.markdown("Herramienta interactiva para la exploración de eventos sísmicos significativos registrados a nivel mundial.")

# Carga de datos con caché para optimizar rendimiento
@st.cache_data
def cargar_datos():
    df = pd.read_csv('database.csv')
    df['Clean_Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df['Year'] = df['Clean_Date'].dt.year
    return df

df = cargar_datos()

# --- SIDEBAR: FILTROS INTERACTIVOS ---
with st.sidebar:
    st.header("🎛️ Filtros de Exploración")
    
    # Filtro 1: Variable categórica (multiselect para permitir comparar o ver uno solo)
    tipos_disponibles = df['Type'].dropna().unique().tolist()
    tipos_seleccionados = st.multiselect(
        "Seleccione el tipo de evento:",
        options=tipos_disponibles,
        default=['Earthquake', 'Nuclear Explosion']
    )
    
    # Filtro 2: Variable numérica (slider de Magnitud)
    mag_min = float(df['Magnitude'].min())
    mag_max = float(df['Magnitude'].max())
    rango_magnitud = st.slider(
        "Rango de Magnitud:",
        min_value=mag_min,
        max_value=mag_max,
        value=(mag_min, mag_max),
        step=0.1
    )

# Aplicar filtros al DataFrame
df_filtrado = df[
    (df['Type'].isin(tipos_seleccionados)) &
    (df['Magnitude'] >= rango_magnitud[0]) &
    (df['Magnitude'] <= rango_magnitud[1])
]

# Evitar errores si el usuario desmarca todas las categorías
if df_filtrado.empty:
    st.warning("⚠️ No hay registros que coincidan con los filtros seleccionados. Por favor, ajuste los controles en el panel izquierdo.")
    st.stop()

# --- SECCIÓN 1: EXPLORACIÓN DE DATOS Y MÉTRICAS CLAVE ---
st.header("📊 1. Exploración de Datos y Métricas Clave")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total de Eventos Filtrados", f"{len(df_filtrado):,}")
col2.metric("Magnitud Promedio", f"{df_filtrado['Magnitude'].mean():.2f}")
col3.metric("Desviación Estándar (Magnitud)", f"{df_filtrado['Magnitude'].std():.2f}")
col4.metric("Profundidad Promedio (km)", f"{df_filtrado['Depth'].mean():.1f} km")

with st.expander("Ver tabla de registros filtrados"):
    st.dataframe(df_filtrado[['Date', 'Type', 'Magnitude', 'Depth', 'Latitude', 'Longitude', 'Status']], use_container_width=True)

st.divider()

# --- SECCIÓN 2: VISUALIZACIONES INTERACTIVAS (Basadas en Tarea 3 Parte 3) ---
st.header("📈 2. Visualizaciones del Comportamiento Sísmico")
sns.set_theme(style="whitegrid")

col_graf1, col_graf2 = st.columns(2)

with col_graf1:
    # Gráfico 1 de Tarea 3: Frecuencia por tipo de evento
    st.subheader("Cantidad de Eventos por Categoría")
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    conteo_tipos = df_filtrado['Type'].value_counts()
    sns.barplot(x=conteo_tipos.index, y=conteo_tipos.values, palette='viridis', hue=conteo_tipos.index, legend=False, ax=ax1)
    ax1.set_title("Frecuencia de Eventos según los Filtros", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Tipo de Evento")
    ax1.set_ylabel("Cantidad de Registros")
    plt.xticks(rotation=15)
    st.pyplot(fig1)

with col_graf2:
    # Gráfico 4 de Tarea 3: Relación Profundidad vs Magnitud
    st.subheader("Relación entre Profundidad y Magnitud")
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=df_filtrado, x='Depth', y='Magnitude', alpha=0.4, color='darkred', ax=ax2)
    ax2.set_title("Distribución de Magnitud según Profundidad", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Profundidad (km)")
    ax2.set_ylabel("Magnitud")
    st.pyplot(fig2)

# Gráfico 7 de Tarea 3: Tendencia Temporal
st.subheader("Evolución Histórica de Registros por Año")
fig3, ax3 = plt.subplots(figsize=(12, 4))
sismos_ano = df_filtrado.groupby('Year').size()
sismos_ano.plot(kind='line', marker='o', color='crimson', linewidth=2, ax=ax3)
ax3.set_title("Tendencia Anual de Eventos Registrados", fontsize=12, fontweight='bold')
ax3.set_xlabel("Año")
ax3.set_ylabel("Cantidad de Eventos")
ax3.grid(True)
st.pyplot(fig3)

st.divider()

# --- SECCIÓN 3: VALIDACIÓN ESTADÍSTICA (Basada en Tarea 3 Parte 1) ---
st.header("🔬 3. Validación Estadística: ¿Ocurren a la misma profundidad?")

grupo1 = df[df['Type'] == 'Earthquake']['Depth'].dropna()
grupo2 = df[df['Type'] == 'Nuclear Explosion']['Depth'].dropna()
t_stat, p_val = stats.ttest_ind(grupo1, grupo2, equal_var=False)

c1, c2 = st.columns([1, 2])
with c1:
    st.info(f"**Comparación:** Terremotos naturales vs. Explosiones nucleares\n\n"
            f"**Profundidad media Terremotos:** {grupo1.mean():.1f} km\n\n"
            f"**Profundidad media Explosiones:** {grupo2.mean():.1f} km")
with c2:
    st.success(
        "**Conclusión en lenguaje claro:**\n\n"
        "Al comparar matemáticamente miles de registros históricos, confirmamos con total certeza "
        "que **los terremotos naturales y las explosiones nucleares ocurren a profundidades completamente distintas**. "
        "Mientras que las explosiones se registran prácticamente en la superficie (menos de 1 km de profundidad promedio), "
        "los terremotos naturales se originan en capas profundas de la corteza terrestre (alrededor de 70 km en promedio). "
        "Esta diferencia no es casualidad y permite distinguir el origen de un movimiento telúrico de forma confiable."
    )

st.divider()

# --- SECCIÓN 4: HALLAZGOS Y NARRATIVA PARA AUDIENCIA NO TÉCNICA (Componente 2) ---
st.header("📋 4. Hallazgos Clave y Recomendaciones Ejecutivas")

st.markdown("""
### 1. ¿Qué analicé?
Se examinó un catálogo histórico global con **23,412 eventos sísmicos** registrados entre 1965 y 2016 por el Servicio Geológico de los Estados Unidos (USGS). El propósito fue entender cómo se comportan los movimientos de tierra de intensidad moderada a alta, qué tipos de eventos existen (naturales frente a provocados por actividad humana) y cómo ha evolucionado su detección a lo largo de cinco décadas.

### 2. ¿Qué encontré?
* **Predominio de eventos naturales:** Más del 99% de los registros corresponden a terremotos naturales, mientras que el resto se divide principalmente en explosiones nucleares y detonaciones controladas.
* **Estabilidad en las mediciones y eventos extremos reales:** La mayoría de los sismos registrados se agrupan alrededor de una magnitud de 5.8, pero existen eventos extremos (magnitudes superiores a 7.0 y hasta 9.1) que representan liberación masiva de energía y no errores de lectura.
* **Diferencia clara de profundidad:** Como se validó en la sección anterior, los eventos de origen humano son superficiales, mientras que los terremotos ocurren a decenas o cientos de kilómetros bajo tierra.
* **Aumento en el número de reportes anuales:** Se observa un crecimiento sostenido en la cantidad de eventos registrados desde 1965 hasta la actualidad.

### 3. ¿Qué significa?
El incremento de registros por año **no significa que el planeta esté temblando más que antes**; significa que hoy contamos con una red mundial de sensores mucho más moderna, densa y sensible capaz de detectar movimientos que hace 50 años pasaban desapercibidos. Asimismo, la clara separación entre profundidad y tipo de evento demuestra que los sensores actuales permiten diferenciar rápidamente una emergencia natural de una detonación artificial.

### 4. ¿Qué se recomendaría?
* **No descartar los valores extremos en planes de riesgo:** Los sismos de magnitud superior a 7.0 son poco frecuentes, pero son los que generan mayor impacto humano y económico; los planes de infraestructura y alerta temprana deben diseñarse pensando en estos escenarios.
* **Automatizar alertas tempranas por profundidad:** Integrar filtros automáticos de profundidad en los centros de monitoreo para clasificar en segundos si una vibración corresponde a actividad tectónica profunda o a actividad superficial.
* **Contextualizar los reportes históricos:** Al presentar informes a la ciudadanía o autoridades, aclarar siempre que el aumento de registros responde a mejoras tecnológicas de monitoreo para evitar alarmismo innecesario.
""")

# Dos visualizaciones en lenguaje no técnico que ilustran los hallazgos de la narrativa
col_nar1, col_nar2 = st.columns(2)
with col_nar1:
    fig_n1, ax_n1 = plt.subplots(figsize=(7, 4))
    sns.boxplot(x=df['Magnitude'], color='#4C72B0', ax=ax_n1)
    ax_n1.set_title("Rango Habitual vs. Terremotos Extremos", fontsize=11, fontweight='bold')
    ax_n1.set_xlabel("Intensidad del Sismo (Escala de Magnitud)")
    st.pyplot(fig_n1)

with col_nar2:
    fig_n2, ax_n2 = plt.subplots(figsize=(7, 4))
    top_2 = df[df['Type'].isin(['Earthquake', 'Nuclear Explosion'])]
    sns.barplot(data=top_2, x='Type', y='Depth', palette=['#55A868', '#C44E52'], hue='Type', legend=False, ax=ax_n2)
    ax_n2.set_xticklabels(['Terremoto Natural', 'Explosión Nuclear'])
    ax_n2.set_title("Profundidad Promedio según el Origen del Evento", fontsize=11, fontweight='bold')
    ax_n2.set_xlabel("Origen del Movimiento")
    ax_n2.set_ylabel("Profundidad bajo tierra (km)")
    st.pyplot(fig_n2)
