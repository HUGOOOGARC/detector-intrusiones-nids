import gc
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_kddcup99
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="NIDS IA · Centro de Operaciones de Seguridad",
    page_icon="🛰️",
    layout="wide",
)


def entrenar_en_servidor():
    datos_kdd = fetch_kddcup99(percent10=True, as_frame=True)
    df = datos_kdd.frame

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(
            lambda x: x.decode("utf-8") if isinstance(x, bytes) else str(x)
        )

    cols_cat = ["protocol_type", "service", "flag"]
    cols_num = [
        "duration",
        "src_bytes",
        "dst_bytes",
        "count",
        "srv_count",
        "serror_rate",
        "dst_host_srv_count",
    ]

    for col in cols_num:
        df[col] = pd.to_numeric(df[col])

    mapa_ataques = {
        "normal.": "Normal",
        "neptune.": "Ataque DoS",
        "smurf.": "Ataque DoS",
        "back.": "Ataque DoS",
        "teardrop.": "Ataque DoS",
        "pod.": "Ataque DoS",
        "land.": "Ataque DoS",
        "satan.": "Escaneo (Probe)",
        "ipsweep.": "Escaneo (Probe)",
        "portsweep.": "Escaneo (Probe)",
        "nmap.": "Escaneo (Probe)",
    }
    df["categoria"] = df["labels"].apply(
        lambda x: mapa_ataques.get(x, "Intrusión / Acceso")
    )

    servicios_top = ["http", "private", "domain_u", "smtp", "ftp_data", "ecr_i", "other"]
    df["service"] = df["service"].apply(lambda s: s if s in servicios_top else "other")

    X = df[cols_cat + cols_num].copy()
    y = df["categoria"].copy()
    total_registros = len(df)

    # Liberar memoria del dataset completo
    del datos_kdd, df
    gc.collect()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocesador = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), cols_num),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cols_cat),
        ]
    )

    X_train_proc = preprocesador.fit_transform(X_train)
    X_test_proc = preprocesador.transform(X_test)

    clf_rf = RandomForestClassifier(
        n_estimators=60,
        max_depth=14,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf_rf.fit(X_train_proc, y_train)

    y_pred = clf_rf.predict(X_test_proc)
    acc = accuracy_score(y_test, y_pred)
    reporte_dict = classification_report(y_test, y_pred, output_dict=True)
    matriz_conf = confusion_matrix(y_test, y_pred, labels=clf_rf.classes_)

    X_solo_normal = X_train_proc[y_train == "Normal"][:20000]
    iso_forest = IsolationForest(
        n_estimators=100,
        contamination=0.05,
        random_state=42,
        n_jobs=-1,
    )
    iso_forest.fit(X_solo_normal)

    return {
        "preprocesador": preprocesador,
        "clasificador_rf": clf_rf,
        "detector_anomalias": iso_forest,
        "cols_cat": cols_cat,
        "cols_num": cols_num,
        "metricas": {
            "accuracy": round(acc * 100, 2),
            "total_registros": total_registros,
            "registros_test": len(X_test),
            "clases": list(clf_rf.classes_),
            "matriz_confusion": matriz_conf.tolist(),
            "reporte": reporte_dict,
        },
    }


@st.cache_resource(show_spinner="⚙️ Inicializando motores de IA y telemetría de red...")
def cargar_sistema_nids():
    try:
        return joblib.load("modelo_nids.joblib")
    except Exception:
        # Si existe incompatibilidad entre la versión de scikit-learn de Colab y la del servidor,
        # entrena el pipeline nativamente en este entorno y lo mantiene en caché.
        return entrenar_en_servidor()


artefacto = cargar_sistema_nids()
preprocesador = artefacto["preprocesador"]
clf_rf = artefacto["clasificador_rf"]
iso_forest = artefacto["detector_anomalias"]
cols_cat = artefacto["cols_cat"]
cols_num = artefacto["cols_num"]
metricas = artefacto.get("metricas", {})

# Valores iniciales para los controles del simulador
valores_defecto = {
    "protocol_type": "tcp",
    "service": "http",
    "flag": "SF",
    "duration": 0,
    "src_bytes": 240,
    "dst_bytes": 1850,
    "count": 4,
    "srv_count": 4,
    "serror_rate": 0.0,
    "dst_host_srv_count": 255,
}
for k, v in valores_defecto.items():
    if k not in st.session_state:
        st.session_state[k] = v


def aplicar_escenario(escenario):
    for k, v in escenario.items():
        st.session_state[k] = v


def explicar_comportamiento_red(datos):
    hallazgos = []
    if datos["flag"] == "S0" and datos["serror_rate"] >= 0.7:
        hallazgos.append(
            "Handshake TCP incompleto (`flag=S0` + `serror_rate` alto): patrón clásico de saturación **SYN Flood**."
        )
    if datos["count"] > 100 and datos["srv_count"] <= 3:
        hallazgos.append(
            f"Alta frecuencia de conexiones (`count={datos['count']}`) hacia puertos distintos (`srv_count={datos['srv_count']}`): indica **barrido de puertos (Port Scan)**."
        )
    if datos["protocol_type"] == "icmp" and datos["count"] > 150:
        hallazgos.append(
            "Tormenta de paquetes ICMP (`protocol=icmp` masivo): posible inundación **Smurf / Ping Flood**."
        )
    if datos["src_bytes"] > 10000 and datos["dst_bytes"] < 500:
        hallazgos.append(
            f"Asimetría extrema de datos ({datos['src_bytes']} bytes salientes vs {datos['dst_bytes']} entrantes): posible **exfiltración de información**."
        )
    if datos["flag"] == "REJ" and datos["count"] > 50:
        hallazgos.append(
            "Múltiples conexiones rechazadas (`flag=REJ`): intento automatizado de acceso a servicios cerrados."
        )
    if not hallazgos:
        hallazgos.append(
            "Secuencia TCP/IP coherente sin anomalías evidentes en las cabeceras de flujo."
        )
    return hallazgos


# --- BARRA LATERAL (TELEMETRÍA DEL SISTEMA) ---
with st.sidebar:
    st.title("🛡️ SOC · NIDS IA")
    st.caption("Sistema Híbrido de Detección de Intrusiones")
    st.divider()

    st.subheader("⚙️ Calibración Zero-Day")
    sensibilidad_zd = st.slider(
        "Umbral de alerta Isolation Forest:",
        min_value=30,
        max_value=85,
        value=55,
        help="Valores más bajos hacen el detector más estricto frente a tráfico desconocido.",
    )

    st.divider()
    st.subheader("📡 Estado de los Motores")
    st.success("● Motor 1: Random Forest (Activo)")
    st.success("● Motor 2: Isolation Forest (Activo)")

    if metricas:
        st.metric("Dataset Entrenado", f"{metricas['total_registros']:,} flujos")
        st.metric("Precisión Validación", f"{metricas['accuracy']}%")

# --- CABECERA PRINCIPAL ---
st.title("🛰️ Sistema Inteligente de Detección de Intrusiones (NIDS)")
st.caption(
    "Inspección de telemetría TCP/IP mediante Ensemble Learning (Random Forest) y Detección de Anomalías (Isolation Forest)"
)

tab_sim, tab_csv, tab_xai = st.tabs(
    [
        "🎛️ Simulador de Flujos en Vivo",
        "📂 Auditoría Forense de Logs (CSV)",
        "🧠 Explicabilidad y Métricas del Modelo",
    ]
)

# ==============================================================================
# PESTAÑA 1: SIMULADOR INTERACTIVO DE FLUJOS DE RED
# ==============================================================================
with tab_sim:
    st.write("**Selecciona un escenario de red para inyectar paquetes o ajusta las cabeceras manualmente:**")
    b1, b2, b3, b4, b5 = st.columns(5)

    with b1:
        st.button(
            "🌐 Web Normal",
            use_container_width=True,
            on_click=aplicar_escenario,
            args=(
                {
                    "protocol_type": "tcp",
                    "service": "http",
                    "flag": "SF",
                    "duration": 0,
                    "src_bytes": 240,
                    "dst_bytes": 1850,
                    "count": 4,
                    "srv_count": 4,
                    "serror_rate": 0.0,
                    "dst_host_srv_count": 255,
                },
            ),
        )
    with b2:
        st.button(
            "💥 SYN Flood (DoS)",
            use_container_width=True,
            on_click=aplicar_escenario,
            args=(
                {
                    "protocol_type": "tcp",
                    "service": "private",
                    "flag": "S0",
                    "duration": 0,
                    "src_bytes": 0,
                    "dst_bytes": 0,
                    "count": 260,
                    "srv_count": 12,
                    "serror_rate": 1.0,
                    "dst_host_srv_count": 10,
                },
            ),
        )
    with b3:
        st.button(
            "🔎 Port Scan (Nmap)",
            use_container_width=True,
            on_click=aplicar_escenario,
            args=(
                {
                    "protocol_type": "tcp",
                    "service": "private",
                    "flag": "REJ",
                    "duration": 0,
                    "src_bytes": 0,
                    "dst_bytes": 0,
                    "count": 190,
                    "srv_count": 1,
                    "serror_rate": 0.0,
                    "dst_host_srv_count": 1,
                },
            ),
        )
    with b4:
        st.button(
            "🌊 ICMP Smurf",
            use_container_width=True,
            on_click=aplicar_escenario,
            args=(
                {
                    "protocol_type": "icmp",
                    "service": "ecr_i",
                    "flag": "SF",
                    "duration": 0,
                    "src_bytes": 1032,
                    "dst_bytes": 0,
                    "count": 480,
                    "srv_count": 480,
                    "serror_rate": 0.0,
                    "dst_host_srv_count": 255,
                },
            ),
        )
    with b5:
        st.button(
            "🧬 Exfiltración (0-Day)",
            use_container_width=True,
            on_click=aplicar_escenario,
            args=(
                {
                    "protocol_type": "tcp",
                    "service": "ftp_data",
                    "flag": "SF",
                    "duration": 450,
                    "src_bytes": 52000,
                    "dst_bytes": 110,
                    "count": 2,
                    "srv_count": 2,
                    "serror_rate": 0.0,
                    "dst_host_srv_count": 12,
                },
            ),
        )

    st.divider()
    col_izq, col_der = st.columns([1, 1.35])

    with col_izq:
        st.subheader("📡 Cabeceras del Flujo de Red")
        c_p1, c_p2, c_p3 = st.columns(3)
        proto = c_p1.selectbox("Protocolo", ["tcp", "udp", "icmp"], key="protocol_type")
        serv = c_p2.selectbox(
            "Servicio",
            ["http", "private", "domain_u", "smtp", "ftp_data", "ecr_i", "other"],
            key="service",
        )
        flag = c_p3.selectbox("Flag TCP", ["SF", "S0", "REJ", "RSTR", "SH"], key="flag")

        dur = st.number_input("Duración conexión (segundos)", 0, 5000, key="duration")
        c_b1, c_b2 = st.columns(2)
        src_b = c_b1.number_input("Bytes Origen → Destino", 0, 100000, key="src_bytes")
        dst_b = c_b2.number_input("Bytes Destino → Origen", 0, 100000, key="dst_bytes")

        cnt = st.slider("Conexiones mismo host (ventana 2s)", 1, 511, key="count")
        srv_cnt = st.slider("Conexiones mismo puerto/servicio (2s)", 1, 511, key="srv_count")
        serr = st.slider("Tasa de errores SYN (serror_rate)", 0.0, 1.0, step=0.05, key="serror_rate")
        dst_srv = st.slider("Historial conexiones servicio destino", 1, 255, key="dst_host_srv_count")

    datos_actuales = {
        "protocol_type": proto,
        "service": serv,
        "flag": flag,
        "duration": dur,
        "src_bytes": src_b,
        "dst_bytes": dst_b,
        "count": cnt,
        "srv_count": srv_cnt,
        "serror_rate": serr,
        "dst_host_srv_count": dst_srv,
    }
    fila_df = pd.DataFrame([datos_actuales])
    X_proc = preprocesador.transform(fila_df)

    pred_clase = clf_rf.predict(X_proc)[0]
    probs = clf_rf.predict_proba(X_proc)[0]
    clases = clf_rf.classes_

    score_iso = float(iso_forest.decision_function(X_proc)[0])
    indice_anomalia = round(min(max((0.15 - score_iso) * 200, 0), 100), 1)
    es_anomalia = indice_anomalia >= sensibilidad_zd

    with col_der:
        st.subheader("🛡️ Veredicto del Motor Dual")

        if pred_clase != "Normal":
            st.error(f"🚨 **AMENAZA CONFIRMADA:** Firma detectada como **{pred_clase}**")
        elif es_anomalia:
            st.warning(
                f"⚠️ **ALERTA ANOMALÍA ZERO-DAY ({indice_anomalia}%):** El tráfico no coincide con una firma "
                "conocida, pero supera el umbral estadístico de comportamiento sospechoso."
            )
        else:
            st.success("✅ **TRÁFICO LEGÍTIMO:** Flujo dentro de los parámetros habituales de la red.")

        with st.expander("🔍 Diagnóstico Técnico de Red (Análisis TCP/IP)", expanded=True):
            for h in explicar_comportamiento_red(datos_actuales):
                st.markdown(f"- {h}")

        g_col1, g_col2 = st.columns(2)
        with g_col1:
            df_probs = pd.DataFrame({"Categoría": clases, "Probabilidad (%)": probs * 100})
            fig_bar = px.bar(
                df_probs,
                x="Probabilidad (%)",
                y="Categoría",
                orientation="h",
                color="Categoría",
                range_x=[0, 100],
                title="Motor 1: Firma (Random Forest)",
            )
            fig_bar.update_layout(
                height=250,
                showlegend=False,
                margin=dict(l=10, r=10, t=35, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with g_col2:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=indice_anomalia,
                    title={"text": "Motor 2: Anomalía Zero-Day"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#FF4B4B" if es_anomalia else "#00F5D4"},
                        "threshold": {
                            "line": {"color": "yellow", "width": 3},
                            "thickness": 0.75,
                            "value": sensibilidad_zd,
                        },
                        "steps": [
                            {"range": [0, 40], "color": "rgba(0, 245, 212, 0.15)"},
                            {"range": [40, 70], "color": "rgba(255, 161, 90, 0.15)"},
                            {"range": [70, 100], "color": "rgba(255, 75, 75, 0.2)"},
                        ],
                    },
                )
            )
            fig_gauge.update_layout(
                height=250,
                margin=dict(l=20, r=20, t=35, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

# ==============================================================================
# PESTAÑA 2: AUDITORÍA FORENSE DE LOGS (CSV)
# ==============================================================================
with tab_csv:
    st.write(
        "Sube **`muestra_trafico_red.csv`** o **`oleada_ataque_simulada.csv`** (generados en Colab) "
        "para realizar un análisis forense masivo sobre cientos de conexiones:"
    )
    archivo_csv = st.file_uploader("Cargar captura de tráfico (.csv):", type=["csv"])

    if archivo_csv is not None:
        df_log = pd.read_csv(archivo_csv)
        columnas_necesarias = cols_cat + cols_num

        if not all(c in df_log.columns for c in columnas_necesarias):
            st.error(f"El archivo CSV debe incluir estas columnas: {', '.join(columnas_necesarias)}")
        else:
            X_log_proc = preprocesador.transform(df_log[columnas_necesarias])
            df_log["Diagnóstico_IA"] = clf_rf.predict(X_log_proc)
            scores_lote = iso_forest.decision_function(X_log_proc)
            indices_lote = np.clip((0.15 - scores_lote) * 200, 0, 100).round(1)
            df_log["Índice_ZeroDay (%)"] = indices_lote
            df_log["Alerta_ZeroDay"] = np.where(
                indices_lote >= sensibilidad_zd, "⚠️ Sí", "No"
            )

            total_flujos = len(df_log)
            total_ataques = int((df_log["Diagnóstico_IA"] != "Normal").sum())
            total_anomalias = int((df_log["Alerta_ZeroDay"] == "⚠️ Sí").sum())
            tasa_compromiso = round((total_ataques / total_flujos) * 100, 1)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Conexiones Auditadas", total_flujos)
            k2.metric("Tráfico Legítimo", total_flujos - total_ataques)
            k3.metric("Intrusiones Detectadas", total_ataques, f"{tasa_compromiso}% del tráfico")
            k4.metric("Anomalías Zero-Day", total_anomalias)

            g1, g2, g3 = st.columns(3)
            with g1:
                fig_pie = px.pie(
                    df_log,
                    names="Diagnóstico_IA",
                    title="Distribución de Amenazas",
                    hole=0.45,
                )
                fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_pie, use_container_width=True)
            with g2:
                fig_proto = px.histogram(
                    df_log,
                    x="protocol_type",
                    color="Diagnóstico_IA",
                    barmode="group",
                    title="Ataques por Protocolo",
                )
                fig_proto.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_proto, use_container_width=True)
            with g3:
                fig_scatter = px.scatter(
                    df_log,
                    x="count",
                    y="serror_rate",
                    color="Diagnóstico_IA",
                    size="Índice_ZeroDay (%)",
                    title="Mapa de Dispersión (Frecuencia vs Errores SYN)",
                )
                fig_scatter.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_scatter, use_container_width=True)

            solo_amenazas = st.checkbox(
                "Filtrar únicamente conexiones maliciosas o anómalas", value=True
            )
            vista = (
                df_log[
                    (df_log["Diagnóstico_IA"] != "Normal")
                    | (df_log["Alerta_ZeroDay"] == "⚠️ Sí")
                ]
                if solo_amenazas
                else df_log
            )
            st.dataframe(vista, use_container_width=True)

            csv_reporte = vista.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Descargar Informe Forense de Incidentes (.csv)",
                data=csv_reporte,
                file_name="informe_forense_nids.csv",
                mime="text/csv",
            )

# ==============================================================================
# PESTAÑA 3: EXPLICABILIDAD (XAI) Y MÉTRICAS DEL MODELO
# ==============================================================================
with tab_xai:
    col_x1, col_x2 = st.columns(2)

    with col_x1:
        st.subheader("📊 Importancia de Variables (Feature Importance)")
        st.write(
            "Mide qué atributos de red aportan mayor ganancia de información a los 60 árboles "
            "del Random Forest para separar tráfico normal de un ataque:"
        )
        nombres_vars = preprocesador.get_feature_names_out()
        importancias = clf_rf.feature_importances_

        df_imp = (
            pd.DataFrame({"Variable": nombres_vars, "Importancia (%)": importancias * 100})
            .sort_values("Importancia (%)", ascending=False)
            .head(12)
        )
        fig_imp = px.bar(
            df_imp[::-1],
            x="Importancia (%)",
            y="Variable",
            orientation="h",
            title="Top 12 Indicadores de Red Determinantes",
        )
        fig_imp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_imp, use_container_width=True)

    with col_x2:
        st.subheader("🎯 Matriz de Confusión en Validación")
        if metricas and "matriz_confusion" in metricas:
            st.write(
                f"Evaluación real ejecutada sobre **{metricas['registros_test']:,} conexiones** "
                "reservadas durante el entrenamiento en Google Colab:"
            )
            cm = np.array(metricas["matriz_confusion"])
            clases_cm = metricas["clases"]
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=clases_cm,
                y=clases_cm,
                labels=dict(x="Predicción del Modelo", y="Tráfico Real", color="Flujos"),
                title="Matriz de Confusión (Aciertos en la diagonal)",
                color_continuous_scale="Teal",
            )
            fig_cm.update_layout(paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_cm, use_container_width=True)
        else:
            st.info("Entrena el modelo para visualizar la matriz de confusión.")
