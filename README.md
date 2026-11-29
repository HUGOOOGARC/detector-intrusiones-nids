# 🛰️ Sistema Inteligente de Detección de Intrusiones en Red (NIDS)

Plataforma web de ciberseguridad defensiva y analítica forense basada en **Machine Learning Híbrido** que combina **Aprendizaje Supervisado (Random Forest)** y **Aprendizaje No Supervisado (Isolation Forest)** para detectar ataques conocidos y anomalías *Zero-Day* en tráfico TCP/IP.

---

## 🧠 Arquitectura del Motor Dual

El sistema procesa registros de flujo de red (protocolos, servicios, flags TCP, volumen de bytes y tasas de error) a través de dos modelos complementarios:

```text
[Telemetría de Red TCP/IP (10 Variables)]
                  │
                  ▼
1. Preprocesamiento Tabular (ColumnTransformer)
   ├── StandardScaler (Normalización Z-score de bytes, duración y tasas)
   └── OneHotEncoder (Codificación binaria de protocolos, servicios y flags)
                  │
      ┌───────────┴───────────┐
      ▼                       ▼
2. Random Forest          3. Isolation Forest
   (Supervisado)             (No Supervisado)
   ├── Normal                └── Modela la línea base legítima
   ├── Ataque DoS                y aísla anomalías Zero-Day
   ├── Escaneo (Probe)           nunca vistas previamente
   └── Intrusión / Acceso
```

---

## ✨ Funcionalidades Principales

* **Simulador de Flujos en Tiempo Real:** Permite inyectar escenarios de red (*Navegación Normal*, *SYN Flood*, *Port Scan Nmap*, *ICMP Smurf* y *Exfiltración Zero-Day*) o manipular manualmente las cabeceras TCP/IP.
* **Calibración Dinámica de Sensibilidad:** Control deslizante en tiempo real para ajustar el umbral de detección del motor no supervisado *Isolation Forest*.
* **Auditoría Forense de Logs (CSV):** Procesamiento por lotes de cientos de conexiones con gráficos interactivos en Plotly (distribución de amenazas, protocolos afectados y mapa de dispersión) y exportación de informes filtrados.
* **Explicabilidad (XAI) y Diagnóstico TCP/IP:** Visualización de importancia de variables (*Feature Importance*), matriz de confusión de validación y explicación legible de anomalías de protocolo.

---

## 📁 Estructura del Proyecto

```text
detector-intrusiones-nids/
├── .streamlit/
│   └── config.toml         # Configuración visual oscura estilo SOC
├── app.py                  # Interfaz Streamlit, motor de inferencia dual y gráficos forenses
├── modelo_nids.joblib      # Artefacto serializado (Preprocesador + RF + Isolation Forest + Métricas)
├── requirements.txt        # Dependencias de producción
└── README.md               # Documentación técnica
```

---

## 🛠️ Stack Tecnológico

* **Lenguaje:** Python 3
* **Machine Learning:** Scikit-learn (`RandomForestClassifier`, `IsolationForest`, `ColumnTransformer`)
* **Procesamiento y Visualización:** Pandas, NumPy, Plotly
* **Despliegue Web:** Streamlit Community Cloud

---

## 💻 Ejecución en Local

```bash
git clone [https://github.com/HUGOOOGARC/detector-intrusiones-nids.git](https://github.com/HUGOOOGARC/detector-intrusiones-nids.git)
cd detector-intrusiones-nids
pip install -r requirements.txt
streamlit run app.py
```
