import os
import re
import base64
import string
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from unidecode import unidecode
from wordcloud import WordCloud, STOPWORDS
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from dash import Dash, html, dcc, Input, Output
import dash_bootstrap_components as dbc

# ============================================================
# 1. RUTAS — funcionando LOCAL y en HEROKU
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

CSV_PATH = os.path.join(DATA_DIR, "tweets_proforma.csv")
print("📂 Cargando archivo desde:", CSV_PATH)


# ============================================================
# 2. FUNCIÓN — Limpieza de texto
# ============================================================
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = unidecode(text)
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    return text.strip()


# ============================================================
# 3. FUNCIÓN — Limpieza del dataset completo
# ============================================================
def clean_dataset(df):
    df = df.copy()

    df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce", utc=True).dt.tz_localize(None)
    df = df.dropna(subset=["fecha"])

    df["texto_limpio"] = df["texto"].astype(str).fillna("").apply(clean_text)

    for col in ["usuario", "nombre"]:
        df[col] = df[col].astype(str).fillna("").str.strip()

    for col in ["retweets", "likes", "replies"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    return df


# ============================================================
# 4. FUNCIÓN — Sentimiento adaptado a español
# ============================================================
def compute_sentiment(df):
    analyzer = SentimentIntensityAnalyzer()

    # Ajustes para español
    analyzer.lexicon.update({
        "corrupcion": -3.5,
        "crisis": -2.2,
        "riesgo": -2.0,
        "deficit": -2.3,
        "pobreza": -2.8,
        "progreso": 2.4,
        "estabilidad": 2.0,
        "mejora": 2.2,
        "salud": 1.4,
        "educacion": 1.6,
    })

    df["sentimiento"] = df["texto_limpio"].apply(
        lambda t: analyzer.polarity_scores(t)["compound"]
    )
    return df


# ============================================================
# 5. WORDCLOUD — compatible con Heroku (/tmp)
# ============================================================
def generate_wordcloud(text):
    custom_stop = {
        "ecuador","gobierno","asamblea","proforma","presupuestaria","presupuesto",
        "del","de","la","las","los","un","una","el","y","o","a","al","en",
        "por","para","con","sin","se","que","su","sus","ya","si","esto","eso",
        "millones","usd","ano","anos","pge","estado", "e", "mas", "lo", "como"
    }

    stopwords = STOPWORDS.union(custom_stop)

    if len(text.strip()) < 5:
        return None

    wc = WordCloud(
        width=900,
        height=450,
        background_color="white",
        colormap="Dark2",
        stopwords=stopwords
    ).generate(text)

    wc_path = os.path.join("/tmp", "wc.png")  # SOLO permitido en Heroku
    wc.to_file(wc_path)

    with open(wc_path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


# ============================================================
# 6. CARGA Y PROCESAMIENTO DEL CSV
# ============================================================
df = pd.read_csv(CSV_PATH, encoding="utf-8")
df = clean_dataset(df)
df = compute_sentiment(df)

start_date = df["fecha"].min().strftime("%Y-%m-%d")
end_date   = df["fecha"].max().strftime("%Y-%m-%d")


# ============================================================
# 7. DASH APP
# ============================================================
app = Dash(__name__, external_stylesheets=[dbc.themes.COSMO])
server = app.server  # ← obligatorio para Heroku

app.layout = dbc.Container([

    html.H2("📊 Dashboard — Proforma Presupuestaria 2026 (Ecuador)", className="mt-4"),
    html.H5("Elaborado por PhD. Francisco Orlando Rosales", className="text-muted", style={"margin-top": "-10px"}),

    dcc.DatePickerRange(
        id="date-picker",
        start_date=start_date,
        end_date=end_date,
        min_date_allowed=start_date,
        max_date_allowed=end_date,
        display_format="YYYY-MM-DD",
        className="mb-4"
    ),

    dbc.Row([
        dbc.Col(dcc.Graph(id="time-series"), width=6),
        dbc.Col(dcc.Graph(id="sentiment-series"), width=6),
    ]),

    dbc.Row([
        dbc.Col(dcc.Graph(id="top-users"), width=6),
        dbc.Col(dcc.Graph(id="top-retweets"), width=6),
    ]),

    dbc.Row([
        dbc.Col(dcc.Graph(id="top-likes"), width=6),
        dbc.Col(html.Img(id="wordcloud-img", style={"width": "90%"}), width=6),
    ])
], fluid=True)


# ============================================================
# 8. CALLBACKS
# ============================================================
@app.callback(
    [
        Output("time-series", "figure"),
        Output("sentiment-series", "figure"),
        Output("top-users", "figure"),
        Output("top-retweets", "figure"),
        Output("top-likes", "figure"),
        Output("wordcloud-img", "src")
    ],
    [Input("date-picker", "start_date"), Input("date-picker", "end_date")]
)
def update_dashboard(start_date, end_date):

    dff = df[
        (df["fecha"] >= pd.to_datetime(start_date)) &
        (df["fecha"] <= pd.to_datetime(end_date))
    ]

    if dff.empty:
        empty_fig = go.Figure()
        return empty_fig, empty_fig, empty_fig, empty_fig, empty_fig, None

    # ---- Time Series
    ts = dff.groupby(dff["fecha"].dt.date).size().reset_index(name="tweets")
    fig_ts = px.line(ts, x="fecha", y="tweets", title="Tweets por día")

    # ---- Sentimiento Diario
    ss = dff.groupby(dff["fecha"].dt.date)["sentimiento"].mean().reset_index()
    fig_sent = px.line(
        ss, x="fecha", y="sentimiento",
        title="Sentimiento promedio (−1 negativo / +1 positivo)"
    )

    # ---- Top usuarios
    fig_users = px.bar(
        dff["usuario"].value_counts().nlargest(10),
        title="Usuarios más activos"
    )

    # ---- Top retweets
    fig_rt = px.bar(
        dff.nlargest(10, "retweets"),
        x="usuario", y="retweets",
        hover_data=["texto"],
        title="Tweets con más retweets"
    )

    # ---- Top likes
    fig_like = px.bar(
        dff.nlargest(10, "likes"),
        x="usuario", y="likes",
        hover_data=["texto"],
        title="Tweets con más likes"
    )

    # ---- Wordcloud
    wc = generate_wordcloud(" ".join(dff["texto_limpio"]))

    return fig_ts, fig_sent, fig_users, fig_rt, fig_like, wc


# ============================================================
# 9. EJECUCIÓN LOCAL
# ============================================================
if __name__ == "__main__":
    app.run_server(host="0.0.0.0", port=8050, debug=True)
