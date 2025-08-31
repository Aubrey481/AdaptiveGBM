from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware
from starlette.middleware.wsgi import WSGIMiddleware
from flask import Flask
import dash
from dash import dcc, html
import plotly.express as px
from src.web.mlflow_utils import load_latest_model, get_sample_data

# FastAPI 
app = FastAPI()
flask_app = Flask(__name__)

# Dash
dash_app = dash.Dash(
    __name__,
    server=flask_app,
    routes_pathname_prefix="/",
    requests_pathname_prefix="/dash/",
    suppress_callback_exceptions=True
)

def generate_dashboard():
    model, metrics, params, run_id = load_latest_model()
    X, y = get_sample_data()
    y_pred = model.predict(X)

    fig_pred = px.scatter(
        x=y, y=y_pred,
        labels={"x": "Actual", "y": "Predicted"},
        title=f"Prediction vs Actual (Run ID: {run_id})"
    )
    fig_err = px.histogram(
        x=y - y_pred,
        nbins=50,
        title="Error Distribution"
    )

    return html.Div([
        html.H1("AdaptiveGBModel Prediction Dashboard"),
        html.H3("Model Parameters"),
        html.Pre(str(params)),
        html.H3("Metrics"),
        html.Pre(str(metrics)),
        dcc.Graph(figure=fig_pred),
        dcc.Graph(figure=fig_err)
    ])

dash_app.layout = generate_dashboard


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"message": "Go to /dash/ for real-time model visualization"}


app.mount("/dash", WSGIMiddleware(flask_app))


