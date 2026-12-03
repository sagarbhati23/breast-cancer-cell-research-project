
import streamlit as st

from app.overview import render_overview
from app.classification import render_classification
from app.performance import render_performance


st.set_page_config(
    page_title="Breast Cancer Histopathology Classification",
    page_icon="🔬",
    layout="wide",
)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Research Overview",
        "Image Classification",
        "Model Performance",
    ],
)

st.sidebar.divider()

st.sidebar.caption(
    "ResNet-18 | BreakHis Dataset | Academic Research"
)

st.title("Breast Cancer Histopathology Classification")

st.caption(
    "ResNet-18 | BreakHis Dataset | Research Prototype"
)

if page == "Research Overview":
    render_overview()

elif page == "Image Classification":
    render_classification()

elif page == "Model Performance":
    render_performance()
