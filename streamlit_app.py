
import streamlit as st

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

if page == "Image Classification":
    render_classification()

elif page == "Model Performance":
    render_performance()
