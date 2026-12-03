
import streamlit as st

from app.classification import render_classification


st.set_page_config(
    page_title="Breast Cancer Histopathology Classification",
    page_icon="🔬",
    layout="wide",
)

st.title("Breast Cancer Histopathology Classification")

st.caption("ResNet-18 | BreakHis Dataset | Research Prototype")

render_classification()
