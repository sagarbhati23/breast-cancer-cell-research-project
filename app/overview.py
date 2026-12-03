
import streamlit as st
import pandas as pd


def render_overview():

    st.header("Research Project Overview")

    st.subheader(
        "Breast Cancer Cell Image Classification "
        "for Histopathological Diagnosis"
    )

    st.write(
        "An experimental deep learning framework for "
        "breast cancer histopathological image classification "
        "and subtype-level performance analysis."
    )

    st.divider()

    # Research objective
    st.subheader("Research Objective")

    st.write(
        "To investigate whether systematic subtype-level "
        "error analysis can guide targeted training strategies "
        "that improve the recognition of difficult and minority "
        "breast cancer subtypes without increasing model "
        "architectural complexity."
    )

    # Dataset information
    st.subheader("Dataset Overview — BreakHis")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Images", "7,909")
    col2.metric("Patients", "82")
    col3.metric("Subtypes", "8")
    col4.metric("Magnifications", "4")

    st.write(
        "The BreakHis dataset contains breast tissue "
        "histopathological images captured at four "
        "magnification levels: 40X, 100X, 200X and 400X."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Benign Subtypes**")
        st.markdown(
            "- Adenosis\n"
            "- Fibroadenoma\n"
            "- Phyllodes tumor\n"
            "- Tubular adenoma"
        )

    with col2:
        st.markdown("**Malignant Subtypes**")
        st.markdown(
            "- Ductal carcinoma\n"
            "- Lobular carcinoma\n"
            "- Mucinous carcinoma\n"
            "- Papillary carcinoma"
        )

    # Dataset distribution
    st.subheader("Dataset Distribution")

    distribution = pd.DataFrame({
        "Category": ["Benign", "Malignant"],
        "Images": [2480, 5429],
    })

    st.bar_chart(
        distribution,
        x="Category",
        y="Images",
    )

    # Data splitting
    st.subheader("Patient-Disjoint Dataset Splitting")

    splits = pd.DataFrame({
        "Dataset Split": [
            "Training",
            "Validation",
            "Testing",
        ],
        "Images": [3623, 1382, 2904],
        "Patients": [39, 15, 28],
    })

    st.dataframe(splits, hide_index=True)

    st.caption(
        "The experimental splits are derived from Fold 1. "
        "Patient-level separation prevents images from the "
        "same patient appearing in multiple splits."
    )

    # Methodology
    st.subheader("Research Methodology")

    methodology = [
        "Dataset preparation and validation",
        "Patient-disjoint dataset splitting",
        "Image preprocessing and normalization",
        "Baseline ResNet-18 model training",
        "Subtype-level error analysis",
        "Class-weighted model training",
        "Comparative performance evaluation",
        "Validation-based model selection",
        "Application development and integration",
    ]

    for index, step in enumerate(methodology, start=1):
        st.write(f"{index}. {step}")

    # Model information
    st.subheader("Model Architecture")

    model_details = pd.DataFrame({
        "Parameter": [
            "Architecture",
            "Input dimensions",
            "Output classes",
            "Initialization",
            "Optimizer",
            "Learning rate",
            "Batch size",
            "Training epochs",
            "Trainable parameters",
        ],
        "Configuration": [
            "ResNet-18",
            "224 x 224 x 3",
            "8",
            "Random initialization",
            "Adam",
            "0.0001",
            "4",
            "5",
            "11,180,616",
        ],
    })

    st.dataframe(model_details, hide_index=True)

    # Experimental findings
    st.subheader("Experimental Findings")

    st.markdown(
        "- The baseline model revealed substantial "
        "subtype-level classification errors.\n"
        "- Class weighting improved the recognition "
        "of some subtypes.\n"
        "- Class weighting did not consistently improve "
        "aggregate classification performance.\n"
        "- The baseline model was selected using "
        "validation accuracy and macro-F1."
    )

    st.info(
        "Detailed experimental results are available "
        "in the Model Performance section."
    )

    # Research limitations
    st.subheader("Research Limitations")

    st.markdown(
        "- Experiments are limited to a single dataset fold.\n"
        "- Models were trained for only five epochs.\n"
        "- Experiments used a single random seed.\n"
        "- Current classification accuracy is limited.\n"
        "- Baseline test results were examined before "
        "final model selection.\n"
        "- Model probabilities are not calibrated.\n"
        "- Clinical validation has not been performed."
    )

    # Future work
    st.subheader("Future Research Directions")

    st.markdown(
        "- Transfer learning and pretrained architectures.\n"
        "- Targeted data augmentation.\n"
        "- Improved subtype-level error mitigation.\n"
        "- Explainability using Grad-CAM.\n"
        "- Patient-disjoint cross-validation.\n"
        "- Further model optimization and evaluation."
    )

    st.divider()

    st.warning(
        "This application is an academic research prototype "
        "and must not be used for clinical diagnosis."
    )
