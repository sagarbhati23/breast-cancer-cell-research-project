
from pathlib import Path

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.data.breakhis_dataset import SUBTYPES


ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "results" / "metrics"

RESULT_FILES = {
    "Validation": {
        "Baseline": "validation_results.csv",
        "Class-weighted": "weighted_validation_results.csv",
    },
    "Test": {
        "Baseline": "baseline_results.csv",
        "Class-weighted": "weighted_test_results.csv",
    },
}

MATRIX_FILES = {
    "Validation": {
        "Baseline": "validation_confusion_matrix.csv",
        "Class-weighted": "weighted_validation_confusion_matrix.csv",
    },
    "Test": {
        "Baseline": "confusion_matrix.csv",
        "Class-weighted": "weighted_test_confusion_matrix.csv",
    },
}


def load_csv(filename, index_col=None):
    return pd.read_csv(
        METRICS_DIR / filename,
        index_col=index_col,
    )


def format_subtype(name):
    return name.replace("_", " ").title()


def extract_metrics(report):
    return {
        "Accuracy (%)": report.loc["accuracy", "f1-score"] * 100,
        "Macro Precision": report.loc["macro avg", "precision"],
        "Macro Recall": report.loc["macro avg", "recall"],
        "Macro F1-score": report.loc["macro avg", "f1-score"],
        "Weighted F1-score": report.loc["weighted avg", "f1-score"],
    }


def render_overall_performance(baseline, weighted):

    st.subheader("Overall Performance Comparison")

    baseline_metrics = extract_metrics(baseline)
    weighted_metrics = extract_metrics(weighted)

    col1, col2 = st.columns(2)

    col1.metric(
        "Baseline Accuracy",
        f"{baseline_metrics['Accuracy (%)']:.2f}%",
    )

    col2.metric(
        "Weighted Accuracy",
        f"{weighted_metrics['Accuracy (%)']:.2f}%",
    )

    col3, col4 = st.columns(2)

    col3.metric(
        "Baseline Macro-F1",
        f"{baseline_metrics['Macro F1-score']:.3f}",
    )

    col4.metric(
        "Weighted Macro-F1",
        f"{weighted_metrics['Macro F1-score']:.3f}",
    )

    comparison = pd.DataFrame({
        "Baseline": baseline_metrics,
        "Class-weighted": weighted_metrics,
    })

    st.dataframe(comparison.round(4))

    st.write("**Accuracy Comparison (%)**")
    st.bar_chart(comparison.loc["Accuracy (%)"])

    st.write("**Precision, Recall and F1-score**")
    st.bar_chart(
        comparison.drop("Accuracy (%)"),
        stack=False,
    )


def render_training_history():

    st.subheader("Training History and Learning Curves")

    baseline = load_csv("baseline_pilot.csv")
    weighted = load_csv("weighted_history.csv")

    training_accuracy = pd.DataFrame({
        "Baseline": baseline.set_index("epoch")["train_accuracy"] * 100,
        "Class-weighted": weighted.set_index("epoch")["train_accuracy"] * 100,
    })

    validation_accuracy = pd.DataFrame({
        "Baseline": baseline.set_index("epoch")["val_accuracy"] * 100,
        "Class-weighted": weighted.set_index("epoch")["val_accuracy"] * 100,
    })

    st.write("**Training Accuracy (%)**")
    st.line_chart(training_accuracy)

    st.write("**Validation Accuracy (%)**")
    st.line_chart(validation_accuracy)

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Baseline Loss**")
        st.line_chart(
            baseline.set_index("epoch")[["train_loss", "val_loss"]]
        )

    with col2:
        st.write("**Class-weighted Loss**")
        st.line_chart(
            weighted.set_index("epoch")[
                ["train_weighted_loss", "val_loss"]
            ]
        )

    st.caption(
        "Training losses use different loss formulations and "
        "are not directly comparable. Validation loss uses "
        "unweighted cross-entropy."
    )

    with st.expander("Baseline training history"):
        st.dataframe(baseline, hide_index=True)

    with st.expander("Class-weighted training history"):
        st.dataframe(weighted, hide_index=True)


def render_subtype_performance(baseline, weighted):

    st.subheader("Subtype-Level Performance")

    metric = st.selectbox(
        "Select evaluation metric",
        ["f1-score", "precision", "recall"],
        format_func=lambda value: value.title(),
    )

    comparison = pd.DataFrame({
        "Baseline": baseline.loc[list(SUBTYPES), metric],
        "Class-weighted": weighted.loc[list(SUBTYPES), metric],
    })

    comparison.index = [
        format_subtype(name) for name in comparison.index
    ]

    st.bar_chart(comparison, stack=False)

    comparison["Difference"] = (
        comparison["Class-weighted"] - comparison["Baseline"]
    )

    st.dataframe(comparison.round(4))

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Improved Subtypes",
        int((comparison["Difference"] > 1e-9).sum()),
    )

    col2.metric(
        "Decreased Subtypes",
        int((comparison["Difference"] < -1e-9).sum()),
    )

    col3.metric(
        "Unchanged Subtypes",
        int((comparison["Difference"].abs() <= 1e-9).sum()),
    )

    st.caption(
        "Difference = class-weighted score minus baseline score."
    )


def render_confusion_matrices(split):

    st.subheader("Confusion Matrix Analysis")

    selected_model = st.radio(
        "Select model",
        ["Baseline", "Class-weighted"],
        horizontal=True,
    )

    matrix = load_csv(
        MATRIX_FILES[split][selected_model],
        index_col=0,
    )

    matrix = matrix.loc[list(SUBTYPES), list(SUBTYPES)]

    normalize = st.checkbox(
        "Normalize by actual subtype",
        value=False,
    )

    if normalize:
        matrix = matrix.div(
            matrix.sum(axis=1).replace(0, float("nan")),
            axis=0,
        ).fillna(0)
    else:
        matrix = matrix.astype(int)

    matrix.index = [
        format_subtype(name) for name in matrix.index
    ]

    matrix.columns = [
        format_subtype(name) for name in matrix.columns
    ]

    fig, ax = plt.subplots(figsize=(10, 7))

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".1%" if normalize else "d",
        cmap="Blues",
        vmin=0,
        vmax=1 if normalize else None,
        ax=ax,
    )

    ax.set_xlabel("Predicted Subtype")
    ax.set_ylabel("Actual Subtype")
    ax.set_title(f"{selected_model} - {split} Confusion Matrix")

    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Diagonal cells represent correct predictions. "
        "Off-diagonal cells represent classification errors."
    )


def render_performance():

    st.header("Experimental Model Performance")

    st.write(
        "Compare the baseline and class-weighted ResNet-18 "
        "models using recorded experimental results."
    )

    split = st.radio(
        "Evaluation dataset",
        ["Validation", "Test"],
        horizontal=True,
    )

    try:
        baseline = load_csv(
            RESULT_FILES[split]["Baseline"],
            index_col=0,
        )

        weighted = load_csv(
            RESULT_FILES[split]["Class-weighted"],
            index_col=0,
        )

        st.caption(
            f"Evaluation samples: "
            f"{int(baseline.loc['macro avg', 'support']):,}"
        )

        tabs = st.tabs([
            "Overall Performance",
            "Training History",
            "Subtype Analysis",
            "Confusion Matrices",
        ])

        with tabs[0]:
            render_overall_performance(baseline, weighted)

        with tabs[1]:
            render_training_history()

        with tabs[2]:
            render_subtype_performance(baseline, weighted)

        with tabs[3]:
            render_confusion_matrices(split)

    except (FileNotFoundError, KeyError, ValueError) as error:
        st.error(f"Unable to load experimental results: {error}")
        return

    st.divider()
    st.subheader("Research Findings")

    st.write(
        "Class weighting improved recognition of some subtypes "
        "but did not consistently improve overall performance."
    )

    st.write(
        "The baseline model was selected based on its superior "
        "validation accuracy and macro-F1."
    )

    st.warning(
        "Preliminary results based on a single dataset fold, "
        "one random seed and five training epochs. "
        "Baseline test results were examined before final "
        "model selection. Neither model is clinically validated."
    )
