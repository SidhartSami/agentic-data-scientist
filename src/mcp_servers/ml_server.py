"""MCP server: ``train_model`` and ``evaluate_model`` — sklearn Pipeline + PNGs.

Both tools handle binary and multiclass targets: multiclass metrics use
``f1_score(average='weighted')`` and ``roc_auc_score(multi_class='ovr')``.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # noqa: E402

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler  # noqa: E402

from mcp.server import Server  # noqa: E402
from mcp.server.stdio import stdio_server  # noqa: E402
import mcp.types as types  # noqa: E402

ID_LIKE_COLS = {"customerID", "customer_id", "id", "ID", "uuid", "index"}

TRAIN_SCHEMA = {
    "type": "object",
    "properties": {
        "csv_path": {"type": "string"},
        "target_column": {"type": "string"},
        "model_type": {
            "type": "string",
            "enum": ["auto", "logistic", "random_forest", "gradient_boosting"],
            "description": "Model choice. 'auto' picks based on dataset size and class balance.",
        },
        "output_dir": {
            "type": "string",
            "description": "Directory for model.pkl, metrics.json, confusion_matrix.png.",
        },
        "drop_columns": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Extra columns to drop (e.g. high-cardinality IDs).",
        },
        "test_size": {"type": "number", "minimum": 0.05, "maximum": 0.5},
    },
    "required": ["csv_path", "target_column", "output_dir"],
}

EVALUATE_SCHEMA = {
    "type": "object",
    "properties": {
        "model_path": {"type": "string"},
        "csv_path": {"type": "string"},
        "target_column": {"type": "string"},
        "output_dir": {"type": "string"},
    },
    "required": ["model_path", "csv_path", "target_column", "output_dir"],
}


app = Server("ml_server")


def _split_features_target(df: pd.DataFrame, target: str, drop: list[str]):
    if target not in df.columns:
        raise ValueError(f"target column {target!r} not in CSV")
    drop = [c for c in drop if c in df.columns]
    drop += [c for c in df.columns if c in ID_LIKE_COLS]
    drop.append(target)
    feature_cols = [c for c in df.columns if c not in drop]
    X = df[feature_cols].copy()
    y = df[target].copy()

    for col in X.select_dtypes(include="object").columns:
        coerced = pd.to_numeric(X[col], errors="coerce")
        if coerced.notna().sum() >= X[col].notna().sum() * 0.9:
            X[col] = coerced

    numeric_cols = X.select_dtypes(include="number").columns.tolist()
    categorical_cols = X.select_dtypes(exclude="number").columns.tolist()

    label_encoder: LabelEncoder | None = None
    if not pd.api.types.is_numeric_dtype(y):
        label_encoder = LabelEncoder()
        y = pd.Series(label_encoder.fit_transform(y), index=y.index, name=target)

    return X, y, numeric_cols, categorical_cols, label_encoder


def _build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _build_model(model_type: str, n_rows: int) -> Any:
    if model_type == "auto":
        # Logistic on tiny datasets keeps things interpretable; tree ensembles
        # win once there are enough samples per class.
        if n_rows < 1000:
            return LogisticRegression(max_iter=1000, random_state=42)
        return RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    if model_type == "logistic":
        return LogisticRegression(max_iter=1000, random_state=42)
    if model_type == "random_forest":
        return RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    if model_type == "gradient_boosting":
        return GradientBoostingClassifier(random_state=42)
    raise ValueError(f"unknown model_type: {model_type}")


def _save_confusion_matrix(y_true, y_pred, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, cmap="Blues")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _save_roc_curve(model, X, y, path: Path) -> Path | None:
    """Save ROC curve when the model can produce probabilities. Returns the path or None."""
    try:
        proba = model.predict_proba(X)
        if proba.shape[1] < 2:
            return None
        fig, ax = plt.subplots(figsize=(7, 6))
        RocCurveDisplay.from_predictions(y, proba[:, 1], ax=ax)
        ax.set_title("ROC Curve")
        plt.tight_layout()
        plt.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return path
    except Exception:
        return None


@app.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="train_model",
            description=(
                "Train a quick classifier on a CSV. Auto-detects numeric vs "
                "categorical features, builds a Pipeline (preprocessing + model), "
                "saves the fitted Pipeline to model.pkl, a metrics JSON, and a "
                "confusion matrix PNG. Returns the metrics summary."
            ),
            inputSchema=TRAIN_SCHEMA,
        ),
        types.Tool(
            name="evaluate_model",
            description=(
                "Load a previously-trained model.pkl and evaluate it on a "
                "(possibly held-out) CSV. Returns a full classification report "
                "and saves a ROC curve PNG."
            ),
            inputSchema=EVALUATE_SCHEMA,
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[types.ContentBlock]:
    if name == "train_model":
        return await _train(arguments)
    if name == "evaluate_model":
        return await _evaluate(arguments)
    return [
        types.TextContent(
            type="text", text=json.dumps({"status": "error", "error": f"unknown tool: {name}"})
        )
    ]


async def _train(arguments: dict[str, Any]) -> list[types.ContentBlock]:
    try:
        csv_path = arguments["csv_path"]
        target = arguments["target_column"]
        model_type = arguments.get("model_type", "auto")
        output_dir = Path(arguments["output_dir"])
        drop = arguments.get("drop_columns", []) or []
        test_size = float(arguments.get("test_size", 0.2))

        output_dir.mkdir(parents=True, exist_ok=True)

        df = pd.read_csv(csv_path)
        X, y, numeric_cols, categorical_cols, label_encoder = _split_features_target(
            df, target, drop
        )
        n_rows = len(df)

        preprocessor = _build_preprocessor(numeric_cols, categorical_cols)
        model = _build_model(model_type, n_rows)
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

        # Stratify when both classes have ≥2 samples; otherwise train_test_split
        # would throw.
        stratify = y if y.value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=stratify
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        proba_full = pipeline.predict_proba(X_test) if hasattr(pipeline, "predict_proba") else None
        n_classes = len(np.unique(y_test))
        y_proba = proba_full[:, 1] if (proba_full is not None and n_classes == 2) else None

        # Binary/multi averaging differs; see f1_score and roc_auc_score docs.
        f1_avg = "binary" if n_classes == 2 else "weighted"
        metrics = {
            "model_type": model_type,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "n_features": int(X.shape[1]),
            "n_classes": n_classes,
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1": float(f1_score(y_test, y_pred, average=f1_avg)),
        }
        if y_proba is not None:
            try:
                metrics["roc_auc"] = float(roc_auc_score(y_test, y_proba))
            except Exception:
                pass
        elif proba_full is not None and n_classes > 2:
            try:
                metrics["roc_auc"] = float(
                    roc_auc_score(y_test, proba_full, multi_class="ovr", average="weighted")
                )
            except Exception:
                pass
        metrics = {k: v for k, v in metrics.items() if v is not None}

        model_path = output_dir / "model.pkl"
        joblib.dump(
            {"pipeline": pipeline, "label_encoder": label_encoder, "feature_cols": list(X.columns)},
            model_path,
        )

        metrics_path = output_dir / "metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2))

        cm_path = output_dir / "confusion_matrix.png"
        _save_confusion_matrix(y_test, y_pred, cm_path)

        roc_path = output_dir / "roc_curve.png"
        roc_saved = _save_roc_curve(pipeline, X_test, y_test, roc_path)
        if roc_saved is None and roc_path.exists():
            roc_path.unlink()

        report = classification_report(y_test, y_pred, output_dict=True)
        return [
            types.TextContent(
                type="text",
                text=json.dumps(
                    {
                        "status": "ok",
                        "metrics": metrics,
                        "model_path": str(model_path.resolve()),
                        "metrics_path": str(metrics_path.resolve()),
                        "confusion_matrix_path": str(cm_path.resolve()),
                        "roc_curve_path": str(roc_path.resolve()) if roc_saved else None,
                        "classification_report": report,
                        "feature_columns": list(X.columns),
                        "target_classes": list(label_encoder.classes_) if label_encoder else None,
                    },
                    default=str,
                ),
            )
        ]
    except Exception as e:
        return [
            types.TextContent(
                type="text",
                text=json.dumps(
                    {
                        "status": "error",
                        "error": str(e),
                        "error_type": type(e).__name__,
                    }
                ),
            )
        ]


async def _evaluate(arguments: dict[str, Any]) -> list[types.ContentBlock]:
    try:
        model_path = Path(arguments["model_path"])
        csv_path = Path(arguments["csv_path"])
        target = arguments["target_column"]
        output_dir = Path(arguments["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)

        bundle = joblib.load(model_path)
        pipeline: Pipeline = bundle["pipeline"]
        label_encoder: LabelEncoder | None = bundle.get("label_encoder")
        feature_cols: list[str] = bundle.get("feature_cols", [])

        df = pd.read_csv(csv_path)
        if target not in df.columns:
            raise ValueError(f"target column {target!r} not in CSV")
        available = [c for c in feature_cols if c in df.columns]
        X = df[available].copy()
        y_raw = df[target].copy()
        if label_encoder is not None and not pd.api.types.is_numeric_dtype(y_raw):
            y = label_encoder.transform(y_raw)
        else:
            y = y_raw.to_numpy()

        y_pred = pipeline.predict(X)
        proba_full = pipeline.predict_proba(X) if hasattr(pipeline, "predict_proba") else None
        n_classes = len(np.unique(y))
        y_proba = proba_full[:, 1] if (proba_full is not None and n_classes == 2) else None

        f1_avg = "binary" if n_classes == 2 else "weighted"
        metrics = {
            "accuracy": float(accuracy_score(y, y_pred)),
            "f1": float(f1_score(y, y_pred, average=f1_avg)),
        }
        if y_proba is not None:
            try:
                metrics["roc_auc"] = float(roc_auc_score(y, y_proba))
            except Exception:
                pass
        elif proba_full is not None and n_classes > 2:
            try:
                metrics["roc_auc"] = float(
                    roc_auc_score(y, proba_full, multi_class="ovr", average="weighted")
                )
            except Exception:
                pass
        metrics = {k: v for k, v in metrics.items() if v is not None}

        report = classification_report(y, y_pred, output_dict=True)
        roc_path = output_dir / "roc_curve_eval.png"
        roc_saved = _save_roc_curve(pipeline, X, y, roc_path) if y_proba is not None else None

        return [
            types.TextContent(
                type="text",
                text=json.dumps(
                    {
                        "status": "ok",
                        "metrics": metrics,
                        "classification_report": report,
                        "roc_curve_path": str(roc_path.resolve()) if roc_saved else None,
                    },
                    default=str,
                ),
            )
        ]
    except Exception as e:
        return [
            types.TextContent(
                type="text",
                text=json.dumps(
                    {
                        "status": "error",
                        "error": str(e),
                        "error_type": type(e).__name__,
                    }
                ),
            )
        ]


async def main() -> None:
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
