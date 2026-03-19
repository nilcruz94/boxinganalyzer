from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


TARGET_EVENTS = ["jab", "duck", "slip", "no_action"]


def normalize_labels_df(labels_df: pd.DataFrame) -> pd.DataFrame:
    """
    Garante que o labels.csv tenha as colunas mínimas para o cruzamento.
    Se estiver usando a versão antiga do arquivo, adiciona defaults.
    """
    required_basic = {
        "fighter_id",
        "event_type",
        "start_frame",
        "end_frame",
        "peak_frame",
    }
    missing_basic = required_basic - set(labels_df.columns)
    if missing_basic:
        raise ValueError(
            f"labels.csv sem colunas obrigatórias: {sorted(missing_basic)}"
        )

    if "review_status" not in labels_df.columns:
        labels_df["review_status"] = "confirmado"

    if "confidence_human" not in labels_df.columns:
        labels_df["confidence_human"] = "pendente"

    if "source_model" not in labels_df.columns:
        labels_df["source_model"] = labels_df["event_type"]

    if "video" not in labels_df.columns:
        labels_df["video"] = "unknown_video.mp4"

    labels_df["fighter_id"] = labels_df["fighter_id"].astype(int)
    labels_df["start_frame"] = labels_df["start_frame"].astype(int)
    labels_df["end_frame"] = labels_df["end_frame"].astype(int)
    labels_df["peak_frame"] = labels_df["peak_frame"].astype(int)

    labels_df["event_type"] = labels_df["event_type"].astype(str).str.strip().str.lower()
    labels_df["review_status"] = labels_df["review_status"].astype(str).str.strip().str.lower()

    return labels_df


def normalize_features_df(features_df: pd.DataFrame) -> pd.DataFrame:
    required = {"frame", "fighter_id"}
    missing = required - set(features_df.columns)
    if missing:
        raise ValueError(
            f"features.csv sem colunas obrigatórias: {sorted(missing)}"
        )

    features_df["frame"] = features_df["frame"].astype(int)
    features_df["fighter_id"] = features_df["fighter_id"].astype(int)
    return features_df


def resolve_target_event(label_row: pd.Series) -> str | None:
    """
    Decide qual rótulo final usar para treino.
    """
    review_status = str(label_row["review_status"]).strip().lower()
    event_type = str(label_row["event_type"]).strip().lower()

    if review_status == "descartado":
        return "no_action"

    if review_status in {"confirmado", "corrigido", "adicionado"}:
        return event_type

    if review_status == "pendente":
        return None

    return None


def apply_labels_to_features(
    features_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    mode: str = "peak_window",
    peak_window: int = 2,
    keep_only_labeled_frames: bool = False,
) -> pd.DataFrame:
    """
    Cria target_event para cada frame/fighter.
    """
    df = features_df.copy()

    # default
    df["target_event"] = "no_action"
    df["label_source"] = "default"
    df["label_review_status"] = "default"

    # prioridade: eventos reais vencem no_action
    priority = {
        "no_action": 0,
        "slip": 1,
        "duck": 2,
        "jab": 3,
    }
    df["label_priority"] = 0

    for _, row in labels_df.iterrows():
        target_event = resolve_target_event(row)
        if target_event is None:
            continue

        fighter_id = int(row["fighter_id"])

        if mode == "span":
            start_frame = int(row["start_frame"])
            end_frame = int(row["end_frame"])
        elif mode == "peak_window":
            peak_frame = int(row["peak_frame"])
            start_frame = peak_frame - peak_window
            end_frame = peak_frame + peak_window
        else:
            raise ValueError("mode deve ser 'span' ou 'peak_window'")

        mask = (
            (df["fighter_id"] == fighter_id)
            & (df["frame"] >= start_frame)
            & (df["frame"] <= end_frame)
        )

        new_priority = priority.get(target_event, 0)

        replace_mask = mask & (df["label_priority"] <= new_priority)

        df.loc[replace_mask, "target_event"] = target_event
        df.loc[replace_mask, "label_source"] = row.get("source_model", row["event_type"])
        df.loc[replace_mask, "label_review_status"] = row["review_status"]
        df.loc[replace_mask, "label_priority"] = new_priority

    for event_name in TARGET_EVENTS:
        df[f"is_{event_name}"] = (df["target_event"] == event_name).astype(int)

    if keep_only_labeled_frames:
        df = df[df["label_source"] != "default"].copy()

    df = df.drop(columns=["label_priority"])
    df = df.sort_values(["frame", "fighter_id"]).reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cruza labels.csv com features.csv para gerar training_frames.csv"
    )
    parser.add_argument("--features", required=True, help="Caminho do features.csv")
    parser.add_argument("--labels", required=True, help="Caminho do labels.csv")
    parser.add_argument("--output", required=True, help="Caminho do training_frames.csv")
    parser.add_argument(
        "--mode",
        choices=["span", "peak_window"],
        default="peak_window",
        help="Estratégia de marcação dos frames",
    )
    parser.add_argument(
        "--peak-window",
        type=int,
        default=2,
        help="Janela ao redor do peak_frame quando mode=peak_window",
    )
    parser.add_argument(
        "--keep-only-labeled-frames",
        action="store_true",
        help="Se ativado, remove linhas default no_action sem label explícito",
    )
    args = parser.parse_args()

    features_path = Path(args.features)
    labels_path = Path(args.labels)
    output_path = Path(args.output)

    if not features_path.exists():
        raise FileNotFoundError(f"features.csv não encontrado: {features_path}")

    if not labels_path.exists():
        raise FileNotFoundError(f"labels.csv não encontrado: {labels_path}")

    features_df = pd.read_csv(features_path)
    labels_df = pd.read_csv(labels_path)

    features_df = normalize_features_df(features_df)
    labels_df = normalize_labels_df(labels_df)

    training_df = apply_labels_to_features(
        features_df=features_df,
        labels_df=labels_df,
        mode=args.mode,
        peak_window=args.peak_window,
        keep_only_labeled_frames=args.keep_only_labeled_frames,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    training_df.to_csv(output_path, index=False)

    print("\ntraining_frames.csv gerado com sucesso.")
    print(f"Saída: {output_path}")
    print(f"Total de linhas: {len(training_df)}")
    print("\nDistribuição de classes:")
    print(training_df["target_event"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()