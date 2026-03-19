from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class TemporalWindowConfig:
    center: bool = True
    min_periods: int = 1
    group_col: str = "fighter_id"
    frame_col: str = "frame"


class TemporalWindowBuilder:
    """
    Utilitário para criação de features temporais em janelas.

    Pensado para boxe:
    - rolling mean / max / min / std;
    - janelas temporais curtas para movimentos explosivos;
    - pico local;
    - contexto antes/depois do frame atual;
    - cálculo por lutador.

    Reutilizável em:
    - feature_builder.py
    - heuristics.py
    - treino supervisionado
    """

    def __init__(self, config: TemporalWindowConfig | None = None) -> None:
        self.config = config or TemporalWindowConfig()

    # ============================================================
    # Helpers internos
    # ============================================================

    def _validate_required(
        self,
        df: pd.DataFrame,
        cols: list[str],
    ) -> None:
        required = set(cols + [self.config.group_col, self.config.frame_col])
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"DataFrame sem colunas obrigatórias para temporal windows: {sorted(missing)}"
            )

    def _sorted_copy(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.sort_values(
            by=[self.config.group_col, self.config.frame_col],
            ascending=[True, True],
        ).reset_index(drop=True)

    def _rolling_series(
        self,
        series: pd.Series,
        group_ids: pd.Series,
        window: int,
        agg: str,
    ) -> pd.Series:
        window = max(1, int(window))
        min_periods = max(1, int(self.config.min_periods))

        def _apply(group: pd.Series) -> pd.Series:
            rolled = group.rolling(
                window=window,
                min_periods=min_periods,
                center=self.config.center,
            )

            if agg == "mean":
                return rolled.mean()
            if agg == "max":
                return rolled.max()
            if agg == "min":
                return rolled.min()
            if agg == "std":
                return rolled.std()
            if agg == "median":
                return rolled.median()

            raise ValueError(f"Agregação temporal não suportada: {agg}")

        return series.groupby(group_ids, group_keys=False).apply(_apply)

    # ============================================================
    # Rolling stats
    # ============================================================

    def add_rolling_stat(
        self,
        df: pd.DataFrame,
        col: str,
        window: int,
        agg: str = "mean",
        output_col: str | None = None,
    ) -> pd.DataFrame:
        self._validate_required(df, [col])

        out = self._sorted_copy(df)

        if output_col is None:
            output_col = f"{col}_w{window}_{agg}"

        out[output_col] = self._rolling_series(
            series=out[col],
            group_ids=out[self.config.group_col],
            window=window,
            agg=agg,
        )

        return out

    def add_basic_rolling_stats(
        self,
        df: pd.DataFrame,
        col: str,
        window: int,
        add_mean: bool = True,
        add_max: bool = True,
        add_min: bool = True,
        add_std: bool = True,
    ) -> pd.DataFrame:
        out = df.copy()

        if add_mean:
            out = self.add_rolling_stat(out, col, window, agg="mean")
        if add_max:
            out = self.add_rolling_stat(out, col, window, agg="max")
        if add_min:
            out = self.add_rolling_stat(out, col, window, agg="min")
        if add_std:
            out = self.add_rolling_stat(out, col, window, agg="std")

        return out

    # ============================================================
    # Lags / leads
    # ============================================================

    def add_lag_feature(
        self,
        df: pd.DataFrame,
        col: str,
        lag: int = 1,
        output_col: str | None = None,
    ) -> pd.DataFrame:
        self._validate_required(df, [col])

        out = self._sorted_copy(df)
        lag = int(lag)

        if output_col is None:
            output_col = f"{col}_lag{lag}"

        out[output_col] = out.groupby(self.config.group_col)[col].shift(lag)
        return out

    def add_lead_feature(
        self,
        df: pd.DataFrame,
        col: str,
        lead: int = 1,
        output_col: str | None = None,
    ) -> pd.DataFrame:
        self._validate_required(df, [col])

        out = self._sorted_copy(df)
        lead = int(lead)

        if output_col is None:
            output_col = f"{col}_lead{lead}"

        out[output_col] = out.groupby(self.config.group_col)[col].shift(-lead)
        return out

    def add_delta_from_lag(
        self,
        df: pd.DataFrame,
        col: str,
        lag: int = 1,
        output_col: str | None = None,
    ) -> pd.DataFrame:
        out = self.add_lag_feature(df, col, lag=lag)
        lag_col = f"{col}_lag{lag}"

        if output_col is None:
            output_col = f"{col}_delta_lag{lag}"

        out[output_col] = out[col] - out[lag_col]
        return out

    # ============================================================
    # Pico local / extremos locais
    # ============================================================

    def add_local_peak_flag(
        self,
        df: pd.DataFrame,
        col: str,
        window: int = 3,
        output_col: str | None = None,
        strict: bool = False,
    ) -> pd.DataFrame:
        """
        Marca se o frame atual é pico local dentro da janela.
        """
        self._validate_required(df, [col])

        out = self._sorted_copy(df)

        if output_col is None:
            output_col = f"{col}_is_local_peak_w{window}"

        max_col = f"__tmp_{col}_w{window}_max"
        out[max_col] = self._rolling_series(
            series=out[col],
            group_ids=out[self.config.group_col],
            window=window,
            agg="max",
        )

        if strict:
            prev_col = f"__tmp_{col}_lag1"
            next_col = f"__tmp_{col}_lead1"
            out[prev_col] = out.groupby(self.config.group_col)[col].shift(1)
            out[next_col] = out.groupby(self.config.group_col)[col].shift(-1)

            out[output_col] = (
                (out[col] == out[max_col]) &
                (out[col] > out[prev_col]) &
                (out[col] > out[next_col])
            ).astype(int)

            out = out.drop(columns=[prev_col, next_col, max_col])
            return out

        out[output_col] = (out[col] == out[max_col]).astype(int)
        out = out.drop(columns=[max_col])
        return out

    def add_local_valley_flag(
        self,
        df: pd.DataFrame,
        col: str,
        window: int = 3,
        output_col: str | None = None,
        strict: bool = False,
    ) -> pd.DataFrame:
        """
        Marca se o frame atual é vale local dentro da janela.
        """
        self._validate_required(df, [col])

        out = self._sorted_copy(df)

        if output_col is None:
            output_col = f"{col}_is_local_valley_w{window}"

        min_col = f"__tmp_{col}_w{window}_min"
        out[min_col] = self._rolling_series(
            series=out[col],
            group_ids=out[self.config.group_col],
            window=window,
            agg="min",
        )

        if strict:
            prev_col = f"__tmp_{col}_lag1"
            next_col = f"__tmp_{col}_lead1"
            out[prev_col] = out.groupby(self.config.group_col)[col].shift(1)
            out[next_col] = out.groupby(self.config.group_col)[col].shift(-1)

            out[output_col] = (
                (out[col] == out[min_col]) &
                (out[col] < out[prev_col]) &
                (out[col] < out[next_col])
            ).astype(int)

            out = out.drop(columns=[prev_col, next_col, min_col])
            return out

        out[output_col] = (out[col] == out[min_col]).astype(int)
        out = out.drop(columns=[min_col])
        return out

    # ============================================================
    # Janela de contexto
    # ============================================================

    def add_context_window_features(
        self,
        df: pd.DataFrame,
        col: str,
        past_window: int = 3,
        future_window: int = 3,
        prefix: str | None = None,
    ) -> pd.DataFrame:
        """
        Cria contexto temporal com média/max antes e depois do frame atual.
        """
        self._validate_required(df, [col])

        out = self._sorted_copy(df)

        if prefix is None:
            prefix = col

        # passado
        past_mean_col = f"{prefix}_past_mean_w{past_window}"
        past_max_col = f"{prefix}_past_max_w{past_window}"

        past_series = out.groupby(self.config.group_col)[col].transform(
            lambda s: s.shift(1).rolling(
                window=max(1, int(past_window)),
                min_periods=1,
                center=False,
            ).mean()
        )
        out[past_mean_col] = past_series

        past_max_series = out.groupby(self.config.group_col)[col].transform(
            lambda s: s.shift(1).rolling(
                window=max(1, int(past_window)),
                min_periods=1,
                center=False,
            ).max()
        )
        out[past_max_col] = past_max_series

        # futuro
        future_mean_col = f"{prefix}_future_mean_w{future_window}"
        future_max_col = f"{prefix}_future_max_w{future_window}"

        future_mean_series = out.groupby(self.config.group_col)[col].transform(
            lambda s: s[::-1].shift(1).rolling(
                window=max(1, int(future_window)),
                min_periods=1,
                center=False,
            ).mean()[::-1]
        )
        out[future_mean_col] = future_mean_series

        future_max_series = out.groupby(self.config.group_col)[col].transform(
            lambda s: s[::-1].shift(1).rolling(
                window=max(1, int(future_window)),
                min_periods=1,
                center=False,
            ).max()[::-1]
        )
        out[future_max_col] = future_max_series

        return out

    # ============================================================
    # Diferença contra estatística local
    # ============================================================

    def add_relative_to_window_mean(
        self,
        df: pd.DataFrame,
        col: str,
        window: int = 5,
        output_col: str | None = None,
    ) -> pd.DataFrame:
        self._validate_required(df, [col])

        out = self._sorted_copy(df)

        mean_col = f"__tmp_{col}_w{window}_mean"
        out[mean_col] = self._rolling_series(
            series=out[col],
            group_ids=out[self.config.group_col],
            window=window,
            agg="mean",
        )

        if output_col is None:
            output_col = f"{col}_minus_local_mean_w{window}"

        out[output_col] = out[col] - out[mean_col]
        out = out.drop(columns=[mean_col])

        return out

    # ============================================================
    # Pipeline resumido
    # ============================================================

    def add_basic_temporal_pack(
        self,
        df: pd.DataFrame,
        col: str,
        window: int = 5,
        add_context: bool = True,
        add_peak: bool = True,
        add_valley: bool = True,
    ) -> pd.DataFrame:
        out = df.copy()

        out = self.add_basic_rolling_stats(out, col=col, window=window)

        out = self.add_delta_from_lag(out, col=col, lag=1)
        out = self.add_relative_to_window_mean(out, col=col, window=window)

        if add_peak:
            out = self.add_local_peak_flag(out, col=col, window=window)

        if add_valley:
            out = self.add_local_valley_flag(out, col=col, window=window)

        if add_context:
            out = self.add_context_window_features(
                out,
                col=col,
                past_window=window,
                future_window=window,
            )

        return out


# ============================================================
# Funções simples de conveniência
# ============================================================

def add_basic_temporal_pack(
    df: pd.DataFrame,
    col: str,
    window: int = 5,
    group_col: str = "fighter_id",
    frame_col: str = "frame",
) -> pd.DataFrame:
    builder = TemporalWindowBuilder(
        TemporalWindowConfig(
            group_col=group_col,
            frame_col=frame_col,
        )
    )
    return builder.add_basic_temporal_pack(df=df, col=col, window=window)