"""Shared feature engineering and lap-time prediction module."""

import warnings
import numpy as np
import pandas as pd

COMPOUNDS_DRY = ["SOFT", "MEDIUM", "HARD"]
COMPOUNDS_ALL = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]

WEATHER_COLS = [
    "Weather_AirTemp",
    "Weather_TrackTemp",
    "Weather_Humidity",
    "Weather_Pressure",
    "Weather_WindSpeed"
]

TEAM_CANON = {'AlphaTauri': 'Racing Bulls', 'RB': 'Racing Bulls', 'Alfa Romeo': 'Kick Sauber', 'Haas F1 Team': 'Haas'}


def canonical_team(name):
    if not isinstance(name, str):
        return name
    return TEAM_CANON.get(name.strip(), name.strip())


def make_target(frame, target):
    lap = frame["LapSec"].astype(float)
    pole = frame["PoleTime"].astype(float)

    if target == "absolute":
        return lap

    if target == "delta":
        return lap - pole

    if target == "ratio":
        return lap / pole - 1.0

    raise ValueError("Invalid target formulation.")


def to_seconds(pred, pole, target):
    pred = np.asarray(pred, dtype=float)
    pole = np.asarray(pole, dtype=float)

    if target == "absolute":
        return pred

    if target == "delta":
        return pole + pred

    if target == "ratio":
        return pole * (1.0 + pred)

    raise ValueError("Invalid target formulation.")


def fit_state(train_raw, scope, team_mode,
              target="delta", drop=()):

    if scope not in ("dry", "wetdry"):
        raise ValueError("Invalid training scope.")

    if team_mode not in ("onehot", "qgap", "none"):
        raise ValueError("Invalid team representation.")

    if target not in ("absolute", "delta", "ratio"):
        raise ValueError("Invalid prediction target.")

    if train_raw.empty:
        raise ValueError("Training data cannot be empty.")

    compounds = (
        COMPOUNDS_DRY if scope == "dry"
        else COMPOUNDS_ALL
    )

    teams = (
        sorted(train_raw["Team"].dropna().unique().tolist())
        if team_mode == "onehot"
        else []
    )

    qgap_median = float(train_raw["TeamQGap"].median())

    if not np.isfinite(qgap_median):
        qgap_median = 0.0

    weather_median = {}
    weather_range = {}

    for c in WEATHER_COLS:
        values = pd.to_numeric(train_raw[c], errors="coerce")

        if values.notna().sum() == 0:
            raise ValueError(f"No valid training values for {c}")

        weather_median[c] = float(values.median())
        weather_range[c] = (
            float(values.min()),
            float(values.max())
        )

    state = {
        "scope": scope,
        "team_mode": team_mode,
        "target": target,
        "drop": sorted(set(drop)),
        "compounds": list(compounds),
        "teams": teams,
        "qgap_median": qgap_median,
        "team_qgap_ref": (
            train_raw.groupby("Team")["TeamQGap"]
            .mean().to_dict()
        ),
        "weather_median": weather_median,
        "weather_range": weather_range,
        "max_age": (
            train_raw.groupby("Compound")["TyreLife"]
            .max().astype(float).to_dict()
        )
    }

    state["features"] = list(
        build_features(train_raw.iloc[:1], state).columns
    )

    return state


def build_features(raw, state):
    X = pd.DataFrame(index=raw.index)

    drop = set(state.get("drop", []))

    X["TyreLife"] = pd.to_numeric(
        raw["TyreLife"], errors="coerce"
    )

    X["LapNumber"] = pd.to_numeric(
        raw["LapNumber"], errors="coerce"
    )

    if "lapfrac" not in drop:
        X["LapFrac"] = (
            raw["LapNumber"].astype(float)
            / raw["RaceLaps"].astype(float)
        )

    if "stint_fresh" not in drop:
        X["Stint"] = raw["Stint"].astype(float)
        X["Fresh"] = raw["FreshTyre"].astype(int)

    if "weather" not in drop:
        for c in WEATHER_COLS:
            X[c] = pd.to_numeric(raw[c], errors="coerce")

    if state["scope"] == "wetdry":
        X["WetLap"] = raw["WetLap"].astype(int)

    compound = (
        raw["Compound"].astype(str).str.upper().str.strip()
    )

    for comp in state["compounds"]:
        X["C_" + comp] = (compound == comp).astype(int)

    if state["team_mode"] == "onehot":
        teams = raw["Team"].map(canonical_team)

        for team in state["teams"]:
            X["T_" + team] = (teams == team).astype(int)

    elif state["team_mode"] == "qgap":
        X["TeamQGap"] = (
            pd.to_numeric(raw["TeamQGap"], errors="coerce")
            .fillna(state["qgap_median"])
        )

    return X


def parse_boolean(values, column_name):
    text = (
        values.astype("string")
        .str.strip()
        .str.lower()
    )

    true_values = ["true", "1", "yes", "y"]
    false_values = ["false", "0", "no", "n"]

    invalid = ~text.isin(true_values + false_values)

    if invalid.any():
        raise ValueError(
            f"{column_name} contains invalid boolean values."
        )

    return text.isin(true_values).astype(bool)


class LapTimePredictor:
    """Predict Formula 1 lap times in seconds."""

    def __init__(self, model, state, meta=None):
        self.model = model
        self.state = state
        self.meta = meta or {}

    @classmethod
    def load(cls, path):
        import joblib

        bundle = joblib.load(path)

        return cls(
            bundle["model"],
            bundle["state"],
            bundle.get("meta")
        )

    def _prepare(self, df):
        s = self.state
        d = df.copy().reset_index(drop=True)

        required = [
            "PoleTime",
            "Compound",
            "TyreLife",
            "LapNumber",
            "RaceLaps"
        ]

        missing = [
            c for c in required if c not in d.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required input columns: {missing}"
            )

        d["Compound"] = (
            d["Compound"]
            .astype(str)
            .str.upper()
            .str.strip()
        )

        invalid_compounds = sorted(
            set(d["Compound"]) - set(s["compounds"])
        )

        if invalid_compounds:
            raise ValueError(
                f"Unsupported compounds: {invalid_compounds}. "
                f"Supported compounds: {s['compounds']}"
            )

        numeric_cols = [
            "PoleTime",
            "TyreLife",
            "LapNumber",
            "RaceLaps"
        ]

        for c in numeric_cols:
            d[c] = pd.to_numeric(d[c], errors="raise")

            if not np.isfinite(d[c]).all():
                raise ValueError(f"{c} contains invalid values.")

        if not d["PoleTime"].between(30, 200).all():
            raise ValueError(
                "PoleTime must be in seconds, between 30 and 200."
            )

        if (d["TyreLife"] < 1).any():
            raise ValueError("TyreLife must be at least 1.")

        if (d["LapNumber"] < 1).any():
            raise ValueError("LapNumber must be at least 1.")

        if (d["RaceLaps"] < 1).any():
            raise ValueError("RaceLaps must be positive.")

        if (d["LapNumber"] > d["RaceLaps"]).any():
            raise ValueError(
                "LapNumber cannot exceed scheduled race distance."
            )

        if "Stint" not in d.columns:
            d["Stint"] = 1

        d["Stint"] = pd.to_numeric(
            d["Stint"], errors="raise"
        )

        if not np.isfinite(d["Stint"]).all():
            raise ValueError("Stint contains invalid values.")

        if (d["Stint"] < 1).any():
            raise ValueError("Stint must be at least 1.")

        if "FreshTyre" not in d.columns:
            d["FreshTyre"] = True

        d["FreshTyre"] = parse_boolean(
            d["FreshTyre"], "FreshTyre"
        )

        if (
            d["FreshTyre"]
            & (d["TyreLife"] > d["LapNumber"])
        ).any():
            raise ValueError(
                "Fresh tyres cannot be older than the race lap. "
                "Use FreshTyre=False for a previously used set."
            )

        filled_weather = []

        for c in WEATHER_COLS:
            if c not in d.columns:
                d[c] = np.nan

            d[c] = pd.to_numeric(
                d[c], errors="coerce"
            ).replace([np.inf, -np.inf], np.nan)

            if d[c].isna().any():
                filled_weather.append(c)

                d[c] = d[c].fillna(
                    s["weather_median"][c]
                )

            low, high = s["weather_range"][c]

            if ((d[c] < low) | (d[c] > high)).any():
                warnings.warn(
                    f"{c} is outside its training range. "
                    "Prediction may be unreliable."
                )

        if filled_weather:
            warnings.warn(
                f"Weather values missing for {filled_weather}. "
                "Training medians were used."
            )

        if "WetLap" not in d.columns:
            d["WetLap"] = False

        d["WetLap"] = parse_boolean(
            d["WetLap"], "WetLap"
        )

        if s["scope"] == "dry":
            if d["WetLap"].any():
                raise ValueError(
                    "This model supports dry conditions only."
                )

        if "Team" not in d.columns:
            d["Team"] = None

        d["Team"] = d["Team"].map(canonical_team)

        if s["team_mode"] == "onehot":
            unknown = (
                set(d["Team"].dropna()) - set(s["teams"])
            )

            if unknown:
                warnings.warn(
                    f"Unknown teams: {sorted(unknown)}. "
                    "Team-neutral encoding applied."
                )

        elif s["team_mode"] == "qgap":
            if "TeamQGap" not in d.columns:
                d["TeamQGap"] = np.nan

            d["TeamQGap"] = pd.to_numeric(
                d["TeamQGap"], errors="coerce"
            )

            
            team_reference = d["Team"].map(
                s["team_qgap_ref"]
            )

            # Warn when an explicitly supplied team is unknown.
            unknown_teams = (
                d["Team"].notna()
                & team_reference.isna()
            )

            if unknown_teams.any():
                warnings.warn(
                    f"Unknown teams: {sorted(d.loc[unknown_teams, 'Team'].unique().tolist())}. "
                    "Using team-neutral qualifying-gap fallback.",
                    UserWarning
                )

            d["TeamQGap"] = (
                d["TeamQGap"]
                .fillna(team_reference)
                .fillna(s["qgap_median"])
            )

            if not np.isfinite(d["TeamQGap"]).all():
                raise ValueError("Invalid TeamQGap values.")

        max_age = d["Compound"].map(s["max_age"])

        too_old = (
            d["TyreLife"] > max_age.fillna(np.inf)
        )

        if too_old.any():
            warnings.warn(
                "Some tyre ages exceed the training range. "
                "These predictions are extrapolations."
            )

        return d

    def predict_batch(self, df):
        d = self._prepare(df)

        X = build_features(d, self.state)

        X = X[self.state["features"]]

        predictions = self.model.predict(X)

        return to_seconds(
            predictions,
            d["PoleTime"].to_numpy(dtype=float),
            self.state["target"]
        )

    def predict_lap(
        self,
        pole_time,
        compound,
        tyre_age,
        lap_number,
        race_laps,
        stint=1,
        team=None,
        team_qgap=None,
        air_temp=None,
        track_temp=None,
        humidity=None,
        pressure=None,
        wind_speed=None,
        wet=False,
        fresh_tyre=True
    ):
        row = {
            "PoleTime": pole_time,
            "Compound": compound,
            "TyreLife": tyre_age,
            "LapNumber": lap_number,
            "RaceLaps": race_laps,
            "Stint": stint,
            "Team": team,
            "TeamQGap": team_qgap,
            "Weather_AirTemp": air_temp,
            "Weather_TrackTemp": track_temp,
            "Weather_Humidity": humidity,
            "Weather_Pressure": pressure,
            "Weather_WindSpeed": wind_speed,
            "WetLap": wet,
            "FreshTyre": fresh_tyre
        }

        return float(
            self.predict_batch(pd.DataFrame([row]))[0]
        )

    def predict_stint(
        self,
        pole_time,
        compound,
        n_laps,
        start_lap,
        race_laps,
        stint=1,
        start_tyre_age=1,
        fresh_tyre=True,
        **context
    ):
        if not isinstance(n_laps, (int, np.integer)):
            raise ValueError("n_laps must be an integer.")

        if n_laps < 1:
            raise ValueError("n_laps must be positive.")

        if start_lap < 1:
            raise ValueError("start_lap must be positive.")

        if start_lap + n_laps - 1 > race_laps:
            raise ValueError(
                "Stint extends beyond scheduled race distance."
            )

        frame = pd.DataFrame({
            "PoleTime": pole_time,
            "Compound": compound,
            "TyreLife": (
                start_tyre_age + np.arange(n_laps)
            ),
            "LapNumber": (
                start_lap + np.arange(n_laps)
            ),
            "RaceLaps": race_laps,
            "Stint": stint,
            "FreshTyre": fresh_tyre
        })

        for key, value in context.items():
            frame[key] = value

        return self.predict_batch(frame)
