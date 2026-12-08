"""Objective 3 — Genetic Algorithm pit-stop strategy optimisation.

This is a direct port of the GA notebook
(Objective3_GA_Strategy_LightGBM_X1_FINAL.ipynb, originally F1_PitWall_Intelligence_FINAL_FINAL_FINAL),
sections 6.11 – 6.36:

    6.11  strategy representation           -> COMPOUNDS, MIN/MAX_STINTS, MAX_TYRE_AGE
    6.14  validate_strategy / generate_random_strategy (refined versions)
    6.25  predict_hybrid_stint / evaluate_strategy_race_time
    6.27  fitness_function
    6.28  tournament_selection
    6.30  mutate_strategy (improved version)
    6.35  crossover (boundary-preserving, multi-circuit version)
    6.32  GA_CONFIG
    6.36  run_genetic_algorithm

The algorithm, constraints and maths are unchanged. The only changes are:

  * Notebook globals (gbm, predictor, fp_values, test_* variables) are passed in
    through the StrategyEngine instance instead of being read from the notebook
    namespace.
  * The FP_LongRunDeg lookup takes the circuit + year explicitly instead of
    inferring the circuit from the race distance (identical values for the
    notebook's 50/52/58-lap 2023 cases).
  * Optional scenario inputs with notebook defaults: team_qgap (default: the
    model's qgap_median, as in 6.25), deg_multiplier (default 1.0; the 1.5/2.0
    values come from notebook section 13) and the allowed compound set (default
    all three dry compounds).
  * Fitness and stint predictions are memoised. They are deterministic and do
    not consume random numbers, so the GA trajectory and results are identical
    to the notebook; the GA just finishes much faster.
"""

from __future__ import annotations

import random
import threading
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- 6.11 / 6.14
COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
MIN_STINTS = 2
MAX_STINTS = 4
MIN_PIT_STOPS = MIN_STINTS - 1
MAX_PIT_STOPS = MAX_STINTS - 1
MAX_TYRE_AGE = {"SOFT": 30, "MEDIUM": 40, "HARD": 45}
MIN_STINT_LENGTH = 5

# ---------------------------------------------------------------- 6.24 / 6.25
PIT_STOP_PENALTY_SCENARIOS = [15, 20, 25]
BASELINE_PIT_STOP_PENALTY = 20
GA_REFERENCE_YEAR = 2023
# degradation_function.py exports no TYPICAL table, so the notebook used its
# documented fallback (output of cell 6.25: "fallback reference scenario").
DEGRADATION_POSITION_START = 9.0

# ---------------------------------------------------------------- 6.32
GA_CONFIG = {
    "population_size": 30,
    "generations": 50,
    "crossover_rate": 0.80,
    "mutation_rate": 0.20,
    "tournament_size": 3,
    "elite_count": 2,
}

# Section 11.1 fixed one-stop baselines (even Medium -> Hard split).
FIXED_BASELINE_STRATEGIES = {
    "Saudi_Arabian_Grand_Prix": [("MEDIUM", 25), ("HARD", 25)],
    "British_Grand_Prix": [("MEDIUM", 26), ("HARD", 26)],
    "Abu_Dhabi_Grand_Prix": [("MEDIUM", 29), ("HARD", 29)],
}

# The notebook seeds Python's and NumPy's global RNGs. Requests are serialised
# so concurrent optimisations cannot interleave their random streams.
GA_LOCK = threading.Lock()


@dataclass
class RaceContext:
    grand_prix: str
    year: int
    race_laps: int
    pole_time: float
    weather: dict
    pit_stop_penalty: float = BASELINE_PIT_STOP_PENALTY
    position_start: float = DEGRADATION_POSITION_START
    team_qgap: float | None = None
    deg_multiplier: float = 1.0
    compounds: list = field(default_factory=lambda: list(COMPOUNDS))
    # Team-specific mode (dashboard): extra seconds per lap of tyre age vs the field, estimated from the team's /
    # driver's real stints in other races (team_factors.py). 0.0 = the notebook's team-neutral evaluator.
    team_wear_delta: float = 0.0

    def key(self):
        w = self.weather
        return (
            self.grand_prix, self.year, self.race_laps, float(self.pole_time),
            float(w["air_temp"]), float(w["track_temp"]), float(w["humidity"]),
            float(w["pressure"]), float(w["wind_speed"]), float(self.pit_stop_penalty),
            float(self.position_start), self.team_qgap, float(self.deg_multiplier),
            tuple(self.compounds), float(self.team_wear_delta),
        )


class StrategyEngine:
    def __init__(self, models: dict):
        self.gbm = models["gbm"]
        self.predictor = models["predictor"]
        # v1: the original degradation_curve(); v2: the v2 rate model (adds circuit + track temp).
        self.deg_curve = models["deg_curve"]
        self.version = models.get("version", "v1")
        self.fp_values = models["fp_values"]
        self._fitness_cache: dict = {}
        self._stint_cache: dict = {}

    # ------------------------------------------------------------ 6.14
    @staticmethod
    def validate_strategy(strategy, race_laps, compounds=COMPOUNDS):
        """Validate a candidate race strategy: list of (compound, stint_laps)."""
        if not MIN_STINTS <= len(strategy) <= MAX_STINTS:
            return False, "Invalid number of stints."

        total_laps = 0
        used_compounds = set()

        for compound, stint_laps in strategy:
            if compound not in compounds:
                return False, f"Unsupported compound: {compound}"
            if not isinstance(stint_laps, (int, np.integer)):
                return False, "Stint length must be an integer."
            if stint_laps < MIN_STINT_LENGTH:
                return False, f"Stint is shorter than {MIN_STINT_LENGTH} laps."
            if stint_laps > MAX_TYRE_AGE[compound]:
                return False, (
                    f"{compound} stint exceeds its maximum "
                    f"supported age of {MAX_TYRE_AGE[compound]} laps."
                )
            total_laps += stint_laps
            used_compounds.add(compound)

        if total_laps != race_laps:
            return False, f"Strategy covers {total_laps} laps, but race distance is {race_laps}."

        if len(used_compounds) < 2:
            return False, "Strategy must use at least two compounds."

        return True, "Strategy is valid."

    def generate_random_strategy(self, race_laps, compounds=COMPOUNDS):
        """Generate a valid random strategy (notebook 6.14)."""
        for _ in range(1000):
            n_stints = np.random.randint(MIN_STINTS, MAX_STINTS + 1)
            if race_laps < n_stints * MIN_STINT_LENGTH:
                continue
            remaining_laps = race_laps - (n_stints * MIN_STINT_LENGTH)
            extra_laps = np.random.multinomial(remaining_laps, np.ones(n_stints) / n_stints)
            stint_lengths = (extra_laps + MIN_STINT_LENGTH).tolist()

            strategy = []
            for stint_laps in stint_lengths:
                eligible_compounds = [c for c in compounds if stint_laps <= MAX_TYRE_AGE[c]]
                if not eligible_compounds:
                    break
                compound = str(np.random.choice(eligible_compounds))
                strategy.append((compound, int(stint_laps)))

            if len(strategy) == n_stints:
                is_valid, _ = self.validate_strategy(strategy, race_laps, compounds)
                if is_valid:
                    return strategy

        raise RuntimeError("Could not generate a valid strategy. Review the optimization constraints.")

    # ------------------------------------------------------------ 6.25
    def get_fp_long_run_deg(self, grand_prix, year=GA_REFERENCE_YEAR):
        matched = self.fp_values.loc[
            (self.fp_values["GrandPrix"] == grand_prix) & (self.fp_values["Year"] == year),
            "FP_LongRunDeg",
        ]
        if matched.empty or pd.isna(matched.iloc[0]):
            raise ValueError(f"Missing FP_LongRunDeg for {grand_prix}, {year}.")
        return float(matched.iloc[0])

    def _xgb_age_one_table(self, compound, race_laps, pole_time, weather, qgap):
        key = ("xgb", compound, int(race_laps), float(pole_time),
               tuple(float(weather[k]) for k in ("air_temp", "track_temp", "humidity", "pressure", "wind_speed")),
               float(qgap))
        if key not in self._stint_cache:
            if "Stint" in self.predictor.state["features"]:
                raise RuntimeError("Stint is a model feature; per-race XGBoost batching is not valid.")
            frame = pd.DataFrame({
                "PoleTime": float(pole_time),
                "Compound": compound,
                "TyreLife": 1,
                "LapNumber": np.arange(1, int(race_laps) + 1, dtype=int),
                "RaceLaps": int(race_laps),
                "Stint": 1,
                "FreshTyre": True,
                "TeamQGap": qgap,
                "Weather_AirTemp": weather["air_temp"],
                "Weather_TrackTemp": weather["track_temp"],
                "Weather_Humidity": weather["humidity"],
                "Weather_Pressure": weather["pressure"],
                "Weather_WindSpeed": weather["wind_speed"],
            })
            self._stint_cache[key] = np.asarray(self.predictor.predict_batch(frame), dtype=float)
        return self._stint_cache[key]

    def predict_hybrid_stint(self, compound, stint_length, start_lap, race_laps, stint_number,
                             pole_time, weather, fp_long_run_deg,
                             position_start=DEGRADATION_POSITION_START,
                             team_qgap=None, deg_multiplier=1.0, grand_prix=None, team_wear_delta=0.0):
        """XGBoost age-one lap baseline + LightGBM within-stint degradation increment."""
        if stint_length > 45:
            raise ValueError("LightGBM degradation curves are evaluated only through tyre age 45.")

        cache_key = (compound, int(stint_length), int(start_lap), int(race_laps), int(stint_number),
                     float(pole_time), tuple(float(weather[k]) for k in
                                             ("air_temp", "track_temp", "humidity", "pressure", "wind_speed")),
                     float(fp_long_run_deg), float(position_start), team_qgap, float(deg_multiplier), grand_prix,
                     float(team_wear_delta))
        if cache_key in self._stint_cache:
            return self._stint_cache[cache_key]

        lap_numbers = np.arange(start_lap, start_lap + stint_length, dtype=int)
        qgap = self.predictor.state["qgap_median"] if team_qgap is None else float(team_qgap)

        # XGBoost is queried at TyreLife=1 for each race lap (notebook 6.25). The
        # rows are independent and the trained feature set does not include
        # Stint, so the whole race is predicted once per compound and sliced.
        table = self._xgb_age_one_table(compound, race_laps, pole_time, weather, qgap)
        xgb_age_one_lap_times = table[lap_numbers - 1]

        mean_race_progress = float(np.mean(lap_numbers) / race_laps)
        degradation_curve_values = self.deg_curve(
            compound=compound,
            fp=fp_long_run_deg,
            position_start=float(position_start),
            race_progress=mean_race_progress,
            fresh_tyre=1,
            max_tyre_life=stint_length,
            weather=weather,
            grand_prix=grand_prix,
        )
        degradation_values = np.asarray(
            degradation_curve_values.loc[np.arange(1, stint_length + 1)], dtype=float
        )
        degradation_increment = (degradation_values - degradation_values[0]) * float(deg_multiplier)
        if team_wear_delta:   # team-specific mode only; zero at tyre age 1, like the LightGBM increment
            degradation_increment = degradation_increment + float(team_wear_delta) * np.arange(stint_length)
        hybrid_lap_times = xgb_age_one_lap_times + degradation_increment

        result = {
            "LapNumbers": lap_numbers,
            "XGBoostAgeOneLapTimes": xgb_age_one_lap_times,
            "LightGBMDegDelta": degradation_values,
            "LightGBMDegIncrement": degradation_increment,
            "HybridLapTimes": hybrid_lap_times,
            "MeanRaceProgress": mean_race_progress,
        }
        self._stint_cache[cache_key] = result
        return result

    def evaluate_strategy_race_time(self, strategy, ctx: RaceContext, pit_stop_penalty=None):
        """Evaluate a strategy using both predictive models and a pit-loss assumption."""
        penalty = ctx.pit_stop_penalty if pit_stop_penalty is None else pit_stop_penalty
        is_valid, validation_message = self.validate_strategy(strategy, ctx.race_laps, ctx.compounds)
        if not is_valid:
            raise ValueError(f"Invalid strategy supplied: {validation_message}")

        fp_long_run_deg = self.get_fp_long_run_deg(ctx.grand_prix, ctx.year)
        total_predicted_racing_time = 0.0
        current_lap = 1
        stint_details = []
        laps = []

        for stint_number, (compound, stint_length) in enumerate(strategy, start=1):
            hybrid = self.predict_hybrid_stint(
                compound=compound, stint_length=stint_length, start_lap=current_lap,
                race_laps=ctx.race_laps, stint_number=stint_number, pole_time=ctx.pole_time,
                weather=ctx.weather, fp_long_run_deg=fp_long_run_deg,
                position_start=ctx.position_start, team_qgap=ctx.team_qgap,
                deg_multiplier=ctx.deg_multiplier, grand_prix=ctx.grand_prix, team_wear_delta=ctx.team_wear_delta,
            )
            stint_time = float(np.sum(hybrid["HybridLapTimes"]))
            total_predicted_racing_time += stint_time
            stint_details.append({
                "Stint": stint_number,
                "Compound": compound,
                "StartLap": current_lap,
                "EndLap": current_lap + stint_length - 1,
                "StintLength": stint_length,
                "XGBoostAgeOneBaseline": float(np.sum(hybrid["XGBoostAgeOneLapTimes"])),
                "LightGBMDegIncrement": float(np.sum(hybrid["LightGBMDegIncrement"])),
                "HybridStintTime": stint_time,
                "MeanRaceProgress": hybrid["MeanRaceProgress"],
            })
            for i, lap in enumerate(hybrid["LapNumbers"]):
                laps.append({
                    "Lap": int(lap), "Stint": stint_number, "Compound": compound, "TyreAge": i + 1,
                    "XGBoostAgeOne": float(hybrid["XGBoostAgeOneLapTimes"][i]),
                    "LightGBMIncrement": float(hybrid["LightGBMDegIncrement"][i]),
                    "Hybrid": float(hybrid["HybridLapTimes"][i]),
                })
            current_lap += stint_length

        number_of_pit_stops = len(strategy) - 1
        total_pit_penalty = number_of_pit_stops * float(penalty)
        return {
            "PredictedRacingTime": total_predicted_racing_time,
            "NumberOfPitStops": number_of_pit_stops,
            "PitStopPenaltyPerStop": float(penalty),
            "TotalPitPenalty": total_pit_penalty,
            "EstimatedRaceTime": total_predicted_racing_time + total_pit_penalty,
            "FP_LongRunDeg": fp_long_run_deg,
            "DegradationPositionStartAssumption": float(ctx.position_start),
            "StintDetails": stint_details,
            "Laps": laps,
            "IntegrationMethod": "XGBoost age-one lap baseline + LightGBM within-stint degradation increment",
        }

    # ------------------------------------------------------------ 6.27
    def fitness_function(self, strategy, ctx: RaceContext):
        """Estimated total race time; lower is better; invalid -> inf."""
        key = (ctx.key(), tuple((c, int(n)) for c, n in strategy))
        if key in self._fitness_cache:
            return self._fitness_cache[key]
        is_valid, _ = self.validate_strategy(strategy, ctx.race_laps, ctx.compounds)
        if not is_valid:
            value = float("inf")
        else:
            try:
                value = self.evaluate_strategy_race_time(strategy, ctx)["EstimatedRaceTime"]
            except (ValueError, TypeError, KeyError):
                value = float("inf")
        self._fitness_cache[key] = value
        return value

    # ------------------------------------------------------------ 6.28
    def tournament_selection(self, population, ctx: RaceContext, tournament_size=3):
        tournament_size = min(tournament_size, len(population))
        tournament = random.sample(population, tournament_size)
        tournament_fitness = [self.fitness_function(c, ctx) for c in tournament]
        return tournament[np.argmin(tournament_fitness)]

    # ------------------------------------------------------------ 6.30
    def mutate_strategy(self, strategy, race_laps, mutation_rate=0.20, max_attempts=50,
                        max_shift=5, compounds=COMPOUNDS):
        original_strategy = [(c, int(n)) for c, n in strategy]
        if random.random() >= mutation_rate:
            return original_strategy

        for _ in range(max_attempts):
            candidate = original_strategy.copy()
            mutation_kind = random.choice(["compound", "length"])

            if mutation_kind == "compound":
                i = random.randrange(len(candidate))
                current_compound, stint_length = candidate[i]
                alternatives = [c for c in compounds if c != current_compound]
                random.shuffle(alternatives)
                for new_compound in alternatives:
                    trial = candidate.copy()
                    trial[i] = (new_compound, stint_length)
                    if self.validate_strategy(trial, race_laps, compounds)[0]:
                        return trial

            elif len(candidate) >= 2:
                i = random.randrange(len(candidate) - 1)
                c1, n1 = candidate[i]
                c2, n2 = candidate[i + 1]
                shift = random.randint(1, max_shift)
                if random.random() < 0.5:
                    shift = -shift
                trial = candidate.copy()
                trial[i] = (c1, n1 + shift)
                trial[i + 1] = (c2, n2 - shift)
                if self.validate_strategy(trial, race_laps, compounds)[0]:
                    return trial

        if not self.validate_strategy(original_strategy, race_laps, compounds)[0]:
            raise ValueError("mutate_strategy received an invalid parent strategy.")
        return original_strategy

    # ------------------------------------------------------------ 6.35
    def crossover(self, parent1, parent2, ctx: RaceContext, max_attempts=100):
        race_laps = ctx.race_laps

        def expand_strategy(strategy):
            lap_compounds, boundaries, cumulative = [], set(), 0
            for compound, length in strategy:
                if int(length) < 1:
                    raise ValueError("Stint lengths must be positive.")
                lap_compounds.extend([compound] * int(length))
                cumulative += int(length)
                if cumulative < race_laps:
                    boundaries.add(cumulative)
            if len(lap_compounds) != race_laps:
                raise ValueError("Parent strategy does not match race distance.")
            return lap_compounds, boundaries

        p1_laps, p1_boundaries = expand_strategy(parent1)
        p2_laps, p2_boundaries = expand_strategy(parent2)

        for _ in range(max_attempts):
            cut = random.randint(1, race_laps - 1)
            child_laps = p1_laps[:cut] + p2_laps[cut:]
            child_boundaries = (
                {b for b in p1_boundaries if b < cut} | {cut} | {b for b in p2_boundaries if b > cut}
            )
            boundaries = [0] + sorted(child_boundaries) + [race_laps]
            child = []
            for left, right in zip(boundaries[:-1], boundaries[1:]):
                segment = child_laps[left:right]
                if not segment:
                    continue
                child.append((segment[0], len(segment)))
            if self.validate_strategy(child, race_laps, ctx.compounds)[0]:
                return child

        f1 = self.fitness_function(parent1, ctx)
        f2 = self.fitness_function(parent2, ctx)
        return parent1.copy() if f1 <= f2 else parent2.copy()

    # ------------------------------------------------------------ 6.36
    def run_genetic_algorithm(self, initial_population, ctx: RaceContext, config=GA_CONFIG):
        population = [s.copy() for s in initial_population]
        history = []
        fitness_values = [self.fitness_function(s, ctx) for s in population]
        best_index = int(np.argmin(fitness_values))
        history.append({"Generation": 0, "BestFitness": fitness_values[best_index],
                        "MeanFitness": float(np.mean(fitness_values)),
                        "BestStrategy": population[best_index]})

        for generation in range(1, config["generations"] + 1):
            ranked_indices = np.argsort(fitness_values)
            new_population = [population[i].copy() for i in ranked_indices[:config["elite_count"]]]

            while len(new_population) < config["population_size"]:
                parent1 = self.tournament_selection(population, ctx, config["tournament_size"])
                parent2 = self.tournament_selection(population, ctx, config["tournament_size"])

                if random.random() < config["crossover_rate"]:
                    child = self.crossover(parent1, parent2, ctx)
                else:
                    child = parent1.copy()

                child = self.mutate_strategy(child, ctx.race_laps, mutation_rate=config["mutation_rate"],
                                             compounds=ctx.compounds)

                if self.validate_strategy(child, ctx.race_laps, ctx.compounds)[0]:
                    new_population.append(child)
                else:
                    new_population.append(parent1.copy())

            population = new_population
            fitness_values = [self.fitness_function(s, ctx) for s in population]
            best_index = int(np.argmin(fitness_values))
            history.append({"Generation": generation, "BestFitness": fitness_values[best_index],
                            "MeanFitness": float(np.mean(fitness_values)),
                            "BestStrategy": population[best_index]})

        best_index = int(np.argmin(fitness_values))
        return population[best_index], fitness_values[best_index], population, fitness_values, history

    # ------------------------------------------------------------ v2 additions
    def enumerate_strategies(self, ctx: RaceContext, max_stops=2):
        """Every valid strategy with 1..max_stops stops under the notebook's constraints."""
        import itertools
        n, comps, out = ctx.race_laps, ctx.compounds, []

        def splits(total, parts):
            if parts == 1:
                if MIN_STINT_LENGTH <= total:
                    yield (total,)
                return
            for first in range(MIN_STINT_LENGTH, total - MIN_STINT_LENGTH * (parts - 1) + 1):
                for rest in splits(total - first, parts - 1):
                    yield (first,) + rest

        for stints in range(2, max_stops + 2):
            for lengths in splits(n, stints):
                for combo in itertools.product(comps, repeat=stints):
                    s = list(zip(combo, (int(x) for x in lengths)))
                    if self.validate_strategy(s, n, comps)[0]:
                        out.append(s)
        return out

    def exhaustive_best(self, ctx: RaceContext, max_stops=2):
        """Global optimum over all 1..max_stops-stop strategies (used to verify the GA)."""
        best, best_f, count = None, float("inf"), 0
        for s in self.enumerate_strategies(ctx, max_stops):
            f = self.fitness_function(s, ctx)
            count += 1
            if f < best_f:
                best, best_f = s, f
        return best, best_f, count

    def local_search(self, strategy, ctx: RaceContext, max_shift=3):
        """Memetic refinement of the GA winner: repeatedly try every single pit-lap shift
        (+-1..max_shift laps between adjacent stints) and every single compound change;
        keep the best improvement until none is left. Deterministic and RNG-free."""
        cur, cur_f = [(c, int(n)) for c, n in strategy], self.fitness_function(strategy, ctx)
        steps = 0
        while True:
            best_move, best_f = None, cur_f
            for i in range(len(cur) - 1):
                for d in range(-max_shift, max_shift + 1):
                    if d == 0:
                        continue
                    t = cur.copy()
                    t[i], t[i + 1] = (t[i][0], t[i][1] + d), (t[i + 1][0], t[i + 1][1] - d)
                    f = self.fitness_function(t, ctx)
                    if f < best_f - 1e-9:
                        best_move, best_f = t, f
            for i in range(len(cur)):
                for c in ctx.compounds:
                    if c == cur[i][0]:
                        continue
                    t = cur.copy()
                    t[i] = (c, t[i][1])
                    f = self.fitness_function(t, ctx)
                    if f < best_f - 1e-9:
                        best_move, best_f = t, f
            if best_move is None:
                return cur, cur_f, steps
            cur, cur_f, steps = best_move, best_f, steps + 1

    # ------------------------------------------------------------ driver
    def optimise(self, ctx: RaceContext, config=None, seed=42):
        """Seed -> initial population -> GA, as in notebook cells 6.43 / 6.49."""
        config = {**GA_CONFIG, **(config or {})}
        with GA_LOCK, warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            random.seed(seed)
            np.random.seed(seed)
            initial = [self.generate_random_strategy(ctx.race_laps, ctx.compounds)
                       for _ in range(config["population_size"])]
            initial_best = min(self.fitness_function(s, ctx) for s in initial)
            best, best_fit, population, fitness, history = self.run_genetic_algorithm(initial, ctx, config)
        return {
            "best_strategy": best,
            "best_fitness": best_fit,
            "initial_best_fitness": initial_best,
            "population": population,
            "fitness": fitness,
            "history": history,
            "config": config,
            "seed": seed,
            "warnings": sorted({str(w.message) for w in caught}),
        }
