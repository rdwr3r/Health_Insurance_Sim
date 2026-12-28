# =============================================================================
# Copyright (C) 2025 W. Beau Griffith
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.
# =============================================================================

# Version 3.0.0
#
# Changes from 2.0.0 (the Excel input format is unchanged):
#   * Events are stored as a sparse list and the cost engine is vectorised
#     across simulations, replacing the per-cell xarray loop. xarray is no
#     longer a dependency.
#   * Family deductible accrues deductible-qualifying spend only (was OOP spend).
#   * Family deductible / OOP totals update event by event (were a day behind).
#   * Deductible credit for an event is limited to what was paid after OOP caps.
#   * Negative premiums are no longer tax-adjusted (matches the printed message).
#   * Fixed events are kept separately from random events, so clearing them
#     cannot delete a random event and run_simulation() no longer wipes them.
#   * Optional: aggregate (non-embedded) family deductible per plan, FICA savings
#     on HSA contributions, lognormal cost variability per event type.
#   * Reports: percentiles, paired plan differences, expected regret, paired-difference plot.
#   * Leap years, numpy Generator seeding, quiet parsing.

import calendar
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

# Below this many (simulation x event-slot) cells, run_cost_analysis(n_jobs=None)
# runs serially because starting worker processes costs more than the work itself.
PARALLEL_AUTO_THRESHOLD = 20_000_000

# Fixed categorical palette. A plan's colour follows its position in the input
# sheet, so plotting a subset of plans never repaints the ones that remain.
PLAN_COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600',
               '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
INK = '#191919'
INK_SECONDARY = '#666666'


@dataclass
class PackedEvents:
    """
    Every simulated event, sorted by (day, family member, event) within each
    simulation and padded to a rectangular (n_simulations, max_events) layout.
    Padding slots have valid == False.
    """
    day: np.ndarray            # (S, K) day index, 0-based
    member: np.ndarray         # (S, K) family member index
    event: np.ndarray          # (S, K) event index
    amount: np.ndarray         # (S, K) billed amount for this occurrence
    valid: np.ndarray          # (S, K) bool
    month_of_day: np.ndarray   # (n_days,) month index 0-11
    event_names: List[str]
    family_members: List[str]

    @property
    def n_simulations(self) -> int:
        return self.day.shape[0]


@dataclass
class PlanResults:
    """Costs for one plan across all simulations."""
    event_costs: np.ndarray        # (S, K) patient cost of each event
    medical_by_member: np.ndarray  # (S, M) yearly medical cost per family member
    monthly_medical: np.ndarray    # (S, 12)
    monthly_premium: np.ndarray    # (12,) premium net of HSA tax benefit

    @property
    def monthly_total(self) -> np.ndarray:
        """(S, 12) medical + premium per month."""
        return self.monthly_medical + self.monthly_premium[None, :]

    @property
    def yearly_medical(self) -> np.ndarray:
        return self.monthly_medical.sum(axis=1)

    @property
    def yearly_total(self) -> np.ndarray:
        return self.yearly_medical + self.monthly_premium.sum()


@dataclass
class PlanParameters:
    """
    Represents an insurance plan's parameters and cost calculation rules.

    Attributes:
        name: Plan identifier
        premium: Annual premium cost (after tax adjustment)
        deductible_individual: Individual deductible amount
        max_oop_individual: Individual out-of-pocket maximum
        deductible_family: Family deductible amount
        max_oop_family: Family out-of-pocket maximum
        event_coverage: Dictionary mapping event names to their coverage values
                       (<= 1 for coinsurance, > 1 for copay)
        hsa_eligible: Whether the HSA tax benefit applies
        embedded_deductible: True (default) if one member can satisfy the
                       individual deductible on their own. False for an
                       aggregate family deductible, where only the family
                       deductible counts. Individual OOP maximum applies
                       either way.
    """
    name: str
    premium: float
    deductible_individual: float
    max_oop_individual: float
    deductible_family: float
    max_oop_family: float
    event_coverage: Dict[str, float]
    hsa_eligible: bool = False
    embedded_deductible: bool = True
    cost_results: Optional[PlanResults] = field(default=None, repr=False, compare=False)

    def calculate_costs(self,
                        events: PackedEvents,
                        hsa_contribution: float = 0,
                        tax_rate: float = 0,
                        hsa_fica_rate: float = 0) -> PlanResults:
        """
        Calculate costs for every event in every simulation under this plan.

        Works through the k-th event of all simulations at once. Each event is
        split at the deductible threshold (100% patient responsibility below it,
        coinsurance above it), copays bypass the deductible, and both
        out-of-pocket maximums cap the result. Running totals update after
        every event, so two events on the same day see each other.
        """
        S, K = events.day.shape
        M = len(events.family_members)
        rows = np.arange(S)

        coverage = np.array([self.event_coverage.get(name, np.nan) for name in events.event_names],
                            dtype=float)
        used = np.unique(events.event[events.valid])
        missing = [events.event_names[i] for i in used if np.isnan(coverage[i])]
        if missing:
            raise ValueError(f"Plan '{self.name}' has no coverage value for: {missing}")
        coverage = np.nan_to_num(coverage)

        ind_deductible = np.zeros((S, M))
        ind_oop = np.zeros((S, M))
        fam_deductible = np.zeros(S)
        fam_oop = np.zeros(S)
        event_costs = np.zeros((S, K))

        for k in range(K):
            active = events.valid[:, k]
            member = events.member[:, k]
            base_cost = events.amount[:, k]
            cov = coverage[events.event[:, k]]
            is_copay = cov > 1

            # Remaining deductible is zero once the controlling deductible is met
            remaining_deductible = np.maximum(0, self.deductible_family - fam_deductible)
            if self.embedded_deductible:
                remaining_deductible = np.minimum(
                    remaining_deductible,
                    np.maximum(0, self.deductible_individual - ind_deductible[rows, member]))

            # Coinsurance events: pre-deductible part at 100%, the rest at the coinsurance rate.
            # Copay events: fixed cost, nothing counts toward the deductible.
            pre_deductible = np.where(is_copay, 0.0, np.minimum(base_cost, remaining_deductible))
            cost = np.where(is_copay, cov, pre_deductible + (base_cost - pre_deductible) * cov)

            # Out-of-pocket maximums: individual first, then family
            cost = np.minimum(cost, np.maximum(0, self.max_oop_individual - ind_oop[rows, member]))
            cost = np.minimum(cost, np.maximum(0, self.max_oop_family - fam_oop))

            cost = np.where(active, cost, 0.0)
            # Deductible credit cannot exceed what the patient actually paid after the caps
            pre_deductible = np.where(active, np.minimum(pre_deductible, cost), 0.0)

            event_costs[:, k] = cost
            ind_deductible[rows, member] += pre_deductible
            fam_deductible += pre_deductible
            ind_oop[rows, member] += cost
            fam_oop += cost

        # Roll event costs up by family member and by month
        sim_idx = np.repeat(rows, K)
        flat_cost = event_costs.ravel()
        medical_by_member = np.bincount(sim_idx * M + events.member.ravel(),
                                        weights=flat_cost, minlength=S * M).reshape(S, M)
        month = events.month_of_day[np.where(events.valid, events.day, 0)].ravel()
        monthly_medical = np.bincount(sim_idx * 12 + month,
                                      weights=flat_cost, minlength=S * 12).reshape(S, 12)

        # Premium is charged monthly; HSA-eligible plans get the monthly tax benefit
        monthly_cost = self.premium / 12
        if self.hsa_eligible and hsa_contribution > 0:
            monthly_cost -= hsa_contribution * (tax_rate + hsa_fica_rate) / 12
        monthly_premium = np.full(12, monthly_cost)

        self.cost_results = PlanResults(event_costs, medical_by_member, monthly_medical, monthly_premium)
        return self.cost_results


def _process_single_plan(plan: PlanParameters, events: PackedEvents, hsa_contribution: float,
                         tax_rate: float, hsa_fica_rate: float):
    """Module-level so joblib can ship it to a worker process."""
    return plan.name, plan.calculate_costs(events, hsa_contribution, tax_rate, hsa_fica_rate)


class HealthSimulation:
    """
    Monte Carlo simulation of healthcare events for a family, and of what those
    events cost under each insurance plan in the input workbook.

    Typical use:
        sim = HealthSimulation("Health_Monte_Carlo_Input.xlsx")
        sim.initialize_simulation(5000)
        sim.run_simulation(seed=1)
        sim.run_cost_analysis()
        sim.print_cost_summaries()
        sim.print_plan_comparison()
    """

    def __init__(self, excel_path: str, verbose: bool = False, hsa_fica_rate: float = 0.0):
        """
        Args:
            excel_path: Path to Excel file containing simulation parameters
            verbose: Print the step-by-step parsing trace
            hsa_fica_rate: Extra tax saved on HSA contributions made through
                           payroll (e.g. 0.0765). Default 0 reproduces v2.
        """
        self.verbose = verbose
        self.hsa_fica_rate = hsa_fica_rate
        self.raw_data = pd.read_excel(excel_path)

        # Family members are the quoted names in the headers from column C onward
        self.family_members = []
        for header in self.raw_data.columns[2:]:
            if not (isinstance(header, str) and '"' in header) or header.startswith('Unnamed'):
                break
            self.family_members.append(header.split('"')[1])
        if not self.family_members:
            raise ValueError('No family member columns found. Expected headers like: Member "Name" Average')
        self.n_family_members = len(self.family_members)

        self.tax_rate = float(self._labelled_value("Effective Tax Rate"))
        self.hsa_contribution = float(self._labelled_value("HSA Contribution"))

        self.events_df = self._extract_events()
        self.plans = self._extract_plans()

        self.n_simulations = None
        self.year = None
        self.dates = None
        self.n_days = None
        self.applied_fixed_events = []
        self._random_events = None   # dict of flat arrays: sim, day, member, event, multiplier
        self._packed = None          # cached PackedEvents
        self._cost_cv = {}           # event name -> coefficient of variation

        print(f"Loaded {self.n_family_members} family members, {len(self.events_df)} event types, "
              f"{len(self.plans)} plans: {list(self.plans.keys())}")

    # ------------------------------------------------------------------ parsing

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message)

    def _labelled_value(self, label: str):
        matches = self.raw_data[self.raw_data.iloc[:, 0] == label].index
        if len(matches) == 0:
            raise ValueError(f"Could not find '{label}' in column A.")
        return self.raw_data.iloc[matches[0], 1]

    def _events_end(self) -> int:
        """Row index of the first empty cell in column A (end of the event table)."""
        empty = self.raw_data[self.raw_data.iloc[:, 0].isna()].index
        return empty[0] if len(empty) else len(self.raw_data)

    def _extract_events(self) -> pd.DataFrame:
        """
        Extract event names, raw costs and each member's annual frequency.

        Returns:
            DataFrame with columns event, raw_cost, and per member
            "<name>_annual" and "<name>_daily_prob" (annual / 365, informational;
            the simulation divides by the actual number of days in the year).
        """
        source = self.raw_data.iloc[:self._events_end()].dropna(subset=['Issue'])
        events_df = pd.DataFrame({
            'event': source['Issue'].values,
            'raw_cost': pd.to_numeric(source['Raw Cost'], errors='coerce').values,
        })
        if events_df['raw_cost'].isna().any():
            bad = list(events_df.loc[events_df['raw_cost'].isna(), 'event'])
            raise ValueError(f"Non-numeric Raw Cost for: {bad}")
        if events_df['event'].duplicated().any():
            raise ValueError(f"Duplicate event names: {list(events_df['event'][events_df['event'].duplicated()])}")

        for offset, member in enumerate(self.family_members):
            annual = pd.to_numeric(source.iloc[:, 2 + offset], errors='coerce').fillna(0).values
            events_df[f"{member}_annual"] = annual
            events_df[f"{member}_daily_prob"] = annual / 365.0
        return events_df

    def _extract_plans(self) -> Dict[str, PlanParameters]:
        """
        Extract insurance plan parameters. A plan column is any column to the
        right of the family member columns that has a real header and a numeric
        value in the "Premium (Annual)" row. The five rows below the premium are
        individual deductible, individual OOP max, family deductible, family OOP
        max and HSA eligibility.
        """
        premium_row = None
        for col in range(self.raw_data.shape[1]):
            matches = self.raw_data[self.raw_data.iloc[:, col] == "Premium (Annual)"].index
            if len(matches) > 0:
                premium_row = matches[0]
                self._log(f"Found 'Premium (Annual)' at row {premium_row}, column {col}")
                break
        if premium_row is None:
            raise ValueError("Could not find 'Premium (Annual)'. Please check Excel file structure.")

        events_end = self._events_end()
        plans = {}

        for col_idx in range(2 + self.n_family_members, self.raw_data.shape[1]):
            plan_name = self.raw_data.columns[col_idx]
            if not isinstance(plan_name, str) or plan_name == '' or plan_name.startswith('Unnamed'):
                continue
            raw_premium = pd.to_numeric(self.raw_data.iloc[premium_row, col_idx], errors='coerce')
            if pd.isna(raw_premium):
                self._log(f"Skipping column '{plan_name}': premium is not numeric")
                continue

            # Premiums are paid pre-tax. A negative premium is taken as already net of tax.
            effective_premium = raw_premium * (1 - self.tax_rate) if raw_premium > 0 else raw_premium

            parameters = [pd.to_numeric(self.raw_data.iloc[premium_row + i, col_idx], errors='coerce')
                          for i in range(1, 5)]
            if any(pd.isna(value) for value in parameters):
                print(f"WARNING: plan '{plan_name}' skipped: non-numeric deductible or OOP maximum.")
                continue

            hsa_cell = self.raw_data.iloc[premium_row + 5, col_idx]
            hsa_eligible = isinstance(hsa_cell, str) and hsa_cell.strip().upper() == 'YES'

            event_coverage = {}
            for row_idx in range(events_end):
                event_name = self.raw_data.iloc[row_idx, 0]
                value = pd.to_numeric(self.raw_data.iloc[row_idx, col_idx], errors='coerce')
                if pd.isna(event_name):
                    continue
                if pd.isna(value):
                    print(f"WARNING: plan '{plan_name}' has no numeric coverage for '{event_name}'.")
                    continue
                event_coverage[event_name] = float(value)

            plans[plan_name] = PlanParameters(
                name=plan_name,
                premium=float(effective_premium),
                deductible_individual=float(parameters[0]),
                max_oop_individual=float(parameters[1]),
                deductible_family=float(parameters[2]),
                max_oop_family=float(parameters[3]),
                event_coverage=event_coverage,
                hsa_eligible=hsa_eligible,
            )
            self._log(f"Plan '{plan_name}': premium ${raw_premium:,.2f} -> ${effective_premium:,.2f} effective, "
                      f"deductible {parameters[0]:,.0f}/{parameters[2]:,.0f}, "
                      f"OOP max {parameters[1]:,.0f}/{parameters[3]:,.0f}, HSA eligible: {hsa_eligible}")

        if not plans:
            raise ValueError("No valid plan columns found. Check spreadsheet structure and data.")
        return plans

    # --------------------------------------------------------------- simulation

    def initialize_simulation(self, n_simulations: int, year: Optional[int] = None):
        """
        Set the number of simulations and the year to simulate.
        Leap years get 366 days. Clears any previous simulation and fixed events.

        Args:
            n_simulations: Number of simulation runs to perform
            year: Year to simulate (defaults to current year)
        """
        if year is None:
            year = datetime.now().year
        self.year = year
        self.n_simulations = int(n_simulations)
        self.n_days = 366 if calendar.isleap(year) else 365
        self.dates = [datetime(year, 1, 1) + timedelta(days=x) for x in range(self.n_days)]
        self._month_of_day = np.array([d.month - 1 for d in self.dates])
        self._random_events = None
        self.applied_fixed_events = []
        self._invalidate()

    def _invalidate(self) -> None:
        """Events changed: drop the packed cache and any cost results built on it."""
        self._packed = None
        for plan in self.plans.values():
            plan.cost_results = None

    def set_cost_variability(self, event_type: str, cv: float) -> None:
        """
        Make the billed amount of an event type random instead of fixed:
        lognormal with mean equal to the sheet's Raw Cost and the given
        coefficient of variation (std / mean). cv=0 restores the fixed cost.
        Applies to randomly generated events from the next run_simulation();
        fixed events always use the Raw Cost.

        Example:
            sim.set_cost_variability("CATASTROPHE", 1.0)
        """
        if event_type not in self.events_df['event'].values:
            raise ValueError(f"Event type '{event_type}' not found. Available: {list(self.events_df['event'])}")
        if cv < 0:
            raise ValueError("cv must be >= 0")
        self._cost_cv[event_type] = float(cv)
        if self._random_events is not None:
            print("Note: cost variability takes effect the next time run_simulation() is called.")

    def run_simulation(self, seed: Optional[int] = None):
        """
        Run the Monte Carlo simulation of event occurrences. Each family member
        has an independent chance (annual frequency / days in year) of each
        event on each day. All plans are later costed against these same events.

        Args:
            seed: Random seed for reproducibility
        """
        if self.n_simulations is None:
            raise ValueError("Must call initialize_simulation before running simulation")

        rng = np.random.default_rng(seed)
        S, D = self.n_simulations, self.n_days
        events = list(self.events_df['event'])
        chunk = max(1, 4_000_000 // D)   # simulations per block, bounds memory at ~32 MB

        sims, days, members, event_ids, multipliers = [], [], [], [], []
        for event_idx, event_name in enumerate(events):
            cv = self._cost_cv.get(event_name, 0.0)
            for member_idx, member_name in enumerate(self.family_members):
                annual = self.events_df[f"{member_name}_annual"].values[event_idx]
                daily_prob = annual / D
                if daily_prob <= 0:
                    continue
                if daily_prob > 1:
                    print(f"WARNING: {member_name} / {event_name}: more than one per day requested; capped at daily.")
                for start in range(0, S, chunk):
                    block = min(chunk, S - start)
                    sim, day = np.nonzero(rng.random((block, D)) < daily_prob)
                    sims.append(sim + start)
                    days.append(day)
                    members.append(np.full(len(sim), member_idx))
                    event_ids.append(np.full(len(sim), event_idx))
                    if cv > 0:
                        sigma2 = np.log1p(cv ** 2)
                        multipliers.append(rng.lognormal(-sigma2 / 2, np.sqrt(sigma2), len(sim)))
                    else:
                        multipliers.append(np.ones(len(sim)))

        def join(parts, dtype):
            return np.concatenate(parts).astype(dtype) if parts else np.zeros(0, dtype)

        self._random_events = {
            'sim': join(sims, np.int64), 'day': join(days, np.int64),
            'member': join(members, np.int64), 'event': join(event_ids, np.int64),
            'multiplier': join(multipliers, float),
        }
        self._invalidate()

        per_sim = np.bincount(self._random_events['sim'], minlength=S)
        print(f"Simulated {S:,} years of {self.year} ({D} days). Random events per simulation: "
              f"mean {per_sim.mean():.1f}, min {per_sim.min()}, max {per_sim.max()}")

        if self.verbose:
            for member_idx, member_name in enumerate(self.family_members):
                print(f"\n{member_name} events per year (simulated vs. input):")
                for event_idx, event_name in enumerate(events):
                    hit = (self._random_events['member'] == member_idx) & (self._random_events['event'] == event_idx)
                    expected = self.events_df[f"{member_name}_annual"].values[event_idx]
                    print(f"  {event_name}: {hit.sum() / S:.4f} vs {expected:.4f}")

    def _events(self) -> PackedEvents:
        """Merge random and fixed events, sort them and pad to (simulations, max events)."""
        if self._packed is not None:
            return self._packed
        if self._random_events is None:
            raise ValueError("Must run simulation before using event data")

        S, D, M, E = self.n_simulations, self.n_days, self.n_family_members, len(self.events_df)
        rnd = self._random_events
        sim, day, member, event, mult = [rnd['sim']], [rnd['day']], [rnd['member']], [rnd['event']], [rnd['multiplier']]

        for record in self.applied_fixed_events:
            fixed_days = np.asarray(record['days'], dtype=np.int64)
            n = len(fixed_days) * S
            sim.append(np.repeat(np.arange(S, dtype=np.int64), len(fixed_days)))
            day.append(np.tile(fixed_days, S))
            member.append(np.full(n, record['member_idx'], dtype=np.int64))
            event.append(np.full(n, record['event_idx'], dtype=np.int64))
            mult.append(np.ones(n))

        sim, day, member, event, mult = (np.concatenate(x) for x in (sim, day, member, event, mult))

        # One key per (simulation, day, member, event). np.unique sorts by it and keeps the
        # first copy, so a fixed event landing on an existing random event is not double counted.
        key = ((sim * D + day) * M + member) * E + event
        _, first = np.unique(key, return_index=True)
        sim, day, member, event, mult = sim[first], day[first], member[first], event[first], mult[first]

        counts = np.bincount(sim, minlength=S)
        K = max(int(counts.max()) if len(counts) else 0, 1)
        slot = np.arange(len(sim)) - np.repeat(np.cumsum(counts) - counts, counts)

        packed_day = np.zeros((S, K), dtype=np.int64)
        packed_member = np.zeros((S, K), dtype=np.int64)
        packed_event = np.zeros((S, K), dtype=np.int64)
        packed_amount = np.zeros((S, K))
        valid = np.zeros((S, K), dtype=bool)
        packed_day[sim, slot] = day
        packed_member[sim, slot] = member
        packed_event[sim, slot] = event
        packed_amount[sim, slot] = self.events_df['raw_cost'].values[event] * mult
        valid[sim, slot] = True

        self._packed = PackedEvents(packed_day, packed_member, packed_event, packed_amount, valid,
                                    self._month_of_day, list(self.events_df['event']),
                                    list(self.family_members))
        return self._packed

    @property
    def raw_costs(self) -> pd.Series:
        """Series mapping event names to their raw costs."""
        return self.events_df.set_index('event')['raw_cost']

    def set_aggregate_deductible(self, plan_names: Union[str, Sequence[str]], aggregate: bool = True) -> None:
        """
        Mark plans as having an aggregate (non-embedded) family deductible:
        no individual deductible, coinsurance starts only once the family
        deductible is met. Common on family HDHPs. Re-run run_cost_analysis() after.
        """
        for name in ([plan_names] if isinstance(plan_names, str) else plan_names):
            if name not in self.plans:
                raise ValueError(f"Plan '{name}' not found. Available: {list(self.plans.keys())}")
            self.plans[name].embedded_deductible = not aggregate
            self.plans[name].cost_results = None

    def run_cost_analysis(self, n_jobs: Optional[int] = None) -> None:
        """
        Cost every plan against the simulated events.

        Args:
            n_jobs: Worker processes (joblib). None chooses automatically: one
                    process for small runs, where starting workers costs more
                    than the calculation, otherwise one per plan up to the CPU
                    count. Pass a number to force it (1 = serial).
        """
        events = self._events()
        if n_jobs is None:
            workload = events.day.size * len(self.plans)
            n_jobs = 1 if workload < PARALLEL_AUTO_THRESHOLD else min(len(self.plans), os.cpu_count() or 1)

        start = datetime.now()
        arguments = (events, self.hsa_contribution, self.tax_rate, self.hsa_fica_rate)
        if n_jobs == 1:
            results = [_process_single_plan(plan, *arguments) for plan in self.plans.values()]
        else:
            results = Parallel(n_jobs=n_jobs)(
                delayed(_process_single_plan)(plan, *arguments) for plan in self.plans.values())

        for plan_name, cost_results in results:
            self.plans[plan_name].cost_results = cost_results

        print(f"Cost analysis complete: {len(self.plans)} plans x {events.n_simulations:,} simulations "
              f"on {n_jobs} process{'es' if n_jobs != 1 else ''} in {(datetime.now() - start).total_seconds():.2f}s")

    def _results(self, plan_name: str) -> PlanResults:
        if plan_name not in self.plans:
            raise ValueError(f"Plan '{plan_name}' not found. Available: {list(self.plans.keys())}")
        results = self.plans[plan_name].cost_results
        if results is None:
            raise ValueError("No cost results (events changed or analysis not run). Call run_cost_analysis().")
        return results

    def _plan_list(self, plan_names) -> List[str]:
        if plan_names is None:
            return list(self.plans.keys())
        return [plan_names] if isinstance(plan_names, str) else list(plan_names)

    def _color(self, plan_name: str) -> str:
        return PLAN_COLORS[list(self.plans.keys()).index(plan_name) % len(PLAN_COLORS)]

    # ------------------------------------------------------------------ reports

    def summarize_events(self, sim_index: int, family_member: Optional[str] = None) -> None:
        """
        Print every event that occurred in one simulation, in date order.

        Args:
            sim_index: Which simulation to summarize (integer index)
            family_member: Optional family member name. If None, shows the entire family.
        """
        events = self._events()
        if family_member is not None and family_member not in self.family_members:
            raise ValueError(f"Family member '{family_member}' not found. Available: {self.family_members}")

        print(f"\nSummary for Simulation {sim_index}, {family_member if family_member else 'Entire Family'}:")
        for k in np.nonzero(events.valid[sim_index])[0]:
            member = self.family_members[events.member[sim_index, k]]
            if family_member is not None and member != family_member:
                continue
            formatted_date = self.dates[events.day[sim_index, k]].strftime('%B %d, %Y')
            event = events.event_names[events.event[sim_index, k]]
            if family_member is None:
                print(f"On {formatted_date}, {member} had a(n) {event}.")
            else:
                print(f"On {formatted_date}, there was a(n) {event}.")

    def get_yearly_totals(self, plan_name: str) -> np.ndarray:
        """Total yearly cost (medical + premium) for a plan, one value per simulation."""
        return self._results(plan_name).yearly_total

    def get_daily_costs(self, plan_name: str) -> np.ndarray:
        """Medical cost by day as a dense array of shape (simulation, family_member, day)."""
        events, results = self._events(), self._results(plan_name)
        S, M, D = events.n_simulations, self.n_family_members, self.n_days
        flat = (np.repeat(np.arange(S), events.day.shape[1]) * M + events.member.ravel()) * D + events.day.ravel()
        return np.bincount(flat, weights=results.event_costs.ravel(), minlength=S * M * D).reshape(S, M, D)

    def cost_summary_table(self, plan_names=None) -> pd.DataFrame:
        """Mean, spread and percentiles of yearly total cost for each plan."""
        rows = {}
        for plan in self._plan_list(plan_names):
            totals = self.get_yearly_totals(plan)
            p50, p75, p90, p95, p99 = np.percentile(totals, [50, 75, 90, 95, 99])
            rows[plan] = {'Mean': totals.mean(), 'Std Dev': totals.std(), 'Min': totals.min(),
                          'P50': p50, 'P75': p75, 'P90': p90, 'P95': p95, 'P99': p99, 'Max': totals.max()}
        return pd.DataFrame(rows).T

    def print_cost_summaries(self, plan_name=None) -> None:
        """
        Print summary statistics for yearly total costs.

        Args:
            plan_name: Optional plan name or list of names. If None, analyzes all plans.
        """
        print("\nYearly Cost Summary Statistics (medical + premium, $):")
        print("-" * 100)
        print(self.cost_summary_table(plan_name).to_string(float_format=lambda v: f"{v:,.0f}"))

    def compare_plans(self, baseline: Optional[str] = None, plan_names=None) -> pd.DataFrame:
        """
        Paired comparison of every plan against a baseline, simulation by
        simulation. Because all plans see the same simulated events, the
        difference is far less noisy than comparing two separate means.

        Args:
            baseline: Plan to compare against. Defaults to the lowest-mean plan.

        Returns:
            DataFrame, one row per plan: mean difference vs. baseline, its
            standard error, the 5th/50th/95th percentile of the difference and
            the share of simulations in which the plan beats the baseline.
        """
        plans = self._plan_list(plan_names)
        totals = {plan: self.get_yearly_totals(plan) for plan in plans}
        if baseline is None:
            baseline = min(totals, key=lambda plan: totals[plan].mean())
        base = self.get_yearly_totals(baseline)

        rows = {}
        for plan in plans:
            diff = totals[plan] - base
            p5, p50, p95 = np.percentile(diff, [5, 50, 95])
            rows[plan] = {'Mean diff': diff.mean(), 'Std err': diff.std() / np.sqrt(len(diff)),
                          'P5 diff': p5, 'P50 diff': p50, 'P95 diff': p95,
                          '% sims cheaper': (diff < 0).mean() * 100}
        table = pd.DataFrame(rows).T.sort_values('Mean diff')
        table.attrs['baseline'] = baseline
        return table

    def print_plan_comparison(self, baseline: Optional[str] = None, plan_names=None) -> None:
        """Print the paired comparison from compare_plans()."""
        table = self.compare_plans(baseline, plan_names)
        print(f"\nYearly cost of each plan minus '{table.attrs['baseline']}', same simulated year ($):")
        print("-" * 100)
        print(table.to_string(float_format=lambda v: f"{v:,.1f}"))

    def plot_distributions(self, plan_name=None, ylim=0.03,
                           show: bool = True, save_path: Optional[str] = None) -> None:
        """
        Plot histograms and cumulative distributions of yearly total costs.

        Args:
            plan_name: Optional plan name or list of names. If None, plots all plans.
            ylim: Upper limit of the histogram's y-axis (density). Defaults to 0.03.
            show: Call plt.show()
            save_path: Optional file to save the figure to
        """
        import matplotlib.pyplot as plt

        plans_to_analyze = self._plan_list(plan_name)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        for plan in plans_to_analyze:
            yearly_totals = self.get_yearly_totals(plan)
            color = self._color(plan)

            # Histogram
            ax1.hist(yearly_totals, bins=15, alpha=0.6, color=color, density=True,
                     label=f"{plan}\n\u03bc=\\${yearly_totals.mean():,.0f}, \u03c3=\\${yearly_totals.std():,.0f}")

            # Cumulative distribution
            ax2.hist(yearly_totals, bins=30, alpha=0.3, density=True, cumulative=True,
                     histtype='stepfilled', color=color, label=plan)

        ax1.set_title("Distribution of Yearly Total Costs")
        ax1.set_xlabel("Total Cost ($)")
        ax1.set_ylabel("Density")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, ylim)

        ax2.set_title("Cumulative Distribution of Yearly Total Costs")
        ax2.set_xlabel("Total Cost ($)")
        ax2.set_ylabel("Cumulative Probability")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        self._finish(fig, show, save_path)

    def plot_plan_differences(self, plan_name=None, baseline: Optional[str] = None,
                              show: bool = True, save_path: Optional[str] = None) -> None:
        """
        Plot the cumulative distribution of each plan's yearly cost minus the
        baseline plan's cost in the same simulated year (the picture behind
        print_plan_comparison).

        Args:
            plan_name: Optional plan name or list of names. If None, plots all plans.
            baseline: Plan to compare against. Defaults to the lowest-mean plan.
        """
        import matplotlib.pyplot as plt

        plans_to_analyze = self._plan_list(plan_name)
        baseline = self.compare_plans(baseline, plans_to_analyze).attrs['baseline']
        base = self.get_yearly_totals(baseline)

        fig, ax = plt.subplots(figsize=(9, 6))
        for plan in plans_to_analyze:
            if plan == baseline:
                continue
            diff = np.sort(self.get_yearly_totals(plan) - base)
            ax.step(diff, np.arange(1, len(diff) + 1) / len(diff), where='post', linewidth=2,
                    color=self._color(plan), label=plan)

        ax.axvline(0, color=INK_SECONDARY, linewidth=1)
        ax.set_title(f"Yearly cost minus '{baseline}', same simulated year", color=INK)
        ax.set_xlabel("Cost difference ($); left of zero = cheaper than baseline")
        ax.set_ylabel("Share of simulations at or below")
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.25)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(colors=INK_SECONDARY)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=9, loc='upper left')
        self._finish(fig, show, save_path)

    def analyze_lowest_cost(self, plot: bool = True, show: bool = True,
                            save_path: Optional[str] = None) -> pd.DataFrame:
        """
        How often each plan has the lowest total annual cost, and how much each
        plan costs over the cheapest plan of that simulated year (its "regret").
        A plan can rarely be cheapest and still have low regret, or often be
        cheapest and lose badly when it loses.

        Args:
            plot: If True, displays bar plot of how often each plan is cheapest
        """
        plans = list(self.plans.keys())
        totals = np.stack([self.get_yearly_totals(plan) for plan in plans])
        n_sims = totals.shape[1]
        cheapest_counts = np.bincount(totals.argmin(axis=0), minlength=len(plans))
        regret = totals - totals.min(axis=0)

        table = pd.DataFrame({
            '% cheapest': cheapest_counts / n_sims * 100,
            'Times cheapest': cheapest_counts,
            'Mean regret': regret.mean(axis=1),
            'P95 regret': np.percentile(regret, 95, axis=1),
            'Max regret': regret.max(axis=1),
        }, index=plans)

        print(f"\nFrequency of Each Plan Being Cheapest, and Regret vs. the Cheapest Plan ({n_sims:,} simulations):")
        print("-" * 100)
        print(table.to_string(formatters={
            '% cheapest': '{:.1f}%'.format, 'Times cheapest': '{:,.0f}'.format,
            'Mean regret': '${:,.0f}'.format, 'P95 regret': '${:,.0f}'.format, 'Max regret': '${:,.0f}'.format}))

        if plot:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(10, 6))
            bars = ax.bar(plans, table['% cheapest'], color=PLAN_COLORS[0], width=0.6)
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f'{bar.get_height():.1f}%',
                        ha='center', va='bottom', color=INK)
            ax.set_title("Frequency of Each Plan Having Lowest Total Cost", color=INK)
            ax.set_ylabel("Percentage of Simulations")
            ax.tick_params(axis='x', rotation=45)
            ax.tick_params(colors=INK_SECONDARY)
            ax.grid(True, alpha=0.25, axis='y')
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
            self._finish(fig, show, save_path)
        return table

    def _calculate_monthly_costs(self, plan_results: PlanResults) -> np.ndarray:
        """Monthly total costs, shape (n_simulations, 12)."""
        return plan_results.monthly_total

    def print_monthly_cost_summaries(self, plan_names: Optional[List[str]] = None) -> None:
        """
        Print minimum, maximum, and average monthly costs for each plan.

        Args:
            plan_names: Optional list of plan names to analyze. If None, analyzes all plans.
        """
        print("\nMonthly Cost Summary Statistics:")
        print("-" * 60)

        for plan_name in self._plan_list(plan_names):
            if plan_name not in self.plans:
                print(f"Warning: Plan '{plan_name}' not found. Skipping.")
                continue
            monthly_costs = self._results(plan_name).monthly_total

            print(f"\n{plan_name}:")
            print(f"  Minimum (lowest max monthly): ${monthly_costs.max(axis=1).min():,.2f}")
            print(f"  Maximum (highest monthly):    ${monthly_costs.max():,.2f}")
            print(f"  Average (overall):           ${monthly_costs.mean():,.2f}")

    def plot_monthly_cost_analysis(self, plan_names: Optional[List[str]] = None,
                                   show: bool = True, save_path: Optional[str] = None) -> None:
        """
        Plot monthly costs (left) and cumulative costs (right) for three scenarios:
        Minimum (simulation with the lowest peak month), Maximum (simulation with
        the highest single month) and Average (mean across simulations).

        Args:
            plan_names: Optional list of plan names to analyze. If None, analyzes all plans.
        """
        import matplotlib.pyplot as plt

        plans_to_analyze = [p for p in self._plan_list(plan_names) if p in self.plans]
        month_labels = [calendar.month_abbr[i] for i in range(1, 13)]
        fig, axes = plt.subplots(3, 2, figsize=(16, 12))
        width = 0.8 / len(plans_to_analyze)

        for row, scenario in enumerate(['Minimum', 'Maximum', 'Average']):
            ax_monthly, ax_cumulative = axes[row]
            for position, plan_name in enumerate(plans_to_analyze):
                monthly_costs = self._results(plan_name).monthly_total
                if scenario == 'Minimum':
                    scenario_costs = monthly_costs[monthly_costs.max(axis=1).argmin()]
                elif scenario == 'Maximum':
                    scenario_costs = monthly_costs[monthly_costs.max(axis=1).argmax()]
                else:
                    scenario_costs = monthly_costs.mean(axis=0)

                color = self._color(plan_name)
                offset = (position - (len(plans_to_analyze) - 1) / 2) * width
                ax_monthly.bar(np.arange(12) + offset, scenario_costs, width=width * 0.9,
                               color=color, label=plan_name)
                ax_cumulative.plot(range(12), np.cumsum(scenario_costs), color=color, linewidth=2,
                                   marker='o', markersize=4, label=plan_name)

            ax_monthly.set_title(f'{scenario} scenario: monthly cost', fontweight='bold', color=INK)
            ax_cumulative.set_title(f'{scenario} scenario: cumulative cost', fontweight='bold', color=INK)
            ax_monthly.set_ylabel('Monthly cost ($)')
            ax_cumulative.set_ylabel('Cumulative cost ($)')
            for ax in (ax_monthly, ax_cumulative):
                ax.set_xticks(range(12))
                ax.set_xticklabels(month_labels)
                ax.grid(True, alpha=0.25, axis='y')
                ax.set_axisbelow(True)
                ax.spines[['top', 'right']].set_visible(False)
                ax.tick_params(colors=INK_SECONDARY)

        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, ncol=len(labels), loc='upper center')
        self._finish(fig, show, save_path, top=0.95)

    @staticmethod
    def _finish(fig, show: bool, save_path: Optional[str], top: float = 1.0) -> None:
        import matplotlib.pyplot as plt
        fig.tight_layout(rect=(0, 0, 1, top))
        if save_path:
            fig.savefig(save_path, dpi=150)
        if show:
            plt.show()
        else:
            plt.close(fig)

    # ------------------------------------------------------------- fixed events

    def add_fixed_events(self, family_member: str, event_type: str, count: int,
                         distribution: str = 'even', specific_days: Optional[List[int]] = None,
                         seed: Optional[int] = None):
        """
        Add events that happen in every simulation, on the same days.
        They are held separately from the random events, so they survive
        run_simulation() and can be cleared without touching random events.
        Fixed events cost the sheet's Raw Cost. Re-run run_cost_analysis() after.

        Args:
            family_member: Name of family member (must match Excel file)
            event_type: Type of event (must match Excel file events)
            count: Number of times this event will occur
            distribution: How to distribute events ('even', 'random', or 'manual')
            specific_days: For 'manual' distribution, list of specific day indices (0-based)
            seed: Random seed for 'random' distribution (optional)

        Examples:
            # 12 PT appointments spread evenly through the year
            sim.add_fixed_events("John", "Physical Therapy", 12, "even")

            # 4 specialist visits at random times
            sim.add_fixed_events("Mary", "Specialist Visit", 4, "random", seed=42)

            # Annual physical on day 100
            sim.add_fixed_events("John", "Routine PCP Visit", 1, "manual", [100])
        """
        if self.n_simulations is None:
            raise ValueError("Must call initialize_simulation() before adding fixed events")
        if family_member not in self.family_members:
            raise ValueError(f"Family member '{family_member}' not found. Available: {self.family_members}")
        if event_type not in self.events_df['event'].values:
            raise ValueError(f"Event type '{event_type}' not found. Available: {list(self.events_df['event'])}")
        if distribution not in ['even', 'random', 'manual']:
            raise ValueError("Distribution must be 'even', 'random', or 'manual'")
        if distribution == 'manual' and (specific_days is None or len(specific_days) != count):
            raise ValueError("For manual distribution, must provide specific_days list with length = count")

        n_days = self.n_days
        if distribution == 'even':
            if count == 1:
                event_days = [n_days // 2]
            else:
                spacing = n_days / count
                event_days = [int(i * spacing + spacing / 2) for i in range(count)]
        elif distribution == 'random':
            if count > n_days:
                raise ValueError(f"Cannot place {count} events on {n_days} distinct days")
            rng = np.random.default_rng(seed)
            event_days = sorted(rng.choice(n_days, size=count, replace=False).tolist())
        else:
            event_days = [int(day) for day in specific_days]
            if any(day >= n_days or day < 0 for day in event_days):
                raise ValueError(f"Day indices must be between 0 and {n_days-1}")

        self.applied_fixed_events.append({
            'family_member': family_member,
            'event_type': event_type,
            'count': count,
            'distribution': distribution,
            'days': list(event_days),
            'member_idx': self.family_members.index(family_member),
            'event_idx': list(self.events_df['event']).index(event_type),
            'seed': seed,
        })
        self._invalidate()

        print(f"Applied fixed events: {family_member} will have {count} {event_type} events "
              f"on days {event_days} ({distribution})")

    def clear_fixed_events(self):
        """Remove ALL previously added fixed events. Random events are untouched."""
        if not self.applied_fixed_events:
            print("No fixed events to clear.")
            return
        for record in self.applied_fixed_events:
            print(f"  Removed: {record['family_member']} - {record['event_type']} "
                  f"x{record['count']} from days {record['days']}")
        self.applied_fixed_events = []
        self._invalidate()
        print("Fixed events cleared.")

    def summarize_fixed_events(self):
        """Print a detailed summary of all applied fixed events."""
        if not self.applied_fixed_events:
            print("No fixed events currently applied.")
            return

        print(f"\nApplied Fixed Events ({len(self.applied_fixed_events)} configurations):")
        print("-" * 70)
        for i, record in enumerate(self.applied_fixed_events, 1):
            print(f"{i}. {record['family_member']}: {record['event_type']} x{record['count']} "
                  f"({record['distribution']}) on days {record['days']}")
        total_events = sum(record['count'] for record in self.applied_fixed_events)
        print(f"\nTotal fixed events across all family members: {total_events}")

    def validate_fixed_events(self, sim_index: int = 0, verbose: bool = True):
        """
        Validate that applied fixed events exist in the event data that gets costed.

        Args:
            sim_index: Which simulation to check (default: first simulation)
            verbose: If True, print detailed validation results

        Returns:
            bool: True if all fixed events are found
        """
        if not self.applied_fixed_events:
            if verbose:
                print("No fixed events to validate.")
            return True

        events = self._events()
        valid = events.valid[sim_index]
        present = set(zip(events.day[sim_index][valid].tolist(),
                          events.member[sim_index][valid].tolist(),
                          events.event[sim_index][valid].tolist()))
        if verbose:
            print(f"\nValidating fixed events in simulation {sim_index}:")
            print("-" * 50)

        all_valid = True
        total_expected = total_found = 0
        for record in self.applied_fixed_events:
            missing_days = sorted(day for day in set(record['days'])
                                  if (day, record['member_idx'], record['event_idx']) not in present)
            expected_count = len(record['days'])
            found_count = expected_count - len(missing_days)
            total_expected += expected_count
            total_found += found_count
            all_valid &= not missing_days

            if verbose:
                print(f"{record['family_member']} - {record['event_type']}: Expected {expected_count} "
                      f"on specific days, Found {found_count} {'✓' if not missing_days else '✗'}")
                if missing_days:
                    print(f"  Missing on days: {missing_days[:5]}{'...' if len(missing_days) > 5 else ''}")

        if verbose:
            print(f"\nOverall validation: {total_found}/{total_expected} events found "
                  f"{'✓ VALID' if all_valid else '✗ INVALID'}")
        return all_valid

    def get_fixed_events_summary_stats(self):
        """
        Get summary statistics about applied fixed events.

        Returns:
            dict: Summary statistics including total events per family member
        """
        if not self.applied_fixed_events:
            return {}

        stats = {
            'total_configurations': len(self.applied_fixed_events),
            'total_events': sum(record['count'] for record in self.applied_fixed_events),
            'by_family_member': {},
            'by_event_type': {},
        }
        for record in self.applied_fixed_events:
            member, event_type, count = record['family_member'], record['event_type'], record['count']
            stats['by_family_member'][member] = stats['by_family_member'].get(member, 0) + count
            stats['by_event_type'][event_type] = stats['by_event_type'].get(event_type, 0) + count
        return stats


if __name__ == "__main__":
    foo = HealthSimulation('/Users/beau/Dropbox/Family Room/Job Stuff/2026/Health_Monte_Carlo_Input_2026_Worse.xlsx')
    foo.initialize_simulation(5000)

    # Optional modeling choices (uncomment to use):
    # foo.set_aggregate_deductible("OAP HDHPQ")        # aggregate (non-embedded) family deductible
    # foo.set_cost_variability("CATASTROPHE", 1.0)     # random cost around the sheet's Raw Cost
    # foo.add_fixed_events("A", "Specialist Visit", 4, "even")

    foo.run_simulation()                               # foo.run_simulation(seed=42) for a reproducible run
    foo.run_cost_analysis()
    foo.print_cost_summaries()
    foo.print_plan_comparison()
    foo.plot_distributions(ylim=0.002)
    foo.analyze_lowest_cost()
    foo.print_monthly_cost_summaries()
    foo.plot_monthly_cost_analysis()
