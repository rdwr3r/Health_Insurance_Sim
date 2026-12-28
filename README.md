
# Healthcare Insurance Monte Carlo Simulation

**Version 3.0.0**
This is a Monte Carlo simulation tool to analyze healthcare costs and compare insurance plans. It captures the interactions between individual and family deductibles and out-of-pocket maxima for numbers (and probabilities) of events that the user can define. 

This Beta release has a rewritten cost engine. The engine has been checked against an independent, event-by-event implementation of the same rules (all plans in the example input file, with and without fixed events, embedded and aggregate deductibles), but given its design for an arbitrary number of events, costs, healthcare plans, and family members, it has not been comprehensively or rigorously tested. Results will not match Version 2.0.0 exactly: several accounting bugs were fixed (see the Changelog) and the random number generator changed.

## Overview

This tool helps analyze the possible costs of various health insurance plans by simulating thousands of possible healthcare scenarios throughout a year. Unlike simple premium comparisons, it accounts for the complex interactions between deductibles, out-of-pocket maximums, coinsurance, copays, and individual family member health risks.

### Key Features

#### 🎯 **Individualized Risk Modeling**

-   Each family member has their own health risk profile
-   Customizable annual (average) occurrence rates for different medical events
-   Fixed event scheduling for deterministic healthcare needs
-   Optional random (lognormal) costs for events whose price is uncertain, such as a hospitalization

#### 💰 **Comprehensive Cost Analysis**

-   Models complex insurance rules (deductibles, OOP maximums, copays vs coinsurance)
-   Handles threshold crossing logic for accurate cost calculations
-   Includes tax adjustments for premium costs based on effective tax rate
-   Accounts for family vs individual deductible interactions, for both embedded and aggregate family deductibles
-   Accommodates tax savings from HSA contributions where applicable, optionally including payroll (FICA) tax

#### 📊 **Advanced Analytics**

-   Monte Carlo simulation with thousands of scenarios
-   Percentiles (P50 through P99) of yearly cost for each plan
-   Paired plan comparisons: every plan is costed against the same simulated years, so differences between plans are measured directly
-   Frequency analysis of which plans perform best, and how much each plan loses by when it is not the best ("regret")
-   Visualization tools for cost comparisons
-   Visualization and analysis of "worst case," "best case," and "average" monthly costs for all plans

#### ⚡ **Performance Optimized**

-   Events are stored as a sparse list (only the events that happen), not a grid of every day
-   Cost engine vectorized across simulations with numpy: 5,000 simulations of 8 plans in well under a second
-   Optional parallel processing using Joblib for large runs

## Use

### Packages
This release was developed and tested using the following packages:

 - Python 3.13
 - Pandas 3.0.5
 - Numpy 2.5.3
 - Matplotlib 3.11.2
 - Joblib 1.6.0
 - Openpyxl 3.1.5 (used by Pandas to read the .xlsx)

Xarray is no longer required.

It is likely that this will run on legacy and future versions of these packages, but has not been tested.

### Files
There are two files: the code for the simulation itself (```health_insurance_sim_v3.py```) and the companion .xlsx that is used as an input file (you can rename this, but on the release it is named ```Health_Monte_Carlo_Input.xlsx```). The input file layout is unchanged from Version 2.0.0; existing input files work as they are.

### 1. Set Up Your Input File
#### Input File Layout
##### **Medical Events Section**
```
Column A          Column B     Column C              Column D              Column E
Issue             Raw Cost     Member "A" Average    Member "B" Average    Member "C" Average
Routine PCP Visit    200            6                    18                    12
Specialist Visit     400            4                    12                     8
ER Visit            3500          1.5                   4.5                     3
```
The events section ends at the first empty cell in Column A.

##### **Insurance Plans Section**
Plans start after the events section with parameter rows:
-   **Premium (Annual)**: Annual premium costs
-   **Deductible Individual**: Individual deductible amounts
-   **Max OOP Individual**: Individual out-of-pocket maximums
-   **Deductible Fam**: Family deductible amounts
-   **Max OOP Fam**: Family out-of-pocket maximums
-   **HSA Eligible**: Enter "YES" for HSA-eligible plans, otherwise enter "NO"

##### **Coverage Rules**
For each medical event and plan combination:
-   **Values <= 1.0**: Coinsurance (e.g., 0.2 = 20% patient responsibility)
-   **Values > 1.0**: Copay (e.g., 30 = $30 fixed copay)

##### **Tax Configuration**
This is an optional parameter where your premium will be discounted based on your effective tax rate to properly compare the premium (which is paid pre-tax) to the out-of-pocket costs (post tax in most cases), and your total out-of-pocket costs will be discounted based on tax savings from HSA contributions (where applicable). 

If desired, enter your effective tax rate (otherwise, leave this as 0%).

A negative premium (for example, an employer credit that exceeds the premium) is used as entered and is not tax-adjusted.

##### **HSA Configuration**
If some of your plans are HSA-eligible, enter the annual contribution you would make if these plans were selected. This will allow the tool to calculate those tax benefits and reduce your anticipated out-of-pocket expenses to account for those savings.

**Family Member Profiles:**
-   Add columns for each family member (e.g., 'Member "John" Average')
    -  The sim will pull the name of the family member from whatever is in the quotes in that column's header. For this example, it will use the name "John" to refer to this family member.
-   Enter expected annual occurrences for each medical event
     - Each family member has an independent chance of each event on each day of the year, equal to the annual occurrences divided by the number of days in the year. Another way to think about this is to enter the "most likely" number of occurrences. The random draws will cover less and more.

**Insurance Plans:**
-   Add plan columns with annual premiums
-   Define coverage rules (copays or coinsurance rates)
     - If the amount is 1.0 or less, the sim assumes it is a co-insurance rate (which occurs after your deductible is met). If the amount is > 1.0, the sim assumes it is a co-pay (which is a flat rate you pay every time you go there, and does not apply to the deductible). A co-pay is charged in full even if it is more than the event's Raw Cost.
-   Set deductibles and out-of-pocket maxima
-   Mark HSA eligibility as needed

### 2. Run the Simulation
Methods that the average user will need have been kept small to simplify use:

All commands are methods from a HealthSimulation class object. The only argument needed to create a HealthSimulation instance is the filepath/filename for the Excel input file. Optional arguments: `verbose` (default False) and `hsa_fica_rate` (default 0).

### HealthSimulation Methods:
 - **initialize_simulation**: this sets the number of simulations and the year, and clears any previous simulation and fixed events. | Args:
	 - n_simulations (number of simulations)
	 - year (optional: sets the dates used in summaries and monthly plots, and whether the year has 365 or 366 days. If this is left blank, the default is the current year).
 - **run_simulation**: this generates occurrences based on the event probabilities across all the sims, family members, and days. | Args:
	 - seed (optional: a seed can be set for the random number generator in order to facilitate reproducibility of results)
 - **run_cost_analysis**: this steps through every event in every simulation and calculates its cost, and the deductible and out-of-pocket-maximum statuses, for each plan. It must be re-run after any change to the events (new simulation, fixed events added or cleared) or to a plan's deductible type. | Args:
	 - n_jobs (optional: number of worker processes. By default small runs use one process, because starting workers takes longer than the calculation, and large runs use one process per plan up to the number of cores.)
 - **print_cost_summaries**: this will print the mean, standard deviation, min, max, and percentiles (P50, P75, P90, P95, P99) of yearly total cost for each plan (or the subset you select). | Args:
	 - plan_name (optional: if you want summaries for a specific plan or subset, pass in a name or a list of name(s))
 - **print_plan_comparison**: this will print, for each plan, its yearly cost minus the baseline plan's cost in the same simulated year: the mean difference, its standard error, the 5th/50th/95th percentiles, and the percentage of simulations in which the plan was cheaper than the baseline. | Args:
	 - baseline (optional: plan to compare against. Defaults to the plan with the lowest mean cost)
	 - plan_names (optional: list of name(s) to include)
 - **plot_distributions**: this will give both the probability density functions and cumulative density functions for all plans (or subset of all plans). | Args: 
	 - plan_name (optional: if you want to see a specific plan, or a subset of all the plans, pass in a list of their name(s))
	 - ylim (optional: manually set the y-axis for the pdf. Defaults to 0.03)
 - **plot_plan_differences**: this will plot the cumulative distribution of each plan's yearly cost minus the baseline plan's cost in the same simulated year (the picture behind print_plan_comparison). | Args:
	 - plan_name (optional: list of name(s) to include)
	 - baseline (optional: plan to compare against. Defaults to the plan with the lowest mean cost)
 - **analyze_lowest_cost**: this will go through each simulation and identify which plan had the lowest overall cost for that scenario, then report frequencies for these results as well as each plan's "regret" (its cost minus the cheapest plan's cost in that scenario: mean, 95th percentile, and max), and plot a bar chart of the frequencies. | Args:
	 - plot (defaults to True; change to False if you don't want the chart)
 - **summarize_events**: this will print every event, by date, for the family (or the selected family member) for a given simulation. (Primarily useful in troubleshooting unexpected results). | Args:
	- sim_index (integer index for which simulation to report)
	- family_member (optional: name of the family member to report on)
 - **print_monthly_cost_summaries**: this will analyze the best case, worst case, and average monthly costs for each plan. It will find the simulation where a given plan had the highest monthly cost (worst case), the simulation with the lowest maximum monthly cost (best case), and the average monthly costs across all simulations and print them to the screen. (For clarity, if there were 2 simulations and Plan A had the following monthly costs: {1, 1, 1, 1...1000}; {998, 998, 998,...999}, the "minimum" (best case) reported would be the one with $999 and the "maximum" (worst case) monthly cost would be the one with $1,000 in it. | Args:
	 - plan_names (optional: if you want summaries for a specific plan or a set of plans, pass in a list of their name(s))
 - **plot_monthly_cost_analysis**: this will plot the monthly costs for the minimum, maximum, and average scenarios (as discussed above) and, in a separate panel beside each, cumulative costs aggregated throughout the year. | Args:
	- plan_names (optional: list of name(s) for specific plan(s) you want to have plotted)
 - **add_fixed_events**: Add fixed (deterministic) events that will occur in all simulations. This is useful for known recurring appointments (e.g. physical therapy). Fixed events can be added before or after run_simulation, and are costed at the event's Raw Cost. | Args:
	- family_member (name matching Excel file)
   - event_type (event name matching Excel file)
   - count (number of occurrences to happen in a year)
   - distribution ("even", "random", or "manual")
   - specific_days (for manual distribution, list of day indices 0-364, or 0-365 in a leap year)
   - seed (optional: for reproducible random distribution)
 - **clear_fixed_events**: Remove all previously added fixed events. Randomly generated events are not affected. | Args: None
 - **summarize_fixed_events**: Prints all previously added fixed events to the console. | Args: None
 - **validate_fixed_events**: Verifies that the fixed events have been applied to the simulation data. | Args:
	 - sim_index (simulation to check, defaults to 0)
 	 - verbose (detailed output, default True)
 - **get_fixed_events_summary_stats**: returns a quick summary of the total fixed events that were added, the number of fixed events by family member and event type, and the total events (across all configurations). | Args: None
 - **set_aggregate_deductible**: marks plan(s) as having an aggregate (non-embedded) family deductible, where there is no individual deductible and coinsurance starts only once the family deductible is met. This is common on family HDHPs; check your plan documents. By default every plan is treated as embedded (one family member can meet the individual deductible on their own). The individual out-of-pocket maximum applies either way. | Args:
	 - plan_names (a name or list of name(s))
	 - aggregate (defaults to True; pass False to switch back to embedded)
 - **set_cost_variability**: makes the cost of an event type random rather than fixed: lognormal, with the mean equal to the Raw Cost in the input file. Call it before run_simulation. | Args:
	 - event_type (event name matching Excel file)
	 - cv (coefficient of variation: standard deviation divided by mean. 0 restores the fixed cost)

For users who want the numbers rather than the printouts: **cost_summary_table** and **compare_plans** return the tables above as Pandas DataFrames, **get_yearly_totals** returns one yearly total per simulation for a plan, and **get_daily_costs** returns medical costs as an array of (simulation, family member, day).

An example set of commands in the console might look like:
```python
sim = HealthSimulation("Health_Monte_Carlo_Input.xlsx")
sim.initialize_simulation(n_simulations=5000)

# Add fixed events (before or after running the simulation)
sim.add_fixed_events("John", "Physical Therapy", 12, "even")  # Monthly PT
sim.add_fixed_events("Mary", "Outpatient Surgery", 1, "manual", [100])  #Planned surgery
sim.summarize_fixed_events()  # Show what fixed events were applied

# Optional modeling choices
sim.set_aggregate_deductible("My HDHP Plan")     # Family deductible is aggregate
sim.set_cost_variability("CATASTROPHE", 1.0)     # Cost varies widely around the Raw Cost

# Run Monte Carlo analysis
sim.run_simulation(seed=42)  # Optional: set seed for reproducibility
sim.run_cost_analysis()

# View results
sim.print_cost_summaries()
sim.print_plan_comparison()
sim.plot_distributions(ylim=0.015)
sim.analyze_lowest_cost()
sim.print_monthly_cost_summaries()
sim.plot_monthly_cost_analysis()
```

### Upgrading from Version 2.0.0
 - Input files do not need to change.
 - The main block at the bottom of the file works as before: edit the file path and settings there and run the file. It also has commented-out lines for the new optional features.
 - `sim.sim_data` and the xarray Datasets in `plan.cost_results` no longer exist. `plan.cost_results` now holds numpy arrays (`yearly_total`, `monthly_total`, `medical_by_member`, `event_costs`); use `get_daily_costs` if you need costs by day.
 - Costs will differ from 2.0.0 for the same input. The largest effect is that the family deductible is now met later on plans with copays (see the Changelog).

## Analysis Recommendations
The current version (V 3.0.0) allows for simple analysis of a complex topic. The above example will run the appropriate cases and report out the relevant statistics, and there's not really that much "advanced" work that should need to be done.

### Technical Recommendations
 - Compute time is no longer a constraint: 5,000 simulations take about a second. Run times grow in proportion to the number of simulations (200,000 simulations of 8 plans took about 30 seconds on a 2-core machine).
 - 5,000 simulations is enough for most comparisons. The "Std err" column from print_plan_comparison tells you whether it is: if the mean difference between two plans is many times its standard error, more simulations will not change the answer.
 - Rare, expensive events (a 0.5% per year catastrophe) only occur in a small number of simulations, so the upper percentiles (P99, Max) are noisier than the mean. Run more simulations if those matter to your decision.
 - Use the same seed when comparing what-if cases (e.g. with and without a planned surgery) so the random events are identical between runs.

### Interpretation
 - Generally, one should consider not just the minimum, maximum, and mean (expected) costs for any given plan, but also the distributions (percentiles, standard deviation and shape). 
 - "Percentage of simulations cheapest" does not say how much a plan loses by when it loses. Read it together with the regret columns and the paired comparison.
 - Besides these specific, quantitative factors, one needs to consider things like risk tolerance (the cheapest expected value might also have an unacceptably high potential maximum), cash flow needs (the cheapest plan might also have volatile costs on a month-to-month basis) and other factors (for example, long-term tax advantages with HSA-qualified plans).
 - Besides these factors, things like quality of care, continuity with a given provider, customer service, pre-authorization requirements, network size and provider availability, are all out of the scope of this simulation (no matter how advanced its development becomes) and may be more important than cost metrics.

**Healthcare needs and health insurance are very complex and a single analysis can not possibly represent the needs, risks, and desires of the consumer.**

## License
This is released under the AGPL-3.0 license. See "LICENSE" file for details.

## Changelog

### 1.0.0 Release

-   Initial Monte Carlo simulation engine
-   Excel-based input system
-   Multi-plan cost analysis
-   Basic visualization tools
-   Parallel processing support

### 1.1.0 Release
-   Added print_monthly_cost_summaries and plot_monthly_cost_analysis methods to describe and visualize monthly cash flows across plans.
-   Minor update to how premiums are calculated to facilitate the workaround tax benefits for HSA-eligible plans noted above.

### 1.1.1 Release
-   Corrected a minor bug for the workaround to accommodate HSA-eligible plans when the tax-adjusted premiums started out as a negative number.

### 2.0.0 Release
-   HSA Support: Added comprehensive HSA functionality including automatic tax benefit calculations for eligible plans
-   Fixed Events System: Added ability to schedule predetermined events (e.g., recurring appointments) across all simulations

### 3.0.0 Release
-   Performance: Rewrote the cost engine. Events are stored as a sparse list and costs are calculated across all simulations at once, replacing the loop over every simulation, day, family member, and event. Removed the Xarray dependency. Parallel processing is still available and is used automatically for large runs.
-   Bug fix: The family deductible now accumulates only deductible-qualifying spending. Previously copays and post-deductible coinsurance also counted, so the family deductible was met too early.
-   Bug fix: Family deductible and out-of-pocket totals now update after every event. Previously they updated at the end of each day, so two family members with events on the same day did not see each other's spending.
-   Bug fix: When an out-of-pocket maximum reduces what is paid for an event, only the amount actually paid is credited toward the deductible.
-   Bug fix: Negative premiums are no longer tax-adjusted.
-   Bug fix: Fixed events are stored separately from random events. Clearing fixed events can no longer delete a random event that fell on the same day, and fixed events added before run_simulation are no longer overwritten by it.
-   Added optional aggregate (non-embedded) family deductibles, FICA savings on HSA contributions, and random event costs.
-   Added percentiles, paired plan comparisons, and regret to the reports. Added a paired-difference plot (plot_plan_differences); the monthly plot shows cumulative costs in their own panel.
-   Added leap year support and a quiet-by-default input file reader (use verbose for the details).

### Future Work
Runtime was the main item here in previous versions and is no longer a limitation. There is no specific development planned at the moment.
Please let me know if there are areas you see for improvement or more features in this tool. Bonus points if you will help write them!

### Contributing

Feedback and contributions are welcome:

-   Bug reports and feature requests
-   Additional validation scenarios
-   Performance improvements
-   Documentation enhancements

### Alibis
Earlier releases were developed over the course of several months, in between academic coursework, job commitments, and family obligations, and carried some vestigial elements and inefficient loops as a result. Version 3.0.0 removed most of these in the rewrite of the cost engine. This version has been validated against an independent implementation of its own rules, but not line-by-line against the output of Version 2.0.0, and the new optional features have had lighter testing than the core engine. Collaborators are welcome to help with additional validation where they see fit.

# Disclaimer
This tool is for academic and research purposes only and should not be considered professional financial or medical advice. The author and collaborators are in NO WAY licensed or qualified to give financial, medical, or insurance advice. ALWAYS consult with qualified professionals for insurance decisions.
