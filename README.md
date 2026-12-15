# toehaz

`toehaz` is a Stata command for estimating how the first occurrence of one event changes the hazard of another. It fits two to five piecewise-exponential hazards jointly from a common time origin. Each can have its own covariates, baseline duration bands, calendar effects, and changes in the hazard after an event. The default model allows unobserved propensities for the events to be correlated. Use `subject()` to share a person's frailty across repeated spells.

**References**

- **Event timing and treatment effects.** Jaap H. Abbring and Gerard J. van den Berg (2003), “The Nonparametric Identification of Treatment Effects in Duration Models,” *Econometrica* 71(5), 1491–1517. [DOI](https://doi.org/10.1111/1468-0262.00456)
- **Discrete unobserved heterogeneity.** James Heckman and Burton Singer (1984), “A Method for Minimizing the Impact of Distributional Assumptions in Econometric Models for Duration Data,” *Econometrica* 52(2), 271–320. `toehaz` uses two support values per hazard and estimates the mixing probabilities. [DOI](https://doi.org/10.2307/1911491)
- **Rotterdam replication.** Bas van der Klaauw and Jan C. van Ours (2013), “Carrot and Stick: How Re-Employment Bonuses and Benefit Sanctions Affect Exit Rates from Welfare,” *Journal of Applied Econometrics* 28(2), 275–296. [DOI](https://doi.org/10.1002/jae.1265)

The technical companion derives the likelihood, works through a subject’s exposure intervals, and explains estimation, ordinary forecasts, paired interventions and inference. [Read the PDF](docs/toehaz-companion.pdf) · [LaTeX source](docs/toehaz-companion.tex)

The package also includes **`toehazselect`**. It searches for the occupied cells of a joint frailty distribution and passes the selected cells to `toehaz` for estimation. [Five-type example](#selecting-the-frailty-distribution) · [Selector companion (PDF)](docs/toehazselect-companion.pdf) · [LaTeX source](docs/toehazselect-companion.tex)

Use `predict` for individual spells and `toehazmargins` for standardized risks, contrasts, and standard errors. Both commands integrate over the fitted frailty distribution. [Rotterdam prediction example](#predicting-first-sanctions-in-rotterdam)

**New in 0.8.3.** `predict` and `toehazmargins` now calculate risks faster with one pending intermediate event, even when endpoints compete, or with two pending intermediate events and a single endpoint. For example, an account awaiting an invitation can receive one later, unless dispatch happens first. The [worked example](#event-timing-and-overlapping-shifts) shows how the forecast accounts for both possibilities. The improvements also cover paired interventions, survival, state probabilities, time in each state and marginal hazards. Existing calls and saved fits work unchanged.

## Install

Install both packages in a fresh Stata 16.1 or later session with Python, JAX, NumPy and SciPy configured.

```stata
net install mlad, from("https://raw.githubusercontent.com/jakuboc/mlad/main") replace
net install toehaz, from("https://raw.githubusercontent.com/jakuboc/toehaz/main") replace
which mlad_ll
which toehaz
which toehazmargins
```

Check that `which` reports `mlad` 1.3.4 or later and `toehaz` 0.8.3 or later. If `mlad` 1.3.4 is already installed, you only need to update `toehaz`.

For offline installation, extract the [mlad 1.3.4 ZIP](https://github.com/jakuboc/mlad/archive/refs/tags/v1.3.4.zip) and the [toehaz 0.8.3 ZIP](https://github.com/jakuboc/toehaz/archive/refs/tags/v0.8.3-prediction-fix.zip). In each `net install` command, replace the URL with the local directory containing the corresponding `.pkg` file.

## Rotterdam welfare spells

The main example fits the men's baseline in Table II of van der Klaauw and van Ours (2013). It models exit to any recorded destination and the first benefit sanction in **17,055 welfare spells from 15,350 men**. It uses quarterly calendar effects, flexible duration dependence, and separate anticipation, delay, and incentive effects for the 2001 and 2002 bonuses. [Journal article](https://doi.org/10.1002/jae.1265) · [Replication archive](https://doi.org/10.15456/jae.2022320.0731102574)

```stata
net get toehaz, from("https://raw.githubusercontent.com/jakuboc/toehaz/main") replace
do toehaz_example.do
```

The example downloads the archive CSV, prepares the spells, fits the model, and prints selected estimates alongside the corresponding Table II values. To use a local copy of the archive data, run `do toehaz_example.do "/path/to/datacarrotstick.csv"`. Either call replaces the dataset in memory. [Standalone do-file](toehaz_example.do)

`id(spell)` checks that each row has a unique spell ID. `subject(idnr)` gives each person one frailty draw for all their spells while retaining each spell's own time origin, covariates, and events. `support(p10 p01)` fits the two types in the men's baseline using the existing joint frailty grid. The example initializes the hazard coefficients from the pooled fit and the frailty distribution from Table II.

| Selected effects on the log exit hazard | Table II | toehaz |
| --- | ---: | ---: |
| First sanction | 0.194 | 0.194 |
| 2001 first month eligible | −0.103 | −0.100 |
| 2001 incentive after first month | −0.107 | −0.104 |
| 2002 anticipation | 0.092 | 0.096 |
| 2002 first month eligible | 0.071 | 0.071 |
| 2002 incentive after first month | −0.010 | −0.010 |

The example passes the 14 quarter boundaries from the archived Ox code directly to `calendarcuts()` on the `origin(entry)` clock. It retains the elapsed day cuts at 334, 365, and 396 and moves failures on cutpoints back by a fraction of a day to use the rate immediately before the cut. For ordinary Gregorian quarters, use `calendar(quarter)` with a Stata daily entry date. The journal describes the policy windows in months, and the archive's Ox file estimates an earlier specification with two bonus windows.

## Predicting first sanctions in Rotterdam

After running the Rotterdam example, these commands predict the 21-day risk of a first sanction from spell entry and compare two baseline age-band assignments (under 25 and 25–34) after standardizing over the other covariates. Each eligible spell contributes equally. Earlier spells of the same person inform the frailty probabilities at entry.

```stata
predict double sanction_risk, outcome(2) horizon(21)
toehazmargins, outcome(2) horizons(7 21) at(age_band=1 2) ///
        contrast(difference) per(1000)
```

The example reports net first-sanction risk. At 21 days the overall estimate is **7.652 first sanctions per 1,000 spells** (SE 0.329, 95% CI 7.006–8.298). This net risk uses the sanction hazard with welfare exit excluded from the competing endpoints. The replication encodes the observed sanction date as an external trigger in the exit equation. Forecasts involving the exit hazard require the sanction to be linked as a modeled event (`@2`) if its future timing is unknown. The standard errors use the fitted covariance matrix. See `help toehazmargins` for the risk set, period boundaries, and supported covariate profiles.

## Event timing and overlapping shifts

When a first event is already active at spell entry, specify its indicator
in the fit, for example `entryactive3(invited_at_signup)`. Code the event's
duration and failure indicator as zero for those spells. An invitation then
changes the receiving hazards from signup and starts their invitation-shift
clocks, with no waiting time or invitation failure in its own equation.
An unflagged event at zero contributes its incident density. An unflagged
censoring at zero leaves the invitation shift off. The fit conditions on the
recorded entry state. Selection into that state before signup is outside
the model. The same option works in `toehazselect`. Downstream forecasts
can include accounts already invited, while `intervene(3)` compares first
invitations among accounts still eligible at the landmark.

`shiftinteract2(1 2)` adds one log-rate coefficient while the first and second shifts listed for equation 2 are both active. Each shift retains its own clock. Independently, `toehazmargins, intervene(3)` compares forcing event 3 at the landmark with suppressing it through the horizon. Both arms use the pre-intervention frailty posterior. Other modeled events follow their arm-specific hazards.

The customer example models dispatch (1), cancellation (2) and invitation (3). Dispatch ends invitation eligibility. An account can still cancel after dispatch. The example compares an invitation at month two with deferral for another three or eight months. Save any open dataset before running the example, which replaces the data in memory.

```stata
do toehaz_intervention_example.do
toehazmargins, outcome(2) intervene(3) closeon(3=1) landmark(2) ///
        horizons(3 8) per(100) decompose(1)
```

For the next eight months, the model predicts **12.410 more cancellations per 100 eligible accounts** with an immediate invitation. The difference is 3.359 before dispatch and 9.051 after dispatch. Both parts use the same starting accounts. The forecast averages over possible dispatch dates under each policy, so a change in dispatch timing alone can change the split.

At each horizon `decompose(1)` reports the total, the part before dispatch and the part after dispatch. Each has three rows for immediate invitation, deferral and their difference. `r(J)` contains the gradients and `r(V)` gives the joint covariance across all rows. Omit `decompose(1)` for totals alone. Use `competing(1)` instead for cancellation before dispatch alone.

For a natural-course prediction, use the same closure rule and let invitations arrive under their fitted hazard. An invitation can occur before dispatch, and cancellation can occur on either side of dispatch.

```stata
predict double p_cancel, outcome(2) closeon(3=1) landmark(2) horizon(8)
toehazmargins, outcome(2) closeon(3=1) landmark(2) horizons(3 8) per(100)
```

To predict dispatch before cancellation, run the following command on the same fit.

```stata
toehazmargins, outcome(1) competing(2) landmark(2) horizons(3 8) per(100)
```

The two forecasts have different starting groups. Over eight months the model predicts 21.253 cancellations per 100 open accounts and 44.787 dispatches per 100 open accounts still awaiting dispatch. For accounts awaiting an invitation, both forecasts integrate over possible invitation dates. A future dispatch rules out a later invitation. Neither forecast uses the actual future dates.

To allow invitations after dispatch in a model where both orders are possible, omit `closeon(3=1)`. The forecast then integrates over both event orders. Use `statistic(survival)` to ask what fraction of accounts remain free of all declared endpoints. The same fitted clocks and closure rules apply.

For a risk curve, request all horizons in one call. This lets `toehazmargins` share work across horizons and report their joint covariance. On larger samples with two pending events and one endpoint, the command can use JAX on the CPU to calculate risks and their derivatives together. The first call can take longer while JAX compiles the calculation. You can use this with an existing saved fit.

Ordinary predictions include events observed at the landmark. The intervention arms share the eligible population and history immediately before the landmark. See `help toehazmargins` for the same-day convention, supported event structures, and paired confidence intervals. [Runnable example](toehaz_intervention_example.do)

## When the effect of an event varies across people

Does a reminder speed up payment more for some accounts than for others?
The [reminder example](toehaz_shiftcov_example.do) simulates accounts and
lets the change in the payment rate depend on a score and the service plan.
It estimates separate effects for the first three days and for the period
from day three onward. After `net get toehaz`, run `do toehaz_shiftcov_example.do`
to simulate the data and run the following commands. The example replaces
the data in memory.

```stata
toehaz paid reminder, failures(dp dr) id(account) x1(c.score i.plan) ///
        shift1(@2) shiftcuts1(3) shiftcov1(1: c.score ib0.plan) ///
        shift2(none) vce(cluster branch) frailty(none)

toehazmargins, outcome(1) intervene(2) horizons(2 7) ///
        at(score=(-1 1)) over(plan) per(1000)
```

`x1()` sets the baseline associations with score and plan. They continue
after a reminder. `shiftcov1()` lets the reminder change those associations.
In the first band,
`[post1_1_1]_cons` is the reminder's log hazard ratio at score zero for plan
0. Add `[post1_1_1]score` for each one-unit increase in score and
`[post1_1_1]1.plan` for plan 1. At day three the coefficients in
`post1_1_2` replace the first set. The forecast compares sending a reminder
at signup with deferring it through each horizon. Both arms use the same
accounts at each score within each observed plan.

For example, at a score of −1, the simulation predicts **519 payments per
1,000 standard accounts** by day seven with an immediate reminder and
**319** with deferral. The paired difference is **200 per 1,000** (clustered
SE 16.2). These are model-based predictions. A causal interpretation
requires additional assumptions.

The number before each colon is a **position in the receiving hazard's
trigger list**. For example, `shift3(@2 offer) shiftcov3(1: c.score i.plan, 2: c.age)`
modifies the effect of event 2 by score and plan, and the effect of the external
offer by age. Main effects in `x3()` are optional. Stops, ties and independent
trigger clocks still apply. `shiftinteract3(1 2)` adds one common overlap
coefficient. The same specification works in `toehazselect`.

## Three or more events

List one elapsed time and one failure indicator per process, in the same order. Numbered references identify the event that changes a hazard. In this example all accounts are at risk of all three events from signup. An invitation can change the activation rate, and both invitation and activation can change the report rate.

```stata
toehaz t_invite t_activate t_report, failures(d_invite d_activate d_report) ///
        id(id) shift2(@1) shift3(@1 @2) frailty(joint) ///
        vce(cluster organization) starts(3) nolog

matrix list e(mixing)
matrix list e(correlation)
```

The [three-event example](toehaz_three_example.do) simulates these event histories and runs the fit. By default, with three hazards the joint distribution has eight cells, seven free probability logits, and three hazard-specific frailty shifts. The cell labeled `p101` has the second support value in hazards 1 and 3. With four or five hazards there are 16 or 32 cells. Check the estimated shares and stability across starts, particularly when some event sequences are rare.

To fit a particular set of latent types, add `support()` to the same command.
For example, `support(p000 p100 p010 p001 p111)` retains five of the eight
cells and estimates four log odds relative to `p111`. The other three cells
have exactly zero probability in `e(mixing)`. Use `constraints()` to fix a
hazard-specific log-rate gap, such as `constraint define 1 [u1]_cons = -30`.
The two options can be used together.

## Selecting the frailty distribution

With three hazards, the joint distribution can occupy up to eight cells. The selector tries different sets of cells, estimates their shares and hazard-rate gaps, and fits the best support it found using `toehaz, support(...)`. The default `criterion(ll)` selects the smallest fitted support within `lltol()` of the highest observed total log likelihood. Use `criterion(bic)` to select by BIC. With `subject()`, BIC counts people and the search integrates frailty once per person, as does the final `toehaz` fit.

To compare a single type with the two types allowed in the Rotterdam men's baseline, run the downloaded example with its optional second argument. An empty first argument downloads the archive. You can also supply the path to the archive CSV.

```stata
do toehaz_example.do "" select
```

With `exclude(p00 p11) criterion(bic)`, the selector chooses a single type. Its log likelihood is −82,892.158, compared with −82,889.420 for the paper's specified two-type fit. BIC uses the 15,350 people as the sample size. After selection, the example reports 7.665 first sanctions per 1,000 spells at 21 days (SE 0.329).

The [synthetic example](toehazselect_example.do) follows 1,000 accounts across three features. It recovers the five account types used to construct the data, with a share of 0.20 each. Run it after downloading the examples.

```stata
do toehazselect_example.do
matrix list e(mixing)
matrix list e(search)
```

`e(search_converged)` reports whether a start spanning the candidate converged at every size through the requested cap. An inconclusive search can still return a converged final estimate. Check the `spanning` column of `e(search)` to see which sizes need another attempt. The standard errors condition on the selected cells and any gaps fixed at the floor. [Search and inference details](docs/toehazselect-companion.pdf)

## Model options

- `frailty(joint)` estimates a probability for each of the 2^K latent types, where K is the number of hazards. `frailty(independent)` fits independent frailty distributions, and `frailty(none)` fits ordinary hazards without frailty.
- `subject(person_id)` shares one frailty draw across a person's spells. `e(N)` and `e(N_subjects)` count people, `e(N_spells)` counts rows, and `e(sample)` marks the spells used.
- `origin(entry) calendarcuts(90 181)` starts new calendar periods at 90 and 181 on the entry clock. Each hazard estimates its own effects relative to its earliest observed period. A failure exactly on a cut uses the entering period.
- `shift1(@2) shift2(none)` lets the first sanction shift the exit hazard. With three or more hazards, shifts default to none. Use `shift3(@1 @2)` for modeled events or supply observed trigger-time variables.
- `shiftcov1(1: c.score i.plan)` lets the first trigger in `shift1()` have different effects by score and plan. Use `shiftcuts1(3)` to estimate separate effects before and from day three after that trigger. Specify covariate main effects in `x1()`.
- `shiftstops1(bonus_end)` ends an external trigger's effect at its spell-specific elapsed stop time. Supply a stop variable or a dot per trigger. An event on a stop uses the ending window unless another trigger takes over at that instant.
- With `duration1(90 180)`, `durint1(c.age)` lets the slope on age vary across the duration bands. Include `c.age` in `x1()` to fit its first-band slope.
- With `subject()`, `vce(robust)` uses one score per person. `vce(cluster organization_id)` sums person scores within organizations and requires all fitted spells of each person to belong to one organization.
- `ties(1 2 3)` orders linked same-day events from first to last. Use `ties(rank1 rank2 rank3)` for subject-specific ranks. The two-hazard forms `ties(first)`, `ties(second)`, and `ties(order_var)` also work.
- `startmethod(em)` fits the pooled hazards once, then updates the hazard intercepts, frailty supports, and mixing probabilities for up to 20 EM steps before full maximum likelihood. It supports joint and independent frailty and honors Stata’s linear constraints. Use `emsteps(#)` to change the limit and `matrix list e(em_history)` to inspect the warm-up. It defaults to one start.
- `constraints(1 2)` applies numbered Stata linear restrictions. The commands validate each restriction against the expanded coefficient names before fitting. For `toehazselect`, restrict hazard coefficients only. A `warmstart()` fit must have the same ordered list of hazard coefficients.
- The default iteration log shows the log likelihood. Add `trace` to see the coefficient vector at each iteration, or use `nolog` to suppress the log. Use `notable` to keep the iteration log and display the coefficient table later by typing `toehaz`.

`mlad` 1.3.4 calls the log likelihood, analytical gradient, observed Hessian and subject scores supplied by `toehaz`. JAX compiles these formulas and reuses them across compatible batches. Standard errors still use the fitted information and the requested covariance estimator. The selector and prediction routines also use explicit gradients. With `mlad` 1.3.3, the estimation step falls back to automatic differentiation. See `help toehaz` for the full syntax, risk-set rules, and stored results.
