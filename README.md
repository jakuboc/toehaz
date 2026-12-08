# toehaz

`toehaz` is a Stata command for estimating how the first occurrence of one event changes the hazard of another. It fits two to five piecewise-exponential hazards jointly from a common time origin. Each can have its own covariates, baseline duration bands, calendar effects, and changes in the hazard after an event. The default model allows unobserved propensities for the events to be correlated.

The specification draws on two papers.

- **Event timing and treatment effects.** Jaap H. Abbring and Gerard J. van den Berg (2003), “The Nonparametric Identification of Treatment Effects in Duration Models,” *Econometrica* 71(5), 1491–1517. [DOI](https://doi.org/10.1111/1468-0262.00456)
- **Discrete unobserved heterogeneity.** James Heckman and Burton Singer (1984), “A Method for Minimizing the Impact of Distributional Assumptions in Econometric Models for Duration Data,” *Econometrica* 52(2), 271–320. `toehaz` uses two support values per hazard and estimates the mixing probabilities. [DOI](https://doi.org/10.2307/1911491)

The technical companion derives the likelihood, works through a subject’s exposure intervals, and documents the Stata options, starting values, constraints, and inference. [Read the PDF](docs/toehaz-companion.pdf) · [LaTeX source](docs/toehaz-companion.tex)

The package also includes **`toehazselect` (public beta)**. It searches for the occupied cells of a joint frailty distribution and passes the selected cells to `toehaz` for estimation. [Five-type example](#selecting-the-frailty-distribution-public-beta) · [Selector companion (PDF)](docs/toehazselect-companion.pdf) · [LaTeX source](docs/toehazselect-companion.tex)

## Install

In Stata 16.1 or later with Python, JAX, NumPy, and SciPy configured, run

```stata
net install mlad, from("https://raw.githubusercontent.com/jakuboc/mlad/main") replace
net install toehaz, from("https://raw.githubusercontent.com/jakuboc/toehaz/main") replace
```

To download the synthetic example do-files to your current working directory, run `net get toehaz, from("https://raw.githubusercontent.com/jakuboc/toehaz/main")`.

The 0.6.0-beta.1 package includes the `toehaz` 0.5.3 estimator. Use `which toehazselect` to check the selector version. For offline installation, extract the package ZIP from the [beta release](https://github.com/jakuboc/toehaz/releases/tag/v0.6.0-beta.1) and use the extracted directory in `from()`. The same Python and `mlad` dependencies apply.

## Run the two-event example

The example follows 4,500 simulated software accounts for up to 270 days after signup. Accounts can create their first alert or run their first report in either order. The simulation makes a first report double the rate of creating a first alert for the next 30 days. After that, the multiplier falls to 1.20. The reverse effect has its own two multipliers.

After installation, run the example from the directory containing the do-file.

```stata
do toehaz_example.do
```

The [example do-file](toehaz_example.do) generates all observations, fits the model, and reports the four hazard ratios. Each row represents one account. The two time variables measure days since signup until the corresponding event or censoring. The two event indicators record whether each first use was observed.

```stata
toehaz t_alert t_report, failures(d_alert d_report) id(id) ///
        x1(i.team) x2(i.team) origin(signup) calendar(year) ///
        duration1(60 150) duration2(90) ///
        shift1(other) shiftcuts1(30) shift2(other) shiftcuts2(30) ///
        frailty(joint) starts(3) nolog
```

`duration1(60 150)` lets the baseline alert rate change 60 and 150 days after **signup**. `shiftcuts1(30)` lets the effect of running a report change 30 days after the **first report**. For an account that first runs a report on day 80, its alert hazard enters the second post-report band on day 110.

| Hazard ratio relative to before the other event | Time since the other event | Simulated value | Estimate |
| --- | --- | ---: | ---: |
| First alert after first report | Under 30 days | 2.00 | 2.05 |
| First alert after first report | 30 days onward | 1.20 | 1.23 |
| First report after first alert | Under 30 days | 0.60 | 0.58 |
| First report after first alert | 30 days onward | 0.85 | 0.82 |

For example, `lincom [post1_1_1]_cons, eform` gives the first row. The fitted alert hazard is 2.05 times its pre-report level during the first 30 days after a report, holding account type, time since signup, calendar year, and latent type fixed (95% CI 1.84–2.30).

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

## Selecting the frailty distribution (public beta)

With three hazards, the joint distribution can occupy up to eight cells. The selector tries different sets of cells, estimates their shares and hazard-rate gaps, and fits the best support it found using `toehaz, support(...)`. The default `criterion(ll)` selects the smallest fitted support within `lltol()` of the highest observed total log likelihood. Use `criterion(bic)` to select by BIC.

The [synthetic example](toehazselect_example.do) follows 1,000 accounts across three features. It recovers the five account types used to construct the data, with a share of 0.20 each. After downloading the examples, run:

```stata
do toehazselect_example.do
matrix list e(mixing)
matrix list e(search)
```

`e(search_converged)` reports whether a start spanning the candidate converged at every size through the requested cap. An inconclusive search can still return a converged final estimate. Check the `spanning` column of `e(search)` to see which sizes need another attempt. The standard errors condition on the selected cells and any gaps fixed at the floor. [Search and inference details](docs/toehazselect-companion.pdf)

## Model options

- `frailty(joint)` estimates a probability for each of the 2^K latent types, where K is the number of hazards. `frailty(independent)` fits independent frailty distributions, and `frailty(none)` fits ordinary hazards without frailty.
- `shift2(none)` gives a one-way model in which a first report can change the alert hazard. With three or more hazards, shifts default to none. Use `shift3(@1 @2)` for modeled events or supply externally observed trigger-time variables.
- `shiftstops1(report_end)` ends the first report's effect on the alert hazard at an account-specific elapsed time. With several triggers, supply a stop variable or a dot for each one. An event exactly on a stop uses the ending window unless another trigger takes over at that instant.
- `durint1(team)` lets the effect of account type vary across the alert duration bands. In the example above, `[dur1_2]team` is the change in the team-account log hazard coefficient at day 60 relative to the first band. `durint2()` uses the report hazard's own grid.
- `vce(cluster organization_id)` groups subject scores by organization for cluster-robust standard errors. Keep `id(id)` for the individual account identifier.
- `ties(1 2 3)` orders linked same-day events from first to last. Use `ties(rank1 rank2 rank3)` for subject-specific ranks. The two-hazard forms `ties(first)`, `ties(second)`, and `ties(order_var)` also work.
- `startmethod(em)` fits the pooled hazards once, then updates the hazard intercepts, frailty supports, and mixing probabilities for up to 20 EM steps before full maximum likelihood. It supports joint and independent frailty and honors Stata’s linear constraints. Use `emsteps(#)` to change the limit and `matrix list e(em_history)` to inspect the warm-up. It defaults to one start.
- `constraints(1 2)` applies numbered Stata linear restrictions. The default iteration log shows the log likelihood. Add `trace` to see the coefficient vector at each iteration, or use `nolog` to suppress the log. Use `notable` to keep the iteration log and display the coefficient table later by typing `toehaz`.

Estimation uses `mlad` with a JAX gradient and Hessian. Both `vce(robust)` and `vce(cluster groupvar)` require a version of `mlad` supporting `scoretype(direct)`, as in the 1.3.0 fork. See `help toehaz` for the full syntax, risk-set rules, and stored results.
