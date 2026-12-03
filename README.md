# toehaz

`toehaz` is a Stata command for estimating how the first occurrence of one event changes the hazard of another. It fits two piecewise-exponential hazards jointly. Each can have its own covariates, baseline duration bands, calendar effects, and changes in the hazard after an event. The default model allows unobserved propensities for the two events to be correlated.

## Run the synthetic example

The example follows 4,500 simulated software accounts for up to 270 days after signup. Accounts can create their first alert or run their first report in either order. The simulation makes a first report double the rate of creating a first alert for the next 30 days. After that, the multiplier falls to 1.20. The reverse effect has its own two multipliers.

Use Stata 16.1 or later with `mlad` and a Python environment containing JAX, NumPy, and SciPy. In a fresh Stata session, open the repository folder as the working directory and run

```stata
net install toehaz, from("`c(pwd)'")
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

## Model options

- `frailty(joint)` estimates four latent-type probabilities. `frailty(independent)` fits independent frailty distributions, and `frailty(none)` removes both frailties.
- `shift2(none)` gives a one-way model in which a first report can change the alert hazard. External trigger times can also enter either hazard.
- `shiftstops1(report_end)` ends the first report's effect on the alert hazard at an account-specific elapsed time. With several triggers, supply a stop variable or a dot for each one. An event exactly on a stop uses the ending window unless another trigger takes over at that instant.
- `durint1(team)` lets the effect of account type vary across the alert duration bands. In the example above, `[dur1_2]team` is the change in the team-account log hazard coefficient at day 60 relative to the first band. `durint2()` uses the report hazard's own grid.
- `vce(cluster organization_id)` groups subject scores by organization for cluster-robust standard errors. Keep `id(id)` for the individual account identifier.
- `ties(first)`, `ties(second)`, or `ties(order_var)` specifies the order of tied events when a hazard depends on that order.
- `constraints(1 2)` applies numbered Stata linear restrictions. The default iteration log shows the log likelihood. Add `trace` to see the coefficient vector at each iteration, or use `nolog` to suppress the log.

Estimation uses `mlad` with a JAX gradient and Hessian. Both `vce(robust)` and `vce(cluster groupvar)` require a version of `mlad` supporting `scoretype(direct)`, as in the 1.3.0 fork. See `help toehaz` for the full syntax, risk-set rules, and stored results.
