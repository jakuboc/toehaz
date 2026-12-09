{smcl}
{* version 0.7.0, 09dec2026}{...}
{title:Predictions and standardized comparisons after toehaz and toehazselect}

{pstd}
{cmd:predict double newvar} {ifin}{cmd:,}
[{cmd:outcome(}{it:j}{cmd:)} {cmd:horizon(}{it:h}{cmd:)}
{cmd:statistic(}{it:name}{cmd:)} {cmd:component(}{it:label}{cmd:)}
{cmd:track(}{it:equations}{cmd:)} {cmd:landmark(}{it:time or variable}{cmd:)}
{cmd:competing(}{it:equations}{cmd:)} {cmd:per(}{it:#}{cmd:)}
{cmd:eventstop(}{it:stopvar=# ...}{cmd:)} {cmd:scheduled} {cmd:extendcalendar}]

{pstd}
{cmd:toehazmargins} {ifin}{cmd:,} [{cmd:horizons(}{it:numlist}{cmd:)}
{it:prediction options} {cmd:at(}{it:var1 = (numlist) var2 = (numlist) ...}{cmd:)}
{cmd:over(}{it:numeric group variable}{cmd:)}
{cmd:contrast(difference}|{cmd:ratio)} {cmd:level(}{it:#}{cmd:)}
{cmd:plot} {cmd:saving(}{it:filename}[{cmd:, replace}]{cmd:)}]

{pstd}
Equation numbers follow the duration list in the fitted command. The default
outcome is equation 1, the default landmark is zero and the default scale is
one. Supply the forecast horizon in elapsed time from the landmark, in the
units of the fitted durations. Calendar and duration clocks continue from the
fitted time origin. For {cmd:statistic(posterior)}, omit the horizon or specify
zero. {cmd:per(#)} multiplies estimates and standard errors by that number.
For instance, {cmd:per(1000)} expresses a cumulative incidence as first events
per 1,000 subjects over the specified window.

{pstd}
For fits made with version 0.7.0, use {cmd:predict} directly. A fit saved
with public {cmd:toehaz} 0.6.1 retains its earlier prediction dispatch.
Use {cmd:toehaz_p double newvar, ...} for those estimates. Refitting with
version 0.7.0 also saves the information needed to check new covariate profiles.

{title:Predictions with repeat spells}

{pstd}
After a fit with {cmd:subject()}, predictions refer to individual spells.
Supply {cmd:origin()} when fitting to align spell clocks. For a target spell
beginning at a with elapsed landmark L, the posterior uses each related
spell in memory through calendar time a + L. Completed spells contribute
their effective endpoints, an overlapping spell contributes only its observed
portion, and later spells contribute nothing. A recorded failure exactly at
the landmark enters the posterior. All spell-specific events and trigger
clocks reset at entry. With an overlapping spell this calculation assumes
that the two records describe distinct risk processes conditional on type.

{pstd}
{cmd:if}, {cmd:in}, and {cmd:over()} select forecast spells. Keep their history
rows in memory, including rows outside the forecast cohort. Dropping history
changes the information set. The data in memory define the available
history even after a saved fit or when predicting outside the estimation sample.
{cmd:at()} applies covariates to the target spell from its entry and uses the
observed covariates of its other spells. The covariance includes estimation
uncertainty in the historical type probabilities. Means weight eligible spells
equally, and {cmd:r(N)} counts eligible spells. To weight people equally,
select one forecast spell per person when defining the cohort.

{title:Statistics}

{phang}
{cmd:risk} (default) reports the probability that the specified outcome occurs
by the horizon before any declared competing endpoint.

{phang}
{cmd:survival} reports the probability of reaching the horizon free of all
declared endpoints. With competing endpoints, survival equals one minus the
sum of all their cumulative incidences, including the target's.

{phang}
{cmd:state} reports the probability of occupying each state at the horizon.
Specify intermediate equations with {cmd:track()}. The state starting with
{cmd:s} is free of terminal events. A state starting with {cmd:e#} has
experienced terminal event # first. The suffix contains one bit per tracked
equation in the order supplied. One denotes that this event has occurred by
the horizon or before termination. The history includes intermediate events
observed by the landmark. The first terminal event freezes the state.

{phang}
For example, with outcome 1 and {cmd:track(2)}, the components are
{cmd:s_0}, {cmd:s_1}, {cmd:e1_0}, and {cmd:e1_1}. Add {cmd:competing(3)} to
also obtain {cmd:e3_0} and {cmd:e3_1}. With {cmd:track(3 2)}, the suffix
{cmd:_01} means equation 2 has occurred and equation 3 has not. With no
tracked equations the labels are simply {cmd:s} and {cmd:e#}. Dependencies
outside the tracked list still enter the forecast. On the probability scale
the components sum to one at every horizon.

{phang}
{cmd:time} reports restricted mean time in each of the same states, in model
time units. It is the integral of the state's occupation probability from
the landmark to the horizon. With {cmd:per(1)} the state times sum to the
horizon. Use {cmd:component(s)} without {cmd:track()} for restricted mean
event-free time.

{phang}
{cmd:hazard} reports the instantaneous cause-specific rate for the outcome
at the horizon, conditional on being free of the target and competing
endpoints. A cut at the horizon uses the rate on its right. Within a subject
the rate averages over frailty types and future paths still at risk.
For a standardized population it equals the sum of outcome densities divided
by the sum of event-free probabilities across subjects. Each subject thus
contributes in proportion to their probability of still being at risk.

{phang}
{cmd:posterior} reports landmark probabilities for the fitted frailty support.
Use a Stata cell label, for example {cmd:component(p101)}, or
{cmd:component(pooled)} for {cmd:frailty(none)}. These probabilities condition
on the available observation history, including observed endpoints. This
statistic also applies after a terminal event. Omit {cmd:competing()} and
{cmd:track()}. At entry, before an observed event, the probabilities equal
the fitted mixing shares.

{pstd}
{cmd:toehazmargins} returns all components of the requested statistic unless
{cmd:component()} selects one. Individual {cmd:predict} requires a component
whenever the chosen statistic has more than one.

{title:Risk set and histories}

{pstd}
Prediction starts immediately after all recorded events at the landmark.
For prospective predictions, the target and each specified competing event
must be observed event-free up
to that instant. An event in either at the landmark excludes that person.
Right censoring exactly at the landmark contributes survival to that time.
For an equation fitted with {cmd:closed#}, a recorded nonfailure ending
at or before the landmark establishes permanent closure. Its earlier
exposure contributes to the frailty posterior and its subsequent hazard is
zero. This applies to the target, competing endpoints, and intermediate
events. A closure observed after the landmark never determines a forecast.
Future death or continued employment is never an eligibility requirement.
The fitted durations and event flags define observed histories and must be
present. Noneligible individuals have missing individual predictions.

{pstd}
Within a frailty type, let H_j denote cumulative baseline hazard through the
earlier of the landmark and hazard j's effective endpoint, d_j its event
indicator through that time, and v_j the type's log-rate shift. Its posterior
weight is proportional to the fitted type probability times
exp(sum_j [d_j v_j - exp(v_j) H_j]). Event rates common to all types cancel.
An incident announcement at the landmark contributes its event-density factor.
A scheduled intervention at the same time and a naturally observed announcement
can therefore define different target populations.

{pstd}
Declare substantive competing events with {cmd:competing()}. A competing event
ends the prediction with zero subsequent probability of counting the target.
Omit it if the outcome should continue to accrue after that event. A modeled
first event that changes any relevant hazard, directly or through another
modeled event, is integrated over its possible future times and orders within
each frailty type. The command averages these probabilities with the landmark
posterior. Conditional on the frailty type, future transitions follow the
fitted intensities, and each eligible intermediate event may occur once.

{pstd}
With constant effects of a future event, the command propagates the
probabilities of all reachable event histories through the piecewise-constant
hazard intervals using matrix exponentials. With fitted bands for time since
a future event, it integrates over its occurrence time by adaptive numerical
quadrature. This preserves the duration clock of each trigger. The latter
calculation can take substantially longer with several pending events and
lag bands. Calendar and baseline duration effects, known external schedules,
and covariate interactions apply along each history.

{pstd}
{cmd:eventstop(end_ann=3)} declares that a fitted trigger-stop variable named
end_ann records the occurrence of modeled event 3. If event 3 is pending,
the projection ends the shift at the exit time along each integrated event history.
The observed future exit time is never used. Supply multiple mappings separated
by spaces. The declaration applies to every fitted use of that stop variable
and must agree with the recorded exposure history up to the landmark.
An event-linked stop closes its window even if the opening event has yet to
occur. If both effects should persist after exit, fit both shifts without
a stop. Modeled trigger starts are recognized from {cmd:@#} (or {cmd:other})
in the fitted specification.

{pstd}
Use {cmd:scheduled} only for external starts and stops known at the landmark.
A missing external start specifies absence throughout the forecast. For a
modeled future start, use an equation reference in the fit. For a modeled
future stop, supply its mapping. The command cannot infer either relationship
from matching dates. Future censoring times are never used as transition
rules. {cmd:closed#} honors a closure already observed by the landmark.
A pending process is projected at risk until it occurs or a declared endpoint
ends the path. Additional eligibility windows or future events that permanently
close just one intermediate process require a model for that closure and are
outside version 0.7.0. A needed open process with unknown status before the
landmark cannot be projected. To predict post-exit mortality, fit mortality
using follow-up after exit.

{pstd}
Forecasts stay within each hazard's fitted calendar periods by default.
With {cmd:calendarcuts()}, the prediction clock uses the original numeric
cuts on the {cmd:origin()} scale. A cut starts a new period. A cumulative
risk ending exactly at the cut integrates exposure through that instant,
and an instantaneous hazard evaluated there uses the entering period.
{cmd:extendcalendar} carries the nearest fitted effect forward or backward
outside the fitted periods. If an older fit contains only a single period
and lacks its period label, refit or specify {cmd:extendcalendar}.
Prediction in the final open duration band uses that band's fitted rate.

{title:Standardization and inference}

{pstd}
Without an if/in qualifier, {cmd:toehazmargins} averages over eligible members
of e(sample). An explicit qualifier defines the target dataset, including for
restored estimates whose e(sample) is unavailable. Reapply the original
sampling restrictions when that is the desired population. Keep the same
population across horizons when comparing them. Individual predictions use
the indicated observations. Baseline covariates and history variables must
be available for the relevant subjects.

{pstd}
{cmd:at(age0 = 45 55)} assigns the stated baseline age to everyone in turn.
For multiple covariates use, for example, {cmd:at(age0=(45 55) plan=(0 1))}.
This produces four covariate profiles, with the last variable varying fastest.
Predictions average over the remaining covariates in the population. The
command updates the history likelihood and future hazards at each profile,
including factor terms and duration interactions. {cmd:at()} describes baseline
covariate profiles for the specified histories. Changing the date of an
endogenous event would require a separately defined intervention.

{pstd}
Both commands check factor levels against the estimation sample and check
whether a requested covariate combination is estimable in the fitted design.
For example, if {it:z} equals twice {it:x} in the fit, set both together
with {cmd:at(x=1 z=2)}. Changing {it:x} alone can violate that relation.
An empty cell in a fitted factor interaction can also make a prediction
unidentified. The commands report an error for an unsupported profile.
New fits store these checks with the estimates. For an older fit that
requires the original factor levels or covariate relationships, use the
estimation data with its {cmd:e(sample)} indicator, or refit.

{pstd}
{cmd:over(group)} averages within the observed levels of a numeric grouping
variable. With both {cmd:over()} and {cmd:at()}, group membership is fixed
before assigning the profiles. Subjects with missing grouping or profile
covariates are excluded. {cmd:contrast(difference)} subtracts the first profile
from each later one at the same horizon and component within each group.
With a single profile, it compares groups against the lowest observed group.
{cmd:contrast(ratio)} uses these same references as denominators. A ratio
requiring a log interval is reported as missing when either estimate is zero.
Joint uncertainty across all estimates uses the fitted covariance, including
cross-group covariance for clusters spanning multiple groups.

{pstd}
{cmd:plot} displays the standardized estimates over the supplied horizons with
pointwise confidence bands, one series per profile, group and component.
{cmd:saving(filename, replace)} exports a Stata dataset with all plotted
estimates and limits, including when {cmd:plot} is omitted. Each row identifies
the observed group, profile values, horizon and named component. The fitted
estimates and source data remain available after the command returns.

{pstd}
The delta-method covariance is J e(V) J'. It includes the derivatives of
the frailty probabilities and gaps, landmark posterior weights, transition
rates and, for marginal hazards, the denominator at the horizon. Clustered
fits use their stored clustered covariance. Inference conditions on the
chosen standardization population, its histories, and the fitted support
and constraints. Intervals for levels and differences are pointwise normal
intervals. Ratio intervals are constructed on the log scale.

{title:Stored results}

{phang}
{cmd:r(table)} contains the at value, horizon, estimate, standard error and
confidence limits. Its first column holds the profile number when several
covariates are set. {cmd:r(at)} gives the covariate values of each profile.

{phang}
{cmd:r(index)} maps the same rows to group ID, group value, profile number,
component number and eligible group size. {cmd:r(components)} gives the
ordered component names. {cmd:r(N)} counts eligible forecast rows once across groups.

{phang}
{cmd:r(J)} and {cmd:r(V)} are the gradients and joint covariance of all rows
of {cmd:r(table)}. {cmd:r(contrast)} gives the compared and reference row
numbers followed by the contrast, standard error and limits.
{cmd:r(contrast_V)} is the joint covariance of the contrasts.

{title:Net first-sanction risk in Rotterdam}

{pstd}
After the men's two-type fit in {cmd:toehaz_example.do}, predict from spell
entry. The 21-day standardized risk is 7.652 per 1,000 spells (SE 0.329).

{phang2}{cmd:. predict double p21, outcome(2) horizon(21)}{p_end}
{phang2}{cmd:. toehazmargins, outcome(2) horizons(21) per(1000)}{p_end}

{title:Account activation example}

{pstd}
If equation 1 is account cancellation and equation 2 is activation, the
following commands give six-month occupancy probabilities, expected active
months before cancellation, and a comparison across two subscription plans.

{phang2}{cmd:. toehazmargins, outcome(1) track(2) statistic(state) horizons(0 3 6) plot}{p_end}
{phang2}{cmd:. predict double active_months, outcome(1) track(2) statistic(time) component(s_1) horizon(6)}{p_end}
{phang2}{cmd:. toehazmargins, outcome(1) horizons(3 6) at(plan=0 1) contrast(difference) per(1000)}{p_end}

{pstd}
Run {cmd:toehaz_states_example.do} from the package to simulate
the data, fit the model and check the results against known identities.

{title:Forecast from a later landmark}

{pstd}
For subjects experiencing event 2, predict event 1 before event 3 over the year
after event 2. Here elapsed times are in days and incident2 marks an observed
event 2. The fitted event links and the risk set must support this forecast.

{phang2}{cmd:. predict double p if incident2, outcome(1) competing(3) landmark(t2) horizon(365)}{p_end}
{phang2}{cmd:. toehazmargins if incident2, outcome(1) competing(3) landmark(t2) horizons(90 365) at(age0=45 55) per(1000)}{p_end}

{pstd}
With mortality shifts {cmd:shift1(@2 @3) shiftstops1(end_ann .)}, suppose
end_ann measures exit. Count all deaths in the year after announcement with

{phang2}{cmd:. predict double p_all if incident2, outcome(1) landmark(t2) horizon(365) eventstop(end_ann=3)}{p_end}
{phang2}{cmd:. toehazmargins if incident2, outcome(1) landmark(t2) horizons(90 365) eventstop(end_ann=3) per(1000)}{p_end}

{pstd}
Add {cmd:competing(3)} to count only deaths before exit. Run
{cmd:toehaz_future_example.do} for a synthetic example with clustered standard
errors and a closed-form comparison.
