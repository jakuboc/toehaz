{smcl}
{* version 0.8.3, 15dec2026}{...}
{title:Predictions and standardized comparisons after toehaz and toehazselect}

{pstd}
{cmd:predict double newvar} {ifin}{cmd:,}
[{cmd:outcome(}{it:j}{cmd:)} {cmd:horizon(}{it:h}{cmd:)}
{cmd:statistic(}{it:name}{cmd:)} {cmd:component(}{it:label}{cmd:)}
{cmd:track(}{it:equations}{cmd:)} {cmd:landmark(}{it:time or variable}{cmd:)}
{cmd:competing(}{it:equations}{cmd:)} {cmd:per(}{it:#}{cmd:)}
{cmd:eventstop(}{it:stopvar=# ...}{cmd:)} {cmd:closeon(}{it:process=event ...}{cmd:)}
{cmd:scheduled} {cmd:extendcalendar}]

{pstd}
{cmd:toehazmargins} {ifin}{cmd:,} [{cmd:horizons(}{it:numlist}{cmd:)}
{it:prediction options} {cmd:at(}{it:var1 = (numlist) var2 = (numlist) ...}{cmd:)}
{cmd:intervene(}{it:j}{cmd:)} {cmd:decompose(}{it:k}{cmd:)}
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
For fits made with version 0.7.0 or later, use {cmd:predict} directly. A fit saved
with public {cmd:toehaz} 0.6.1 retains its earlier prediction dispatch.
Use {cmd:toehaz_p double newvar, ...} for those estimates. Refitting with
version 0.7.0 or later also saves the information needed to check new
covariate profiles. Refit saved {cmd:shiftinteract#()} models that
predate the overlap checks before prediction.

{title:Predictions with repeat spells}

{pstd}
After a fit with {cmd:subject()}, predictions refer to individual spells.
Supply {cmd:origin()} when fitting to align spell clocks. For a target spell
beginning at a with elapsed landmark L, the posterior uses each related
spell in memory through calendar time a + L. Completed spells contribute
their effective endpoints, an overlapping spell contributes only its observed
portion, and later spells contribute nothing. For ordinary predictions, a recorded failure exactly at
the landmark enters the posterior. Paired interventions use the history
immediately before that instant. All spell-specific events and trigger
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
endpoints. At an exact duration, calendar or shift cut, the rate uses the
entering band, including any {cmd:shiftcov}{it:j}{cmd:()} slopes. A scheduled
shift is active at its start and off at its stop. Cumulative risks through
a cut include only the exposure up to that instant. Within a subject the
rate averages over frailty types and future paths still at risk.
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
For an equation fitted with {cmd:closed#}, ordinary censoring ending
at or before the landmark establishes permanent closure. Its earlier
exposure contributes to the frailty posterior and its subsequent hazard is
zero. This applies to the target, competing endpoints, and intermediate
events. A closure observed after the landmark never determines a forecast.
Future death or continued employment is never an eligibility requirement.
The fitted durations and event flags define observed histories and must be
present. Noneligible individuals have missing individual predictions.

{pstd}
When the fit includes {cmd:entryactive}{it:j}{cmd:()}, flagged spells
begin with event {it:j} already in their history, even at landmark zero.
Its shift clock runs from spell entry. It contributes no event count or
exposure to the frailty posterior. A first-event forecast for a different
outcome can include these spells if they meet its other eligibility rules.
They are outside the risk set when {it:j} is the target, a competing
endpoint, or the event chosen in {cmd:intervene()}. If a declared
{cmd:closeon()} rule uses {it:j} as a blocker, that closure takes effect
from entry. Retain the entry indicator when restoring estimates. When
{cmd:e(sample)} is unavailable after {cmd:estimates use}, give
{cmd:toehazmargins} an explicit {cmd:if} or {cmd:in} for the forecast cohort.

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
Ordinary risk and survival forecasts include events recorded at the
landmark. A pending event can still occur later under its fitted hazard.
With one pending intermediate, the calculation integrates over its
possible dates analytically, including when several endpoints compete.
For competing risks, it skips empty intervals and processes only the
intervals that can contribute by each horizon.
With two pending intermediates and only one endpoint, the calculation
accounts for each possible order under {cmd:closeon()}. For example,
dispatch first can rule out an invitation while leaving cancellation
possible. If invitation comes first, cancellation can precede or follow
dispatch. Without closure, the model also allows invitation after dispatch.

{pstd}
For {cmd:intervene()}, the command first forces or suppresses the chosen
event. It then applies the same integration rules to the events still
open in each arm. The two arms share the pre-intervention posterior.
The restrictions on {cmd:decompose()} still apply.

{pstd}
The calculation splits event times where a lag cut meets a fixed rate
change or horizon. When both intermediates can occur, it integrates over
the second date analytically and uses error-controlled quadrature over
the first. Each shift keeps its own clock. Survival sums the paths still
free of all endpoints. For state probabilities, times and hazards, the
command integrates the final stage directly once no intermediate can
occur. The general solver handles other structures using matrix
exponentials or adaptive quadrature. Standard errors include uncertainty
in the fitted rates and the landmark frailty weights.

{pstd}
For a risk curve, put all horizons in one {cmd:horizons()} list. On larger
samples with two pending intermediates and one endpoint, the command can
automatically use JAX on the CPU to calculate ordinary risks and their
derivatives together. The first call may take longer while JAX compiles
the calculations. Later calls in the same session can reuse that code.
For very small risks after the second event, the command calculates
incidence directly to avoid subtracting nearly equal probabilities.
If an interval fails the accuracy check, the command splits it further
or uses the standard integration routine. No extra option is needed.

{pstd}
Long forecasts report completed eligible spells for the current group and
covariate profile. {cmd:quietly} suppresses progress output.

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
Use {cmd:closeon(process=event ...)} with {cmd:predict} or {cmd:toehazmargins}
when a modeled event permanently ends eligibility for an intermediate event.
For example, {cmd:closeon(2=3)} sets the future intensity of process 2 to zero
once event 3 occurs. The outcome and other open processes can still occur.
The forecast integrates the blocker time under its fitted hazard. This rule
also applies within each arm of {cmd:intervene()}. Fit the intermediate equation
with its effective observed time at risk. Use {cmd:competing()} when the
blocking event ends follow-up for the target. A needed open process with unknown status before the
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

{title:Paired event-timing policies}

{pstd}
{cmd:intervene(}{it:j}{cmd:)} compares forcing the first occurrence of
modeled event {it:j} at the landmark with suppressing it through each
requested horizon. Specify the target with {cmd:outcome()} and any terminal
competitors with {cmd:competing()}. The selected event must be a distinct
nonterminal process. Both arms use the same spells at risk, baseline profile,
and frailty weights. Other modeled events evolve under the fitted hazards
of each arm. The selected event has no natural transition in either arm.

{pstd}
For these policies the landmark is immediately before recorded events on its
date. Exposure runs up to the landmark. Only failures strictly earlier enter
the frailty posterior, including in other spells when using {cmd:subject()}.
A recorded natural selected event, exit, death, or end of observation exactly
at the landmark does not exclude someone who was at risk just before it.
The forced event comes first at that instant, before prospective stochastic
transitions. Its occurrence contributes no density factor and supplies no
evidence of latent type. A zero horizon gives zero first-event risk in both
arms. Ordinary forecasts retain their after-event landmark convention.

{pstd}
Use {cmd:closeon(process=event ...)} when occurrence of a modeled event
permanently closes another intermediate process. For example, {cmd:closeon(2=3)}
means event 3 ends eligibility for event 2. A prior occurrence of event 3
excludes a spell from an intervention on event 2. In prospective histories the
closure takes effect on the path where it occurs. Multiple blockers can be
listed for a process. Target and competing endpoints are absorbing and cannot
be closure recipients. Supply effective risk durations at estimation, including
the earlier endpoint for a process that can close. The prediction declaration
cannot change the fitted likelihood. When both events of a closure pair occurred at the same recorded time in a
contributing history, {cmd:ties()} must put the process before its blocker.
Spells outside the eligible population are checked when their history
contributes to an eligible spell's shared-frailty posterior.

{pstd}
Use {cmd:@#} for modeled onsets and {cmd:eventstop(var=#)} for modeled stops.
The commands cannot infer event links from variables containing realized dates.
External schedules affecting a paired forecast require {cmd:scheduled} and
must be known before intervention. This specification supports first events and
permanent closure. Reopening, delayed eligibility, and recurrent transitions
require a different model. Use {cmd:intervene()} for cumulative risk. Omit
{cmd:track()}, {cmd:component()}, and {cmd:contrast()}.

{pstd}
For each group, profile and horizon, the first three rows of {cmd:r(table)}
report
{cmd:force_now}, {cmd:defer}, and {cmd:difference} (force minus defer).
{cmd:r(index)} and {cmd:r(components)} identify the rows. {cmd:r(J)} and
{cmd:r(V)} cover all rows jointly. The difference uses the difference of the
two gradients and the fitted {cmd:e(V)}, including clustered covariance.
{cmd:per()} scales all estimates and their SEs, including the additional
rows requested with {cmd:decompose()}. Limits are
pointwise normal delta-method intervals. This is a model-based comparison.
A causal interpretation additionally requires a well-defined intervention,
adequate support, and assumptions that the other fitted intensities and
latent-type distribution remain valid under the policy.

{pstd}
For mortality (1), announcement (2), and exit (3), follow mortality through
exit. Set announcement follow-up to end at announcement, exit, death or
censoring, whichever occurs first. Set exit follow-up to end at exit, death
or censoring. The two persistent shifts in mortality keep their own clocks.

{phang2}{cmd:. toehaz dur adur xdur, failures(died ann_failure exit_event) id(id) shift1(@2 @3) shiftinteract1(1 2) shift2(none) shift3(@2) closed2 closed3 ties(2 3 1) vce(cluster ico)}{p_end}
{phang2}{cmd:. toehazmargins, outcome(1) intervene(2) closeon(2=3) landmark(365) horizons(365 730) per(1000)}{p_end}

{pstd}
Writing A for the announcement shift and X for the exit shift, the four
mortality log-rate increments are 0, A, X, and A + X + {cmd:[postjoint1]_cons}.
An exit keeps the announcement clock running until its fitted stop, if any.

{pstd}
This counts all deaths, including deaths after exit. Add {cmd:competing(3)}
to count only deaths before exit. The same margins call works if the fitted
model omits {cmd:shiftinteract1()}. Run {cmd:toehaz_intervention_example.do}
for a synthetic application using another equation order and time scale.

{title:Splitting an intervention risk by event order}

{pstd}
{cmd:decompose(}{it:k}{cmd:)} reports how much of each arm's cumulative
incidence occurs before and after modeled event {it:k}. For example, to
count all deaths and show the contributions before and after exit, use

{phang2}{cmd:. toehazmargins, outcome(1) intervene(2) decompose(3) closeon(2=3) landmark(365) horizons(365 730) per(1000)}{p_end}

{pstd}
All rows use the same starting population. A worker who dies before
leaving contributes to the first part. A worker who leaves and then dies
within the horizon contributes to the second part. The model averages
over possible future exit dates in each arm. The second part is deaths
after exit per 1,000 starting workers. Its denominator includes workers
who never exit. Both parts can change just because the policy changes
the timing of exit.

{pstd}
Specify {cmd:intervene()} and omit {cmd:competing()}. Choose one modeled
intermediate equation distinct from the target and intervention. This
event need not change the target rate. If the forecast requires another
pending intermediate event, omit {cmd:decompose()} to obtain total risks.
The intermediate event's status must be known up to the landmark. A
prior occurrence, including an entry-active state, puts all subsequent
risk in the after part if the spell is otherwise eligible. A permanent
closure without occurrence puts all risk in the before part, including
when forcing the intervention closes the process. Recorded failures at
the landmark follow the usual left-limit intervention convention.

{pstd}
For each group, profile and horizon, rows 1 to 3 retain the usual totals.
Rows 4 to 6 are {cmd:before_force}, {cmd:before_defer}, and
{cmd:before_difference}. Rows 7 to 9 are {cmd:after_force},
{cmd:after_defer}, and {cmd:after_difference}. Each difference is force
minus defer. The after estimates and gradients equal total minus before.
The joint covariance includes the covariance between those rows.
All parts use the same fitted model. When both specifications are supported,
the before part agrees with {cmd:competing(}{it:k}{cmd:)} on the same
eligible spells still free of event {it:k} at the landmark. A separate model
ending follow-up at that event can give different estimates.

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
including factor terms, duration interactions and {cmd:shiftcov}{it:j}{cmd:()}
modifiers. {cmd:at()} holds the specified histories fixed. Variables that
supply event times, failures or tie ranks cannot be changed. A covariate
named {cmd:other} can be changed when {cmd:shift1(other)} uses the keyword
for a modeled event. Use {cmd:intervene()} to change modeled event timing.

{pstd}
For example, after {cmd:shift1(@2) shiftcuts1(3)}
{cmd:shiftcov1(1: c.score ib0.plan)}, the command
{cmd:toehazmargins, outcome(1) intervene(2) horizons(2 7) at(score=(-1 1)) over(plan) per(1000)}
compares forcing event 2 now with deferring it. In the force arm, each
profile's first band applies for three time units and its second band
thereafter, subject to fitted stops. In the defer arm neither applies.
An independent main effect in {cmd:x1()} enters both arms. With natural
event timing, each possible onset starts the corresponding clock. The
same rule applies to other modeled triggers along each projected path.
Observed future failures never set their onset in these forecasts.

{pstd}
All statistics use the full fitted band equations. The derivatives
include modifier slopes, their contributions to history and future rates,
and their covariance with other estimates. A modifier used only by
{cmd:shiftcov}{it:j}{cmd:()} can be varied in {cmd:at()} and is checked
against the fitted design even after saving and restoring estimates.
Run {cmd:toehaz_shiftcov_example.do} for an example on simulated accounts.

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
ordered component names. {cmd:r(N)} counts eligible forecast rows once across
groups. With {cmd:decompose()}, {cmd:r(decompose)} gives the intermediate
equation number as a local macro.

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

{title:A one-year forecast of paid-work exits in Rotterdam}

{pstd}
One Rotterdam recipient received his first sanction on 1 March 2002. His
welfare spell ended on 10 May with the destination recorded as "other
reason". That exit contributes to estimation. Both forecasts go back to
just before 1 March, when he was receiving welfare and eligible for a
first sanction. In one forecast he gets a sanction that day. In the other
his first sanction is deferred for 365 days. Both exits remain possible
at the fitted rates for the corresponding policy.

{pstd}
The recorded May exit date supplies no future information to either
forecast. On 1 June there is still a chance he is on welfare under each
policy. A paid-work exit on 1 June means that he leaves welfare that day
and the welfare office records paid work as the reason. If he left welfare
in May for another reason and then found a job in June, his welfare spell
would still have ended in May.

{pstd}
Run {cmd:toehaz_rotterdam_forecast.do} to load the archive, fit the three
equations and reproduce the results. Pass the original CSV as its first
argument to run offline. This illustration splits the destinations pooled
in the men's Table II replication. Equation 1 is exit recorded as paid
work (code 11), equation 2 is any other recorded exit, and equation 3
is first sanction. The model uses all 17,055 men's spells. For the forecast,
{cmd:if sanctioned == 1} selects spells with a recorded first sanction.
For each of those spells {cmd:sanction_days} is the elapsed time from entry
to its own sanction. Both forecasts start just before that sanction.

{phang2}{cmd:. toehazmargins if sanctioned == 1, outcome(1) intervene(3) competing(2) landmark(sanction_days) horizons(365) per(100)}{p_end}

{pstd}
Across 2,130 sanctioned spells (2,103 men), the model predicts 12.61
paid-work exits per 100 spells with sanction on the recorded date and 13.38
with a year's deferral. The paired difference is -0.76 per 100 (95% CI
-2.29 to 0.77, clustered by recipient). A change in the rate of exit for
other reasons can change these risks by changing time spent on welfare.

{pstd}
Both forecasts project 365 days using the fitted exit rates. All 925 spells
whose horizon falls after the archive closes contribute to both averages.

{title:Invitation and dispatch example}

{pstd}
Run {cmd:toehaz_intervention_example.do} to fit the simulated account model.
This do-file replaces the data in memory. Compare an invitation at month
two with deferral and split cancellations by whether dispatch occurs first.

{phang2}{cmd:. toehazmargins, outcome(2) intervene(3) closeon(3=1) landmark(2) horizons(3 8) per(100) decompose(1)}{p_end}

{pstd}
Over eight months the paired difference per 100 starting accounts is
12.410 cancellations, comprising 3.359 before dispatch and 9.051 after
dispatch. The command integrates over possible dispatch dates separately
under each policy.

{title:Natural course with closure}

{pstd}
In {cmd:toehaz_intervention_example.do}, dispatch (1) ends eligibility for an
invitation (3). Cancellation (2) remains possible after dispatch. To let
invitations occur naturally before dispatch, use

{phang2}{cmd:. predict double p_cancel, outcome(2) closeon(3=1) landmark(2) horizon(8)}{p_end}
{phang2}{cmd:. toehazmargins, outcome(2) closeon(3=1) landmark(2) horizons(3 8) per(100)}{p_end}

{pstd}
The ordinary forecast includes eligible accounts already invited or dispatched
and conditions on events recorded at the landmark. The paired comparison
requires accounts eligible for invitation immediately before the landmark.
Specify a common risk set if comparing the natural course and the two policies,
and account for events tied with the landmark.

{pstd}
To predict dispatch before cancellation, treat cancellation as a competing
endpoint. An invitation can still occur while the account awaits dispatch.

{phang2}{cmd:. toehazmargins, outcome(1) competing(2) landmark(2) horizons(3 8) per(100)}{p_end}

{pstd}
At eight months, the model predicts 44.787 dispatches per 100 accounts
among the 1,893 open accounts awaiting dispatch at month two. Add
{cmd:statistic(survival)} to estimate how many per 100 remain open and
undispatched. An invitation alone does not remove an account from that group.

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
