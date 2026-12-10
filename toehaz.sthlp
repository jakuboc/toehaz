{smcl}
{* version 0.7.2, 10dec2026}{...}
{title:toehaz}

{pstd}
Multivariate timing-of-events model with piecewise-exponential hazards and
discrete correlated frailty. Estimation uses {help mlad} with a JAX
log likelihood, automatic gradient, and automatic Hessian.

{title:Syntax}

{p 8 12 2}
{cmd:toehaz} {it:time1 time2 [time3 ... timeK]} {ifin}{cmd:,}
{cmd:failures(}{it:d1 d2 [d3 ... dK]}{cmd:)}
[{cmd:id(}{it:spellid}{cmd:)} {cmd:subject(}{it:personid}{cmd:)}
{cmd:entryactive}{it:j}{cmd:(}{it:indicator}{cmd:)}
{cmd:x}{it:j}{cmd:(}{it:fvvarlist}{cmd:)}
{cmd:duration}{it:j}{cmd:(}{it:numlist}{cmd:)}
{cmd:durint}{it:j}{cmd:(}{it:fvvarlist}{cmd:)}
{cmd:shift}{it:j}{cmd:(}{it:triggers}{cmd:)}
{cmd:shiftcuts}{it:j}{cmd:(}{it:numlist}{cmd:)}
{cmd:shiftstops}{it:j}{cmd:(}{it:stops}{cmd:)}
{cmd:shiftinteract}{it:j}{cmd:(}{it:p q}{cmd:)} {cmd:closed}{it:j}
{cmd:origin(}{it:datevar}{cmd:)} {cmd:calendar(}{it:unit}{cmd:)}
{cmd:calendarcuts(}{it:numlist}{cmd:)}
{cmd:ties(}{it:order}{cmd:)} {cmd:frailty(}{it:model}{cmd:)}
{cmd:support(}{it:cellnames}{cmd:)}
{cmd:vce(}{it:vcetype}{cmd:)} {cmd:starts(}{it:#}{cmd:)}
{cmd:startmethod(}{it:method}{cmd:)} {cmd:emsteps(}{it:#}{cmd:)}
{cmd:from(}{it:matrix}{cmd:)} {cmd:constraints(}{it:numlist}{cmd:)}
{cmd:iterate(}{it:#}{cmd:)} {cmd:trace} {cmd:nolog} {cmd:notable} {cmd:level(}{it:#}{cmd:)}
{cmd:poolsetup(}{it:module}{cmd:)}]

{pstd}
List two to five elapsed-time variables. Their positions number the hazards.
For each hazard {it:j}, use its number in the option name, for example
{cmd:x3(i.group)} or {cmd:duration3(30 90)}. Supply one failure indicator per
time variable in the same order. No equation-count option is required.

{title:Data and risk sets}

{pstd}
Supply one row per spell. Each time is elapsed time from a common spell origin
to that process's first event or right censoring, or zero for a process
already active at entry. By default all processes start at risk.
Incident failures are coded 1. {cmd:id()} checks
uniqueness in the estimation sample. Missing times, failure indicators,
covariates, calendar origins, or specified IDs exclude that spell.
A missing external trigger time means the trigger never occurred during the
relevant follow-up. Supply complete external histories for that interpretation.

{phang}
{cmd:entryactive}{it:j}{cmd:(}{it:indicator}{cmd:)} identifies spells for
which first event {it:j} is known to be active when observation begins.
Supply a numeric 0/1 variable observed for every included spell.
On flagged spells, both the duration and
the failure indicator of equation {it:j} must be zero. The three possible
records at time zero have the following meanings.

{p 8 12 2}With entry flag 1 and failure 0, the source contributes exactly 1 for
every frailty type. Its {cmd:@}{it:j} shift is available to every receiver
from entry, including failures at zero. Its lag clock starts at zero;
its fitted stops, bands, and interactions apply normally.{p_end}
{p 8 12 2}With entry flag 0 and failure 1, the source contributes its incident
event density at zero. Its shift follows the usual {cmd:ties()} ordering
for other failures on that date.{p_end}
{p 8 12 2}With entry flag 0 and failure 0, the source contributes 1 and supplies
no shift. Ordinary censoring and {cmd:closed}{it:j} rules apply.{p_end}

{pstd}
Use the option separately for each applicable equation. A known entry
state resolves that source's history for its receivers even when
{cmd:closed}{it:j} is omitted. The model conditions on this state and
uses the fitted mixing distribution at entry. Selection into the state
before observation is outside the likelihood. Keep the indicator with
the data when using saved estimates for postestimation.

{pstd}
When hazard 1 depends on event 2, monitoring of event 2 must cover hazard 1's
risk interval. By default, if event 2 is censored earlier, hazard 1 also
stops there and a later hazard-1 failure becomes censored. The same rule
applies to each link in any direction. With several modeled triggers,
follow-up ends at the earliest loss of monitoring of an open trigger
source. Each spell is counted once per shortened hazard. An observed
source event can still affect another hazard when the source's own
likelihood contribution was shortened by loss of a different history.

{pstd}
{cmd:closed2} specifies that a subject censored for event 2 can never
subsequently experience the eligible trigger. It keeps hazard 1 under
observation. For example, an account can accept a trial invitation only
during its first 14 days. If invitation status is observed for the full
window, an account that declines or lets the invitation expire can still
be followed for event 1. {cmd:closed}{it:j} applies this rule to event {it:j} as a source for any other hazard.
If some accounts leave the study earlier, account for those observation
limits in the supplied follow-up times. When
a terminal event ends another process's risk period, encode that end in the
receiving process's time and failure indicator.

{title:Repeated spells}

{pstd}
{cmd:subject(personid)} groups the rows sharing one latent type. A numeric
or string identifier is accepted. The optional {cmd:id(spellid)} checks
uniqueness of spell records. Without {cmd:subject()}, each row draws its
own type. Covariates, triggers, failures and elapsed clocks are spell-specific.
The model conditions on spell entries and treats spells as independent given
the common type and their modeled histories.

{pstd}
For person i and type m, multiply the conditional likelihoods of all observed
spells, then average the product using the estimated type probabilities.
{cmd:frailty(independent)} factors the distribution across hazards while
sharing each hazard's draw across spells. {cmd:vce(robust)} uses one score
per person. With {cmd:vce(cluster group)}, each person must belong to one
group in the estimation sample. With {cmd:frailty(none)}, grouping changes
the scores used for inference, while the fitted likelihood and coefficients
are the pooled ones.

{title:Hazard specification}

{phang}
{cmd:x1()} and {cmd:x2()} specify subject-level covariates, including
factor variables and interactions. Each hazard has its own intercept and
coefficients.

{phang}
{cmd:duration1()} and {cmd:duration2()} give increasing positive elapsed-time
cutpoints. For example, {cmd:duration1(30 90)} fits three baseline rates on
[0,30), [30,90), and [90,infinity). The first band is the reference.
The later log rate ratios are {cmd:[dur1_2]_cons} and {cmd:[dur1_3]_cons}.
Omitting cutpoints gives a constant baseline.

{phang}
{cmd:durint1()} and {cmd:durint2()} interact the specified baseline
covariates with the nonreference duration bands in the corresponding
{cmd:duration1()} or {cmd:duration2()} grid. Include the same covariate in
{cmd:x1()} or {cmd:x2()} to estimate its first-band slope. For example,
with {cmd:x1(score) duration1(30 90) durint1(score)}, the slope from day
30 up to day 90 is {cmd:[hazard1]score + [dur1_2]score}. The duration
equation's intercept is the band change at score zero. Factor-variable
notation and multiple covariates are supported.

{phang}
{cmd:origin()} records spell entry on a common time scale in the units of
the durations. With {cmd:calendar(year)}, {cmd:calendar(quarter)}, or
{cmd:calendar(month)}, supply Stata daily dates and measure time in days. Exposure splits on actual
calendar boundaries. An event on January 1 uses the new year's coefficient.
The earliest observed period is the reference separately in each equation.
Examples of coefficient names are {cmd:[cal2020_1]_cons} and
{cmd:[cal2020q2_2]_cons}.

{phang}
{cmd:calendarcuts()} specifies strictly increasing period starts on the
same absolute clock as {cmd:origin()}. Use it in place of {cmd:calendar()}
for an irregular or historical calendar. For example, with
{cmd:origin(entry) calendarcuts(90 181)}, a spell entering at 80 crosses
the first cut after 10 time units. A failure at that instant uses the new
period. Exposure up to the cut belongs to the preceding period.
Each hazard uses its earliest observed period as the reference. The
coefficient {cmd:[calcut2_1]_cons} is the effect in hazard 1 of the
period starting at the second supplied cut, relative to that reference.
Cuts outside a hazard's follow-up are skipped, with the original numbering
retained. A censoring at the last cut alone contributes no new period.

{phang}
{cmd:shift1()} and {cmd:shift2()} list the triggers entering the indicated
hazard. Use {cmd:@1}, {cmd:@2}, and so on for a modeled process's
observed failure or known active entry state. For example {cmd:shift3(@1 @2)} gives events 1 and 2
separate effects on hazard 3. In a two-hazard model, {cmd:other} names
the other process. A hazard cannot use its own event as a trigger.
An external numeric variable gives elapsed time to a separately observed
trigger. Use {cmd:none} to turn off all shifts for that hazard. With two hazards the default is {cmd:other} in both equations.
With three or more hazards the default is {cmd:none} in every equation. Negative external times represent triggers
before the common origin. A trigger at time zero is already active there.

{phang}
{cmd:shiftcuts1()} and {cmd:shiftcuts2()} give increasing positive cutpoints
in time since a trigger. The grid applies to each listed trigger in the
receiving hazard. Each trigger gets its own coefficients.
{cmd:shift1(other training_day) shiftcuts1(7 30)} gives six log hazard
ratios in hazard 1. For each trigger they apply over [0,7), [7,30),
and [30,infinity) after it occurs. Before that trigger the multiplier is
one. Overlapping triggers multiply. Without cutpoints, one constant shift
is estimated per trigger. {cmd:[post1_2_3]_cons} is the third band for the
second listed trigger in hazard 1. Exponentiate a single coefficient for
the hazard ratio relative to that trigger's pre-event period.

{phang}
{cmd:shiftinteract}{it:j}{cmd:(}{it:p q}{cmd:)} adds one constant to hazard
{it:j}'s log rate while both selected shifts are active. Number the shifts
from 1 in the order supplied to {cmd:shift}{it:j}{cmd:()}. For example,
{cmd:shift1(@2 @3) shiftinteract1(1 2)} adds {cmd:[postjoint1]_cons}
when both modeled events have occurred and both windows are open.
Each main effect uses its own original start, elapsed-time band and stop.
The interaction follows the fitted failure ordering on a tie and the
ordinary stop and handoff rules. Omit the option for additive log shifts.
One pair per outcome is supported. The fit checks exposure and failures
in the four joint states and checks whether the overlap indicator duplicates
a combination of other fitted rate terms. An unidentified free interaction
requires more independent variation or an identifying constraint. For example,
{cmd:constraint define 71 [postjoint1]_cons = 0} with {cmd:constraints(71)}
fixes the first equation's interaction at its additive value. A forecast
in an unobserved state then depends on that restriction. Refit interaction
models saved by the earlier local preview before using postestimation.
The same option applies to {help toehazselect} and to every frailty choice.

{phang}
{cmd:shiftstops1()} and {cmd:shiftstops2()} give one elapsed stop-time
variable per trigger, in the order listed in {cmd:shift1()} or {cmd:shift2()}.
Write a dot in a slot to leave that trigger open-ended. A missing stop
value for a subject also leaves the trigger open-ended. A missing start means
the trigger is absent. A finite stop can equal or follow its start, including
for triggers that precede entry. Stops use the same origin and units as
the trigger starts.

{pmore}
Exposure accrues from start up to stop. After stop the trigger multiplier
returns to one. An event exactly at a stop uses the final active multiplier.
If another trigger starts at that instant and precedes the outcome, the
arriving trigger takes effect and the earlier window ending there drops out.
A zero-length window can affect an event exactly at that instant and
contributes no exposure. Triggers with genuinely overlapping windows
multiply. For example, {cmd:shift1(other training_day) shiftstops1(report_end .)}
limits the report effect and leaves the training effect open-ended.

{phang}
For a common order, {cmd:ties(2 1 3)} puts event 2 first, event 1
second, and event 3 last when they share a time. List every event number
once. For subject-specific orders, {cmd:ties(rank1 rank2 rank3)} supplies
one numeric rank variable per hazard. At a tie that can change a failure's
rate, the receiver and its tied sources need distinct ranks in 1 through K
for each linked pair, with the smaller rank occurring earlier. Ranks on
unlinked pairs or untied observations need not be supplied.

{phang}
With two hazards, {cmd:ties(first)} orders event 1 before event 2 on every tied failure date.
{cmd:ties(second)} gives event 2 priority. {cmd:ties(order_var)} uses 1 or 2
on each tied subject's row. An explicit order is required when both events
are observed at the same time and either equation uses the other as a modeled trigger.
Only the later event can respond to the earlier one at that instant. No
exposure elapses between them. External triggers and duration/lag cutpoints
use the new band's rate at exact equality. The likelihood uses the supplied
continuous event times and order; grouped or interval-censored times require
a different observation model.

{title:Frailty and estimation}

{pstd}
With the {cmd:mlad} 1.3.3 fork or later, intervals that share duration,
calendar, trigger and duration-interaction values can reuse the time-varying
part of the hazard at each evaluation. The baseline predictor still uses
each subject's full covariates. With {cmd:frailty(none)}, JAX differentiates
each hazard separately to form the Hessian. Robust and clustered inference
use the joint subject scores. On supported CPUs, {cmd:toehaz} automatically
uses sparse matrix products for large sparse covariate designs and for large
sets of intervals with repeated time effects. All frailty specifications use
these products when computing likelihoods, derivatives, and subject scores.

{pstd}
{cmd:frailty(joint)} is the default. Each hazard has two possible latent
log-rate shifts, zero and an estimated value {it:u_j}. A subject draws
one joint type for the entire history. Conditional on that type, each
hazard contributes an event-density or right-censoring term over its
own risk period. The likelihood averages the resulting joint densities
over the type probabilities once per subject.

{pstd}
On the default full grid there are 2^K joint types for K hazards, K estimated shifts and 2^K - 1
free probability logits. Three hazards have eight cells, four have 16
and five have 32. For three hazards the shares are ordered
{cmd:p000 p100 p010 p110 p001 p101 p011 p111}. Within a cell label, the
jth digit indicates whether hazard j uses its second support value.
The first digit varies fastest across cells. The all-ones cell has
logit zero. For K above two, the shift equations are {cmd:u1}, {cmd:u2},
etc. With two hazards the existing equations remain {cmd:u}, {cmd:v},
{cmd:p00}, {cmd:p10}, and {cmd:p01}, with {cmd:p11} the reference.

{pstd}
{cmd:support(}{it:cellnames}{cmd:)} fits a joint model on exactly the
named cells. Other cells have probability zero. For example,
{cmd:support(p000 p100 p010 p001 p111)} retains five of the eight
three-hazard cells. The last retained cell in standard grid order is the
reference, irrespective of the order supplied. Four log odds are estimated
in this example. {cmd:matrix list e(mixing)} reports all eight shares.
Fixing a logit at -30 with {cmd:constraints()} gives a cell positive odds
of exp(-30) relative to the reference.

{pstd}
Free gaps and included cell logits can take Stata constraints.
For a margin with only one occupied level, the gap is normalized to zero
and its level is absorbed in the hazard intercept. A singleton support uses
the pooled likelihood. {cmd:startmethod(em)} uses the specified cells in
both the warm-up and final fit. {cmd:e(cells)}, {cmd:e(reference)},
{cmd:e(points)} and {cmd:e(gaps)} describe an explicit support.

{pstd}
{cmd:frailty(independent)} uses K independent Bernoulli margins with
logit equations {cmd:p1} through {cmd:pK}. {cmd:frailty(none)} removes
all latent shifts. Both options retain the specified cross-event effects.
Support labels can switch. {cmd:e(correlation)} contains the pairwise
frailty correlations, accounting for the signs of the support shifts.
A zero-variance frailty has undefined correlations, reported as missing.
Frailty correlations and post-event hazard ratios describe different
sources of dependence. A causal reading of a post-event coefficient requires the
study's timing, selection, and censoring assumptions.

{pstd}
{cmd:starts(#)} tries deterministic initial values and retains the highest
likelihood among converged runs. If none converges, inspect
{cmd:e(converged)} before using the best returned iterate. Mixtures default
to three starts with {cmd:startmethod(default)}. {cmd:startmethod(em)} and
{cmd:frailty(none)} default to one. {cmd:from(B)} passes a
Stata initial-value matrix to {cmd:mlad} and uses one start. Use
{cmd:matrix B = e(b)} to restart the same specification. {cmd:constraints()}
passes Stata linear constraints to the generated equations. For example,
{cmd:constraint define 1 [u]_cons = -30} fixes the second multiplier in
hazard 1 at exp(-30) when followed by {cmd:constraints(1)}.

{pstd}
{cmd:startmethod(em)} fits the no-frailty model on the joint estimation
sample and uses its integrated hazards to initialize a joint or independent
frailty model. The pooled fit applies the structural restrictions implied by
{cmd:constraints()}. During EM the covariate, duration, calendar and trigger
coefficients stay at their pooled values. EM updates the hazard intercepts,
support shifts and mixing logits within the full set of restrictions. For
example, fixing {cmd:[p10]_cons} at -30 fixes the odds of cell 10 relative
to the reference cell at exp(-30) throughout the warm-up and joint fit.

{pstd}
{cmd:emsteps(#)} sets the maximum number of EM updates per start (default 20).
The observed log likelihood is checked after each update. When constraints
involve hazard intercepts, support shifts or cell logits, feasible starting signs are
screened on evenly spaced estimation rows. EM then uses every subject.
{cmd:starts(#)} varies the initial separation of the support points and,
with joint frailty, the initial cell weights. All starts share one pooled fit.
Finally {cmd:mlad} optimizes the full model with the requested constraints and
{cmd:vce()}. Use {cmd:from()} for an explicit restart or {cmd:startmethod(em)}
for automatic pooling and EM. Different starts can reach different maxima.

{pstd}
By default Stata displays the log likelihood at each optimizer iteration.
Add {cmd:trace} to display the current coefficient vector as well.
With multiple starts, the iteration log is shown separately for each run.
Use {cmd:nolog} to suppress the iteration log. {cmd:notable} suppresses
the final results display while preserving {cmd:e(b)}, {cmd:e(V)}, and the
iteration log. Type {cmd:toehaz} after the fit to display the results.

{pstd}
{cmd:poolsetup(}{it:module}{cmd:)} is for wrapper authors fitting
{cmd:frailty(none)}. It passes a Python setup module to {cmd:mlad} so a
wrapper can reuse the pooled estimation sample, risk intervals, and design
matrices. Stata looks for {it:module}{cmd:.py} on its ado-path. A module
already on Python's import path also works. The module supplies
{cmd:mlad_setup(data)} and may supply {cmd:mlad_setup_design(data, design)}.
Delegate interval and design preparation to the corresponding functions in
{cmd:toehaz_ll}. The pooled likelihood and derivatives come from {cmd:toehaz}.
Ordinary fits use the built-in setup automatically.

{pstd}
{cmd:vce(oim)} uses observed information from the AD Hessian.
{cmd:vce(robust)} uses the sandwich covariance based on one automatically
differentiated score per subject. Robust and clustered inference require
a version of {cmd:mlad} supporting {cmd:scoretype(direct)}, such as the
1.3.0 fork.
{cmd:vce(cluster groupvar)} sums those scores within each group before
forming the sandwich and applies the G/(G-1) correction for G groups.
The cluster identifier can be numeric or string. Missing cluster identifiers
exclude a spell before sample checks and grid construction. At least two
observed clusters are required. {cmd:id()} identifies the spell row and
can be used alongside {cmd:vce(cluster groupvar)}.
{cmd:iterate()} defaults to 200 per start. Mixtures with tiny cell shares,
coincident support points, or nearly collinear calendar and duration effects
can have poorly determined parameters. Check {cmd:e(starts)}, the cell
shares, the covariance, and the available failures and exposure in each band.

{title:Examples}

{pstd}
Use {cmd:predict} for spell-level
predictions and {help toehazmargins} for standardized risks, contrasts,
and standard errors. Both commands use the fitted frailty distribution
and the available history through the landmark.

{pstd}
Use {help toehazselect} to search over joint frailty
supports and estimate the selected model with {cmd:toehaz}.

{pstd}
The main example fits the men's baseline in Table II of van der Klaauw and
van Ours (2013). It models welfare exit and first sanction in 17,055 spells
from 15,350 men. It uses {cmd:subject(idnr)} to share frailty and
{cmd:support(p10 p01)} to fit the two types in the paper. The do-file
downloads the data, builds the duration and bonus windows, and compares
selected estimates with Table II.
{browse "https://doi.org/10.1002/jae.1265":Journal article}.
{browse "https://doi.org/10.15456/jae.2022320.0731102574":Replication archive}.

{phang2}{cmd:net get toehaz, from("https://raw.githubusercontent.com/jakuboc/toehaz/main") replace}{p_end}
{phang2}{cmd:do toehaz_example.do}{p_end}

{pstd}
The second do-file, {cmd:toehaz_three_example.do}, simulates invitation,
activation and first report after signup. Activation can occur before an
invitation. Both earlier events can affect reporting.
{p_end}
{phang2}{cmd:toehaz t_invite t_activate t_report, failures(d_invite d_activate d_report) id(id) shift2(@1) shift3(@1 @2) frailty(joint) vce(cluster organization)}{p_end}

{title:Stored results}

{pstd}
{cmd:e(hazards)} is the number of modeled hazards.
{cmd:e(b)}, {cmd:e(V)}, {cmd:e(N)}, {cmd:e(ll)}, {cmd:e(converged)}, and
{cmd:e(sample)} describe the selected fit.
{cmd:e(N)} and {cmd:e(N_subjects)} count people, {cmd:e(N_spells)} counts
rows, and {cmd:e(sample)} marks spells. The identifier names are stored in
{cmd:e(subject)} and {cmd:e(id)} when specified.
With custom periods, {cmd:e(calendar)} is {cmd:custom},
{cmd:e(calendarcuts)} records the supplied cuts, and
{cmd:e(calendarcuts1)}, ..., {cmd:e(calendarcutsK)} record the cuts
used by each hazard.
{cmd:e(events1)}, {cmd:e(events2)}, {cmd:e(shortened1)}, and
{cmd:e(shortened2)} describe effective follow-up. Every numbered result extends through hazard K.
{cmd:e(durint1)}, {cmd:e(durint2)}, {cmd:e(shiftstops1)}, and
{cmd:e(shiftstops2)} record the corresponding options. Clustered fits
return {cmd:e(clustvar)}, {cmd:e(N_clust)}, and the model-based covariance
in {cmd:e(V_modelbased)}.
{cmd:e(entryactive}{it:j}{cmd:)} records the entry-state indicator for equation {it:j}.
{cmd:e(segments1)} and {cmd:e(segments2)} count the positive-length exposure
intervals actually used. Setup searches each time grid for cuts inside each
subject's risk window, merges coincident boundaries, and passes those
intervals to JAX. Event-time evaluations are kept separately. {cmd:e(mixing)} stores
the 2^K cell shares. {cmd:e(correlation)} stores the K by K matrix
of frailty correlations. For two-hazard mixture fits, {cmd:e(rho)} also
stores the scalar pairwise correlation. {cmd:e(starts)} reports log likelihood, convergence, and
return code by start. {cmd:e(startmethod)} records the selected starting
method. With {cmd:startmethod(em)}, {cmd:e(pooled_ll)} is the preliminary
log likelihood, {cmd:e(emsteps)} the requested limit, and {cmd:e(em_history)}
reports the full mixture log likelihood before and after EM and the number
of accepted updates for each start. {cmd:e(cmdline)} records the specification.

{title:Scope}

{pstd}
This release fits two to five first-event processes with a shared follow-up origin,
baseline covariates, arbitrary observed trigger lists, and calendar and
duration effects. The frailty draw applies to the unit specified by {cmd:subject()}. A
cluster identifier changes the covariance estimate. A shared event that
should contribute once per cluster requires a cluster-level likelihood.
Repeated occurrences within a spell and delayed entry require different risk sets.
