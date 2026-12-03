{smcl}
{* *! version 0.3.0 02dec2026}{...}
{title:toehaz}

{pstd}
Bivariate timing-of-events model with piecewise-exponential hazards and
discrete correlated frailty. Estimation uses {help mlad} with a JAX
log likelihood, automatic gradient, and automatic Hessian.

{title:Syntax}

{p 8 12 2}
{cmd:toehaz} {it:time1 time2} {ifin}{cmd:,}
{cmd:failures(}{it:d1 d2}{cmd:)}
[{cmd:id(}{it:idvar}{cmd:)}
{cmd:x1(}{it:fvvarlist}{cmd:)} {cmd:x2(}{it:fvvarlist}{cmd:)}
{cmd:duration1(}{it:numlist}{cmd:)} {cmd:duration2(}{it:numlist}{cmd:)}
{cmd:durint1(}{it:fvvarlist}{cmd:)} {cmd:durint2(}{it:fvvarlist}{cmd:)}
{cmd:origin(}{it:datevar}{cmd:)} {cmd:calendar(}{it:unit}{cmd:)}
{cmd:shift1(}{it:triggers}{cmd:)} {cmd:shift2(}{it:triggers}{cmd:)}
{cmd:shiftcuts1(}{it:numlist}{cmd:)} {cmd:shiftcuts2(}{it:numlist}{cmd:)}
{cmd:shiftstops1(}{it:stops}{cmd:)} {cmd:shiftstops2(}{it:stops}{cmd:)}
{cmd:ties(}{it:order}{cmd:)} {cmd:closed1} {cmd:closed2}
{cmd:frailty(}{it:model}{cmd:)} {cmd:vce(}{it:vcetype}{cmd:)}
{cmd:starts(}{it:#}{cmd:)} {cmd:from(}{it:matrix}{cmd:)}
{cmd:constraints(}{it:numlist}{cmd:)} {cmd:iterate(}{it:#}{cmd:)}
{cmd:trace} {cmd:nolog} {cmd:level(}{it:#}{cmd:)}]

{title:Data and risk sets}

{pstd}
Supply one row per subject. Each time is elapsed time from a common origin
to that process's first event or right censoring. Both processes start at
risk at time zero. Failures are coded 1 and censoring 0. {cmd:id()} checks
uniqueness in the estimation sample. Missing times, failure indicators,
covariates, calendar origins, or specified IDs exclude the entire subject.
A missing external trigger time means the trigger never occurred during the
relevant follow-up. Supply complete external histories for that interpretation.

{pstd}
When hazard 1 depends on event 2, monitoring of event 2 must cover hazard 1's
risk interval. By default, if event 2 is censored earlier, hazard 1 also
stops there and a later hazard-1 failure becomes censored. The same rule
applies in reverse. The command reports how many histories it shortens.

{pstd}
{cmd:closed2} specifies that a subject censored for event 2 can never
subsequently experience the eligible trigger. It keeps hazard 1 under
observation. For example, an account can accept a trial invitation only
during its first 14 days. If invitation status is observed for the full
window, an account that declines or lets the invitation expire can still
be followed for event 1. {cmd:closed1} is the counterpart.
If some accounts leave the study earlier, account for those observation
limits in the supplied follow-up times. When
a terminal event ends another process's risk period, encode that end in the
receiving process's time and failure indicator.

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
{cmd:origin()} takes the Stata daily date for day zero and requires
{cmd:calendar(year)}, {cmd:calendar(quarter)}, or {cmd:calendar(month)}.
All times and cutpoints must then be in days. Exposure splits on actual
calendar boundaries. An event on January 1 uses the new year's coefficient.
The earliest observed period is the reference separately in each equation.
Examples of coefficient names are {cmd:[cal2020_1]_cons} and
{cmd:[cal2020q2_2]_cons}.

{phang}
{cmd:shift1()} and {cmd:shift2()} list the triggers entering the indicated
hazard. {cmd:other} uses the other modeled process's observed failure.
An external numeric variable gives elapsed time to a separately observed
trigger. Use {cmd:none} to turn off all shifts for that hazard. The default
in each equation is {cmd:other}. Negative external times represent triggers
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
{cmd:ties(first)} orders event 1 before event 2 on every tied failure date.
{cmd:ties(second)} gives event 2 priority. {cmd:ties(order_var)} uses 1 or 2
on each tied subject's row. An explicit order is required when both events
are observed at the same time and either equation includes {cmd:other}.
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
use the scores from both hazards together.

{pstd}
{cmd:frailty(joint)} is the default. Conditional log hazard j consists
of the covariate index, duration and attained-calendar effects, post-trigger
effects, and the subject's latent intercept. The latent multipliers are
(1,1), (exp(u),1), (1,exp(v)), and (exp(u),exp(v)). The three logits p00,
p10, and p01 use cell 11 as their reference. The likelihood sums the four
class-specific joint densities using their class probabilities, once
per subject. Right-censored processes contribute their survival terms.

{pstd}
{cmd:frailty(independent)} factors the cell probabilities into two independent
Bernoulli margins. {cmd:frailty(none)} removes the latent multipliers. Both
options retain the specified cross-event effects. Support labels may switch.
The correlation in {cmd:e(rho)} accounts for the signs of u and v. Frailty
correlation and post-event hazard ratios describe different sources of
dependence. A causal reading of a post-event coefficient requires the
study's timing, selection, and censoring assumptions.

{pstd}
{cmd:starts(#)} tries deterministic initial values and retains the highest
likelihood among converged runs. If none converges, inspect
{cmd:e(converged)} before using the best returned iterate. Mixtures default
to three starts, and {cmd:frailty(none)} uses one. {cmd:from(B)} passes a
Stata initial-value matrix to {cmd:mlad} and uses one start. Use
{cmd:matrix B = e(b)} to restart the same specification. {cmd:constraints()}
passes Stata linear constraints to the generated equations. For example,
{cmd:constraint define 1 [u]_cons = -30} fixes the second multiplier in
hazard 1 at exp(-30) when followed by {cmd:constraints(1)}.

{pstd}
By default Stata displays the log likelihood at each optimizer iteration.
Add {cmd:trace} to display the current coefficient vector as well.
With multiple starts, the iteration log is shown separately for each run.
Use {cmd:nolog} to suppress the iteration log.

{pstd}
{cmd:vce(oim)} uses observed information from the AD Hessian.
{cmd:vce(robust)} uses the sandwich covariance based on one automatically
differentiated score per subject. Robust and clustered inference require
a version of {cmd:mlad} supporting {cmd:scoretype(direct)}, such as the
1.3.0 fork.
{cmd:vce(cluster groupvar)} sums those scores within each group before
forming the sandwich and applies the G/(G-1) correction for G groups.
The cluster identifier can be numeric or string. Missing cluster identifiers
exclude a subject before sample checks and grid construction. At least two
observed clusters are required. {cmd:id()} identifies the subject row and
can be used alongside {cmd:vce(cluster groupvar)}.
{cmd:iterate()} defaults to 200 per start. Mixtures with tiny cell shares,
coincident support points, or nearly collinear calendar and duration effects
can have poorly determined parameters. Check {cmd:e(starts)}, the cell
shares, the covariance, and the available failures and exposure in each band.

{title:Examples}

{pstd}The example do-file simulates 4,500 accounts from signup to first
alert and first report, with follow-up ending at 270 days. The two first
uses can occur in either order. Estimate a two-way model with a separate
coefficient for each direction before and after 30 days of post-event
exposure.{p_end}
{phang2}{cmd:toehaz t_alert t_report, failures(d_alert d_report) id(id) x1(i.team) x2(i.team) origin(signup) calendar(year) duration1(60 150) duration2(90) shift1(other) shiftcuts1(30) shift2(other) shiftcuts2(30) frailty(joint) starts(3) nolog}{p_end}

{pstd}Alert hazard ratio during the first 30 days after a report, relative
to the pre-report rate{p_end}
{phang2}{cmd:lincom [post1_1_1]_cons, eform}{p_end}

{pstd}A one-way specification in which only the alert hazard shifts after
the other event{p_end}
{phang2}{cmd:toehaz t_alert t_report, failures(d_alert d_report) id(id) x1(i.team) x2(i.team) shift1(other) shiftcuts1(30) shift2(none)}{p_end}

{pstd}From the checkout, run the simulated example in a fresh session with
{cmd:do toehaz_example.do}. With a net installation, first obtain the
ancillary do-file in your working directory with
{cmd:net get toehaz, from("/absolute/path/to/toehaz")}.{p_end}

{title:Stored results}

{pstd}
{cmd:e(b)}, {cmd:e(V)}, {cmd:e(N)}, {cmd:e(ll)}, {cmd:e(converged)}, and
{cmd:e(sample)} describe the selected fit.
{cmd:e(events1)}, {cmd:e(events2)}, {cmd:e(shortened1)}, and
{cmd:e(shortened2)} describe effective follow-up.
{cmd:e(durint1)}, {cmd:e(durint2)}, {cmd:e(shiftstops1)}, and
{cmd:e(shiftstops2)} record the corresponding options. Clustered fits
return {cmd:e(clustvar)}, {cmd:e(N_clust)}, and the model-based covariance
in {cmd:e(V_modelbased)}.
{cmd:e(segments1)} and {cmd:e(segments2)} count the positive-length exposure
intervals actually used. Setup searches each time grid for cuts inside each
subject's risk window, merges coincident boundaries, and passes those
intervals to JAX. Event-time evaluations are kept separately. {cmd:e(mixing)} stores
cell probabilities in the order 00, 10, 01, 11; {cmd:e(rho)} stores the
implied frailty correlation. These last two results are available for
mixture models. {cmd:e(starts)} reports log likelihood, convergence, and
return code by start. {cmd:e(cmdline)} records the specification.

{title:Scope}

{pstd}
This release fits two first-event processes with a shared follow-up origin,
baseline covariates, arbitrary observed trigger lists, and calendar and
duration effects. Recurrent events, delayed entry, general covariate
histories, and additional stochastic processes require extensions.
