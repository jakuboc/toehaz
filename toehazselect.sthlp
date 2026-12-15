{smcl}
{* version 0.8.3, 15dec2026}{...}
{title:toehazselect}

{pstd}
Select the support of a joint discrete frailty distribution for two to five
first-event hazards. The likelihood, risk sets, trigger timing, and interval
design agree with {help toehaz}. Once the search chooses the occupied cells,
the selector calls {cmd:toehaz} with {cmd:support()} and the search estimates
as starting values. {cmd:toehaz} fits its own likelihood using {help mlad}.
The other cells have probability zero. The standard errors are conditional
on the selected support and any gaps fixed at the floor.

{pstd}
After selection, {cmd:predict} and {help toehazmargins} use the final fit.
An ordinary forecast updates the weights of the selected types using the
history through the landmark, including events on that date. It averages
over possible future event dates under each type's fitted hazards.
For paired forecasts, {cmd:toehazmargins, intervene()} uses the selected
types and the same pre-intervention weights in both arms. With one
intermediate event and no competing endpoint, add {cmd:decompose()} to
report the total risk and its parts before and after the event. The joint
covariance and standard errors condition on the selected support.

{pstd}
You can restore a compatible saved final fit and request several horizons
in one {cmd:toehazmargins} call. The command uses the selected support
and the same forecast routines as after {cmd:toehaz}. There is no need
to repeat the search.

{title:Syntax}

{p 8 12 2}
{cmd:toehazselect} {it:times} {ifin}{cmd:,}
{cmd:failures(}{it:indicators}{cmd:)}
[{it:toehaz design and inference options}
{cmd:criterion(ll}|{cmd:bic)} {cmd:lltol(}{it:#}{cmd:)}
{cmd:maxpoints(}{it:#}{cmd:)} {cmd:starts(}{it:#}{cmd:)}
{cmd:warmstart(}{it:stored_estimate}{cmd:)}
{cmd:exclude(}{it:cellnames}{cmd:)} {cmd:floor(}{it:#}{cmd:)}
{cmd:floortol(}{it:#}{cmd:)} {cmd:iterate(}{it:#}{cmd:)}
{cmd:trace} {cmd:nolog} {cmd:level(}{it:#}{cmd:)}]

{pstd}
With {cmd:subject(personid)}, the pooled fit, forward and backward searches,
and final {cmd:toehaz} fit share the person's type across all their spells.
The BIC sample size counts people. Add {cmd:id(spellid)} to verify spell
uniqueness. {cmd:e(N_subjects)} counts people and {cmd:e(N_spells)} counts
estimation rows.

{pstd}
{cmd:entryactive}{it:j}{cmd:(}{it:indicator}{cmd:)} has the same meaning as
in {help toehaz}. The pooled model, search, and final fit condition on the
known spell-entry state. It contributes no exposure or incident failure to
equation {it:j}. Receiving hazards use its fitted shifts from entry.
The final fit saves the indicator name for prediction.

{pstd}
Use {cmd:shiftcov}{it:j}{cmd:()} exactly as in {help toehaz}.
For example, {cmd:shift3(@2 offer) shiftcuts3(3)}
{cmd:shiftcov3(1: c.score ib0.plan, 2: c.age)} fits separate slopes
in each of two elapsed-time bands for each trigger. The pooled fit,
candidate scores, and final refit use the same covariate lists, factor
references, and band definitions. Specify main effects in {cmd:x3()}.
The search selects frailty support while retaining the specified
modifiers. Restrictions on the slopes use their usual equation names,
such as {cmd:[post3_1_2]score}. The final fit saves the lists for
{cmd:predict} and {help toehazmargins}.

{title:Model and search}

{pstd}
For K hazards, the candidate grid contains 2^K joint types. In cell
{cmd:p010} the second hazard uses its lower rate, and the first and third
hazards use their higher rates. Each hazard has a common log-rate gap
u <= 0. Bit zero contributes 0 to its log hazard and bit one contributes u.
This fixes the label convention for the search. A hazard with a single
occupied level has gap zero. Log odds in the final coefficient table use
the last selected cell in grid order as reference. {cmd:e(mixing)} always
gives probabilities for the complete grid in {cmd:toehaz} order.

{pstd}
The search starts with a pooled fit. Two pairs with the same varying levels,
orientation, and starting values define the same fit. The search fits one
representative of each such pair. Three hazards with all eight cells allowed
give 19 distinct forward fits from 28 pairs. When an unrestricted hazard has
one occupied level, its coefficients and likelihood contribution can be
taken directly from the pooled fit. With structural constraints, all hazards
are optimized together. At each
subsequent size it tries each one-cell addition to the most successful
preceding face. It continues across likelihood plateaus. Additional starts
challenge the largest candidate support. A backward pass refits one-cell
deletions from the best solutions found. For given hazard parameters, the
inner solver estimates the probabilities on the simplex, allows exact zeros,
and checks the scores of occupied and unoccupied cells. The outer search
re-estimates the hazard coefficients and frailty gaps. The search over
locations and support combinations can reach local maxima. Results describe
the best converged fits found.

{pstd}
The search computes an analytical score after fitting the mixing shares,
reusing the current hazard values. On supported CPUs it can use sparse
products for baseline covariates and exposure intervals. The pooled fit and
final refit use the same derivatives as {cmd:toehaz}. With {cmd:mlad} 1.3.4
or later the estimator supplies the analytical gradient, observed Hessian
and subject scores.

{pstd}
{cmd:criterion(ll)} selects the smallest fitted support within {cmd:lltol()}
of the highest observed total log likelihood. The default tolerance is
0.00001 log-likelihood units for the entire sample. {cmd:criterion(bic)}
minimizes -2*ll + df*ln(N) using the number of subjects. Degrees of freedom
include the free structural coefficients, one gap per varying hazard, and
one fewer probability than occupied cells. The count includes a gap selected
at the floor. BIC is a descriptive complexity penalty in this mixture model.

{pstd}
{cmd:maxpoints()} caps the size considered. By default all allowed cells
can enter. {cmd:starts()} gives the number of additional independent starts
on the largest candidate support, default 3. At a cap below the full grid,
the starts use the largest face reached by the forward search.

{pstd}
{cmd:warmstart(}{it:name}{cmd:)} adds a refit of a stored, converged
{cmd:toehazselect} solution to the search. Use the same duration variables
in the same order. The command sets aside the frailty gaps and logits
when comparing the stored fit with the new pooled model. All remaining
equation and coefficient names must match in order, including any
{cmd:shiftcov}{it:j}{cmd:()} terms. The occupied cells must satisfy the
current cap and exclusions. The search still checks the pooled fit and
smaller candidate sizes.

{pstd}
{cmd:exclude(p010 p110)} imposes exact zero probability on those cells at
every stage. An old constraint fixing a logit at -30 specifies small positive
odds, so substituting {cmd:exclude()} changes that restriction to an exact zero.

{pstd}
{cmd:floor(-30)} bounds the lower-to-higher log-rate ratio. At the default
floor the lower rate is exp(-30), approximately 9.36e-14, times the higher
rate. The group may have substantial probability. If a fitted gap reaches
the bound or falls to -10 or below, the command tries fixing it at the floor
and re-estimating the other parameters. It accepts a set of fixed gaps when
the total log-likelihood loss from that candidate fit is at most
{cmd:floortol()}, default 0.000001. A large negative finite gap can remain
free if a floor refit fits worse. Gaps fixed at the floor are stored in
{cmd:e(gaps)}. The final {cmd:toehaz} call uses numbered Stata constraints
for these gaps. {cmd:e(Cns)} records the fitted restrictions and
{cmd:e(fixed_gaps)} gives the gap names. Temporary constraint definitions
are removed after estimation.
{cmd:floor()} accepts values from -700 through -1.

{pstd}
{cmd:constraints()} accepts restrictions on the structural hazard equations,
including restrictions linking modifier slopes across bands or hazards.
Every constraint must be defined and valid for the pooled model. The same
restrictions apply throughout the search and final fit. The selector
rejects constraints referencing frailty gap or logit equations. The search
supplies its own starts and requires joint frailty. {cmd:iterate()} limits
each structural optimization, including retries.

{pstd}
Progress appears by default. During pooled setup, the bar counts hazards
whose risk intervals have been built. Stata then prints the iteration
number and log likelihood as the pooled optimizer runs. During the support
search, each bar counts finished attempts out of the candidates for that
stage. Failed attempts also advance the bar. The counts measure work
completed, and candidate fit times can vary. {cmd:nolog} suppresses progress
and iteration output. {cmd:quietly} also suppresses the final output.
{cmd:trace} adds the detailed optimization trace for the final refit.

{pstd}
{cmd:vce(cluster} {it:firm}{cmd:)}
uses the same estimation sample throughout and requests cluster-robust
inference for the selected support. Reported standard errors condition on
the selected support and any fixed gaps.

{title:Example}

{pstd}
Run {cmd:do toehazselect_example.do} for a synthetic example with five
equally frequent account types. The package README links the do-file and
the technical companion. Use {cmd:net get toehaz} with the installation URL, then run
{cmd:do toehaz_example.do "" select} for the Rotterdam BIC comparison.

{pstd}
Three durations measured from the same origin. Event 1 can shift hazard 2.
Both preceding events can shift hazard 3.

{phang2}{cmd:. toehazselect t1 t2 t3, failures(d1 d2 d3) id(id) shift2(@1) shift3(@1 @2) ties(1 2 3) vce(cluster firm)}{p_end}
{phang2}{cmd:. matrix list e(search)}{p_end}
{phang2}{cmd:. matrix list e(mixing)}{p_end}
{phang2}{cmd:. matrix list e(floor_checks)}{p_end}

{title:Stored results}

{pstd}
{cmd:e(b)}, {cmd:e(V)}, {cmd:e(ll)}, and {cmd:e(sample)} describe the final
mlad refit. {cmd:e(points)} counts occupied distinct cells.
{cmd:e(cells)} lists their names. {cmd:e(reference)} names the logit reference.

{pstd}
{cmd:e(search)} has one row per support cap. The first columns give the log
likelihood, gap from the overall best likelihood, number of active points,
degrees of freedom, and BIC for the best eligible fit under the chosen
criterion at that cap. The last three columns count attempts, converged
fits, and converged starts spanning a candidate of that size. A fresh start
separates all candidate types. An embedded or stored start qualifies only
if it already occupied the entire candidate. A larger face may converge with fewer occupied
cells. Under {cmd:criterion(ll)}, the final selection applies {cmd:lltol()}
to the cap-wise results.

{pstd}
{cmd:e(mixing)} contains the joint probabilities, {cmd:e(gaps)} the signed
log-rate gaps, and {cmd:e(correlation)} the correlations. A correlation is
missing for a hazard without frailty variation. {cmd:e(at_floor)} flags the
fixed gaps. {cmd:e(floor_checks)} records, for each attempted boundary check
in the selected fit, the freely fitted gap and the change in log likelihood
from that refit. Missing values indicate that the corresponding quantity
was unavailable.

{pstd}
{cmd:e(search_converged)} equals one when at least one spanning start
converged at every size up to the requested cap (the pooled fit counts at
size one). Zero marks an inconclusive search. For example, an embedded
pooled start may stay pooled while all starts with distinct types fail.
A spanning start that converges back to one occupied type does count.
{cmd:e(full_checked)} records whether a spanning start converged on the
entire allowed grid. A user cap can leave this zero even when the requested
search converged. These flags describe search coverage. Different starting
values can still yield a higher likelihood. {cmd:e(search_failures)} counts
failed attempts and {cmd:e(converged)} describes the final {cmd:toehaz} fit.
A failed final refit returns an error and restores the previous estimates.

{title:Reference}

{pstd}
Kim, Y., P. Carbonetto, M. Stephens, and M. Anitescu. 2020.
A fast algorithm for maximum likelihood estimation of mixture proportions
using sequential quadratic programming. Journal of Computational and
Graphical Statistics 29, 261-273.
{browse "https://doi.org/10.1080/10618600.2019.1689985":Journal article}.
For three or more cells, nearby evaluations first try Newton updates from the
previous shares and check the scores of every cell. SciPy SLSQP with a Newton
refinement handles cold starts and unsuccessful updates. The structural search
uses up to 30 L-BFGS-B curvature updates and retries with the original history
of 10 if a larger-history fit fails.
