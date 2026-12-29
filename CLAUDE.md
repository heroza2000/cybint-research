# Working rules for this repository

## What this project is

A cyber and digital network intelligence study on the universe shared by the
companion repositories [SSRN 7822378, 7822998, 7823378, 7826598, 7827399,
7837361]. It takes the two halves of that discipline -- multivariate anomaly
detection against a baseline, and the modular-exponentiation decryption
identity -- and asks what each delivers on an equity panel.

Like TECHINT and PATTERN, half of this study has ground truth. Use it. Any
claim about the real panel that could instead be measured on planted data
should be measured on planted data first.

The unit of observation is a **day**, not a name. That is the whole difference
from PATTERN, which put names in feature space and asked which class they
belonged to. Here a day is a point and the question is whether it belongs to
the baseline at all: one-class detection, not classification. If a change to
this repository starts treating names as observations, it belongs in the other
repository.

## The rule that matters most

**No nominal threshold decides anything about a real day.**

Every threshold applied to real data is read off the surrogate distribution in
`results/surrogates/`. The chi-squared, Beta and F thresholds are computed and
reported because the gap between them and the surrogate threshold is a result,
and for no other reason. On these features that gap is a factor between 5 and
16. A future version that quietly starts using `threshold(..., "chi2")` to
flag a day has undone the paper.

Criteria, fixed in advance in `PREREGISTRATION.txt` and never moved:

    detected    <=>  true-positive rate >= 0.80 at FPR = 0.01
    detectable  <=>  ROC AUC >= 0.70

## Non-negotiables

1. **Shrinkage is a precondition, not a refinement.** The unshrunk sample
   covariance of these ten features is rank-deficient on 44 of 120 clean
   surrogate panels. Ledoit-Wolf is the primary estimator everywhere and the
   intensity is reported with every result. `_invert_positive_definite` raises
   on a non-positive-definite or ill-conditioned covariance rather than
   returning a pseudo-inverse, because a pseudo-inverse along a degenerate
   direction makes every distance enormous and the detector then flags noise
   with great confidence.

2. **An estimator that cannot be fitted has no false-positive rate.** Count
   the failures and report them. Averaging over the replicates that happened
   to work reports the sample covariance as better than it is.

3. **Everything is computed in standardised units.** The features differ in
   scale by three orders of magnitude. Standardising leaves the Mahalanobis
   distance unchanged in exact arithmetic and is the only reason it is
   computable in floating point. The scale lives on the fitted baseline and is
   applied to anything scored against it; scoring raw features against a
   standardised covariance would break the invariance silently.

4. **The diagonal estimator is the control that matters.** It is exactly the
   detector you get from per-feature z-scores. Any claim that the dependency
   structure carries information has to beat it, and against covariance
   inflation it sits at or below chance, which is the finding that justifies
   the multivariate machinery at all.

5. **Check the sign of the test before believing a weak result.** A one-sided
   upper-tail test against a dependence-change anomaly can have power below
   chance, because tightening the correlations can move an observation closer
   to the baseline mean in the baseline's own metric. AUC 0.241 is not a weak
   detector; it is a detector being read backwards. `two_sided_score` exists
   for this and costs about 0.09 AUC against a mean shift.

6. **The windows overlap and the features are not independent.** Lag-one
   autocorrelation runs from 0.94 to 0.999. Every significance statement uses
   a block bootstrap or a surrogate panel, never a nominal p-value, and the
   block is a full window.

7. **A feature that cannot vary is worse than no feature.** `tail_coincidence`
   was first defined against its own window's fifth percentile and was
   therefore constant at 0.0635 on all 2,388 days. The error is invisible in
   the formula and obvious in the standard deviation. Check the standard
   deviation of every new feature before using it.

## Expectations that were wrong

Six predictions were recorded in `PREREGISTRATION.txt` before the runs. Three
held, one held in direction while its stated bound failed, and two failed.
`FINDINGS.txt` records all of them. Keep the failures in the paper as stated
predictions that failed; a study that reports only the predictions that held
is not reporting predictions.

Two of the more useful findings were not predicted at all -- the near-degeneracy
of the feature set and the wrong-signed test -- and are labelled as
unregistered in both the paper and `FINDINGS.txt`. Do not quietly promote them
to predictions in a future revision.

## What would overturn the paper

The central negative claim is that the network detector loses to a single
rolling standard deviation, 0.556 against 0.892 AUC, with the graph features
alone at chance. If a feature design, a window length or a labelling scheme
closes that gap, say so plainly and lead with it. The claim is about these ten
features on this panel, not about dependency networks in general, and the
paper should never be edited to imply the stronger version.
