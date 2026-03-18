### Sensitivity analysis (contamination)

A concern with the LENA diarization algorithm is its inaccuracy and misclassifications (e.g. classifying child as female adult), which can affect downstream modeling. We therefore run a sensitivity analysis: we assume that \(k\%\) of the subsampled child (CHN) diarized clips were actually female adult (FAN), male adult (MAN), or other child (CXN). To simulate a contaminated sample pool, we take the naive assumption that all current CHN, FAN, MAN, and CXN vocalizations predicted by the LENA diarizer are correct; on each subsampling iteration we then replace \(k\%\) of the CHN clips with a mixture of FAN, MAN, and CXN sampled uniformly. These contaminated samples are run through the same statistical modeling and confidence-interval procedure as the main pipeline, yielding a sweep (e.g. 0%–100%) that shows how robust the CHN–FAN distance is to label noise for estimating hearing age and language outcomes.

Across all outcomes, the contamination sweep reveals that the proposed embedding-distance measure is remarkably robust to substantial label noise, with consistent trends and stable inferential conclusions even under severe perturbations of the CHN sample pool. Each plot shows the fitted coefficient/metric 95% bootstrap confidence interval across contamination percentages.

#### Beta (distance) vs contamination
![Beta (distance) vs contamination](data/example_plots/beta_distance_z.png)
The coefficient for standardized distance remains directionally stable across contamination levels. For hearing age and language outcomes (MB-CDI, PPVT-4, EVT-2, GFTA-2), the effect remains consistently negative, indicating that greater distance from the adult reference distribution continues to predict poorer language performance. Notably, the magnitude of this effect attenuates gradually with increasing contamination, but does not reverse, even under extreme (≥80%) corruption. This suggests that the distance metric captures a robust developmental signal rather than overfitting to diarization artifacts.

#### Beta (hearing age) vs contamination
![Beta (hearing age) vs contamination](data/example_plots/beta_hearing_age_z.png)
The coefficient for hearing age remains consistently positive and increases with contamination for all language outcomes. This pattern likely reflects a redistribution of explanatory variance: as distance becomes noisier, hearing age absorbs more of the developmental signal. Importantly, this does not undermine the role of distance, but rather highlights shared variance between maturational and acoustic-structural factors. Note that the hearing age plot is missing because it is the dependent variable in that experiment.

#### Beta (mean F0) vs contamination
![Beta (mean F0) vs contamination](data/example_plots/beta_mean_f0_z.png)
The contribution of mean F0 remains comparatively small and less stable, with wider confidence intervals across contamination levels. While some outcomes show mild trends, F0 does not exhibit the same systematic robustness as distance, reinforcing its role as a control variable rather than a primary predictor. 

#### Model comparison (ΔAIC) vs contamination
![Model comparison (Delta AIC) vs contamination](data/example_plots/delta_aic.png)
Across hearing age and all outcomes, the distance-augmented model (Model 2) consistently outperforms the baseline model (Model 1), as indicated by negative ΔAIC values. Although the advantage diminishes with increasing contamination, Model 2 remains preferred across most of the sweep. This demonstrates that embedding distance provides incremental explanatory value beyond baseline covariates, even when the input labels are heavily corrupted.

#### Incremental variance explained by distance vs contamination
![Incremental variance explained by distance vs contamination](data/example_plots/pct_var_explained_distance_z.png)
The incremental variance explained by distance shows a monotonic decline with increasing contamination, as expected under progressive signal degradation. However, distance continues to account for a non-trivial proportion of variance across outcomes, and in some cases remains substantial even at high contamination levels. This further supports the conclusion that the metric is not overly sensitive to diarization errors.
