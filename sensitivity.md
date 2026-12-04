### Sensitivity analysis (contamination)

Note that in the paper, we refer to the key child as CHD, and the female adult caregiver as FEM for ease of understanding. However, here we use CHN to denote the key child and FAN to denote the female adult caregiver, which is consistent with LENA diarizer speaker labels.

A concern with the LENA diarization algorithm is its inaccuracy and misclassifications (e.g. classifying child as female adult), which can affect downstream modeling. We therefore run a sensitivity analysis: we assume that \(k\%\) of the subsampled child (CHN) diarized clips were misclassified (e.g. female adult (FAN)). To simulate a contaminated sample pool, we take the naive assumption that all current speaker vocalizations predicted by the LENA diarizer are correct; on each subsampling iteration we then replace \(k\%\) of the CHN clips with clips from other predicted speakers. These contaminated samples are run through the same statistical modeling and confidence-interval procedure as the main pipeline, yielding a sweep (e.g. 0%–100%) that shows how robust the CHN–FAN distance is to label noise for estimating hearing age and language outcomes.

Across all outcomes, the contamination sweep shows that the proposed embedding-distance measure is stable, with consistent trends, and inferential conclusions are unchanged under substantial perturbations of the CHN sample pool (up to 30–40%) for every outcome except EVT-2, whose interval reaches zero at about 20%. The trends of increased contamination leading to insignificant relationships also suggest that any observed effects are not merely artifacts of speaker misclassification by the LENA diarizer. In each plot, points correspond to the estimated coefficient/metric at a given contamination level, and each ribbon represents the associated 95% bootstrap confidence intervals computed via the same subsampling procedure used throughout the paper. 

#### Beta (distance) vs contamination
![Beta (distance) vs contamination](data/example_plots/beta_mean_distance_z.png)
The coefficient for standardized distance remains directionally stable across contamination levels. For hearing age and language outcomes (MB-CDI, PPVT-4, EVT-2, GFTA-2), the effect remains consistently negative, indicating that greater distance from the adult reference distribution continues to predict poorer language performance. Notably, the magnitude of this effect attenuates gradually with increasing contamination, but does not reverse, even under extreme (≥80%) corruption. This suggests that the distance metric captures a robust developmental signal rather than overfitting to diarization artifacts.

#### Beta (hearing age) vs contamination
![Beta (hearing age) vs contamination](data/example_plots/beta_hearing_age_z.png)
The coefficient for hearing age remains consistently positive and increases with contamination for all language outcomes. This pattern likely reflects a redistribution of explanatory variance: as distance becomes noisier, hearing age absorbs more of the developmental signal. Importantly, this does not undermine the role of distance, but rather highlights shared variance between maturational and acoustic-structural factors. Note that the hearing age plot is missing because it is the dependent variable in that experiment.

#### Beta (mean F0) vs contamination
![Beta (mean F0) vs contamination](data/example_plots/beta_mean_mean_f0_z.png)
The contribution of mean F0 is small for hearing age, MB-CDI, and GFTA-2, with confidence intervals that include or approach zero throughout. For PPVT-4 and EVT-2 the F0 coefficient is comparable to or larger than the distance coefficient, and its interval excludes zero until roughly 50% contamination. 

#### Model comparison (ΔAIC) vs contamination
![Model comparison (Delta AIC) vs contamination](data/example_plots/delta_aic.png)
For hearing age and MB-CDI, the distance-augmented model (Model 2) outperforms the baseline (negative ΔAIC) across most of the contamination sweep, with the advantage diminishing as contamination increases. For PPVT-4, EVT-2, and GFTA-2 the two models are close (ΔAIC near or above zero), consistent with the model comparisons reported in the paper.

#### Incremental variance explained by distance vs contamination
![Incremental variance explained by distance vs contamination](data/example_plots/pct_var_explained_mean_distance_z.png)
The incremental variance explained by distance declines with increasing contamination for hearing age, MB-CDI, and GFTA-2, as expected under progressive signal degradation. For PPVT-4 it is flat until about 70%, and for EVT-2 it stays near 4% throughout. However, distance continues to account for a non-trivial proportion of variance across outcomes, and in some cases remains substantial even at high contamination levels. This further supports the conclusion that the metric is not overly sensitive to diarization errors.
