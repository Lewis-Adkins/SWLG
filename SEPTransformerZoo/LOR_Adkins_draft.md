To Whom It May Concern,

Re: Letter of Recommendation for Mr. Lewis Adkins

I have advised Mr. Adkins since January 2026 in the Space Weather Lab Group at George Mason University, where he has led a study on forecasting high-energy solar proton flux with transformer models. The work is being prepared for submission to *Space Weather* as a first-author manuscript, *A Comparative Analysis of High Energy Proton Flux Measured at Lagrange Point 1: Forecasting Heterogeneous Models with Time Series Transformers* [Insert Link to study]. I am writing in strong support of his application to your doctoral program in [PROGRAM].

I provide this recommendation having completed a PhD and post-doctoral research at the University of Cambridge and having served as a senior researcher at the University of Oxford (where I held an honorary position from 2020 to 2024). I have published 33 first-author papers (>55 in total) and received more than 3,900 citations (h-index: 31). My work has also been supported by $2.3 million in research funding (PI: $1.55m, Co-PI: $0.28m, Other: $0.46m), including awards from the National Science Foundation and NSF National Center for Atmospheric Research. Past projects include developing decision-support models for the International Monetary Fund, World Bank, Meta, and numerous governments.

Lewis came to me with an interest in transformer architectures and was excited to explore applications in the space weather forecasting field. After reviewing previous models he noticed attention-based models had not been tested in space weather applications. Relativistic electrons reach the L1 Lagrange point minutes before the >10 MeV protons that cause single-event upsets on satellites, and earlier machine-learning work had used this electron precursor with neural and recurrent networks, but not with transformers. His overarching question is whether attention-based forecasts can give operators enough warning to act before upsets occur. I expect this kind of problem framing from a PhD student.

Lewis built the study with great care for fair comparison. Using SOHO/COSTEP-EPHIN data from 1995 to 2002 at 5-minute cadence and a catalog of 39 SEP events, he forecasts the >10 MeV proton flux 30 and 60 minutes ahead from a two-hour window of electron and proton fluxes. He compared the published neural-network and recurrent models with three encoder-only transformers that differ only in positional encoding (sinusoidal, rotary, and zero-initialized). He chose an embedding size that keeps the transformers close in size to those models (about 3,400 versus 2,300 to 3,200 trainable parameters). He added persistence, linear regression, and an established physics-based forecasting matrix as baselines, and ran every model both with and without labeled event phases.

His treatment of uncertainty stands out most. With only 39 events, an 80/20 split of the original series leaves 21 events for training and 18 for testing. Lewis learned the block-bootstrap literature and designed a resampling scheme for this time series. He removed each SEP event intact, resampled the remaining background with a moving block bootstrap, and chose the block length from the autocovariance and spectral density of the data (Bertail and Dudek, 2024). He used matched-block resampling (Carlstein et al., 1998) so that appending blocks do not create false flux spikes. Afterwards, he reinserted the events. The result is ten datasets that let the models learn from all 39 events, with 100 trained models per architecture and forecast horizon, from which he estimates bootstrap means, standard errors, and confidence intervals for every metric.

Lewis is also willing to let the statistics speak against his own models. He compared every model with persistence on seven metrics (MAE, MSE, prediction efficiency, onset-to-peak lag, F1, HSS, and TSS). He used one-sided Welch t-tests for accuracy and a one-sided Levene's test for consistency. The honest result so far is that, at this model size, the machine-learning models perform comparably to persistence, their clearest advantage is in timing (lag), and all of them outperform the physics-based matrix. He reports this plainly rather than overselling it. He hopes to establish a standard method of model comparisons in the space weather field.

Lewis has produced all of this while working full time as an analyst and taking graduate-level classes. Despite these commitments his quality of work has not suffered.

He has already set out where the work goes next. His research questions cover model scaling, the length of the input window, the lead time at which skill falls below an acceptable level, and the operator response time.

Given this evidence, my strong advice is to extend Mr. Adkins an offer of admission to your doctoral program. He combines technical skill in modern machine learning with the statistical maturity along with SEP forecasting to judge his own results honestly.

Sincerely,

Edward J. Oughton (eoughton@gmu.edu)
Associate Professor
Geography and Geoinformation Sciences (GGS)
College of Science
George Mason University
