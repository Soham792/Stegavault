Analysis and Detectors
======================

Steganalysis in StegaVault relies on four complementary methods:

1. **Chi-Square Analysis**: Tests for equalisation in Pairs of Values (PoVs).
2. **RS Analysis**: Evaluates Regular/Singular groups using mask perturbations.
3. **Histogram Pairs**: Measures discrepancies in pixel intensity probabilities.
4. **SPAM Features**: Computes a transition matrix of Markov probabilities based on subtractive pixel adjacencies (very powerful against spatial stego).

All methods are automatically run by the ``StegAnalyser``, which yields a combined metric confidence score.
