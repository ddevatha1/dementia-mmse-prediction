# Input Matrix Architecture (Optimal LightGBM)

This figure documents every component used to build the final input matrix X_full.

```mermaid
flowchart TD
    A[Sample construction\nN_orig = 139 rows] --> B[X_raw\nVisit-level linguistic summaries\n30 columns]
    A --> C[X_emb_raw\nAggregated SBERT embeddings\n768 columns]
    A --> D[X_demo\nClinical baseline metadata\n9 columns]

    C --> E[PCA on SBERT\n768 -> 20 columns]

    B --> F[X_combined = hstack(X_raw, X_emb_pca, X_demo)\n30 + 20 + 9 = 59 columns]
    E --> F
    D --> F

    F --> G[Correlation filtering\nDropped: 0\nX_uncorr: 59 columns]
    G --> H[RobustScaler\nX_scaled: 59 columns]

    H --> I[Permutation-importance pruning\nTop-k natural = 15]
    I --> J[Force-add all demo features\n+5 forced demo columns]
    J --> K[X_pruned\n20 columns]

    K --> L[KBinsDiscretizer (quantile)\n20 binned columns]
    K --> M[Continuous feature block\n20 columns]
    L --> N[X_full = hstack(X_pruned, X_bins)\n20 + 20 = 40 columns]
    M --> N

    N --> O[Gaussian augmentation\nNOISE_COPIES = 3\nRow multiplier = 4x]
    O --> P[Training matrix X_aug\nN_aug = 556 rows x 40 columns]
```

## Final Matrix Dimension

- Original training matrix before augmentation: 139 x 40
- Augmented training matrix: 556 x 40
- Dimension rule:
  - rows: N_aug = N_orig x (NOISE_COPIES + 1) = 139 x 4 = 556
  - columns: D = |top_k| + |top_k_bin| = 20 + 20 = 40

## Every Column in X_full (40 total)

### Continuous block (20)
1. demo_entry_mmse
2. demo_blessed
3. demo_basedx
4. sbert_pca_6
5. demo_mattis
6. sbert_pca_18
7. sbert_pca_5
8. sbert_pca_13
9. sbert_pca_7
10. mattr_last
11. inter_sent_repetition_last
12. sbert_pca_8
13. sbert_pca_1
14. sbert_pca_20
15. embedding_variance_last
16. demo_age
17. demo_educ
18. demo_sex
19. demo_cdr
20. demo_nyu

### Binned block (20)
1. demo_entry_mmse_bin
2. demo_blessed_bin
3. demo_basedx_bin
4. sbert_pca_6_bin
5. demo_mattis_bin
6. sbert_pca_18_bin
7. sbert_pca_5_bin
8. sbert_pca_13_bin
9. sbert_pca_7_bin
10. mattr_last_bin
11. inter_sent_repetition_last_bin
12. sbert_pca_8_bin
13. sbert_pca_1_bin
14. sbert_pca_20_bin
15. embedding_variance_last_bin
16. demo_age_bin
17. demo_educ_bin
18. demo_sex_bin
19. demo_cdr_bin
20. demo_nyu_bin

## Source Groups (for interpretation)

- Clinical baseline features (9):
  - demo_entry_mmse, demo_blessed, demo_basedx, demo_mattis, demo_age, demo_educ, demo_sex, demo_cdr, demo_nyu
- SBERT PCA features (8 selected):
  - sbert_pca_6, sbert_pca_18, sbert_pca_5, sbert_pca_13, sbert_pca_7, sbert_pca_8, sbert_pca_1, sbert_pca_20
- Linguistic handcrafted features (3 selected):
  - mattr_last, inter_sent_repetition_last, embedding_variance_last
- Each of the above 20 continuous columns has one quantile-binned companion column with suffix _bin.
