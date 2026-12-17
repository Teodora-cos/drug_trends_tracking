# Results

Scores on split == "test". `macro_f1_incl_excluded` (temporal only) also counts posts by authors who posted in the training period. `coverage` < 1 only for the keyword baseline (posts without a lexicon term, or with a tie, get no prediction and count as wrong).

## Main results

| name | model | split | train_text | eval_text | n_test | macro_f1 | macro_f1_incl_excluded | accuracy | coverage | best_epoch | min_per_epoch | peak_gpu_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| keyword_random | Keyword count | random | - | text | 53528 | 0.770 |  | 0.623 | 0.650 |  |  |  |
| tfidf_random_text | TF-IDF + LR | random | text | text | 53528 | 0.878 |  | 0.893 | 1.000 |  |  |  |
| tfidf_random_text_masked | TF-IDF + LR | random | text_masked | text_masked | 53528 | 0.707 |  | 0.752 | 1.000 |  |  |  |
| random_text_seed42 | RoBERTa | random | text | text | 53528 | 0.901 |  | 0.914 | 1.000 | 3 | 47.900 | 5.260 |
| random_text_seed42 on text_masked | RoBERTa | random | text | text_masked | 53528 | 0.700 |  | 0.750 | 1.000 |  |  |  |
| random_text_masked_seed42 | RoBERTa | random | text_masked | text_masked | 53528 | 0.762 |  | 0.799 | 1.000 | 3 | 53.700 | 5.250 |
| keyword_temporal | Keyword count | temporal | - | text | 257497 | 0.781 | 0.782 | 0.644 | 0.671 |  |  |  |
| tfidf_temporal_text | TF-IDF + LR | temporal | text | text | 257497 | 0.865 | 0.868 | 0.880 | 1.000 |  |  |  |
| tfidf_temporal_text_masked | TF-IDF + LR | temporal | text_masked | text_masked | 257497 | 0.679 | 0.684 | 0.721 | 1.000 |  |  |  |
| temporal_text_seed42 | RoBERTa | temporal | text | text | 257497 | 0.895 | 0.898 | 0.907 | 1.000 | 3 | 34.200 | 5.260 |
| temporal_text_seed42 on text_masked | RoBERTa | temporal | text | text_masked | 257497 | 0.673 | 0.678 | 0.722 | 1.000 |  |  |  |
| temporal_text_masked_seed42 | RoBERTa | temporal | text_masked | text_masked | 257497 | 0.743 | 0.749 | 0.777 | 1.000 | 3 | 33.800 | 5.260 |

## Temporal split: macro-F1 per test year

Posts per year: 2023: 82,501, 2024: 73,730, 2025: 61,729, 2026: 39,537

| name | train_text | eval_text | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|
| keyword_temporal | - | text | 0.774 | 0.785 | 0.783 | 0.783 |
| tfidf_temporal_text | text | text | 0.862 | 0.867 | 0.863 | 0.865 |
| tfidf_temporal_text_masked | text_masked | text_masked | 0.666 | 0.678 | 0.679 | 0.698 |
| temporal_text_seed42 | text | text | 0.889 | 0.896 | 0.894 | 0.900 |
| temporal_text_seed42 on text_masked | text | text_masked | 0.658 | 0.671 | 0.675 | 0.695 |
| temporal_text_masked_seed42 | text_masked | text_masked | 0.728 | 0.744 | 0.745 | 0.764 |

## Confidence threshold (random split)

A post is kept when its highest class probability is at least tau.

| name | model | eval_text | tau | share_kept | n_kept | accuracy_kept | macro_f1_kept |
|---|---|---|---|---|---|---|---|
| tfidf_random_text | TF-IDF + LR | text | none | 1.000 | 53528 | 0.893 | 0.878 |
| tfidf_random_text | TF-IDF + LR | text | 0.500 | 0.840 | 44967 | 0.962 | 0.954 |
| tfidf_random_text | TF-IDF + LR | text | 0.700 | 0.728 | 38943 | 0.980 | 0.976 |
| tfidf_random_text | TF-IDF + LR | text | 0.900 | 0.533 | 28512 | 0.990 | 0.987 |
| tfidf_random_text_masked | TF-IDF + LR | text_masked | none | 1.000 | 53528 | 0.752 | 0.707 |
| tfidf_random_text_masked | TF-IDF + LR | text_masked | 0.500 | 0.659 | 35261 | 0.896 | 0.863 |
| tfidf_random_text_masked | TF-IDF + LR | text_masked | 0.700 | 0.456 | 24425 | 0.958 | 0.938 |
| tfidf_random_text_masked | TF-IDF + LR | text_masked | 0.900 | 0.243 | 13003 | 0.987 | 0.975 |
| random_text_seed42 | RoBERTa | text | none | 1.000 | 53528 | 0.914 | 0.901 |
| random_text_seed42 | RoBERTa | text | 0.500 | 0.958 | 51268 | 0.940 | 0.928 |
| random_text_seed42 | RoBERTa | text | 0.700 | 0.914 | 48913 | 0.960 | 0.952 |
| random_text_seed42 | RoBERTa | text | 0.900 | 0.859 | 45960 | 0.979 | 0.975 |
| random_text_seed42 on text_masked | RoBERTa | text_masked | none | 1.000 | 53528 | 0.750 | 0.700 |
| random_text_seed42 on text_masked | RoBERTa | text_masked | 0.500 | 0.891 | 47714 | 0.804 | 0.757 |
| random_text_seed42 on text_masked | RoBERTa | text_masked | 0.700 | 0.776 | 41516 | 0.859 | 0.817 |
| random_text_seed42 on text_masked | RoBERTa | text_masked | 0.900 | 0.641 | 34291 | 0.918 | 0.886 |
| random_text_masked_seed42 | RoBERTa | text_masked | none | 1.000 | 53528 | 0.799 | 0.762 |
| random_text_masked_seed42 | RoBERTa | text_masked | 0.500 | 0.893 | 47799 | 0.855 | 0.822 |
| random_text_masked_seed42 | RoBERTa | text_masked | 0.700 | 0.775 | 41463 | 0.908 | 0.882 |
| random_text_masked_seed42 | RoBERTa | text_masked | 0.900 | 0.641 | 34287 | 0.956 | 0.941 |

## F1 per class (test)

| name | model | split | eval_text | benzos | ketamine | kratom | lsd | opioids | stimulants |
|---|---|---|---|---|---|---|---|---|---|
| keyword_random | Keyword count | random | text | 0.816 | 0.830 | 0.754 | 0.696 | 0.774 | 0.752 |
| tfidf_random_text | TF-IDF + LR | random | text | 0.888 | 0.875 | 0.872 | 0.938 | 0.857 | 0.840 |
| tfidf_random_text_masked | TF-IDF + LR | random | text_masked | 0.735 | 0.604 | 0.685 | 0.870 | 0.686 | 0.661 |
| random_text_seed42 | RoBERTa | random | text | 0.915 | 0.887 | 0.886 | 0.950 | 0.889 | 0.876 |
| random_text_seed42 on text_masked | RoBERTa | random | text_masked | 0.747 | 0.564 | 0.690 | 0.874 | 0.680 | 0.648 |
| random_text_masked_seed42 | RoBERTa | random | text_masked | 0.788 | 0.674 | 0.742 | 0.897 | 0.748 | 0.726 |
| keyword_temporal | Keyword count | temporal | text | 0.828 | 0.838 | 0.756 | 0.731 | 0.779 | 0.755 |
| tfidf_temporal_text | TF-IDF + LR | temporal | text | 0.863 | 0.855 | 0.863 | 0.932 | 0.841 | 0.837 |
| tfidf_temporal_text_masked | TF-IDF + LR | temporal | text_masked | 0.689 | 0.573 | 0.653 | 0.853 | 0.657 | 0.648 |
| temporal_text_seed42 | RoBERTa | temporal | text | 0.906 | 0.878 | 0.886 | 0.946 | 0.880 | 0.871 |
| temporal_text_seed42 on text_masked | RoBERTa | temporal | text_masked | 0.705 | 0.527 | 0.651 | 0.860 | 0.649 | 0.646 |
| temporal_text_masked_seed42 | RoBERTa | temporal | text_masked | 0.764 | 0.642 | 0.731 | 0.881 | 0.727 | 0.716 |
