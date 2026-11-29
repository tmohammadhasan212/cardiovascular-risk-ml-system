# Demographic assessment — source-only recorded-label predictions

No fairness certification or demographic decision changes. Intervals in group_metrics.csv are conditional fixed-prediction percentiles, not refit/new-center confidence bounds. Empty/sparse intersections remain in the CSVs.

| Design | Stage | Group | n | Positive labels | Negative labels | Recall | Specificity | AUC |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| held_out_site | fixed/raw | age_band:50_to_59 | 302 | 176 | 126 | 0.8352 | 0.6190 | 0.7990 |
| held_out_site | fixed/raw | age_band:60_plus | 200 | 144 | 56 | 0.8611 | 0.5000 | 0.7256 |
| held_out_site | fixed/raw | age_band:missing | 0 | 0 | 0 | NA | NA | NA |
| held_out_site | fixed/raw | age_band:under_50 | 232 | 86 | 146 | 0.7093 | 0.7877 | 0.8139 |
| held_out_site | fixed/raw | sex:0 | 158 | 42 | 116 | 0.7381 | 0.8103 | 0.7736 |
| held_out_site | fixed/raw | sex:1 | 576 | 364 | 212 | 0.8269 | 0.5991 | 0.7808 |
| held_out_site | fixed/raw | sex:missing | 0 | 0 | 0 | NA | NA | NA |
| held_out_site | selected/raw | age_band:50_to_59 | 302 | 176 | 126 | 0.8239 | 0.5794 | 0.7830 |
| held_out_site | selected/raw | age_band:60_plus | 200 | 144 | 56 | 0.8611 | 0.3750 | 0.7217 |
| held_out_site | selected/raw | age_band:missing | 0 | 0 | 0 | NA | NA | NA |
| held_out_site | selected/raw | age_band:under_50 | 232 | 86 | 146 | 0.7209 | 0.7123 | 0.7908 |
| held_out_site | selected/raw | sex:0 | 158 | 42 | 116 | 0.7619 | 0.6983 | 0.7475 |
| held_out_site | selected/raw | sex:1 | 576 | 364 | 212 | 0.8214 | 0.5519 | 0.7766 |
| held_out_site | selected/raw | sex:missing | 0 | 0 | 0 | NA | NA | NA |
| stratified_split | fixed/raw | age_band:50_to_59 | 302 | 176 | 126 | 0.8466 | 0.6984 | 0.8614 |
| stratified_split | fixed/raw | age_band:60_plus | 200 | 144 | 56 | 0.9097 | 0.5536 | 0.8229 |
| stratified_split | fixed/raw | age_band:missing | 0 | 0 | 0 | NA | NA | NA |
| stratified_split | fixed/raw | age_band:under_50 | 232 | 86 | 146 | 0.7093 | 0.8904 | 0.8891 |
| stratified_split | fixed/raw | sex:0 | 158 | 42 | 116 | 0.6667 | 0.9138 | 0.8612 |
| stratified_split | fixed/raw | sex:1 | 576 | 364 | 212 | 0.8599 | 0.6745 | 0.8532 |
| stratified_split | fixed/raw | sex:missing | 0 | 0 | 0 | NA | NA | NA |
| stratified_split | selected/raw | age_band:50_to_59 | 302 | 176 | 126 | 0.8750 | 0.7460 | 0.8711 |
| stratified_split | selected/raw | age_band:60_plus | 200 | 144 | 56 | 0.9306 | 0.4286 | 0.7722 |
| stratified_split | selected/raw | age_band:missing | 0 | 0 | 0 | NA | NA | NA |
| stratified_split | selected/raw | age_band:under_50 | 232 | 86 | 146 | 0.7442 | 0.8699 | 0.8809 |
| stratified_split | selected/raw | sex:0 | 158 | 42 | 116 | 0.7143 | 0.8879 | 0.8612 |
| stratified_split | selected/raw | sex:1 | 576 | 364 | 212 | 0.8846 | 0.6698 | 0.8403 |
| stratified_split | selected/raw | sex:missing | 0 | 0 | 0 | NA | NA | NA |

Complete counts, uncertainty and 84 predeclared disparity summaries accompany the scientific review. Prediction rows repeatedly describe734 cases, not new patients.
