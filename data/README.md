# Data

**YouTube Spam Collection** from the UCI Machine Learning Repository
https://archive.ics.uci.edu/dataset/380/youtube+spam+collection · License: CC BY 4.0

The notebook downloads the five CSV files (one per video: Psy, Katy Perry, LMFAO, Eminem, Shakira) into `data/raw/` the first time it runs.

| Column | Meaning |
|---|---|
| COMMENT_ID | unique comment id |
| AUTHOR | comment author |
| DATE | posting date |
| CONTENT | comment text |
| CLASS | 1 = spam, 0 = ham (legitimate) |

Citation: Alberto, T.C., Lochter, J.V. & Almeida, T.A. (2015). *TubeSpam: Comment Spam Filtering on YouTube.* Proceedings of the 14th IEEE International Conference on Machine Learning and Applications (ICMLA'15).
