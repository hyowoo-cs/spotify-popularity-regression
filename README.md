# Least Squares and Spotify Song Popularity

Can a linear model predict how popular a song will be from how it sounds, and how many songs does it need before its predictions on *new* songs can be trusted?

This project fits a least-squares model to ~28,000 Spotify songs, predicting popularity (0–100) from 10 audio features, and measures the gap between how well the model fits the songs it was trained on and how well it predicts songs it has never seen.

> Group project for MATH UN2015 *Linear Algebra and Probability* at Columbia University (Fall 2026), Group 16: Isaiah Nam, Natalia Becerra, Yasuko Yoshida.

![Train vs. test R²](assets/train_vs_test_r2.png)

## Key results

| Songs used to fit | R² on those songs | R² on 5,000 new songs |
|---:|---:|---:|
| 30 | 0.39 | −1.11 |
| 100 | 0.15 | −0.06 |
| 1,000 | 0.07 | 0.05 |
| 23,356 (all) | 0.06 | 0.06 |

- **Small samples overfit badly.** Fit on 30 songs, the model appears to explain 39% of the variance, but on new songs it is worse than always guessing the average (R² = −1.11).
- **The gap closes as data grows.** Beyond ~3,000 songs, training and test R² converge at about 0.06.
- **Sound alone explains little.** Even with all the data, audio features explain only ~6% of popularity; artist fame, marketing, playlisting, and release timing are outside the model.

## Method

1. **Data.** Public Spotify dataset ([TidyTuesday 2020-01-21](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-01-21)); 32,833 rows → 28,356 unique songs after removing duplicates.
2. **Matrix setup.** `A` is 28,356 × 11: ten standardized audio features (danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence, tempo, duration) plus a column of 1s. `b` holds popularity scores.
3. **Least squares.** Solve for x̂ minimizing ‖b − Ax‖² two ways, `numpy.linalg.lstsq` and the normal equations AᵀA x̂ = Aᵀb, and verify they agree (max difference ≈ 3e-14) and that the residual is orthogonal to the column space (max |Aᵀr| ≈ 8e-10).
4. **Generalization experiment.** Hold out 5,000 songs as a test set. For each training size n ∈ {30, 50, 100, 300, 1k, 3k, 10k, all}, sample n songs, fit x̂, and record R² on the training sample and on the test set, averaged over 200 repetitions.

## Largest fitted weights (standardized features)

| Feature | Weight |
|---|---:|
| energy | −4.26 |
| loudness | +3.50 |
| duration | −2.65 |
| instrumentalness | −2.17 |

Energy and loudness are correlated (r = 0.68), so their opposite-signed weights partly offset each other. This collinearity makes individual weights unstable, which is a next step for the project.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook spotify_least_squares.ipynb   # Run All; the dataset is downloaded automatically
```

## Next steps

- Derive the expected test error and compare it with the experiment.
- Study how near-dependent columns (energy and loudness) make x̂ unstable across samples.
