# Football Match Predictor (Point-in-Time Poisson Model)

Creation of an interactive web application built using Python and Streamlit which predicts results of football matches and the exact scoreline probabilities through a regularized **Independent Poisson Regression Model** estimated via **Penalized Maximum Likelihood Estimation (MLE)**.

To guarantee an outcome as reliable as possible and to prevent data leakage, the application considers the historical date of any selected fixture and trains the model exclusively on matches played before the one that we want to predict.

## Methodology
Every team is characterized by their own attacking strength ($\alpha_i$) and defensive weakness ($\beta_i$), which are computed based on the number of scored and conceded goals, while there is a global home-field advantage multiplier ($\gamma$).
For a match between Home team $i$ and Away team $j$, the expected number of goals is modeled as:

$$\lambda_{\text{home}} = \alpha_i \cdot \beta_j \cdot \gamma$$
$$\lambda_{\text{away}} = \alpha_j \cdot \beta_i$$

### Regularized Maximum Likelihood Estimation
Parameters are computed after the minimization of the negative log-likelihood over the filtered historical match dataset using the `L-BFGS-B` bounded optimization algorithm (`scipy.optimize.minimize`). To avoid overfitting and parameter explosion during early-season fixtures (small-sample regime), an **L2 regularization penalty** centered around the league average (`1.0`) is added to the objective function:

$$\mathcal{L}_{\text{reg}}(\theta) = -\sum_{k} \left[ \log P(Y_{\text{home}, k} \mid \lambda_{\text{home}, k}) + \log P(Y_{\text{away}, k} \mid \lambda_{\text{away}, k}) \right] + \eta \sum_{m} (\theta_m - 1)^2$$

where $\eta = 0.1$ shrinks team parameters toward `1.0` when sample sizes are small and it count less as the season progresses.

### Key Features
- **Automatic Point-in-Time Filtering (No Look-Ahead Bias):** Selecting a fixture automatically filters the dataset to matches played only before that fixture's date.
- **Small-Sample Stability (L2 Regularization):** Prevents extreme expected goal estimates in the early weeks of the season.
- **Expected Goals ($\lambda$) & 1X2 Probabilities:** Shows predicted scoring rates alongside aggregated Home Win (1), Draw (X), and Away Win (2) probabilities.
- **Exact Scoreline Matrix:** Visualizes the full joint probability distribution of exact match scores.
- **Historical Backtesting:** Includes an expandable panel to reveal the actual historical match result after generating a prediction.

## Project Structure
- `data_loader.py`: Fetches, cleans, and parses chronological match data from `football-data.co.uk`.
- `model.py`: Implements the `PoissonPredictor` class and regularized MLE optimization logic.
- `predictor.py`: Computes expected goals ($\lambda$), exact scoreline probability matrices, and 1X2 outcome probabilities.
- `app.py`: Interactive Streamlit dashboard with automatic temporal filtering and backtesting.
- `requirements.txt`: Required Python dependencies.

## Installation & Usage

1. Clone the repository and navigate to the project folder:
   ```bash
   git clone https://github.com/ecinelli2-gif/football-poisson-predictor.git
   cd football-poisson-predictor
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
3. Launch the app:
   ```bash
   streamlit run app.py
4. Select a home team and an away team, then click Predict Match.

## Notes and Limitations
- The app uses only one season (Serie A 2024/25, 380 matches). Each ordered pair of teams appears once, so a selected fixture identifies exactly one match.
- The two teams' goals are assumed to be independent given the expected goals. However real matches show a small dependence at low scores (e.g. 0-0 and 1-1), which extensions such as Dixon-Coles correct.
- Team strengths are assumed constant over the training period. Time-decay weights would give more importance to recent matches.
- The penalty coefficient is set by hand, and the model has not been validated systematically. Comparing single predictions with the actual result is a sanity check, not a validation.
