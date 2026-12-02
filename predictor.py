import numpy as np
from scipy.stats import poisson

class Predictor:
    def __init__(self, model):
        self.model = model

    def predict_match(self, home_team, away_team, max_goals=10):
        """Computes expected goals (lambda) and the exact scoreline probability matrix."""
        home_att = self.model.attack_params[home_team]
        home_def = self.model.defense_params[home_team]
        away_att = self.model.attack_params[away_team]
        away_def = self.model.defense_params[away_team]
        
        home_lambda = home_att * away_def * self.model.home_advantage
        away_lambda = away_att * home_def
        
        home_probs = poisson.pmf(np.arange(max_goals + 1), home_lambda)
        away_probs = poisson.pmf(np.arange(max_goals + 1), away_lambda)
        
        # Outer product gives the joint probability matrix of exact scorelines
        matrix = np.outer(home_probs, away_probs)
        
        return home_lambda, away_lambda, matrix

    def get_outcome_probabilities(self, matrix):
        """Aggregates scoreline probabilities into 1X2 match outcomes."""
        home_win = np.tril(matrix, -1).sum()
        draw = np.trace(matrix)
        away_win = np.triu(matrix, 1).sum()
        
        return {
            'Home Win': home_win,
            'Draw': draw,
            'Away Win': away_win
        }