import pandas as pd
import numpy as np
from scipy.stats import poisson
from scipy.optimize import minimize

class PoissonPredictor:
    def __init__(self):
        self.teams = []
        self.team_to_idx = {}
        self.home_advantage = 1.0
        self.attack_params = {}
        self.defense_params = {}

    def _objective_function(self, params, df):
        """
        Computes the Negative Log-Likelihood for the Poisson goal model.
        params: Array containing [home_advantage, att_team_1 ... att_team_n, def_team_1 ... def_team_n]
        """
        num_teams = len(self.teams)
        home_adv = params[0] 
        attacks = params[1 : num_teams+1] 
        defenses = params[num_teams+1 :]
        
        home_idx = df['Home'].map(self.team_to_idx).values
        away_idx = df['Away'].map(self.team_to_idx).values
        
        home_goals = df['HomeGoals'].values
        away_goals = df['AwayGoals'].values
        
        # Expected goals (lambda)
        home_lambda = attacks[home_idx] * defenses[away_idx] * home_adv
        away_lambda = attacks[away_idx] * defenses[home_idx]
        
        # Log-Likelihood using Poisson PMF
        home_log_lik = poisson.logpmf(home_goals, home_lambda)
        away_log_lik = poisson.logpmf(away_goals, away_lambda)
        penalty = 0.1 * np.sum((params - 1.0) ** 2)
        return -np.sum(home_log_lik + away_log_lik) + penalty

    def fit(self, df: pd.DataFrame):
        """Cerca i valori per team_attack e team_defense per ogni team, che rappresentano la forza di una squadra, che massimizzano la probabilità di ottenre i risultati reali verificati, per farlo richiama ad ogni passo objective_function che calcola quanto con questi valori siano probabili i risultati reali """
        """Fits the model by estimating Attack, Defense, and Home Advantage parameters via MLE."""
        self.teams = sorted(list(set(df['Home'].unique()).union(set(df['Away'].unique()))))
        self.team_to_idx = {team: i for i, team in enumerate(self.teams)}
        num_teams = len(self.teams)
        
        # Initial parameter guess: Home advantage = 1.1, Attack/Defense = 1.0 for all teams
        initial_guess = np.concatenate([[1.1], np.ones(num_teams), np.ones(num_teams)])
        bounds = [(0.01, 5.0)] * len(initial_guess)
        
        res = minimize(
            self._objective_function, 
            initial_guess, 
            args=(df,), 
            bounds=bounds, 
            method='L-BFGS-B'
        )
        
        if res.success:
            self.home_advantage = res.x[0]
            for i, team in enumerate(self.teams):
                self.attack_params[team] = res.x[1 + i]
                self.defense_params[team] = res.x[1 + num_teams + i]