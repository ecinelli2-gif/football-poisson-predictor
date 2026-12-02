import pandas as pd

def load_data_from_url(url: str) -> pd.DataFrame:
    """
    Downloads the CSV dataset from football-data.co.uk and returns a cleaned DataFrame.
    In that moment the table is full, we don't care about which match are we looking at or which games are played after 
    
    Extracted columns:
    - Date: Match date
    - HomeTeam: Home team name
    - AwayTeam: Away team name
    - FTHG: Full Time Home Team Goals
    - FTAG: Full Time Away Team Goals
    """
    try:
        df = pd.read_csv(url)
        columns_needed = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG']
        
        missing = [col for col in columns_needed if col not in df.columns]
        if missing:
            raise KeyError(f"Missing columns in dataset: {missing}")
            
        df = df[columns_needed].copy()
        df.rename(columns={
            'HomeTeam': 'Home',
            'AwayTeam': 'Away',
            'FTHG': 'HomeGoals',
            'FTAG': 'AwayGoals'
        }, inplace=True)
        
        # Drop rows with missing values (e.g., postponed or unplayed matches)
        df.dropna(inplace=True)
        
        df['HomeGoals'] = df['HomeGoals'].astype(int)
        df['AwayGoals'] = df['AwayGoals'].astype(int)
        # it converts the column in date time (dayfirst=True as European format GG/MM/AAAA)
        df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
        df.sort_values('Date', inplace=True)
        return df

    except Exception as e:
        print(f"Error loading data: {e}")
        return pd.DataFrame()

def get_league_teams(df: pd.DataFrame) -> list:
    """Returns a sorted list of unique teams present in the dataset."""
    if df.empty:
        return []
    return sorted(list(set(df['Home'].unique()).union(set(df['Away'].unique()))))