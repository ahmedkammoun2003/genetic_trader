import os
import pandas as pd
import numpy as np
import random
import logging
import time
from tqdm import tqdm

np.seterr(all="ignore")  

DATA_FOLDER = "./archive/data"
MIN_ROWS = 50
POPULATION_SIZE = 10
GENERATIONS = 20
STOP_LOSS = 0.06
TAKE_PROFIT = 0.20

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")


class TradingEnv:
    def __init__(self, df, window=10, stop_loss=0.06, take_profit=0.20):
        self.df = df.reset_index(drop=True).copy()
        self.df = self.df.replace([np.inf, -np.inf], np.nan).dropna()
        self.window = window
        self.stop_loss = stop_loss
        self.take_profit = take_profit
        self.reset()

    def reset(self):
        if len(self.df) <= self.window + 1:
            raise ValueError("Dataset too short for the chosen window.")
        self.current_step = self.window
        self.position = 0
        self.entry_price = None
        self.done = False
        return self._get_obs()

    def _get_obs(self):
        start = self.current_step - self.window
        end = self.current_step

        data = self.df.loc[start:end-1, ["open", "high", "low", "close", "volume"]].copy()

        # Normalize safely (avoid divide by zero)
        base = data.iloc[0].replace(0, np.nan)
        normalized = (data / base) - 1
        normalized = normalized.fillna(0).clip(-1, 1)

        return normalized.to_numpy(dtype=np.float32)

    def step(self, action):
        if self.done or self.current_step >= len(self.df) - 1:
            return self._get_obs(), 0.0, True, {}

        price = self.df.loc[self.current_step, "close"]
        reward = 0.0

        if self.position == 0:
            if action == 1:  # Buy
                self.position = 1
                self.entry_price = price
            elif action == 2:  # Sell
                self.position = -1
                self.entry_price = price

        elif self.position == 1:  # Long
            change = (price - self.entry_price) / self.entry_price
            if change >= self.take_profit or change <= -self.stop_loss:
                reward = change
                self.position = 0
                self.entry_price = None

        elif self.position == -1:  # Short
            change = (self.entry_price - price) / self.entry_price
            if change >= self.take_profit or change <= -self.stop_loss:
                reward = change
                self.position = 0
                self.entry_price = None

        self.current_step += 1
        done = self.current_step >= len(self.df) - 1
        return self._get_obs(), float(reward), done, {}


class GeneticTrader:
    def __init__(self, envs, population_size=10, generations=5):
        self.envs = envs
        self.population_size = population_size
        self.generations = generations
        self.models = [np.random.randn(5, 3) * 0.1 for _ in range(population_size)]

    def _evaluate(self, model):
        total_reward = 0.0
        # tqdm for environments inside evaluation
        for env in tqdm(self.envs, desc="Env loop", leave=False, ncols=80):
            obs = env.reset()
            done = False
            ep_reward = 0.0
            while not done:
                last_obs = np.nan_to_num(obs[-1])
                output = last_obs @ model
                if not np.all(np.isfinite(output)):
                    action = 0
                else:
                    action = int(np.argmax(output))
                obs, reward, done, _ = env.step(action)
                ep_reward += reward
            total_reward += ep_reward
        return total_reward / len(self.envs)

    def evolve(self):
        for gen in tqdm(range(self.generations), desc="Generations", ncols=100):
            print(f"\n🚀 Generation {gen+1}/{self.generations}")
            time_start = time.time()

            scores = []
            for model in tqdm(self.models, desc=f"Evaluating models (Gen {gen+1})", ncols=100):
                score = self._evaluate(model)
                scores.append(score)

            best_idx = np.argsort(scores)[-self.population_size // 2:]
            best = [self.models[i] for i in best_idx]
            best_score = np.max(scores)
            elapsed = time.time() - time_start
            print(f"✅ Gen {gen+1} complete | Best reward: {best_score:.4f} | Time: {elapsed:.1f}s")

            # Reproduce with mutation
            new_models = best.copy()
            while len(new_models) < self.population_size:
                p1, p2 = random.sample(best, 2)
                child = (p1 + p2) / 2 + np.random.randn(5, 3) * 0.05
                new_models.append(child)

            self.models = new_models

        best_idx_global = int(np.argmax(scores))
        print(f"\n🏆 Final best score: {scores[best_idx_global]:.4f}")
        return self.models[best_idx_global]

def load_tickers(folder, min_rows=50):
    tickers = {}
    files = [f for f in os.listdir(folder) if f.endswith(".csv")]
    for file in tqdm(files, desc="Loading tickers", ncols=100):
        path = os.path.join(folder, file)
        try:
            df = pd.read_csv(path)
            if len(df) < min_rows:
                print(f"⚠️ Skipping {file}: only {len(df)} rows (<{min_rows})")
                continue
            df.columns = [c.lower() for c in df.columns]
            for col in ["open", "high", "low", "close", "volume"]:
                if col not in df.columns:
                    raise ValueError(f"Missing column: {col}")
            df = df.dropna(subset=["open", "high", "low", "close"]).fillna(0)
            tickers[file.replace(".csv", "")] = df
        except Exception as e:
            print(f"❌ Error loading {file}: {e}")
    print(f"✅ Loaded {len(tickers)} valid tickers.")
    return tickers


if __name__ == "__main__":
    tickers = load_tickers(DATA_FOLDER, min_rows=MIN_ROWS)
    if not tickers:
        raise RuntimeError("No valid tickers found!")

    first_ticker = list(tickers.keys())[0]
    print(f"📊 Using first ticker: {first_ticker}")

    # tqdm for environment creation
    envs = []
    for df in tqdm(tickers.values(), desc="Creating environments", ncols=100):
        if len(df) > 20:
            envs.append(TradingEnv(df, stop_loss=STOP_LOSS, take_profit=TAKE_PROFIT))

    agent = GeneticTrader(envs, population_size=POPULATION_SIZE, generations=GENERATIONS)
    best_model = agent.evolve()

    print("\n✅ Training complete! Best model weights:")
    print(best_model)
