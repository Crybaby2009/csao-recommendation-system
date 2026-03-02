import pandas as pd
import numpy as np

np.random.seed(42)

n_sessions = 2000
candidates_per_session = 15

rows = []

for session in range(n_sessions):

    cart_value = np.random.randint(200, 1200)
    user_order_freq = np.random.randint(1, 100)
    restaurant_rating = np.random.uniform(3.0, 5.0)
    hour = np.random.randint(0, 24)

    for item in range(candidates_per_session):

        item_popularity = np.random.randint(1, 200)
        price_ratio = np.random.uniform(0.05, 0.6)

        score = (
            0.003 * user_order_freq +
            0.0015 * cart_value +
            0.6 * (restaurant_rating - 3) +
            0.015 * item_popularity -
            0.5 * price_ratio +
            0.03 * hour +

            # nonlinear interactions
            0.000002 * cart_value * user_order_freq +
            0.08 * int(restaurant_rating > 4) * item_popularity -
            0.2 * int(hour < 10)
        )

        probability = 1 / (1 + np.exp(-score))

        label = np.random.binomial(1, probability)

        rows.append({
            "session_id": session,
            "user_order_freq": user_order_freq,
            "cart_value": cart_value,
            "restaurant_rating": restaurant_rating,
            "hour": hour,
            "item_popularity": item_popularity,
            "price_ratio": price_ratio,
            "label": label
        })

df = pd.DataFrame(rows)
df.to_csv("dataset.csv", index=False)

print("dataset.csv created successfully ✅")