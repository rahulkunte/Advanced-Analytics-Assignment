"""Stand in for the course's review stream: send the saved reviews to the first client."""

import json
import socket
import time
from pathlib import Path

import pandas as pd

ADDRESS = ("localhost", 7778)
REVIEWS_PER_SECOND = 2


def main() -> None:
    reviews = pd.read_csv(Path(__file__).with_name("reviews.csv"))
    rows = reviews[["review_id", "review_text", "label"]].sample(frac=1).to_dict("records")
    with socket.create_server(ADDRESS) as server:
        print(f"Waiting for a connection on port {ADDRESS[1]}")
        connection, _ = server.accept()
        with connection:
            for row in rows:
                connection.sendall((json.dumps(row) + "\n").encode())
                time.sleep(1 / REVIEWS_PER_SECOND)


if __name__ == "__main__":
    main()
