# Advanced Analytics in Business

Four projects from the Advanced Analytics course of the MSc in Statistics and Data Science at KU
Leuven (2023): price prediction, image classification, streaming text and graph analysis. They were
made by a team of six (Group 10).

The code was cleaned up and rerun in December 2026. **That changed three of our original conclusions**,
as described below.

| Project | Tools | Result |
|---|---|---|
| [1. Airbnb prices](1-airbnb-prices/price_models.ipynb) | scikit-learn, XGBoost | No model beats the average price: the prices don't relate to the listings |
| [2. Restaurant photos](2-michelin-images/train.py) | TensorFlow, InceptionV3 | About 97% validation accuracy in 2023 (not rerun) |
| [3. Steam reviews](3-steam-reviews/train.py) | Spark ML, Structured Streaming | ROC AUC 0.78, but accuracy below always answering "positive" |
| [4. Twitch graph](4-twitch-graph/queries.cypher) | Cypher, Memgraph, NetworkX | Squad members' recommendations stay in the squad far more often than by chance |

## 1. Airbnb prices

Predict the price per night of 6,495 Belgian listings.

| Model | RMSE (5-fold cross-validation) |
|---|---|
| Average price | 51.82 |
| Elastic net | 51.82 |
| Linear regression | 52.05 |
| Random forest | 52.52 |
| XGBoost | 53.65 |

**What changed:** our report said that linear regression improved the RMSE from 51.9 to 46.0. Those
two numbers came from different subsets of the data. On the same subset, the average price does just as
well. In this dataset an entire home costs about the same as a shared room, so the prices were probably
separated from their listings before we received the file.

## 2. Restaurant photos

Tell food from interiors in Michelin Guide photos. We labelled 2,000 photos by hand and trained one new
layer on top of a frozen InceptionV3.

![Training and validation accuracy over 10 epochs in 2023](2-michelin-images/images/accuracy.png)

The labelled photos are no longer available, so the accuracy is the one from 2023. The script was only
checked with generated images.

## 3. Steam reviews

Predict from its text whether a review recommends the game, on a live stream. The model uses TF-IDF and
logistic regression, trained on 947 reviews collected from the stream.

| Average over 5 random splits | |
|---|---|
| Accuracy | 0.79 |
| Accuracy if always answering "positive" | 0.84 |
| Balanced accuracy | 0.68 |
| ROC AUC | 0.78 |

**What changed:** our report gave 81% accuracy without a baseline. Since 84% of the reviews are
positive, accuracy hides the real picture: the model does pick up sentiment, but it misses many negative
reviews.

The course's stream is offline, so `replay.py` sends the saved reviews instead. The review texts are
unfiltered and contain offensive language.

## 4. Twitch graph

Explore 92,909 streamers and what they play, which squads they belong to and which other streamers
Twitch recommends next to them.

![The ten streamers with the most viewers on average, and what they play](4-twitch-graph/images/top_streamers.png)

| Squad | Members | Recommendations within the squad |
|---|---|---|
| PUBG Partners | 82 | 17.2% |
| Team Liquid | 64 | 5.7% |
| Chess.com | 62 | 48.2% |
| All 2,925 squads | | 6.8% (0.04% expected by chance) |

**What changed:** from pictures of the graph, we concluded that squad members don't favour each other.
Counting the links shows that they are recommended together far more often than by chance. This doesn't
show that the squad is the cause: members often stream the same game, as with Chess.com.

## Run the code

Requires Python 3.11 or later, and Java 17 for project 3.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Project 3 is the only one whose data is included:

```bash
python 3-steam-reviews/train.py           # evaluate and save the model
python 3-steam-reviews/replay.py          # terminal 1: send reviews
python 3-steam-reviews/predict_stream.py  # terminal 2: predict them as they arrive
```

The other data came from the course and isn't included. The files go here:

| Project | Data |
|---|---|
| 1 | `1-airbnb-prices/data/train.csv` |
| 2 | `2-michelin-images/data/{train,valid}/{food,interior}/` |
| 4 | `4-twitch-graph/twitch.graphml` for `squads.py`, or the Memgraph database for `queries.cypher` |
