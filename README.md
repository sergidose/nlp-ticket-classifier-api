# Ticket classifier

[![CI](https://github.com/sergidose/nlp-ticket-classifier-api/actions/workflows/ci.yml/badge.svg)](https://github.com/sergidose/nlp-ticket-classifier-api/actions/workflows/ci.yml)

Reads a customer message, says what it is about, and **passes it to a person when it is not sure**. It learns from your own tickets, without changing code.

On 3,080 real messages in 77 categories that it had not seen:

| | |
|---|---|
| Handled without a person | **82.7%** |
| Accuracy on those | **97.5%** |
| Accuracy if it answered everything | 90.8% |

That is the trade-off that matters in support: a wrong automatic answer costs more than a message in a queue. You choose the accuracy you want, and training finds the confidence threshold that reaches it.

## Try it

```bash
docker compose up --build        # trains with public data, then serves on port 8001
curl localhost:8001/predict -H "Content-Type: application/json" \
  -d '{"texts": ["my card has not arrived yet", "hello?"]}'
```

Each prediction has the `intent`, its `confidence`, two `alternatives` and `needs_person`. The interactive documentation is at http://localhost:8001/docs.

## Use it with your company's messages

Export your old tickets to a CSV file with the text and the category that a person gave them. Any set of categories works, and any language that separates words with spaces.

```bash
uv sync
uv run ticket-classifier train --csv tickets.csv --text-column message --label-column team \
  --target 0.95 --report report.md
uv run ticket-classifier serve
```

`--target` is the accuracy you want on the messages answered without a person. The report says how many messages that covers. Each category needs at least 10 examples, and a few hundred work much better.

## Put it in production

Build an image with your model inside, so every copy answers the same and going back means deploying the previous tag:

```dockerfile
FROM ticket-classifier:base
COPY models ./models
```

```bash
docker build -t ticket-classifier:base .
docker build -t registry.example.com/ticket-classifier:1 -f company.Dockerfile .
```

[`deploy/kubernetes.yaml`](deploy/kubernetes.yaml) runs two copies without root, with a read-only disk and health checks.

| Variable | Use |
|---|---|
| `API_KEYS` | Keys accepted in `X-API-Key`, split by commas. Without it, the API is open |
| `MODEL_DIR` | Folder with the model. Default: `models` |
| `LOG_LEVEL` | Default: `INFO` |

`/metrics` has Prometheus metrics, including how many messages go to a person: if that share grows, the messages have changed and it is time to train again. Keep `/metrics` inside your network. Logs are JSON with a request id, and never include the messages.

## How it works

TF-IDF over words and pieces of words, then logistic regression. It trains in under a minute on a normal CPU and needs no GPU or paid API.

| Model, on validation data | Macro F1 |
|---|---|
| Most frequent class | 0.000 |
| Words | 0.893 |
| **Words + pieces of words** | **0.906** |

The full evaluation, with other thresholds and the most common mistakes, is in [`reports/evaluation.md`](reports/evaluation.md). The command that trains the model also writes it.

## Design decisions

- **Real data.** The first version of this project trained on 30 invented sentences repeated 1,800 times. It scored 100% because the test set held the same sentences. It now uses [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets), and 100% is gone.
- **No leaks.** Messages that appear in both train and test, ignoring punctuation, are removed from train. The model and the threshold are chosen on validation data, and test data is used once.
- **The threshold belongs to one model.** After choosing it, the model is not trained again with more data, because its confidence would shift and the promised accuracy would no longer hold.
- **It fails early.** The app does not start without a model, or with one trained by another version of scikit-learn.
- **The download is pinned** to a commit and checked with SHA-256.

## Limits

- The example knows 77 banking intents, in English. Any other topic should get low confidence, but that is not measured here.
- The 97.5% holds for messages like the ones in the dataset. With real traffic, review a sample regularly.
- A fine-tuned language model scores higher on this dataset, at a higher cost per message.

## Development

```bash
uv sync --all-extras && uv run pytest && uv run ruff check . && uv run mypy
```

Code under the MIT license. Banking77 is by Casanueva et al. (2020), [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807), CC BY 4.0. It is downloaded, not included.
