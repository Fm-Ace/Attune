# Attune model comparison

Run from the repository root in the Windows ML environment. Only the download step needs a network connection. Model files, intermediate results and logs stay out of Git. These commands never start the tracker, open its database or update live weights.

```powershell
python -m modeltesting.fetch
python -m unittest modeltesting.test_protocol
python -m modeltesting.run
python -m modeltesting.run --final
python -m modeltesting.baseline
```

The two rounds write `cache/round1/screen.jsonl` and `cache/round1/final.jsonl`. Each command replaces its own output. The baseline uses Attune's existing local BGE installation. The original run used CPU PyTorch 2.15.0, Transformers 4.57.6, NumPy 2.5.5 and psutil 7.2.2.

## Second shortlist

[Research notes](research.csv) link to model cards. Sizes are for a single
safetensors file, rounded down to decimal MB. A missing size means the listing
did not confirm a single file of that name. File size alone cannot predict RAM.

[Screening and final results](round2.csv) use the original training and
screening splits. Finalists and the first BGE-base challenger all get the
same 736 training labels. The new holdout has 36 synthetic tasks with three
useful windows, one topical diversion and two titles borrowed from other
tasks per task. The first 192 cases stay out of this round. V3 keeps its
existing weights and calibration.

```powershell
python -m modeltesting.fetch --round2
python -m modeltesting.run --round2
python -m modeltesting.run --round2 --final
python -m modeltesting.compare
python -m modeltesting.baseline fresh
python -m modeltesting.timing BAAI/bge-base-en-v1.5
```

The second round writes to `cache/round2`. The comparison resamples entire
tasks 10,000 times and reports the central 95% of paired accuracy differences.
This measures sensitivity to the mix of synthetic tasks. It cannot establish
accuracy for real users. The same title sometimes appears in multiple tasks.

The [timing check](timing.csv) runs one encoder per process on 18 uncached
pairs at three-second intervals. CPU is measured across that loop. Memory
includes model loading. Latency covers tokenization and feature extraction.
The tracker, UI and database are excluded. Some screening jobs overlapped,
so use this check for typical latency and the screening table for batch peaks.

### Second round verdict

Keep V3. The first BGE challenger got 192/216 versus 191/216 for V3.
The paired interval for its advantage spans roughly -2.8 to +4.2 percentage
points. It caught two more distractions but flagged one more useful window.
The best new finalist, GTE-base, got 184 right and left little RAM for the UI.
Granite was also trained while screening was in progress. Its exploratory
result is reported separately because it fell outside the final selection.

Twenty of the 23 additional checkpoints passed the initial resource checks.
ModernBERT exceeded 1 GB in batch screening. ALBERT and the MoritzLaurer
DeBERTa variant exceeded 500 ms. The latter was faster in the paced retest.
The BGE challenger measured 512 ms during the concurrent final run and 240 ms
in the paced check. None of the finalists reached 95% accuracy and 3% ECE.

The shortlist includes general-purpose BERT baselines using mean pooling and
retrieval models such as [Arctic](https://huggingface.co/Snowflake/snowflake-arctic-embed-s)
and [E5](https://huggingface.co/intfloat/e5-base-v2) with query prefixes.
As the [MTEB evaluation](https://arxiv.org/abs/2210.07316) illustrates, ranks
depend on the task. This experiment evaluates frozen features with a specific
classifier, so it cannot rank the potential of full encoder fine-tuning.

## What we tested

[Model revisions and license metadata](pins.json) come from Hugging Face. Check each model's terms before distribution. The shortlist covers three strategies.

- Embedding models encode the task and title separately. We compare cosine similarity against a learned classifier using the same feature recipe as Attune.
- Relevance and similarity cross-encoders read the pair together. We compare the raw score against a classifier using that score and the final first-token representation.
- Entailment models read the title and a statement that the activity helps with the task. They use the log odds of entailment as their score.

The encoder stays frozen throughout. Training fits a ridge classifier with penalty 3. This tests a low-cost adaptation strategy. Full transformer fine-tuning, generative models, app history and personalization are outside this comparison.

## Data and selection

| Purpose | Examples | Source |
|---|---:|---|
| Initial fit | 256 | windows_fit |
| Confidence calibration | 144 | selection |
| Screening | 256 | windows_test |
| Extra training for finalists | 480 | switches |
| Final comparison | 192 | blind.csv |

Each split is balanced and synthetic. Tests check for exact task or title overlap between splits. The final set has 32 tasks with three useful titles, one related diversion and two titles borrowed from other tasks per task. Repeated titles make the examples dependent. Small differences need a second test with independently labeled activity.

Raw scores use an accuracy-maximizing threshold learned on the fit split. The trained classifier uses zero as its decision boundary. Confidence uses Attune's logistic curve, five-point rounding and 95% ceiling. ECE is the weighted mean absolute calibration gap across ten-point bins. Lower is better.

Selection ranks trained screening accuracy, breaking ties by lower ECE. We take three models plus the strongest joint reader if absent. We require MIT or Apache 2.0 metadata, peak process memory below 1000 MB, estimated CPU below 5% and mean warm latency below 500 ms. Each finalist gets the same 736 labels and separate calibration set.

The tracker handles neutral navigation with shared rules. We test those independently and exclude them from accuracy. V3 is a reference with its own training history. Its screening data was previously used for development.

## Measurement limits

Each model runs in its own process with one Torch compute thread. After warmup we time 12 individual task/title pairs without caching. CPU is process time divided by eight logical processors and a hypothetical three seconds per prediction. Memory is Windows peak working set including batch extraction and fitting. Background load affects timings. These estimates do not certify sustained tracker usage.


## Results from the first run

[All screening and finalist measurements](results.csv) use fractions for accuracy, recall and ECE. [BGE-base](https://huggingface.co/BAAI/bge-base-en-v1.5) led with 169/192, followed by BGE-small (162), [GTE-small](https://huggingface.co/thenlper/gte-small) (157) and [Mixedbread](https://huggingface.co/mixedbread-ai/mxbai-rerank-xsmall-v1) (149). V3 scored 164/192 with 5.26% ECE. The BGE-base challenger caught 86/96 distractions versus 79 for V3, while useful recall fell from 85/96 to 83/96. Its ECE rose to 5.70%.

Keep V3 live. The five-answer lead on 32 tasks is preliminary. No model met the proposed 95% accuracy and 3% ECE targets. The next comparison should use independent human labels, especially for legitimate work with indirect titles. The synthetic neutral checks cover common navigation strings only.

The first run overlapped some processes, so latency can vary. One additional STS checkpoint was inaccessible and is excluded. No user corrections were used.
