# Attune pair scorer

Derived from [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a)
under the [Apache License 2.0](LICENSE). Attune fine-tuned all six layers
on task and title pairs and saved the parameters in half precision.
The local configuration omits the upstream training path. Inference
uses float32 on CPU and the tokenizer already installed with BGE.

V12 further fine-tunes the final transformer layer, pooler and classifier.
These updated parameters are stored separately in `ml/block-v12.safetensors`.

See [the training report](../../EXPERIMENTS.md) for the evaluation and
reproduction commands.
