# What does my language model job waste? `noona run --insights`

```sh
noona run --gpu-share 100 --gpu-gb 20 --insights -- python answer_questions.py
```

No change to the program. Noona records its own `generate()` calls, then puts questions to the same model with the same
prompts, runs every promising answer for real, and writes the findings to the job's log. `noona report ID` shows them
again, with `--json` as numbers. It takes a few minutes of GPU time.

| Finding | How it is shown |
| --- | --- |
| Free seats | Your prompts one by one, then in one batch: tokens per second of both |
| Prompt diet | Lines are taken out of a prompt until the generated answer would change |
| Where it reads | The layers and lines of a document that one answer needs. The rest of the document's attention cache is really deleted, then the answer is generated again |
| Copy meter | Prompt lookup decoding with settings searched on your answers. Only answers that stay identical count |
| Speed room | Time of a step against the time to read all weights once |
| Repeated | Prompt tokens that repeat the start of an earlier prompt, and reading them with the cache kept |
| Decided early | The layer from which the final choice is already the first choice |

The questions keep to what the job declared with `--gpu-gb`: a larger budget lets more prompts be tried at once.

Works with Hugging Face models built like Llama (Qwen, Mistral, SmolLM and others) and plain greedy generation; with sampling
or beam search it says so and does nothing. A finding holds for the prompts it was measured on: which layers and lines
are needed changes with the question. In half precision a batch can change an answer by rounding; the report counts how many.
