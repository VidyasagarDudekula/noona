# What can the model actually see? `noona run --eyetest`

```sh
noona run --gpu-share 50 --gpu-gb 8 --eyetest -- python train.py
```

No change to the program. Once, on a few rows of a real batch, Noona changes part of the input, runs the model again and
looks which answers move. The result is in the job's log:

```
[eyetest] What GPT sees (text, input 4 x 64, training mode, 12 extra runs of 4 rows)
[eyetest] !! The model sees the future: changing only the tokens from place 32 on changed the answer at place 31. [...]
[eyetest] ok The last answer sees all the way back to the first token (63 back).
[eyetest] ok Rows of a batch do not affect each other.
```

(Example output.) **Text models:** answers that depend on later tokens, on padding, on other rows of the batch or on another
packed document; how many tokens back the last answer really looks; the share of padding. **Image models:** the pixels
and channels that can never change the answer, drawn as a map (a resize without antialiasing skips most of a large
image), and rows that affect each other.

An answer that moves proves influence. Changes as small as rounding are checked again on a copy in double precision,
where rounding vanishes and a leak stays. "Never" means: not one bit moved when all of that part was replaced, in the
batch that was tried. It says what reaches the answer, not whether that is wrong: BERT is meant to look both ways.

It works for PyTorch models whose first input is a batch of token numbers (rows x places) or images (rows x channels x
height x width). Training is examined at the 10th call, other use at the first. Random state, buffers and gradients are
left as they were; Python counters and caches inside a model are not. The key-value cache is switched off while it looks. A leak that needs a longer input than the batch has is not found.
