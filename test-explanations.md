# My Three Additional Tests and Bug Demonstration

**Project:** Fundamentals of Large Language Models — Assignment 1  
**Student:** Isek George Obazi

I added three student tests in `assignment1/tests/test_student.py`. Below I explain the behaviour I intended each test to check, which errors it can detect, and its limits. I used ChatGPT to help organise and phrase these explanations; I reviewed the test results and remain responsible for demonstrating the behaviour.

## 1. Next-token targets preserve order, dtype and device

**Test:** `test_next_token_targets_preserve_order_dtype_and_device`

**What I tested.** I tested the `make_targets` step that converts token windows into input tokens and next-token targets. In next-token prediction, an input window `[t0, t1, t2, t3]` should produce inputs `[t0, t1, t2]` and targets `[t1, t2, t3]`. The relative order must remain unchanged, and the output tensors should retain the expected integer dtype and device.

**Bug this could catch.** An off-by-one shift, selecting the wrong target tokens, reordering tokens, or inadvertently changing tensor dtype or device.

**What it might miss.** It does not show that the model learns the targets correctly, that the optimizer updates the weights, or that every unusual input shape is handled properly.

**How I would explain it in the defence.** At each position, the model learns to predict the next token, not the current token. The shift is essential because otherwise a model may be trained against incorrect labels.

## 2. Causal attention prevents future-token leakage

**Test:** `test_causal_mask_prevents_future_leakage`

**What I tested.** I built a small model and evaluated two sequences that start with the same tokens but have different later tokens: `[1, 2, 3, 4]` and `[1, 2, 55, 56]`. I compared the logits at the first two positions using `torch.testing.assert_close` with an absolute and relative tolerance of `1e-6`. I expected those earlier logits to be unchanged because future positions must not influence them.

**Bug this could catch.** A missing, reversed, or otherwise incorrect causal attention mask that lets the first two positions attend to later tokens. This is the test used for my deliberate bug demonstration.

**What it might miss.** It examines a particular small configuration and selected positions. Passing it does not prove that the entire attention implementation, all masks, or every sequence length are correct.

**How I would explain it in the defence.** In an autoregressive decoder, the prediction at time *t* may use tokens at or before *t*, but not tokens after *t*. Changing future tokens should therefore leave earlier logits unchanged.

## 3. GELU activation matches the gated feed-forward formula

**Test:** `test_gelu_activation_matches_explicit_gated_formula`

**What I tested.** I constructed a small transformer block with `activation='gelu'`. After computing the attention residual, I independently wrote out the block's expected gated feed-forward result as `x_attn + block.down(F.gelu(block.gate(h)) * block.up(h))`, where `h = block.ffn_norm(x_attn)`. I compared this expression with the block's actual output using `torch.testing.assert_close` with tolerances of `1e-6`.

**Bug this could catch.** Accidentally using SiLU instead of GELU in the modified block, or changing the order of the gate, activation, multiplication or down-projection in the feed-forward branch.

**What it might miss.** The expected expression reuses the same attention implementation and block layers, so this test does not independently validate causal attention or establish that GELU trains better than SiLU.

**How I would explain it in the defence.** This test verifies that my intended model modification is actually used. It is not a performance test; the held-out validation BPB is used for the final model comparison.

## My deliberate bug demonstration

I intentionally changed the causal-attention masking behaviour to demonstrate that the future-leakage test could detect a regression. I recorded the deliberate code change, the resulting failing test, and the passing test after restoring the corrected implementation. My submission includes:

| Evidence file | Purpose |
|---|---|
| `test-evidence/deliberate-bug.diff` | The intentional code change |
| `test-evidence/failing-test.txt` | Test output while the bug was present |
| `test-evidence/passing-test.txt` | Test output after the correction |
| `test-evidence/bug-demonstration.txt` | Short written account of the demonstration |

I submitted the **corrected implementation** rather than the deliberately broken version. The stored evidence shows both the failure and the successful retest.

## Running my tests

From the project's `practicals` folder with the Python environment activated:

```bash
python -m pytest assignment1/tests -q
```

The full GSC1 assignment test suite previously reported **7 passed**. The separately packaged submission tests reported **3 passed**. Those results refer to different test selections and should not be confused.
