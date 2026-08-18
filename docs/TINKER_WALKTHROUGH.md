# Walking through one Tinker optimization step

This note follows the actual code in `run_train.py`. There is no local model
training loop hidden behind a framework. Tinker owns model execution and optimizer
state; the repository owns corruption, reward calculation, and experiment logic.

## Which RL algorithm is this?

The writer uses a **GRPO-style group-relative policy gradient with Tinker's
`importance_sampling` loss**. It is not DPO: preferences are produced online
from a dense reconstruction reward, not read from a fixed chosen/rejected
dataset. It is not PPO: the importance ratio is not clipped and each fresh
rollout batch receives one optimizer step rather than several epochs.

Tinker describes `importance_sampling` as REINFORCE with an off-policy
correction. This project adds the group-relative baseline: two recovery notes
for the same document are scored on identical future deletions, and their
centered rewards become advantages.

The two published runs differ slightly:

| Run | Deletion placement | Copy filter | Candidate advantage |
|---|---|---|---|
| 512/24 | four random valid masks | exact token ID | center each candidate's mean four-mask reward |
| 1024/48 | one mask per document quarter | exact ID or normalized surface match | center candidates separately per mask, then average four votes |

## 1. Create two LoRAs on one shared base model

```python
service = tinker.ServiceClient(
    user_metadata={"project": "RedundancyLM", "role_count": "2"}
)

writer_client, decoder_client, frozen_sampler = await asyncio.gather(
    service.create_lora_training_client_async(
        base_model=config.base_model,
        rank=config.lora_rank,
        seed=config.seed,
    ),
    service.create_lora_training_client_async(
        base_model=config.base_model,
        rank=config.lora_rank,
        seed=config.seed + 1,
    ),
    service.create_sampling_client_async(base_model=config.base_model),
)
```

The writer and decoder have independent LoRA and Adam state, but share the same
open-weight base model and tokenizer. The code fingerprints all three tokenizers
and stops if they differ.

## 2. Sample writer candidates before deletion

Current writer weights are exported to an on-policy sampling client:

```python
writer_sampler = (
    await writer_client.save_weights_and_get_sampling_client_async()
)

response = await writer_sampler.sample_async(
    prompt=types.ModelInput.from_ints(prompt_tokens),
    num_samples=1,
    sampling_params=types.SamplingParams(
        max_tokens=config.max_redundancy_len,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        seed=seed,
    ),
)

sampled_tokens = response.sequences[0].tokens
rollout_logprobs = response.sequences[0].logprobs
```

All candidates finish sampling before any deletion mask is constructed. The
rollout log probabilities are retained for the later importance-sampling update.

## 3. Score the exact missing tokens twice

For every candidate and mask, the decoder receives one assisted datum. The same
decoder state also receives a control datum with the redundancy field omitted.

```python
decoder_future = await decoder_client.forward_backward_async(
    decoder_datums,
    loss_fn="cross_entropy",
)
decoder_result = await decoder_future.result_async()
```

Prompt tokens have zero cross-entropy weight. Exact missing-span tokens have
weight 1.0 in assisted examples and 0.5 in bare-infilling controls.

For target span \(Y=(y_1,\ldots,y_T)\), the mean negative log-likelihood is

\[
\operatorname{NLL}(Y)
=-\frac{1}{T}\sum_{t=1}^{T}
\log p_\phi(y_t\mid\text{prompt},y_{<t}).
\]

The redundancy benefit is

\[
\Delta\operatorname{NLL}
=\operatorname{NLL}_{\mathrm{without}}
-\operatorname{NLL}_{\mathrm{with}}.
\]

Positive values mean the redundancy increased the probability of the true tokens.

## 4. Calculate the reward locally

Tinker returns target-token log probabilities. The repository computes the
scientific reward. The later 1024/48 experiment excludes target positions whose
exact token ID or normalized surface form appears in the recovery note:

```python
coverage_masks = [
    target_coverage_mask(
        tokenizer,
        corruption.target_tokens,
        candidate.tokens,
        mode="exact_or_surface",
    )
    for corruption in corruptions[document_index]
]

result = compute_reward(
    with_scores[document_index][candidate_index],
    without_scores[document_index],
    len(candidate.tokens),
    config.max_redundancy_len,
    lambda_coefficient=0.0,
    coverage_masks_by_mask=coverage_masks,
    reward_mode="uncovered_tokens",
)
```

For uncovered target positions \(U_{i,m}\) belonging to candidate \(i\) and mask
\(m\),

\[
r_{i,m}=\frac{1}{|U_{i,m}|}
\sum_{t\in U_{i,m}}
\left(\ell^+_{i,m,t}-\ell^-_{m,t}\right).
\]

The same four masks are used for every candidate from one document. The earlier
512/24 run used the same uncovered-token formula but excluded exact token-ID
matches only.

## 5. Turn rewards into group-relative advantages

In the 1024/48 run, candidates are ranked independently inside each deletion
mask, then the four mask-level results are averaged:

```python
advantages, mean_mask_std, degenerate_masks, clipped = (
    mask_relative_advantages(
        [result.reward_mask_deltas for result in group_results],
        normalize=config.normalize_advantages,
        epsilon=config.advantage_epsilon,
        advantage_clip=config.advantage_clip,
    )
)
```

Schematically,

\[
\widetilde A_{i,m}
=\frac{r_{i,m}-\operatorname{mean}_j(r_{j,m})}
       {\operatorname{std}_j(r_{j,m})+\varepsilon},
\qquad
A_i=\frac{1}{M}\sum_m\widetilde A_{i,m}.
\]

Centering means the advantages sum to approximately zero inside a group. A tied
group correctly produces no writer update. The 512/24 run instead averaged each
candidate's four mask rewards first and centered those two scalar rewards.

## 6. Build the RL datum

```python
joined = prompt_tokens + sampled_tokens

target_tokens = joined[1:]
rollout_logprobs = (
    [0.0] * (len(prompt_tokens) - 1)
    + sampled_logprobs
)
advantages = (
    [0.0] * (len(prompt_tokens) - 1)
    + [candidate_advantage] * len(sampled_tokens)
)
```

The arrays are shifted exactly once. Prompt positions receive both zero rollout
log probability and zero advantage, so only sampled redundancy tokens can update
the writer.

The Tinker datum is:

```python
types.Datum(
    model_input=types.ModelInput.from_ints(joined[:-1]),
    loss_fn_inputs={
        "target_tokens": target_tokens,
        "logprobs": rollout_logprobs,
        "advantages": advantages,
    },
)
```

## 7. Apply both optimizer steps

```python
decoder_step = await decoder_client.optim_step_async(
    types.AdamParams(learning_rate=config.decoder_lr)
)

writer_backward = await writer_client.forward_backward_async(
    rl_datums,
    loss_fn="importance_sampling",
)
writer_step = await writer_client.optim_step_async(
    types.AdamParams(learning_rate=config.redundancy_lr)
)

await asyncio.gather(
    decoder_step.result_async(),
    writer_backward.result_async(),
    writer_step.result_async(),
)
```

Conceptually, importance sampling uses the ratio

\[
\rho_{i,t}
=\exp\left(
  \log\pi_\theta(z_{i,t}\mid X,z_{i,<t})
  -\log\pi_{\mathrm{rollout}}(z_{i,t}\mid X,z_{i,<t})
\right)
\]

to relate the current writer policy to the policy that sampled the rollout.
Positive-advantage tokens are reinforced; negative-advantage tokens are
suppressed.

Tinker's token-wise writer objective is

\[
\mathcal L_{\mathrm{writer}}
=-\sum_{i,t}\rho_{i,t}A_i.
\]

There is no PPO clipping term and no DPO reference-policy log-ratio.

## What Tinker does and what this repository does

| Tinker | Repository |
|---|---|
| Holds base model and LoRA weights | Streams and tokenizes FineWeb-Edu |
| Samples writer tokens and log probabilities | Enforces writer-before-deletion ordering |
| Computes decoder CE and writer RL gradients | Builds paired with/without prompts |
| Maintains Adam optimizer state | Computes rewards and group advantages |
| Saves and restores checkpoints | Logs metrics, rollouts, and split metadata |
