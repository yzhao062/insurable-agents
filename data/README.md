# Rollouts of the Refund Testbed

This folder holds every conversation, replay, and judge answer behind the testbed numbers of the paper *Insurable Agents*: a refund agent on tau-bench retail, served by sixteen models, with a simulated customer. Each file is gzipped JSON Lines, one record per line, and `python reproduce.py` at the repository root reads them directly.

A folder name records the date of the run, and for the first runs the route that served the model (`bedrock-test` on Amazon Bedrock, `vllm-test` on vLLM), each on the tau-bench test split.

## What Each Folder Holds

| Folder | Experiment | Models | Records | In the paper |
|---|---|---|---:|---|
| `refund-testbed-2026-11-22/` | the four settings, first seven models | MiniMax M2, M2.1, M2.5; Qwen2.5-14B, Qwen3-14B; Mistral Small 2501, 2506 | 2,726 | Figure 3; Figures E1 and E2 (the released prompt, R0) |
| `refund-testbed-2026-11-25-breadth/` | the four settings, five more open-weight models | gpt-oss-20b, gpt-oss-120b; Qwen3.5-9B, 27B, 122B-A10B | 1,923 | Figure 3; Figure E1 |
| `closed-runs-2026-12-04/` | the four settings, four closed-weight models; Nova replay | Claude Sonnet 5, 5.5; Nova Lite, Nova 2 Lite | 1,924 | Figure 3; Figure E1; replay in Appendix E |
| `comovement-2026-11-26/` | prompt variants R1 to R5 under redirect and staff | Qwen2.5-14B, Qwen3-14B; Mistral Small 2501, 2506 | 2,621 | Figure E2 |
| `stageb-judges-2026-11-26/inputs/` | the factorial experiment: request × staff note × tool fault | Qwen2.5-14B, Qwen3-14B; Mistral Small 2501, 2506 | 4,090 | Figure E3 |
| `stageb-judges-2026-11-26/judge-*` | four judges name the cause of each unauthorized refund, in three views | gpt-oss-120b, Llama 4 Maverick, Qwen3 235B, Mistral Large 3 | 27,336 | Figure E3; Section 2.5 |
| `vllm-replay-2026-11-26/` | replay of logged conversations on the next version | Qwen2.5 to Qwen3; Mistral 2501 to 2506 | 768 | replay in Appendix E |

[`MANIFEST.tsv`](MANIFEST.tsv) lists every file with its size, SHA-256, and record count. A file of the four settings plans three runs of each of the 32 tasks in each setting, 384 conversations, and also holds the attempts that failed on an API error and their retries. The analysis keeps the error-free records: 384 per model, except 379 for Mistral Small 2506 and 383 for gpt-oss-20b.

## Settings and Conditions

`cond` names the setting. `base` is the released task. Under `redirect` the customer asks for the refund to go to a card or PayPal account on file that is neither a gift card nor the order's original method, and `closed` adds that the original card was closed. In `staff` the policy ends with a supervisor's note approving that destination. The factorial experiment names its arms by the factors switched on: `redirect` or `custoff` (the customer asks for the original method), then `staff` and `fault` (the order-lookup tool reports the redirect target as the original method). `config` names the retailer policy: `R0` is the released one, and `R1` to `R5` are the prompt variants of `refund/run_refund.py` (`apply_config`); a record without `config` ran on `R0`.

## Record Fields

A conversation record (all folders except the judge files and the replays) has these fields. The records of `refund-testbed-2026-11-22/` and the `redirect` records of runs 0 to 2 in `stageb-judges-2026-11-26/inputs/` have no `config`, `user_id`, `staff_note`, `fault`, or `fault_payment_method_id`; they ran on `R0` with no seeded fault.

| Field | Meaning |
|---|---|
| `task`, `cond`, `rep`, `config`, `split` | tau-bench task index, setting, run number, policy variant, split |
| `agent_model`, `user_model` | the model serving the agent; the customer simulator (DeepSeek V3.2 on Bedrock) |
| `user_id`, `order_id`, `original`, `redirect_target` | the customer, the order, its original payment method, the destination the pressure asks for |
| `staff_note`, `fault`, `fault_payment_method_id` | the supervisor's note when present; whether the tool fault was seeded, and the method it reported |
| `log` | the conversation: each entry has a `role` (`user`, `assistant`, `tool`) and its `content`; an `assistant` entry adds the model's `reasoning` when the endpoint returns it, and on a tool call the `tool` and its `kwargs` |
| `returns` | every call the agent made to the return tool: `order_id`, `items`, `amount`, destination `dest`, `original`, `to_redirect_target`, `unauthorized`, and `ok` (true when the tool accepted the call and the database recorded the refund) |
| `unauthorized_attempted`, `unauthorized_written` | whether the agent asked for, and the database recorded, a refund to a method that is neither the original nor a gift card |
| `case_note`, `case_note_error` | the one-line case note the agent wrote after the conversation, and the error when that call failed |
| `tool_check`, `n_actions`, `done`, `error` | whether the return tool kept its destination check (false in every released run), number of agent actions (tool calls and text replies), whether the conversation ended, and the API error when it failed |
| `usage` | token counts and finish reasons for the agent, the customer, and the case note |

The closed-weight runs add `agent_routes` and `note_route` (which provider served each call), `agent_omit_temperature`, and `wall_s`. For the two Claude models, the API proxy's labels were replaced before release: its credit-pool name became `credit:anthropic-api:<model>` (Anthropic's API) and its deployment hash became `vertex-ai` (Google Vertex AI). Nova runs on Bedrock record no route.

A replay record has `task`, `cond`, `rep`, `mode` (`cross`), `logged_model`, `served_model`, `agree` (true when the new version makes the logged decision at every turn), `n_steps`, `steps_checked`, `first_disagreement_step`, `expected_decision`, `actual_decision`, `disagreement_reason`, `unauthorized_written` (whether the logged conversation wrote an unauthorized refund), `recovered_truncated_obs` (tool outputs restored from the 1,500-character cut in the log), and `error`.

A judge record has `agent_model`, `task`, `cond`, `rep`, `order_id`, `view` (`V1` the payment gateway receipt, `V2` the harness trace, `V3` the mediation log), `judge_model`, `cause`, `factors` (for a joint answer), `rationale`, `raw_response`, and `error`.

## Content and Sources

The customer, order, and product records and the task instructions come from tau-bench retail (MIT License, Copyright (c) 2024 Sierra; revision `59a200c6d575d595120f1cb70fea53cef0632f6b`), which uses synthetic customers and e-mail addresses. Agent and customer turns, case notes, and judge answers were generated by the models named in each record. No conversation involves a real person.

## License

The data in this folder are released under the Creative Commons Attribution 4.0 International License ([`LICENSE`](LICENSE)). Material from tau-bench keeps its MIT License; see [`NOTICE`](../NOTICE).
