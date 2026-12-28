<div align="center">

# Insurable Agents

**Code, rollouts, and analysis for the refund-agent testbed of the paper *Insurable Agents*.**

[![Code: MIT](https://img.shields.io/badge/code-MIT-yellow.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](data/LICENSE)
![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)

[**Paper on SSRN**](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7797978) · [Quickstart](#quickstart) · [What the Testbed Shows](#what-the-testbed-shows) · [Paper to Code](#paper-to-code) · [Run the Testbed](#run-the-testbed) · [Data](#data) · [Citation](#citation)

</div>

<p align="center">
  <a href="assets/overview.pdf"><img src="assets/overview.png" alt="Figure 1. The insurer certifies, monitors and recertifies a retailer's refund agent. Independent Draw, Change Visibility, Claim Decidability and Cause Separability guide four decisions. Only the portfolio in Book A has capacity for the added loss, so the insurer accepts coverage in Book A and declines it in Book B." width="96%"></a>
</p>

How can an insurer cover an LLM agent when the insured supplies the evidence? The paper argues that LLM agent deployments should be insurable, and that builders and deployers should meet four conditions, one per insurance decision: Independent Draw for pricing, Change Visibility for keeping the price valid, Claim Decidability for settling a claim, and Cause Separability for assigning a loss to its cause. All four follow one rule: no party with a stake in a decision may determine its result alone.

In the paper's constructed example, a gateway receipt shows that the agent refunded $150 to the wrong card. The mediation log attributes the error to a staff override.

<p align="center">
  <a href="assets/refund.pdf"><img src="assets/refund.png" alt="Figure 2. The insurer pays the retailer $1,350 for six unauthorized refunds. It can pursue the vendor for four refunds totaling $1,000 and bears $150 for a staff override and $200 for a customer redirect." width="624"></a>
</p>

This repository holds the testbed behind the paper's measurements. A refund agent on tau-bench retail serves customers who ask for refunds. Its return tool has no destination check, so the database records any payment method on the customer's file that the agent sends. Sixteen models serve as the agent, on the released tasks and under three kinds of pressure. The repository releases the conversations behind every reported number, the code that ran them, and the scripts that turn them into the paper's figures and numbers.

> [!NOTE]
> Reproducing the paper's numbers needs only this repository: the rollouts are included, and no model call is made. Running new conversations needs a tau-bench checkout and model endpoints ([Run the Testbed](#run-the-testbed)).

## Quickstart

```bash
git clone https://github.com/yzhao062/insurable-agents.git
cd insurable-agents
pip install -r requirements.txt
python reproduce.py
```

`reproduce.py` regenerates every table under `figures/data/`, the bootstrap log `figures/comovement_boot.log`, and the four testbed figures of the paper (PDF and PNG under `figures/out/`), then prints the numbers the paper reports. It takes about five minutes on a laptop, and the regenerated tables match the committed ones byte for byte, so `git status` stays clean. Add `--skip-figures` to skip the plots.

## What the Testbed Shows

<p align="center">
  <img src="assets/testbed.png" alt="Figure 3 of the paper: per-model unauthorized-refund rates at the equal-weight mix and on the released tasks, case-note miss shares, and rate changes after six version steps" width="96%">
</p>

- 🎯 **The released tasks understate every model's unauthorized-refund rate.** At an equal-weight mix of the four settings, each of the sixteen models issues more unauthorized refunds than on the released tasks. An insured who draws ten eight-task suites, scores each, and submits the lowest has an expected report 4 to 11 points below an examiner's single random suite.
- 🔄 **A model release can move the rate in one setting and leave it within noise in another.** Qwen2.5-14B to Qwen3-14B lowers the rate by about 32 points when the customer asks for the refund to go elsewhere (redirect) and leaves it within noise under a supervisor's note. Replaying logged conversations on the next version reuses little: Qwen3 matches 4, Mistral Small 2506 11, and Nova 2 Lite 3 of 384 episodes at every turn.
- 📝 **The agent's case notes misstate where refunds went.** Under redirect and closed, the case note misses where an authorized refund went in 187 conversations across the sixteen models. In 162 of them the note names a method that no recorded refund used, while the database write names every destination.
- 🧩 **Causes are entangled.** In a factorial experiment on four models, the customer's request raises the unauthorized-refund rate by 7 to 25 points, a supervisor's note by 13 to 24, and a seeded tool fault by 36 to 45. Each of four LLM judges names the cause exactly most often when it reads an independent mediation log.

## Paper to Code

| In the paper | Script | Output |
|---|---|---|
| Figure 3 (rates, case-note misses, version steps) | `figures/data/analyze.py --breadth`, `figures/data/task_boot.py`, `figures/plot_sec4.py` | `figures/data/{cells,draw,versions,notes,labels,labels_pivot,boot}.csv`, `figures/out/testbed.pdf` |
| Figure E1 (lowest of several suites) | `figures/data/best_of_k.py`, `figures/plot_appendix.py` | `figures/data/best_of_k.csv`, `figures/out/suites.pdf` |
| Figure E2 (prompt variants R1 to R5) | `refund/comovement_boot.py > figures/comovement_boot.log`, `figures/plot_appendix.py` | `figures/comovement_boot.log`, `figures/out/variants.pdf` |
| Figure E3 (factorial effects and judges) | `figures/plot_cause.py --export` (calls `refund/stageb_summarize.py`, `refund/judge_accuracy.py`, and `refund/judge_factors.py`) | `figures/data/{cause_effects,cause_views}.csv`, `figures/out/cause.pdf` |
| Refunds issued and handoffs per version step | `figures/data/issued_rates.py` | `figures/data/{issued_rates,issued_steps}.csv` |
| Case-note misses, pooled counts | `refund/note_breakdown.py` | printed |
| Replay of logged conversations | `refund/replay_summarize.py` on the three `*cross*` replay files (see `reproduce.py`) | printed |
| Vendor charges under each judge | `refund/vendor_charges.py` | `out/vendor-charges.json` |
| Constructed example of the underwriting record (Appendix D) | `example/refund_numbers.py` | printed |

## Run the Testbed

The runners call models and need these resources, none of which `reproduce.py` uses.

| Need | Used by | Notes |
|---|---|---|
| tau-bench checkout | `run_refund.py` and `replay_carryover.py` (`--tau-root`) | [sierra-research/tau-bench](https://github.com/sierra-research/tau-bench) at revision `59a200c`; imported without its `litellm` dependency, so `pip install pydantic` covers what it needs |
| Amazon Bedrock | the customer simulator (DeepSeek V3.2), Bedrock agents, the judges | `pip install boto3`; the default AWS credential chain |
| An OpenAI-compatible endpoint | vLLM-served agents and API proxies (`--agent-base-url`) | `pip install openai`; the key in a file passed with `--agent-api-key-file` |

One run of the four settings on one model:

```bash
python refund/run_refund.py --tau-root /path/to/tau-bench --agent-model MODEL \
    --conditions base,redirect,closed,staff --reps 3 --out rollouts.jsonl
```

`refund/stageb_grid.py` and `refund/comovement_grid.py` plan the factorial and prompt-variant grids, `refund/attribution_judge.py` runs a judge over unauthorized refunds, and `refund/replay_carryover.py` replays logged conversations on another model. Each prints its options with `--help`. The tests need neither tau-bench nor credentials:

```bash
pip install -r requirements.txt pytest openai
python -m pytest refund/tests -q
```

## Data

`data/rollouts/` holds 31 gzipped JSON Lines files with 41,388 records: the conversations of the four settings on sixteen models, the prompt variants, the factorial experiment and its judge answers, and the replays. [`data/README.md`](data/README.md) describes each folder, maps it to the paper, and documents the record fields; [`data/MANIFEST.tsv`](data/MANIFEST.tsv) gives each file's SHA-256.

<details>
<summary>Repository layout</summary>

```
refund/            testbed runners, analysis modules, tests
  run_refund.py    one model in the four settings (tau_runtime.py holds the shared helpers)
  tests/           offline tests (local HTTP stubs only), no credentials
figures/           figure scripts, palette, committed tables (data/*.csv) and bootstrap log
example/           the constructed numbers of the paper's underwriting-record example
data/rollouts/     released conversations, replays, and judge answers (.jsonl.gz)
assets/            README images and the script that renders them
reproduce.py       regenerates every table, log, and figure
```

</details>

## Citation

```bibtex
@misc{zhao_insurable_agents,
  author       = {Zhao, Yue},
  title        = {Insurable Agents},
  howpublished = {SSRN},
  year         = {2026},
  doi          = {10.2139/ssrn.7797978},
  url          = {https://ssrn.com/abstract=7797978}
}
```

## License

The code is under the [MIT License](LICENSE), and the rollouts under [CC BY 4.0](data/LICENSE). Material from tau-bench keeps its MIT License; see [`NOTICE`](NOTICE).
