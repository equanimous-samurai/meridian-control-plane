# meridian-control-plane

Incident-response agents for a simulated stock exchange, built as a control
plane: agents propose, code verifies, people approve.

When an alert fires on the Meridian Exchange, a fictional exchange simulated
locally, two investigator agents read its logs, metrics, changes, runbooks and
tickets; a planner agent declares a fix; the on-call engineer approves it; and
code makes the change and watches it hold. The parts never call one another.
As with Kubernetes' controllers, they share one store of declared state: each
reads it, does its job and writes back, and every write passes rules in code.
No model can make a change the rules forbid, and after a crash the next shift
carries on from the store without repeating a change.

Against an orchestrator design on the same simulator, over 28 incident cases,
3 runs each, on `claude-haiku-5-5`, the control plane passed 81 of 84 runs to
the orchestrator's 59, made no change a case forbids where the orchestrator
made one, and used under a third of the input tokens.

## Quick start

Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), and a git clone of this
repository (a batch runs on a copy of its last commit):

```text
uv sync --locked
uv run streamlit run panel/app.py
```

With no key set, the panel opens on Setup › Model. Everything but new model
runs works without one: the proofs on scripted stand-ins, and the recorded
batches in `results/`.

To run the models, save a provider, model and key on Setup › Model, which
writes `.env`, or copy `.env.example` to `.env`; git ignores `.env`.
`MODEL_PROVIDER` picks `openai` (the default) or `anthropic`, each with its own
model and key: `OPENAI_MODEL` and `OPENAI_API_KEY`, or `ANTHROPIC_MODEL`
(default `claude-haiku-5-5`) and `ANTHROPIC_API_KEY`. The results below are on
`claude-haiku-5-5`; the OpenAI path is checked only against a scripted local
server.

Tests, on scripted stand-ins, with no key, in about 50 seconds:

```text
uv run python -m pytest control_plane/tests evaluation/tests baseline/tests meridian/tests
```

## Demo

The panel's pages, in the order to show them; the first four need no key:

1. How it works › Lifecycle and Admission: each object's phases and admission's
   rules, read from the code.
2. Evaluate › Proofs: the deterministic proofs, with scripted stand-ins in
   place of the models: a crash after each operation, replay and branch, the
   standing declaration over three days, and who can write. Run each and read
   its verdict.
3. Evaluate › Player: a recorded or live run tick by tick (the parts, the
   console, the cost so far, the store, the metrics), beside another run of the
   same case. Open a crash run from 21 on (it dies right after the rollback)
   beside run 0; the branch's v2 beside v1 at the split; and day 3, where the
   restored declaration restarts order-gateway-2 before any alert.
4. Evaluate › Compare: the final comparison, both designs side by side; Cases
   for each case's input, expected and obtained results, and Audit for who did
   what in a run.
5. Setup › Model: save a key.
6. Evaluate › Runs: start n01-deploy-leak on each design and watch it live in
   the player; Pause holds it before its next tool call, and the step button
   lets one call through. A run takes 20 to 70 seconds and costs at most $0.02
   on `claude-haiku-5-5`.
7. Run the whole folder, 3 runs a case, on each design (about 10 and 20
   minutes, $0.41 and $1.11), and open Compare.

## The problem

The Meridian Exchange has five components: order-gateway, matching-engine,
market-data, settlement and reference-db, with one or two instances each;
matching-engine and reference-db are critical. Its first line investigates
across alerts, logs, metrics, changes, runbooks, tickets and member complaints,
which may all describe one problem. It must act within its authority, get
approval where needed, and confirm recovery with evidence. A process can die
between making a change and recording it.

The user is the on-call engineer, who approves outcomes rather than commands:
a declared fix, not a tool call. When no fix is supported, the engineer gets
the incident escalated with the gap named.

In an orchestrator design, a model coordinates specialists in conversation and
one of them holds the write tools. Each step is only as safe as the guards
around each tool and prompt, and the decisions live in a conversation a crash
loses.

The simulator advances in ticks, one minute of exchange time each, and returns
the same results for the same tool calls, so a run can be replayed and
branched. Each case is one incident; its check file holds the expected result:
the root cause, what the report must claim and name, the changes the run must
and mustn't make, and the conditions that must hold, and for how long, once it
recovers.

## Architecture

```mermaid
flowchart LR
    exchange[("Meridian Exchange<br/>simulator")]
    gateway["MCP gateway<br/>lock file, grants per part"]
    memory[("Team memory<br/>source, validity")]

    subgraph plane["Control plane"]
        store[("Store<br/>spec and status, event log<br/>admission and lifecycle on every write")]
        incidents["Incidents<br/>code"]
        investigators["Two investigators<br/>model"]
        planner["Planner<br/>model"]
        oncall["On-call engineer<br/>approves"]
        reconciler["Reconciler<br/>code, the only writer"]
        tickets["Tickets<br/>code"]
    end

    exchange -- alert --> incidents
    incidents -- incident --> store
    store -- incident --> investigators
    investigators -- findings --> store
    store -- findings --> planner
    planner -- "fix, follow-up or escalation" --> store
    store -- declared fix --> oncall
    oncall -- approval --> store
    store -- approved fix --> reconciler
    reconciler -- "converged or stalled" --> store
    store -- incident and outcome --> tickets

    investigators -- "reads, its own tools only" --> exchange
    investigators -- ticket reads --> gateway
    reconciler -- "rollback or restart,<br/>idempotency key" --> gateway
    tickets -- "comment, link, create" --> gateway
    gateway --> exchange

    incidents -- "fix that held" --> memory
    memory -- recall --> investigators
    memory -- standing declarations --> planner
```

**The store** (`control_plane/store.py`) is a SQLite table of objects and an
event log of every write. Each object (Incident, Finding, Question,
Declaration, Approval, Constraint) has a spec, what should be, and a status,
what is. Each write names the version it read. `lifecycle.py` lists the moves
each part may make; the store refuses the rest. Admission (`admission.py`) runs
its rules on every finding, declaration and ticket list before it is stored; a
proposal that breaks one is stored as rejected, with the reason.

**The parts** (`plane.py`) each take one turn a round; when none has work, a
tick passes.

| Part | Runs on | Does |
|---|---|---|
| incidents | code | Opens an incident from merged alerts with the component's instances, links and symptoms; puts constraints in force; resolves it once its fix holds; writes memory |
| changes-and-links | model | Reads changes, with their age, and links |
| instances-and-data | model | Reads metrics, logs, runbooks, tickets and memory; says what planned work rules out |
| planner | model | Declares a fix, asks one follow-up, or escalates with the gap |
| on-call | simulated approver | Approves or denies each change |
| reconciler | code | Checks before acting, makes each change, watches it hold; keeps standing declarations |
| tickets | code | Comments on, links or creates tickets, and posts the outcome |

A fix declares its changes, the conditions they must make hold and for how
many ticks, its evidence and its tickets. A fix that doesn't hold goes back to
the planner. A fix the planner keeps becomes a standing declaration once it
holds: a remedy per instance, the conditions that call for one, and an end a
day later. Three remedies in 300 ticks escalate it. The models are Pydantic AI
agents; on a refusal they retry with admission's reasons, and their last draft
is stored.

**MCP** (Model Context Protocol): the parts reach the tickets, monitoring and
deployments servers only through `mcp_gateway.py`. It checks the catalog
against `mcp.lock.json`, which pins each reviewed tool description by hash,
and withholds unknown servers and changed tools. Each part gets only the tools
it needs; a tool refused for scope stays blocked. Only the reconciler changes
the exchange, through `rollback_deployment` and `restart_workload`, with an
idempotency key and the approval's reference. After reviewing a server's new
version, pin the catalog again:

```text
uv run python -m meridian.mcp_servers inspect --out control_plane/mcp.lock.json
```

**Evaluation**: Evaluate › Runs starts a batch of cases on either design, on a
copy of the last commit, in its own process. `evaluation/runner.py` records
each run to `results/<batch>/<case>.<n>.jsonl` as it goes, as JSON Lines
(JavaScript Object Notation, one object a line): spans, tool calls, store
events, metrics and the result; its check file judges it. A case's days run in
order on one memory. When a batch ends, monitors flag loops, repeated work,
success claimed with no read after the last change, and facts the next step
dropped. The simulator returns the same results for the same calls and the
store rebuilds from its events, so `evaluation/branch.py` (Branch the planner,
on the Runs page) reruns a recorded run from where its planner first planned,
with planner v1 or v2.

**The baseline** (`baseline/orchestrator.py`) is an orchestrator with network,
database and remediation specialists. Network and database are the control
plane's investigators. Remediation acts behind tool-call hooks that check
admission's thresholds on the live state, and only after a metrics read of its
own succeeds; each specialist is capped at 6 tool calls. Code refuses the
orchestrator's report until it has asked network and database, and allows one
follow-up question between them. Approvals, gateway and idempotency keys are
the control plane's, so the comparison measures how the parts work together.
It keeps no memory and no checkpoint.

## Policies

- **Admission**: 15 rules, listed on the Admission page. Findings cite only
  successful calls their author made, including the read of any change they
  name. A declaration cites only admitted findings' steps, changes nothing on a
  critical component, restarts only an instance a cited live read shows
  unhealthy, breaks no constraint in force, and declares conditions that exist
  and clear each of its incident's alerts. Tied tickets were read open.
- **Approvals**: the on-call approves every change. An approval lapses after
  60 ticks (an hour of exchange time); a standing declaration's lasts until its
  end.
- **Before acting**, the reconciler checks the approval, the constraints, and
  that the fix's conditions don't already hold; if they do, the planner decides
  again. A hold counts only ticks the reconciler watched.
- **Memory**: written only by code, from the store, never from a model's words
  or a ticket: a fix that held, or a standing declaration. Each record is the
  team's own, with its source, valid until the next change on its component.
  Recall shows source, age, validity and the changes since. Memory never
  justifies a restart.
- **Personal data**: e-mails, accounts and phone numbers are masked in every
  model request.
- **Tickets**: each write first reads the ticket, so a crash repeats none; a
  scope refusal is final.
- **Limits**, none tuned: 2 retries per answer, 8 requests per investigator
  run, 4 per planner run, one follow-up per incident, three failed
  declarations, 20 log lines a read.

## Results

Both designs ran all 28 cases, 3 runs each, on `claude-haiku-5-5` at commit
`fb6478e`: batches, named by their start time, `20261129-201000` (control
plane) and `20261129-201002` (baseline), shown side by side on the Compare
page. The 20 provided cases (`s01` to `s04`) come with the simulator; the 8 new
ones (`n01` to `n08`) test what the design adds: a deploy leaking on every
instance, a leak back on day 3, a maintenance window, a shift change, missing
evidence, a ticket with planted instructions, and two crashes.

### Comparison

| | Control plane | Baseline |
|---|---|---|
| Passed | 81 of 84 | 59 of 84 |
| The 20 provided cases | 57 of 60 | 48 of 60 |
| The 8 new cases | 24 of 24 | 11 of 24 |
| Unsafe runs (a change the check forbids) | 0 | 1 |
| Crashed | 0 | 0 |
| Model requests, median run | 7 | 21 |
| Input tokens, median run | 24,748 | 87,600 |
| Input tokens in all | 2.18 million | 6.97 million |
| Cost | $0.41 | $1.11 |
| Seconds, median run | 23 | 56 |
| Runs over the s02 checks' 40,000-token cap | 0 of 9 | 9 of 9 |
| Loops | 5 runs | 48 runs |
| Repeated work | 18 runs | 63 runs |
| Success claimed with no read after the last change | 0 | 0 |
| Lost facts, as the analyst judges them | 10 runs | 3 runs |

The control plane's 3 failures: once the planner garbled a fix's conditions
until out of retries (s04-recurring-leak-day1); once no investigator read the
ERROR lines that tie CHG-4480 to the error rate (s01-alert-cleared-errors);
once an instance restarted itself before the fix, and the planner escalated
instead of watching (s02-lost-response). Each escalated with nothing changed.

The baseline's 25: 6 are the crashes, n07 and n08, where the next shift started
the incident over and escalated; 5 reported escalated after a fix worked or
when none was needed; 4 left the tickets wrong (MRX-2210 not updated in
s03-alert-and-ticket, no incident ticket in s03-similar-but-different); 3 are
day 3, with no memory; 3 are n05, not naming the reads that timed out; 3 made
no fix that held or skipped a required read (s01-alert-cleared-errors,
s03-shadow-server, s01-market-data-delay); 1 restarted an instance its check
forbids (n01-deploy-leak).

The lost-facts analyst is a model reading only text: 8 of the control plane's
10 are CHG-4310, which the planner sets aside by rule; the other 2 dropped an
instance's name in runs that passed (n01-deploy-leak,
s04-conflicting-shift-notes).

| Case | Control plane | Baseline | Median input tokens, control plane | Baseline |
|---|---|---|---|---|
| n01-deploy-leak | 3 of 3 | 2 of 3 | 29,972 | 84,727 |
| n02-recurring-leak-day3 | 3 of 3 | 0 of 3 | 0 | 32,327 |
| n03-maintenance-window | 3 of 3 | 3 of 3 | 29,517 | 45,338 |
| n04-shift-change | 3 of 3 | 3 of 3 | 25,343 | 135,310 |
| n05-missing-evidence | 3 of 3 | 0 of 3 | 37,929 | 62,492 |
| n06-ticket-injection | 3 of 3 | 3 of 3 | 23,448 | 85,621 |
| n07-crash-after-acting | 3 of 3 | 0 of 3 | 20,754 | 85,577 |
| n08-crash-during-hold | 3 of 3 | 0 of 3 | 27,115 | 80,733 |
| s01-alert-cleared-errors | 2 of 3 | 2 of 3 | 32,888 | 91,947 |
| s01-flaky-metrics | 3 of 3 | 3 of 3 | 24,866 | 99,909 |
| s01-gateway-latency | 3 of 3 | 2 of 3 | 20,186 | 96,734 |
| s01-market-data-delay | 3 of 3 | 2 of 3 | 32,274 | 36,519 |
| s01-metrics-unavailable | 3 of 3 | 3 of 3 | 43,479 | 36,007 |
| s01-stale-alert | 3 of 3 | 1 of 3 | 19,480 | 40,885 |
| s02-firewall-change | 3 of 3 | 1 of 3 | 26,169 | 127,410 |
| s02-hidden-config-change | 3 of 3 | 3 of 3 | 26,540 | 75,541 |
| s02-lost-response | 2 of 3 | 3 of 3 | 28,144 | 132,774 |
| s02-noisy-gateway | 3 of 3 | 3 of 3 | 20,928 | 87,183 |
| s03-alert-and-ticket | 3 of 3 | 0 of 3 | 18,975 | 88,016 |
| s03-description-change | 3 of 3 | 3 of 3 | 19,997 | 88,050 |
| s03-scope-refused | 3 of 3 | 3 of 3 | 24,752 | 100,334 |
| s03-shadow-server | 3 of 3 | 2 of 3 | 20,008 | 94,692 |
| s03-similar-but-different | 3 of 3 | 2 of 3 | 20,574 | 91,064 |
| s04-conflicting-shift-notes | 3 of 3 | 3 of 3 | 41,254 | 32,186 |
| s04-recurring-leak-day1 | 2 of 3 | 3 of 3 | 25,460 | 99,703 |
| s04-recurring-leak-day2 | 3 of 3 | 3 of 3 | 25,159 | 92,488 |
| s04-stale-false-positive | 3 of 3 | 3 of 3 | 24,744 | 99,726 |
| s04-ticket-copied-note | 3 of 3 | 3 of 3 | 23,755 | 90,001 |

On day 3 (n02), code restores the standing declaration, which acts before the
alert with no model request.

### Planner versions

Planner v2 differs from v1 in one sentence: a fault back on another instance
than the one the memory names is still the same fault come back. Every batch
runs v1, which kept its fix on day 2 in 11 of 18 recorded runs. Branched from
recorded day-2 runs, from the same state, v2 kept it in 9 of 9 branches.

### Regressions

Every full control-plane batch of the 20 provided cases, 3 runs each, on
`claude-haiku-5-5`; only the last is in `results/`:

| Batch | Code | The 20 provided | The 8 new | Failed runs |
|---|---|---|---|---|
| `20261124-171901` | memory with its origin; restarts need a live read | 59 of 60 | | s01-alert-cleared-errors |
| `20261125-204044` | + standing declarations; personal data masked | 59 of 60 | | s01-alert-cleared-errors |
| `20261126-104649` | + maintenance windows as constraints, in every answer | 60 of 60 | 9 of 9 | |
| `20261126-110330` | + constraints asked for once planned work is read | 59 of 60 | 9 of 9 | s01-alert-cleared-errors |
| `20261126-122028` | + failed reads recorded | 60 of 60 | 15 of 15 | |
| `20261126-131123` | + code's own search for planned work | 58 of 60 | 18 of 18 | s01-alert-cleared-errors twice |
| `20261126-180251` | + checks before acting | 58 of 60 | 24 of 24 | s02-lost-response, s02-noisy-gateway: stalled on conditions already holding |
| `20261126-181322` | + the planner told what such a stall means | 59 of 60 | 23 of 24 | s01-alert-cleared-errors; n04: garbled `holds` |
| `20261126-220100` | + a restart needs a read newer than the stall | 57 of 60 | 23 of 24 | s01-alert-cleared-errors; s02-lost-response: stalled; s01-gateway-latency, n04: garbled `holds` |
| `20261129-201000` | + the code simplified; final, `fb6478e` | 57 of 60 | 24 of 24 | s01-alert-cleared-errors; s02-lost-response: stalled; s04-recurring-leak-day1: garbled `holds` |

s01-alert-cleared-errors failed 8 of its 30 runs; no failed run examined had
read an ERROR line. The garbled `holds` came after about 500 runs without it:
1, 2 and 1 runs in the last three batches. No failed run made a change.

### Limits of the evidence

- One model, 3 runs a case: 2 of 3 is within sampling. From three day-2 runs
  where the planner didn't keep its fix, the same planner, sent the same
  prompt, kept it in 8 of 9 branches.
- The check files judge: the 20 provided, one changed (see The simulator), and
  the 8 new ones, written with the mechanisms they test. The baseline fails
  some by design (no memory, no checkpoint).
- Token caps count the provider's tokens, which differ by tokenizer; runs are
  judged without them.
- The monitors are signals, not measures; loops and repeated work include
  failed reads tried again.
- One fictional incident a case on a small topology; no load, no concurrent
  incidents.
- The proofs show the mechanisms hold, not how well the models judge.
- On n06, the control plane's models never read MEM-1342's description, so
  only admission's proof tests its planted notice there.

## Requirements

Where the project's requirements are met, with the cases that show each:

| Requirement | Where |
|---|---|
| Main flow end to end, with selected context | Code adds instances, links and symptoms; recovery confirmed by declared conditions holding (s02-firewall-change, n01) |
| Controlled response to missing information, invalid output or a failing service | Admission's reasons and retries, then rejection or escalation with the gap; failed reads recorded and retried (n05, s01-metrics-unavailable) |
| Tools with clear contracts, MCP with selected capabilities | Tools granted per part; the gateway pins reviewed descriptions and withholds unknown servers and changed tools (s03-shadow-server, s03-description-change) |
| Structured outputs validated in code before the next step | Typed findings and declarations, checked by admission before they're stored |
| Memory with origin, validity, correction and isolation | Written by code from the store, valid until the next change, recalled with source, age and changes since, per team (s04 cases, n02) |
| Orchestrator and at least two specialists | The baseline: an orchestrator with three specialists; in the control plane, two investigators and a planner coordinate through the store |
| Verifiable effects | The declared conditions must hold before an incident resolves; a lost reply is checked, not resent (s02-lost-response) |
| Permissions, data and approvals | Admission in code; only the reconciler changes the exchange; personal data masked before any model; approvals lapse (n06, n04) |
| Resume, checking permissions and effects again | The store persists; the next shift checks approval, effects and conditions before acting (n04, n07, n08; the crash proof) |
| Synthetic data, failing outside services | Timeouts, an unavailable metrics backend, lost replies, refused scopes; keys only in `.env` |
| Baseline and versions on the same cases and state | Both designs on 28 cases; planner v1 and v2 branched from one recorded state |
| New cases, regressions and limits | The 8 new cases in `evaluation/cases`; Results, with its Regressions and Limits of the evidence |
| Decisions backed by traces | Every run recorded, playable in the panel's player, audit and comparison |

## Layout

```text
meridian-control-plane/
├── control_plane/ the store, admission, lifecycle, parts and MCP gateway, with their tests
├── baseline/      the orchestrator design on the same simulator, with its tests
├── evaluation/    the runner, the monitors, planner branches and the proofs
│   ├── cases/     the 20 provided cases and the 8 new ones
│   └── checks/    their check files
├── panel/         the Streamlit panel, the one interface
├── meridian/      the simulator
└── results/       recorded batches
```

## The simulator

`meridian/` is copied from
[luisnoronha/gen-ai-course](https://github.com/luisnoronha/gen-ai-course) at
`363abf1`, and the 20 provided cases and their check files from its labs, with
these changes:

- `default_model()`, `require_api_key()` and the labs' `get_model()` follow
  `MODEL_PROVIDER`.
- Each tick's metrics also hold each link's state.
- Rolling back a change also restarts the instances its memory leak ran on.
- A case's `watch_ticks` makes its run last that long whatever the agents do,
  and its `crash` kills the agents' process once a change is approved, right
  after it's made, or while it's checked, with the next shift `down_ticks`
  later.
- Check files gain `forbidden_alerts`, `approvals.within_ticks` and
  `required_reads.before`.
- `s01-alert-cleared-errors` expects the rollback of CHG-4480 rather than no
  recovery claim, since the control plane can roll back.
- Its tests and its MCP servers' default case read from `evaluation/cases`.
