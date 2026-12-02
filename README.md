# Flying Cleaner — LLM-Assisted Optimality-Gap-Guided In-Flight Replanning for Resource-Constrained UAV Missions

At a photovoltaic plant, a cleaning UAV has limited water and flight time to spend on the panels that would recover the most power. A dispatcher may reopen a zone after takeoff, when the aircraft has already used part of its water and must still return on time. A quick repair can keep the current route feasible but miss a newly accessible group of high-value panels. Searching for a better route also has a cost if the aircraft must hover while the planner runs.

Flying Cleaner implements **Repair–Refine–Splice (RRS)** for this decision. It repairs the remaining route, then uses a certified upper bound to estimate how much more power a better plan could recover. When refinement is warranted, RRS uses the time available before handover to search for an improvement. An optional language interface turns a dispatcher's message into a structured update that the planner can check and apply.

![A dispatch message passes through interpretation and validation before RRS repairs the route, checks the optimality gap and verifies a handover to the UAV.](figures/fig1-architecture.png)

*Figure 1. Overall architecture of Flying Cleaner.*

## How replanning works

1. **Repair.** Update the mission constraints and repair the unfinished route from the UAV's current state. Completed work and resources already spent carry forward.
2. **Refine.** Compare the repaired plan with an upper bound on the remaining recoverable power. A gap above the threshold or an unmet mandatory task triggers adaptive large neighborhood search (ALNS).
3. **Splice.** When the UAV can continue along the repaired route during search, check the candidate against the state expected at handover. Keep the repaired route if the candidate fails verification.

## Project structure

```text
demo.py                Runs one cleaning mission with one in-flight update
flycleaner/
  instance.py          Generates the photovoltaic plant and cleaning tasks
  plan.py              Evaluates routes and checks resource constraints
  geometry.py          Computes detours around closed zones
  config.py            Defines plant, UAV and language-model settings
  inflight/            Implements events, route repair, the gap test, RRS and simulation
  language/            Parses dispatcher messages and applies confirmation rules
  solvers/             Provides greedy construction, ALNS and upper bounds
figures/               Contains the architecture diagram
requirements.txt       Lists the Python dependencies
```

## Quick start

Tested with Python 3.13. From the repository root, install the dependencies and run the default case.

```bash
python -m pip install -r requirements.txt
python demo.py
```

The default case runs locally without an API key. It starts with the southeast zone closed and reopens it 517.5 seconds into the shift. The summary reports recovered power, units cleaned, trips, hover time, ground wait, computation time, and any missed deadline or mandatory task. Refinement uses a wall-clock budget, so the final route can vary across runs.

### Use a dispatcher message

Set `DEEPSEEK_API_KEY` in your environment to enable the optional language interface. You can select another OpenAI-compatible endpoint and model with `FC_LLM_BASE_URL` and `FC_LLM_MODEL`.

```bash
python demo.py --message "South-east is clear again, you can go back in there."
```

The interface adopts tighter constraints immediately. It waits for read-back confirmation before relaxing a constraint or adding a task. If a message is ambiguous, it asks for clarification and keeps the current constraints.

## Configuration

| Demo option | Meaning | Default |
| --- | --- | --- |
| `--scale` | Plant size (`S`, `M` or `L`) | `M` |
| `--seed` | Seed used to generate the plant | `15` |
| `--time` | Message arrival time in seconds from the start of the shift | `517.5` |
| `--kappa` | Simulated onboard computation slowdown factor | `1.0` |
| `--confirm` | Simulated read-back confirmation delay in seconds | `30` |

The `RRSPolicy` class in `flycleaner/inflight/rrs.py` sets the gap threshold (`tau=0.05`), nominal refinement budget (`t_cap=1.0` second) and maximum budget (`b_max=10.0` seconds). The demo uses `lam=1.5` for the timing uncertainty margin.
