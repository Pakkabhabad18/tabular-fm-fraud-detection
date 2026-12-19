# Access request triage: one-page PRD

Prakash Bhabad · December 2026 · built on notebook [`11_access_request_triage.ipynb`](../notebooks/11_access_request_triage.ipynb)

## Problem

When someone asks for access to an app or a resource, a manager approves or denies it. Most requests are routine: in the public Amazon Employee Access data, 94 of every 100 requests were approved. Reviewers read every request in the order it arrives, so the few that will be denied wait in the same line as the routine ones and get the same quick look.

## Who it is for

The approver (usually the requester's manager) and the access admin who owns the approval queue.

## What we build

A queue that puts the requests most likely to be denied at the top, shows the reviewer a calibrated chance of denial, and shows what similar people got in the past: how many people with the same role title, in the same department and under the same manager asked for the same resource, and how many were approved.

The model only orders the queue. A person still makes every decision. Nothing is approved automatically.

## Why this is believable: what the data shows

Tested on 6,554 held-out requests (5 seeds, threshold picked on a separate validation split, numbers on test):

| Requests read, from the top | Share of past denials caught |
|---|---|
| top 6% | 48% |
| top 26% | 76% |
| top 48% | 87% |
| top 65% | 93% |

* Model: tuned XGBoost, PR-AUC 0.456 against 0.058 for random order.
* Raw scores were about half the real denial rate. After isotonic calibration on validation, the error between predicted and actual denial share fell from 0.032 to 0.006, so the number shown to the reviewer can be read as a probability.
* A foundation model (TabICLv2) given the same few labelled requests did not beat XGBoost here, so the build uses XGBoost.

## Success metrics

| Metric | Why |
|---|---|
| Share of eventual denials found in the top 10% of the queue | The core promise: risky asks come first |
| Median time to decision for requests at the top of the queue | Should fall, since they are seen first |
| Reviewer agreement with the top of the queue (share of top requests that are denied or sent back) | Tells us if the ordering matches judgement |
| Approvals overturned later (access removed within 30 days) | Guardrail: catches rubber-stamping below the line |

## Scope

In: new access requests, ordering, calibrated chance, peer context, a reviewer screen with approve, deny and ask the manager.

Out: reviews of access people already have (needs usage data this dataset does not have), automatic approval, explanations of the model's internals.

## Risks and open questions

* A past denial is a manager's call, not proof of risk. Ordering by it can copy old habits; the overturn guardrail and periodic sampling of requests below the line are there for that.
* With 87% of denials caught at half the queue, the model is good at ordering and weak as a reason to skip review. Any auto-approve rule would need a much better model and an agreed miss rate.
* The data is from 2010 and 2011, with ID codes in place of names. A real rollout would need to be retrained and rechecked on the team's own history.

## Prototype

[`access_triage_prototype_standalone.html`](access_triage_prototype_standalone.html) (download and open in a browser): a slider sets how far down the queue the reviewer reads, using the real test scores; the top requests show peer context and approve, deny or ask-manager buttons.
