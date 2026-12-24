[← Back to README](../../README.md) · [Documentation index](../README.md)

English | [繁體中文](factory-scheduling.zh-TW.md)

# Scheduling jobs on machines

You describe your jobs, your machines and your deadline in ordinary words to an
AI assistant such as Claude or Codex. The assistant hands the problem to
AnnealBridge, which works out who uses which machine when and checks the
schedule against every rule. You get a table back. You do not need to know
anything about optimization, and you do not write any code.

**Getting started.** AnnealBridge has to be connected to your AI assistant
once. Follow [Installation](../mcp.md#installation), then the section for your
assistant: [Claude Desktop](../mcp.md#claude-desktop-stdio), or
[Claude Code and Codex](../mcp.md#other-mcp-hosts). If those steps look
unfamiliar, ask someone who is comfortable with a terminal; it is a one-time
job. After that, everything happens in the chat.

## What it can solve

- A workshop with a cutting and a painting machine: in which order to run
  today's orders so that the important ones are finished early.
- A bakery with one mixer and one oven: when to start each batch so that they do
  not get in each other's way.
- A repair shop with one test bench: which device goes on it when, given that
  each must be repaired before it is tested.

## What to prepare

- **Jobs**: what has to be made or done.
- **Steps**: for each job, its steps in order, the machine each one needs and
  how long it takes.
- **Machines**: which ones there are, and how many jobs each can handle at once.
- **Time**: when you can start, and when everything must be finished.
- **Rules that must hold**: painting only after cutting, a machine that is
  unavailable in the afternoon.
- **What would be nice**: which jobs matter more, or what "good" means to you,
  such as finishing the important orders early.

Round the times to whole slots, such as hours or half hours. The fewer slots
the day has, the easier the problem is.

## A request you can paste

> Please use AnnealBridge for the request below.
>
> Please schedule three orders, A, B and C, on two machines: one for cutting and
> one for painting. We have 5 hours.
>
> - A: 2 hours of cutting, then 1 hour of painting.
> - B: 1 hour of cutting, then 2 hours of painting.
> - C: 1 hour of cutting, then 1 hour of painting.
>
> These rules must hold:
>
> - An order is painted only after its cutting is finished.
> - Each machine works on one order at a time and does not stop halfway.
> - Everything is finished within the 5 hours.
>
> If possible, finish the important orders early. An hour of waiting for A counts
> 3, for C it counts 2 and for B it counts 1.

Change the orders, the machines and the times to your own and send it. Keep
the first sentence: for a small problem the assistant may work the answer out by
itself, and naming AnnealBridge makes sure every rule is checked by it.

## What you get

A table, and a list that says for each rule whether it is kept. This is the
schedule AnnealBridge returned for the request above:

|  | Hour 1 | Hour 2 | Hour 3 | Hour 4 | Hour 5 |
| --- | --- | --- | --- | --- | --- |
| **Cutting** | C | B | A | A | – |
| **Painting** | – | C | B | B | A |

| Rule | Kept? |
| --- | --- |
| Paint only after cutting is finished | Yes, for A, B and C |
| One order at a time on each machine, without stopping halfway | Yes |
| Everything finished within 5 hours | Yes; C is done after hour 2, B after hour 4 and A after hour 5 |
| *Wish:* important orders early | Best possible total: A 3 × 5 + B 1 × 4 + C 2 × 2 = 23 |

It may look odd that A, the most important order, is finished last. Only three
schedules fit into the 5 hours at all, and none of them finishes A before hour 4.
Finishing A one hour earlier would push C from hour 2 to hour 5, for a total
of 25 instead of 23.

The assistant also tells you how it understood your rules, so you can correct
it, and says in one sentence how the schedule was found and whether it is proven
to be the best one. This one is: with a problem this small, every combination
was tried.

The result comes from running the bundled example
[`factory_scheduling`](../../examples/factory_scheduling.json), which is this
request written in AnnealBridge's format; the example counts the hours from 0,
the table from 1. The wording of your assistant's answer will differ.

To change something, just say so: "the painting machine is down in hour 3,
please redo it" or "A must be finished by hour 4".

## When no schedule comes out

There are two different answers, and the assistant should tell you which one
you have:

- **"No schedule was found this time."** The search did not find one, but one
  may still exist. This is the usual answer once there are more than a few jobs.
  Ask it to try again, to search longer or to use another method.
- **"No schedule can exist."** Every combination was tried and none keeps all
  the rules. This is only possible for very small problems, about the size of
  the one above. Trying again will not help; a rule has to change.

Common reasons, and what you can do:

| Reason | What to try |
| --- | --- |
| The deadline is too tight. Count it: add up the hours each machine is needed, and remember that the second machine has to wait for the first job to reach it. | Allow another hour, or move one order to tomorrow. |
| One machine is needed by everything. | Use a second machine, or work overtime on that one only. |
| Several orders each have a deadline of their own, and they clash. | Decide which deadline may slip, and say it is a wish and not a must. |
| Times were cut into large slots, so each step is rounded up. | Use half hours in place of hours. This makes the problem larger. |

The assistant can name the rule that was broken most often in the attempts. Take
it as a hint on where to look, not as the proven cause.

## How large a schedule can be

**Only small schedules have been measured so far.** The example on this page has
3 orders with 2 steps each, 2 machines and 5 hours, and is solved to the proven
best answer.

There is no table of larger sizes yet. The only other figure is a single
generated case, 6 jobs of 4 steps in 36 time slots, for which two of the search
methods found a schedule that keeps every rule in a few seconds; see
[Order and timing](../problem-format.md#order-and-timing-scheduling). One case
is not a promise for others of that size.

The number of time slots matters as much as the number of jobs, because every
step can start in any of them. Start with a small part of your real problem and
grow it from there. For rosters, which have been measured at several sizes, see
[Making a shift roster](shift-scheduling.md#how-large-a-roster-can-be).
