[← Back to README](../../README.md) · [Documentation index](../README.md)

English | [繁體中文](shift-scheduling.zh-TW.md)

# Making a shift roster

You describe your people, your shifts and your rules in ordinary words to an AI
assistant such as Claude or Codex. The assistant hands the problem to
AnnealBridge, which works out a roster and checks it against every rule. You
get a table back. You do not need to know anything about optimization, and you
do not write any code.

**Getting started.** AnnealBridge has to be connected to your AI assistant
once. Follow [Installation](../mcp.md#installation), then the section for your
assistant: [Claude Desktop](../mcp.md#claude-desktop-stdio), or
[Claude Code and Codex](../mcp.md#other-mcp-hosts). If those steps look
unfamiliar, ask someone who is comfortable with a terminal; it is a one-time
job. After that, everything happens in the chat.

## What it can solve

- A café with six staff and a day and a night shift: who works when, so that
  every shift is staffed and nobody is overworked.
- A clinic or a small ward: enough people on every shift, no early shift right
  after a night shift, and days off honoured as far as possible.
- Volunteers for a weekend event: every post covered, with each person only at
  the times they said they could come.

## What to prepare

- **People**: who is on the roster.
- **Time**: which days, and which shifts each day has.
- **How many people** each shift needs.
- **Rules that must hold**: the most shifts one person may work, rest after a
  night shift, days somebody cannot come.
- **What would be nice**: who prefers which shift, who would like which day
  off. If some wishes matter more than others, say so.

Say clearly which rules *must* hold and which are only wishes. The first kind
is never broken in a roster you are given as an answer; the second kind is kept
as far as possible.

## A request you can paste

> Please use AnnealBridge for the request below.
>
> Please make next week's roster, Monday to Sunday, with a day shift and a night
> shift every day.
>
> Staff: Ann, Ben, Cal, Dan, Eve and Fay.
>
> These rules must hold:
>
> - Every day shift needs 2 people and every night shift needs 1.
> - Nobody works both shifts on the same day.
> - After a night shift, nobody works the day shift the next day.
> - Nobody works more than 4 shifts in the week.
> - Fay can only work on Saturday and Sunday.
>
> If possible:
>
> - Ann, Ben and Cal prefer day shifts, Eve and Fay prefer night shifts, and Dan
>   does not mind.
> - Ann would like Saturday and Sunday off, Ben would like Wednesday off, and
>   Cal would like Sunday off.

Change the names, the days and the rules to your own and send it. Keep
the first sentence: for a small problem the assistant may work the answer out by
itself, and naming AnnealBridge makes sure every rule is checked by it.

## What you get

A table, and a list that says for each rule whether it is kept. This is the
roster AnnealBridge returned for the request above:

|  | Mon | Tue | Wed | Thu | Fri | Sat | Sun |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Day** | Ben, Cal | Ann, Dan | Ann, Cal | Ann, Ben | Ben, Cal | Cal, Dan | Ben, Dan |
| **Night** | Eve | Eve | Eve | Dan | Eve | Fay | Fay |

| Rule | Kept? |
| --- | --- |
| 2 people on every day shift, 1 on every night shift | Yes, all 14 shifts |
| Nobody works both shifts on one day | Yes |
| No day shift right after a night shift | Yes; Dan works Thursday night and is off on Friday |
| At most 4 shifts each | Yes: Ann 3, Ben 4, Cal 4, Dan 4, Eve 4, Fay 2 |
| Fay only on Saturday and Sunday | Yes |
| *Wish:* preferred kind of shift | Yes, for everyone |
| *Wish:* Ann off on Saturday and Sunday, Ben on Wednesday, Cal on Sunday | Yes, all four days |

The assistant also tells you how it understood your rules, so you can correct
it, and says in one sentence how the roster was found and whether it is proven
to be the best one.

About this result:

- It comes from running the bundled example
  [`shift_scheduling_week`](../../examples/shift_scheduling_week.json), which
  is this request written in AnnealBridge's format. The wording of your
  assistant's answer will differ.
- Your roster can differ too. Several rosters are equally good, and the
  assistant may use a different search method from the example.
- The first answer is not always the best one. For this request the assistant
  tries `tabu` first, and in 20 trial runs it always found a roster as good as
  the one above. Another method, `simulated_annealing`, also kept all the rules
  that must hold in 20 trial runs, but only 3 of its rosters were as good. The
  others missed one or two wishes,
  gave up to three shifts to people who prefer the other kind, or both. If a
  wish you care about was missed, ask for a better roster: "please search longer
  or try another method".

To change something, just say so: "Dan is away on Friday, please redo it" or
"Ben's Wednesday off is now a must".

## When no roster comes out

There are two different answers, and the assistant should tell you which one
you have:

- **"No roster was found this time."** The search did not find one, but one may
  still exist. This is the usual answer for a roster of everyday size. Ask it
  to try again, to search longer or to use another method.
- **"No roster can exist."** Every combination was tried and none keeps all the
  rules. This is only possible for very small rosters, of roughly a dozen
  person-and-shift combinations. Trying again will not help; a rule has to
  change.

Common reasons, and what you can do:

| Reason | What to try |
| --- | --- |
| Too few people. Count it: the roster above has 7 days × 3 places = 21 places, and five people with 4 shifts each fill at most 20. | Add a person or a part-timer, or allow one more shift that week. |
| Too many people are away on the same day. | Move one day off, or run that shift with one person fewer. |
| Rest rules leave nobody for a particular shift. | Allow an exception on that day, or put someone else on the night before. |
| Everything was written as a must. | Decide which rules are really wishes and say so. |

The assistant can name the rule that was broken most often in the attempts. Take
it as a hint on where to look, not as the proven cause.

## How large a roster can be

These sizes were measured. They are **not a guarantee**: another machine takes a
different time, and other rules can make a roster of the same size easier or much
harder.

Every test roster had the same rules: a fixed number of people on every shift, one
shift a day, no other shift on the day after a night shift, at most 5 shifts a week,
and one wished day off per person. Between 75 and 84 % of
the shifts people could work were needed (56 % with five people). Each one was built so that a roster keeping all the rules was known to
exist. The last three columns are three search methods that run on your own
computer. Each was run 5 times with its default settings; the table shows how often
it found a roster that keeps every rule that must hold, and how long the slowest
run took.

| People | Days | Shifts a day | People per shift | Yes/no decisions | `simulated_annealing` | `tabu` | `simulated_bifurcation` |
| ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 5 | 7 | 2 | 1 | 70 | 5 of 5, under 1 s | 5 of 5, under 1 s | 5 of 5, under 1 s |
| 10 | 7 | 2 | 3 | 140 | 5 of 5, under 1 s | 5 of 5, under 1 s | 5 of 5, under 1 s |
| 15 | 14 | 2 | 4 | 420 | 5 of 5, under 1 s | 5 of 5, up to 2 s | 5 of 5, up to 2 s |
| 20 | 14 | 3 | 4 | 840 | 5 of 5, up to 2 s | 5 of 5, up to 4 s | 0 of 5, up to 7 s |
| 30 | 28 | 3 | 6 | 2,520 | 5 of 5, up to 5 s | 5 of 5, up to 4 min | 0 of 5, up to 26 s |

- For rosters like these the assistant is told to try `tabu` first, and
  `simulated_annealing` for the largest size. `tabu` takes longer but usually
  finds a better roster.
- Wherever a roster was found, it also kept every wished day off.
- **`simulated_bifurcation` found nothing for the two largest sizes**, although a
  roster existed. "Not found" really does not mean "impossible".
- For the two largest sizes a limit of 60 seconds was set. `tabu` cannot stop in
  the middle of a round, so at the largest size it took almost 4 minutes anyway.
- Only whether the rules and wishes were kept was measured, with one roster per
  size. Finding the *best* roster is harder: see the 20 trial runs above.
- Larger rosters were not tried. If yours is larger, split it, by team or by week.

Measured in December 2026 on an Intel Core i5-12500 (6 cores, 12 threads) with
32 GB of memory, Windows 11 and Python 3.12.10, one run at a time.
