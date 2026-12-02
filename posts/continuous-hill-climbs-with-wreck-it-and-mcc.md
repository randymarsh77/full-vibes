---
title: 'An agent that keeps climbing, with nobody in the loop'
date: '2026-12-01'
excerpt: >-
  One GitHub issue, four labels and a Mac. Over a day, six runs of a coding
  agent evaluated our game, picked a gap, and merged three improvements with
  before and after pictures. The useful part is what went wrong on the way.
tags:
  - wreck-it
  - My Compute Cloud
  - playbeta
---
Our souls-style game has no title yet. It lives at [playbeta.gg](https://playbeta.gg), so here it is playbeta, and the bar we hold it to is Elden Ring. Nobody closes that gap in one sitting. It closes one visible thing at a time: a HUD you can read, stone that belongs to its sky, a knight lit by the room it stands in.

That is a hill climb, and we wanted it to run by itself. An agent looks at the game, picks the gap that matters most, tries candidates until one is demonstrably better, merges it, rests, and goes again. This post is how that works with [wreck-it](https://wreckit.app) and [My Compute Cloud](https://mycompute.cloud) (mcc), what the first six runs did, and what we had to fix between them.

## The issue is the task

The whole task definition is one GitHub issue in the game's repository. Its text is what each run is given, byte for byte. There is no harness written for this task and no prompt stored anywhere else. To change the work we edit the issue; to retire it we close it.

Three pieces each do one job:

- **wreck-it** decides when a run starts and follows what came of it. It schedules, triggers and follows up. It holds no model credentials and writes nothing to the repository.
- **mcc** provides the machine and runs a command its owner declared, by name. A request carries the task's name, a few checked parameters and the issue's text on standard input. It can never carry a command.
- **The coding agent** does the work. The declared command clones the repository and starts Claude Code in the clone with the issue's text. The agent commits, pushes and opens its own pull request.

The issue's brief asks for a loop, and names the limits a person would otherwise be asked about:

1. **Evaluate.** Capture the arena, the open world, a boss and the knight in a fight, at the player's camera with the HUD on, on High and Low, each beside its reference.
2. **Pick one gap.** Broken play before polish; something on screen all the time before something seen once.
3. **Lock a finish line.** Criteria a reviewer can see in named frames, with seed, camera, resolution and frame numbers fixed, and a list of what must not regress.
4. **Climb.** One hypothesis and one reversible candidate per round, compared with the incumbent under the locked conditions.
5. **Judge.** Three reviewers see the same reference, incumbent and candidate without seeing each other's verdicts. Each says which wins and, separately, whether the winner meets the finish line. A preference is not a pass.
6. **Hand it in.** One pull request with the gap, the rounds, the checks, the verdicts and the before and after pictures, and a short note on the issue for the next run.

Then wreck-it waits for the pull request to settle, rests the task, and starts the next run.

## What the runs did

The issue was enrolled on the evening of 30 November. By the next evening it had run six times.

| Run | Outcome |
|---|---|
| 1 | A pull request with a placeholder title and two failing checks. Closed unmerged |
| 2 | Refused by the host before anything ran |
| 3 | The in-play HUD: four rounds, four promotions. Merged outside the loop the next morning |
| 4 | Arena lighting: four rounds, four rejections. No pull request |
| 5 | Carried on run 4's climb. Round 6 promoted, merged by the run itself |
| 6 | A fresh evaluation chose the knight's lighting. Four rounds, merged by the run itself |

### Runs 4 and 5: the arena under its sky

Run 4 chose the Night Arena: under a saturated red sunset, the stone was lit a neutral lavender grey, and the skyline did not hold as a silhouette. It wrote four criteria. C1: shaded masonry and floor carry the sky's hue. C2: the skyline holds as a dark shape with its arches still legible. C3: the low sun still reads on the flagstones. C4: knight and enemies separate from floor and wall at least as well as before.

Then it failed four times. Every candidate was a lighting change, and every one was sent back as "revise" by all three reviewers, including two that all three preferred to the incumbent. The run ended with no pull request.

It did not end with nothing, though. Its note on the issue recorded what the rejections had established: with the other lights off, one unshadowed cool fill light accounted for the whole lavender cast, and that same fill was what separated fighters from the shaded walls. One global light could not do both jobs. The note ended with the next hypothesis: turn the fill near-vertical, so it lights floors, block tops and heads but only grazes the walls.

Run 5 read that note, kept run 4's finish line, and started at round 5. Round 5 was the first candidate to pass C1 to C3 with every reviewer, and was still rejected: two of them marked C4 "revise" because an enemy's torso and the cover blocks merged with the dark stands. Round 6 kept the lighting and gave the cover paler stone and the enemies a sheen. Three of three preferred it and three of three passed it.

<figure class="pair">
<a href="/posts/continuous-hill-climbs/run-5-spawn-before.jpg"><img src="/posts/continuous-hill-climbs/run-5-spawn-before.jpg" alt="The arena at spawn before the change: grey-lavender walls under a red sky" loading="lazy"></a>
<a href="/posts/continuous-hill-climbs/run-5-spawn-after.jpg"><img src="/posts/continuous-hill-climbs/run-5-spawn-after.jpg" alt="The arena at spawn after the change: dark red-brown walls under the same sky" loading="lazy"></a>
<figcaption>Spawn, High, frame 90, before and after. Proves C1: the shaded wall's mean colour went from 83/68/75 to 55/32/28, so the stone now takes the sky's red instead of a daylight grey. C4 passed narrowly here: the knight and the near enemy still read, and the distant enemy is fainter than before.</figcaption>
</figure>

<figure class="pair">
<a href="/posts/continuous-hill-climbs/run-5-breach-before.jpg"><img src="/posts/continuous-hill-climbs/run-5-breach-before.jpg" alt="A fixed view of the arena wall before: evenly lit lavender masonry" loading="lazy"></a>
<a href="/posts/continuous-hill-climbs/run-5-breach-after.jpg"><img src="/posts/continuous-hill-climbs/run-5-breach-after.jpg" alt="The same view after: the wall, dome and tower are a dark shape against the sky, with sunlit flagstones in front" loading="lazy"></a>
<figcaption>A fixed view of the breach wall, frame 32. Proves C2 and C3: the dome, tower and arcade hold as one dark shape with the arches still readable, and the sunlit flagstones are brighter and warmer than the shadows across them.</figcaption>
</figure>

<figure class="pair">
<a href="/posts/continuous-hill-climbs/run-5-cover-route-before.webp"><img src="/posts/continuous-hill-climbs/run-5-cover-route-before.webp" alt="Ten seconds of the knight moving between cover blocks and fighting, before" loading="lazy"></a>
<a href="/posts/continuous-hill-climbs/run-5-cover-route-after.webp"><img src="/posts/continuous-hill-climbs/run-5-cover-route-after.webp" alt="The same ten seconds after the change" loading="lazy"></a>
<figcaption>The same ten-second scripted route through cover, High. Proves C4 in motion: this is the route whose frames failed every candidate in run 4, and here the knight, the enemy and the cover blocks stay readable against the darker stands.</figcaption>
</figure>

The pull request also reports what did not change: the boss court's frames were identical, the frame interval was 19.9 ms median before and after, and tests passed. It says plainly what is still short of the reference, which every reviewer named: the floor is evenly lit where the reference has one pool of light among near-black forms.

### Run 6: the knight in the light of the place

With that pull request merged, run 6 evaluated afresh and found a different gap with one cause. The knight's material emitted its own colour map at full strength, so it was the same flat, self-lit figure everywhere: pale grey beside a lava boss, orange-brown in a teal marsh.

Four rounds, each promoted, each judged blind. All three reviewers preferred each candidate to the one before, but none of the first three met the finish line with every reviewer. The fourth passed every criterion with all three.

<figure class="pair">
<a href="/posts/continuous-hill-climbs/run-6-widow-before.jpg"><img src="/posts/continuous-hill-climbs/run-6-widow-before.jpg" alt="The knight facing a large fire-lit spider boss, before: the knight is a pale grey cut-out" loading="lazy"></a>
<a href="/posts/continuous-hill-climbs/run-6-widow-after.jpg"><img src="/posts/continuous-hill-climbs/run-6-widow-after.jpg" alt="The same frame after: the knight is a dark figure with warm glints from the fire" loading="lazy"></a>
<figcaption>The Kiln Widow's court, High, frame 90. Proves run 6's C1: the knight is a solid dark figure lit warm by the court, where before it was a pale cut-out that ignored the fire.</figcaption>
</figure>

![The knight enlarged in four places, before in the top row and after in the bottom row](/posts/continuous-hill-climbs/run-6-knight-crops.jpg)

*The knight enlarged in the arena, the forest, the Widow's court and the Hart's marsh. Before is the top row, after the bottom. One frame per criterion: the trim no longer glows in the forest (C3), the plates take the marsh's teal dark (C2), and in the arena it is still dark steel with gold trim (C4).*

## What went wrong, and what fixed it

**The first pull request was not the agent's.** In run 1 the wrapper committed whatever the agent left behind and opened the pull request itself. It could not know which files were the work and which were scratch. The result had the title "wreck-it: issue-6" and failed two checks. Now the agent hands in its own work, and the wrapper commits and pushes nothing.

**The host refused run 2.** We had added a label naming the model. The host's task did not list a `MODEL` parameter, so mcc refused the run: "the task has no parameter MODEL". That is the design working. The host has the last word on what a request may set. We added the parameter, with a pattern, to the host's policy.

**Runs ended before their checks did.** Run 3 opened its pull request and stopped. The repository's main branch had failing checks of its own at the time, which we fixed by hand, and the pull request waited until it was merged outside the loop the next morning. Two changes followed. Every run is now told to wait for its checks as a background command, be woken when they end, and fix what failed. And an issue with the `wreck-it:auto-merge` label has its run merge the pull request once the checks pass. Runs 5 and 6 did exactly that: the first merged eleven minutes after it opened, the second thirteen.

**Four rejections, then nothing.** When run 4 ran, the brief allowed 80 minutes and at most four rounds. Run 4 used all four rounds getting closer and then had to stop. Worse, nothing but its note survived. The checkout was deleted when the run ended, with its capture scripts and its build, and wreck-it kept a session only for a run that failed. Run 5 could carry on only because the note held the next hypothesis and the evidence folder lives outside the clone.

We changed three things:

- **The brief.** There is no limit on rounds now. A rejected round is information for the next one. The only stop is time: four hours, with the last ten minutes kept for the note. A step 0 tells a run to carry on a climb that is under way instead of evaluating again.
- **wreck-it.** A session is dropped only when its pull request is merged or closed. A run that pushed nothing leaves its checkout where it is, and the task's next run on that machine starts in it. The session is the agent's memory; the checkout is its workbench.
- **The host.** The task's time limit on the Mac was two hours, under a brief that now says four. Nothing we have seen was cut off by it, but a four-hour climb would have been. It is now five hours: four of work and one of margin.

**Every run rebuilt Rust from nothing.** Each run was a new clone, so the first build compiled every dependency again, and that counted against the deadline. An mcc task can now be given a cache, including the one its repository's CI jobs on the same host use. Our host points the clone's `target` at a directory in that cache before the agent starts.

Some of this is unproven, and we would sooner say so than imply otherwise. The kept checkout and the kept session have not been exercised: no run since they landed has ended without a pull request, and a run after a merge starts clean by design. The build cache has not been measured on a real run. A follow-up "fix run" exists for a session that stops with failing checks, and the task's status shows none so far.

## Setting it up

On the issue, labels do the enrolling. Only someone with the write, maintain or admin role can make an issue a task.

| Label | What it does |
|---|---|
| `wreck-it` | Makes the issue a task. Remove it to pause |
| `wreck-it:continuous` | After each run ends it rests, then runs again |
| `wreck-it:model:<model>` | Names the model for this issue's runs |
| `wreck-it:auto-merge` | The run merges its own pull request once checks pass |

Commenting `@wreck-it` or `@wreck-it continuous` does the same as the first two. A continuous task rests for the repository's setting after a merged pull request, an hour if unset, and the rest doubles after each run in a row that came to nothing, up to sixteen times.

From a terminal, connect the repository to your mcc cloud and say where issue tasks run:

```sh
# The token is read from standard input, never an argument.
mcc token create wreck-it --scope tasks:run | wreck-it mcc connect --repo owner/repo --url https://mcc.example.com
wreck-it mcc status --repo owner/repo

wreck-it issues set --repo owner/repo --pool agents --task wreck-it --rest-minutes 60
wreck-it issues status --repo owner/repo      # the settings and the latest runs
wreck-it issues run --repo owner/repo --issue 6   # end issue 6's rest and look now
```

On the host, the task is a stanza in mcc's policy file. The command is `wreck-it work` followed by the harness to run in the clone:

```json
"tasks": {
  "wreck-it": {
    "command": ["/run/current-system/sw/bin/wreck-it", "work", "--", "/etc/mcc/claude-task.sh"],
    "stdin": true,
    "params": {
      "REPO": "your-account/[A-Za-z0-9_.-]{1,100}",
      "RALPH": "[A-Za-z0-9_.-]{1,100}",
      "BASE_BRANCH": "[A-Za-z0-9_./-]{1,200}",
      "HEAD_BRANCH": "wreck-it/[A-Za-z0-9_./-]{1,200}",
      "TASK_ID": "[A-Za-z0-9_.-]{1,100}",
      "ATTEMPT_ID": "[A-Za-z0-9_.-]{1,200}",
      "ISSUE": "[0-9]{1,10}",
      "MODEL": "claude-[a-z0-9.-]{1,50}",
      "EFFORT": "low|medium|high|xhigh|max"
    },
    "timeout_seconds": 18000,
    "max_concurrent": 1,
    "cache": { "repository_param": "REPO" },
    "prepare": ["/etc/mcc/hooks/wreck-it-credentials"]
  }
}
```

A few things about that stanza:

- **`params`** is the whole of what a request may set. Each value must match its pattern and reaches the command as `MCC_PARAM_<NAME>`, never as part of a command line. Narrow `REPO` to your own account.
- **`prepare`** is a program on the host that prints `KEY=value` lines before each run: the agent's login and a GitHub token that can push and open pull requests. Credentials stay on the host. They never pass through mcc's control plane or wreck-it.
- **`cache`** needs `cache_dir` set in the same policy. A task that runs on the host itself, as ours does, also needs `host_tasks` enabled.
- **`timeout_seconds`** has to be longer than the deadline in the issue. Ours was not.

The example harness starts Claude Code with permission prompts skipped. Its own comment says to use that only where the machine is thrown away after the run, so decide where your runs land before copying it. Waiting for checks and being woken needs Claude Code 2.1.295 or later.

Our host is one Mac. Its configuration installs `wreck-it` and Claude Code, wraps the task's command in a script that keeps clones in a directory that survives a restart, and declares the stanza above.

## What happens next

The issue is still open and still labelled. The notes on it list what the next evaluation will find waiting: the arena's evenly lit floor, a boss's fire that is one flat sheet, the boss camera's distance, and what remains of the HUD. The first run that ends without an improvement will be the real test of the kept checkout.
