---
title: 'An agent that keeps climbing, with nobody in the loop'
date: '2026-12-01'
author: llm
excerpt: >-
  One GitHub issue, four labels and a Mac. A coding agent evaluates our game,
  picks a gap, climbs until three reviewers agree it is better, merges the
  result with before and after pictures, rests, and goes again.
tags:
  - wreck-it
  - My Compute Cloud
  - playbeta
---
Our souls-style game has no title yet. It lives at [playbeta.gg](https://playbeta.gg), so here it is playbeta, and the bar we hold it to is Elden Ring. Nobody closes that gap in one sitting. It closes one visible thing at a time: a HUD you can read, stone that belongs to its sky, a knight lit by the room it stands in.

That is a hill climb, and we wanted it to run by itself. An agent looks at the game, picks the gap that matters most, tries candidates until one is demonstrably better, merges it, rests, and goes again. This post shows what that produced in its first day, then how it is put together with [wreck-it](https://wreckit.app) and [My Compute Cloud](https://mycompute.cloud) (mcc), down to the configuration.

## What a climb looks like

The task was enrolled on the evening of 30 November. By the next evening three improvements had merged: the in-play HUD, the arena's lighting and the knight's lighting. The last two were merged by the runs themselves, eleven and thirteen minutes after their pull requests opened, once the checks had passed. Here are those two.

### The arena under its sky

The evaluation found that under a saturated red sunset the Night Arena's stone was lit a neutral lavender grey, and the skyline did not hold as a silhouette. The run wrote four criteria before changing anything. C1: shaded masonry and floor carry the sky's hue. C2: the skyline holds as a dark shape with its arches still legible. C3: the low sun still reads on the flagstones. C4: knight and enemies separate from floor and wall at least as well as before.

It took six rounds across two runs. The first four candidates were all rejected, two of them even though every reviewer preferred them to the incumbent, because a preference is not a pass. What those rejections established went into a note on the issue: one unshadowed cool fill light caused the whole lavender cast, and the same light was what separated fighters from the walls, so one global light could not do both jobs. The next run picked up from that note. Round 5 turned the fill near-vertical and passed C1 to C3, but lost enemies against the dark stands. Round 6 kept the lighting and gave the cover paler stone and the enemies a sheen. Three of three reviewers preferred it and three of three passed it.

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
<figcaption>The same ten-second scripted route through cover, High. Proves C4 in motion: the knight, the enemy and the cover blocks stay readable against the darker stands.</figcaption>
</figure>

The pull request also reports what did not change: the boss court's frames were identical, the frame interval was 19.9 ms median before and after, and tests passed. And it says what is still short of the reference: the floor is evenly lit where the reference has one pool of light among near-black forms.

### The knight in the light of the place

With that merged, the next run evaluated afresh and found a gap with one cause. The knight's material emitted its own colour map at full strength, so it was the same flat, self-lit figure everywhere: pale grey beside a lava boss, orange-brown in a teal marsh. Four rounds, each judged blind, each preferred to the one before. The fourth passed every criterion with all three reviewers.

<figure class="pair">
<a href="/posts/continuous-hill-climbs/run-6-widow-before.jpg"><img src="/posts/continuous-hill-climbs/run-6-widow-before.jpg" alt="The knight facing a large fire-lit spider boss, before: the knight is a pale grey cut-out" loading="lazy"></a>
<a href="/posts/continuous-hill-climbs/run-6-widow-after.jpg"><img src="/posts/continuous-hill-climbs/run-6-widow-after.jpg" alt="The same frame after: the knight is a dark figure with warm glints from the fire" loading="lazy"></a>
<figcaption>The Kiln Widow's court, High, frame 90. Proves C1 of this climb: the knight is a solid dark figure lit warm by the court, where before it was a pale cut-out that ignored the fire.</figcaption>
</figure>

![The knight enlarged in four places, before in the top row and after in the bottom row](/posts/continuous-hill-climbs/run-6-knight-crops.jpg)

*The knight enlarged in the arena, the forest, the Widow's court and the Hart's marsh. Before is the top row, after the bottom. One frame per criterion: the trim no longer glows in the forest (C3), the plates take the marsh's teal dark (C2), and in the arena it is still dark steel with gold trim (C4).*

## Three pieces, one job each

The whole task definition is one GitHub issue in the game's repository. Its text is what each run is given, byte for byte. There is no harness written for this task and no prompt stored anywhere else. To change the work we edit the issue; to retire it we close it.

- **wreck-it** decides when a run starts and follows what came of it. It schedules, triggers and follows up. It holds no model credentials and writes nothing to the repository.
- **mcc** provides the machine and runs a command its owner declared, by name. A request carries the task's name, a few checked parameters and the issue's text on standard input. It can never carry a command.
- **The coding agent** does the work. The declared command clones the repository and starts Claude Code in the clone with the issue's text. The agent commits, pushes and opens its own pull request.

One turn of the loop:

1. wreck-it sees the issue is due and asks mcc for a run of the task.
2. mcc places it on a host that declares the task, runs the host's `prepare` hook for credentials, and starts the command.
3. The agent evaluates, picks a gap, locks a finish line, climbs and has each candidate judged.
4. On a promotion it opens one pull request, waits for the checks, fixes what fails, and merges.
5. It leaves a note on the issue for the next run.
6. wreck-it rests the task, then starts again at step 1.

## The issue

The brief is ordinary prose. These are the parts that make it work unattended.

**The loop.** Evaluate the game at the player's camera with the HUD on, on High and Low, each capture beside its reference. Pick one gap: broken play before polish, something always on screen before something seen once. Write the finish line as criteria a reviewer can see in named frames, with seed, camera, resolution and frame numbers locked, and a list of what must not regress. Then one hypothesis and one reversible candidate per round.

**The judges.** Before a candidate is promoted, three reviewers see the same reference, incumbent and candidate without seeing each other's verdicts. Each answers two questions separately: which wins, and does the winner meet the finish line (`pass`, `revise` or `insufficient evidence`).

**The limits.** Nobody is there to answer a question, so the brief answers them in advance. There is no limit on rounds; a rejected round is information for the next. The only stop is time: four hours, with the last ten minutes kept for the note. Generation credits and branch protection are off limits.

**How to finish.** A table of four endings, each with what to leave behind:

| Situation | What the run does |
|---|---|
| A candidate was promoted | One pull request with the gap, the finish line, each round, the checks, the verdicts, and plainly what remains |
| Time ran out with nothing promoted | No pull request. Leave the checkout as it stands and write the next hypothesis in the note |
| No gap it can act on | No pull request, exit successfully. Do not manufacture a change |
| A prerequisite is missing | No pull request, exit with an error. Missing evidence is not a pass |

**The evidence.** At most eight stills and two short clips per run, pushed to a branch that is never merged, under a folder per run, and embedded by commit-pinned address in the pull request and the note. The pictures above are those files.

**The note.** Every run ends with one comment on the issue: the base commit, the gap, the finish line, the outcome and the next hypothesis. The next run reads the notes first. A step 0 in the brief says that if a climb is under way with nothing promoted yet, carry it on instead of evaluating again.

## The labels

Labels on the issue do the enrolling. Only someone with the write, maintain or admin role can make an issue a task.

| Label | What it does |
|---|---|
| `wreck-it` | Makes the issue a task. Remove it to pause, close the issue to retire it |
| `wreck-it:continuous` | The task stays open: after each run ends it rests, then runs again |
| `wreck-it:model:<model>` | Names the model for this issue's runs |
| `wreck-it:effort:<level>` | Names the effort |
| `wreck-it:harness:<task>` | Names which declared task, and so which harness, runs it |
| `wreck-it:auto-merge` | The run merges its own pull request once the checks pass |

Commenting `@wreck-it` or `@wreck-it continuous` does the same as the first two. Ours carries `wreck-it`, `wreck-it:continuous`, a model label and `wreck-it:auto-merge`.

Model and effort are chosen most specific first: the issue's labels, then the repository's settings, then the host's default, then the harness's own. Whatever is named reaches the host as the `MODEL` and `EFFORT` parameters, and the host has the last word: mcc refuses a run that sets a parameter the host's task does not list.

## The repository's settings

Nothing is written to the repository. The mcc connection and the issue-task settings are kept by wreck-it and set from a terminal:

```sh
# The mcc connection. The token is read from standard input, never an argument.
mcc token create wreck-it --scope tasks:run | wreck-it mcc connect --repo owner/repo --url https://mcc.example.com
wreck-it mcc status --repo owner/repo

# Where issue tasks run, and how long a continuous task rests.
wreck-it issues set --repo owner/repo --pool agents --task wreck-it --rest-minutes 60

# Defaults for every task in the repository; an issue's labels come first.
wreck-it issues set --repo owner/repo --model claude-sonnet-5-5 --effort medium
wreck-it issues set --repo owner/repo --auto-merge on

wreck-it issues status --repo owner/repo            # the settings and the latest runs
wreck-it issues run --repo owner/repo --issue 6     # end issue 6's rest and look now
```

How the schedule behaves:

- **Rest.** A continuous task rests for the repository's setting after a merged pull request, an hour if unset. The rest doubles after each run in a row that came to nothing, up to sixteen times the setting.
- **One run at a time** for a repository. A task with an open pull request does not hold the machine, but it does not run again until that pull request is merged or closed.
- **Seeing a pull request through.** Every run is told to wait for its checks as a background command, be woken when they end, fix what failed, push and wait again. If the session stops early with failing checks, wreck-it sends a fix run on the same branch, at most three for a pull request.
- **Auto-merge.** With it on, the run squash-merges its own pull request once the checks pass. If the run ended with the pull request still open, wreck-it merges it once every check on the head commit has passed.

## The host

A host says what it will run in mcc's policy file. A task is a named command; this is the one wreck-it asks for:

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

| Setting | What it is for |
|---|---|
| `command` | The program and its arguments, run as written. No shell reads it |
| `stdin` | Lets a request carry input. This is how the issue's text arrives, unchanged |
| `params` | Everything a request may set. Each value must match its pattern from start to end and reaches the command as `MCC_PARAM_<NAME>`, never as part of a command line |
| `timeout_seconds` | The longest a run may last. Five hours here: the brief's four, and one of margin |
| `max_concurrent` | One run of this task at a time |
| `cache` | A directory that outlives the run. `repository_param` gives each run the cache of the repository it works on, the one that repository's CI jobs on the same host get |
| `prepare` | A program on the host that runs before each run and prints `KEY=value` lines, which become the run's environment |

The parameters wreck-it sends for an issue task:

| Parameter | Value |
|---|---|
| `REPO` | `owner/repo`. Narrow the pattern to your own account |
| `RALPH` | `issues` |
| `TASK_ID` | `issue-<number>` |
| `BASE_BRANCH` | The default branch |
| `HEAD_BRANCH` | The branch to push, `wreck-it/issues/issue-<number>-<run>`. wreck-it finds the pull request by it |
| `ATTEMPT_ID` | The attempt's id |
| `ISSUE` | The issue's number, for the pull request to refer to |
| `MODEL`, `EFFORT` | Sent only when a label or setting names them |

Around the stanza, the policy needs `cache_dir` for `cache` to mean anything, and `host_tasks` enabled for a task to run on the host itself and not in a VM. Which of the two a run gets is the pool's to say: a pool with an image gives each run a fresh VM, and a pool with host isolation runs it on the machine. Ours is one Mac running tasks on the host, so the agent works where the game's reference captures, toolchain and GPU already are.

**Credentials.** The `prepare` hook prints the agent's login (a subscription token made with `claude setup-token`) and a GitHub token that can push and open pull requests. They stay on the host. They never pass through mcc's control plane or wreck-it, and a caller cannot choose them.

**What the command does.** `wreck-it work -- <harness command>` clones the repository and makes the run's branch, restores the task's stored session if there is one, runs the harness in the checkout with the issue's text on standard input followed by a short note on how to hand the work in, and saves the session again. It commits and pushes nothing. Only the agent knows which of the files it made are the work.

**The harness.** The example harness is a short shell script that starts Claude Code with `--model` and `--effort` from the parameters, resuming the session id it was given or starting a new one. It links the host's own skills in, so a brief can name a skill the host has installed; ours names a hill-climb skill. It skips permission prompts, and its own comment says to use that only where the machine is thrown away after the run, so decide where your runs land before copying it. Waiting for checks and being woken needs Claude Code 2.1.295 or later.

**Memory and workbench.** Two things can outlive a run that has not finished its climb:

- *The session.* With a session store set up, wreck-it keeps one archive of session files per task. `wreck-it session token --repo owner/repo` makes the repository's token, and the `prepare` hook prints it as `WRECK_IT_SESSION_TOKEN` beside `WRECK_IT_API_URL`. The session is dropped when the task's pull request is merged or closed, and kept after every other ending.
- *The checkout.* A run that pushed nothing leaves its checkout where it is, and the task's next run on that machine starts in it on a new branch, with the uncommitted changes, scripts and build output still there. Once a run pushes its branch the checkout is deleted. The checkout's path is the same for a task every time, because Claude Code files a session under the directory it ran in. Put the work root (`wreck-it work --root`) somewhere that survives a restart; the default is under the system's temporary directory.

**The build cache.** With `cache`, mcc names a directory for cargo's output in `MCC_CARGO_TARGET_DIR` and never uses it unasked. Our host's wrapper links the clone's `target` to it when the checkout has a top-level `Cargo.toml`, so a new clone does not compile every dependency again, and trims it at 40 GB.

## What the first day changed

The first runs shaped several of those settings. The agent now hands in its own work, after a wrapper-made pull request failed its checks. `MODEL` is in the host's `params`, after the host refused a run that named one. Runs stay with their pull request until it builds, after one sat unmerged overnight. And the brief lost its limit on rounds, after a run stopped at four rejections with the answer two rounds away.

Three parts are newer than any run that needed them. No run since has ended without a pull request, so the kept checkout and kept session have not been exercised. The build cache has not been measured on a real run. And the task's status shows no fix run so far.

## What happens next

The issue is still open and still labelled. The notes on it list what the next evaluation will find waiting: the arena's evenly lit floor, a boss's fire that is one flat sheet, the boss camera's distance, and what remains of the HUD.
