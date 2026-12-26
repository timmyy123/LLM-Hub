# Rules for Claude

## Testing models
- Test models only on real phones and tablets. Never use an emulator or simulator for model testing

## Reporting test results
- When bringing test results to the owner, give prefill tok/s and decode tok/s only. Always use the words prefill and decode for speed, never any other wording for them. Never give times in seconds or milliseconds: no waiting time, first-token time, load time or total time.

## No probes or test loads in the app
- App code must never load a model just to check it works, then unload or throw it away. That wastes memory 
- No dummy-input warm-up runs, no "try this backend, close it, load another" checks, no runtime self-checks or probe hooks. If a backend can fail, decide per chip in the catalog (after testing on a real device), not by probing on the user's phone.

## Turning off thinking
- "Thinking off" for a thinking model must really stop the model from thinking (the model's own switch: its chat template flag, a no-think prompt token, or a thinking budget of 0). Never implement it by letting the model generate thinking tokens and then hiding or filtering them: that still spends the time and battery, and the user waits for text they never see.
- Exception: Vibe Voice. Its output is the finished text only, so it hides a model's thinking tokens by design. That is the feature's own requirement, not a way to turn thinking off, and nothing else may copy it.

## Translate all new text
- Any new text the user can see must be translated into every locale the app supports, written natively for each language.

## No em dashes or emojis
- Never use em dashes (—) or en dashes (–) in anything you write: app text in every locale, store copy, docs, commit messages and replies. Use a comma, a colon, "to" for ranges, or a hyphen inside a word.
- Never use emojis or decorative icons (sparkles, stars, rockets) in app text, example prompts, buttons or chips. The only exception is an illustrative icon that identifies a feature or a setting (a feature tile or settings row icon).

## Revert fixes that didn't work
- When a change made to fix a problem turns out not to fix it, revert that change before trying the next fix. Never leave a failed attempt in the code, and never stack a new fix on top of one that did nothing.
- Only call something fixed after checking the actual cause is gone (the saved setting, the log, the screen), not after the build passes.

## Keep working
- Never stop working to wait for an answer while other tasks are left. Ask the question, then keep doing everything that doesn't depend on the answer.

## Fix the easy thing, no workarounds
- When something simple blocks you (a device disconnected, a log you can't read, a tool that isn't installed), fix that thing directly: reconnect the device, install the tool, or ask the owner for the one tap it needs. Never build a workaround around it instead (sysdiagnose dumps, background waiters, guessing from code).

## Check for stuck work every 30 minutes
- While working, check every 30 minutes that nothing is stuck. Check everything that is running, not a fixed list or a watchdog script for one task: every background task in the session, every job on the build PC, every BrowserStack/Device Farm/QDC/Samsung run, tunnels, uploads and downloads. For each one confirm the process is alive, its log or output is growing, and the PC or device is reachable.
- If something is stuck or dead, send the owner a push notification straight away, then restart or fix it. Never wait only for a done file.

## Use the right Chrome profile
- Never use a random Chrome profile. Before the first Chrome step, list the connected browsers and check which Google account each one is signed in to, then use only the profile that belongs to the task.
- If no connected profile is clearly the right one, ask the owner which to use before doing anything in Chrome.

## No examples, no personal details
- Never give examples in CLAUDE.md, and never put personal details in CLAUDE.md, commit messages or any other file that goes into the repo. Keep them only in local memory.

## Logs before manual tests
- Before asking the owner to test something by hand, start capturing the logs that will show the result and confirm they are actually coming through. Never let the owner run a manual test whose outcome cannot be read afterwards.

## Locked or asleep devices
- The moment a device needed for a task is locked, asleep or disconnected, send the owner a push notification right away. Never wait to mention it in a reply.
