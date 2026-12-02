# Rules for Claude

## Testing models
- Test models only on real phones and tablets. Never use an emulator or simulator for model testing: no Android emulator, no iOS Simulator, no QNN HTP emulator (`qnn-net-run` with libQnnHtp.so on the PC), no desktop or PC CPU run in place of a device.
## Keep working
- Never stop working to wait for an answer while other tasks are left. Ask the question, then keep doing everything that doesn't depend on the answer.

## Check for stuck work every 30 minutes
- While working, check every 30 minutes that nothing is stuck. Check everything that is running, not a fixed list or a watchdog script for one task: every background task in the session, every job on the build PC, every BrowserStack/Device Farm/QDC/Samsung run, tunnels, uploads and downloads. For each one confirm the process is alive, its log or output is growing, and the PC or device is reachable.
- If something is stuck or dead, send the owner a push notification straight away, then restart or fix it. Never wait only for a done file.
