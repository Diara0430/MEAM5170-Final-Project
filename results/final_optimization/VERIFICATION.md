# Verification and remaining work

On the updated repository: `python -m unittest discover -s experiments -p 'test_*.py' -q`
passed 226 tests; `python presentation/code/run_integration_tests.py` passed 14 tests and two
fixed-timing default-off fixtures; `python presentation/evidence/verify.py` verified four archived
CSVs. The final summary and paired table were recomputed from all 1,536 repository CSV rows and
matched the saved summaries byte-for-byte. Six new fixed-timing replay clips were rendered, and a
contact sheet was visually inspected. The individual project changes are listed in
[final_optimization_changes.md](../../docs/final_optimization_changes.md).

The existing mobile-base workflow has a meaningful unresolved condition: it has not established
that the cart physically stops before every revised predicted deadline. The additional
[optimistic braking audit](../mobile_braking_bound/README.md) narrows the question but neither
changes the controller nor proves safe braking or abstention. That work, hardware calibration and
real-time worst-case testing remain open. Do not describe the whole mobile requirement as complete.
No commit or push was made.


A later deadline-guard experiment passed 226 root tests, 18 presentation integration tests,
the two default-off fixtures and the evidence verification. Its confirmation tables were
recomputed exactly from the source JSON. The guard was not adopted due to reduced catch success;
see [guard results](../mobile_deadline_guard/README.md). The mobile arrival condition remains open.
