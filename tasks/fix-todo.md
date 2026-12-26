# RevuLens Fix Checklist

See [fix-plan.md](./fix-plan.md) for details.

- [x] **Day 1** — Serve the trained model
  - Push: `fix: load the active registry model in the api when stub mode is off`
- [x] **Day 2** — Separate the word limit from the token limit
  - Push: `fix: align encoder token limit with the word limit and report truncation`
- [x] **Day 3** — Keep earlier contributions
  - Push: `fix: keep previously used contributions in later retraining sets`
- [ ] **Day 4** — Protect the monitoring set
  - Push: `fix: enforce monitoring set size and block overlapping data in retraining`
- [ ] **Day 5** — Automate the retraining trigger
  - Push: `feat: add automated trigger loop to the retraining script`
- [ ] **Day 6** — Match the acceptance rule in Chapter 3
  - Push: `fix: check per-class f1 drop against the previous model`
- [ ] **Day 7** — Prepare the dataset splits
  - Push: `feat: add dataset preparation script with faster near-duplicate grouping`
- [ ] **Day 8** — Run on other review pages
  - Push: `fix: run the extension on any page the user opens it on`
- [ ] **Day 9** — Update the documents
  - Push: `docs: update usage docs for model serving, data preparation, and retraining`
