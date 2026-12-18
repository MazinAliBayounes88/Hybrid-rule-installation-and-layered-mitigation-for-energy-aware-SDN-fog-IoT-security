# Licence: NOT chosen yet (your decision)

Nothing here picks a licence for you. Without a `LICENSE` file the default is "all rights reserved".
Decide, then add the file in the repository root and uncomment the `license:` line in `CITATION.cff`.

Common choices for a research repository:

| Part | Typical choice | Notes |
|---|---|---|
| Code (`code/`, `tests/`, `paper/*.py`) | MIT (simple) or Apache-2.0 (adds a patent grant) | |
| Results and figures (`results/`, `paper/figures/`) | CC BY 4.0 | per-seed CSVs of *simulation output*, not third-party data |

Check before choosing:

* The public datasets (CICIDS2017, InSDN, TON_IoT, Edge-IIoTset, CICIoT2023, KDD CUP 99, Azure Functions trace) carry their **own** licences. This repository does not redistribute them; it ships only aggregated mapping reports and calibration parameters. See `docs/DATA_LINKS.md`.
* Your university or funder may require a specific licence or repository (e.g. Zenodo archive with a DOI).

If you pick MIT, this is the text to put in `LICENSE` (replace the year and the name):

```
MIT License

Copyright (c) 2026 [Your full name]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
