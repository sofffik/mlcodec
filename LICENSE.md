# Licensing

mlcodec is Copyright (c) 2026 Sofia Budman. The code is available under **two** licenses; you choose one.

## 1. Open source: GNU General Public License, version 2 or later

You may use, modify and redistribute the code under the GPL (`COPYING.GPLv2`). If you distribute a program that
contains mlcodec, or a modified mlcodec, the whole program must be distributed under the GPL with its source code,
as with x264.

## 2. Commercial license

If you want to use mlcodec in a product without the GPL's obligations (for example in closed-source software or
devices that you distribute), a commercial license is available from the author, Sofia Budman. See `COMMERCIAL.md`.

## What is covered

All files written for this project: the `mlcodec` package, the C library sources in `src_c/`, the build scripts,
tests, benchmarks, research code and documentation.

## Third-party code

`src_c/ggufq_tables.h` holds the IQ3_S grid table of ggml, generated from the `gguf` Python package. It is under the
MIT License, which allows its use under either license above; its notice must be kept:

```
MIT License

Copyright (c) 2023 Georgi Gerganov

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

## Contributions

To keep dual licensing possible, contributions can only be accepted from contributors who agree in writing that the
author may distribute them under both licenses.
