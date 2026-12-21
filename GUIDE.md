# One GPU, many fine-tunes

**MLCodec Versions lets one model take turns doing the work of several closely
related models.** Its main benefit is fitting more versions into GPU memory.
A single model still runs one version at a time.

[Try the package](README.md) · [Run the benchmark](benchmarks/switch.py) · [See the math](#part-2-the-math)

## Part 1. The practical decision

### Imagine a support service for three shops

All three shops started from the same model. Each trained it on different examples.
One shop handles shoe sizes, another troubleshoots appliances, and the third takes
custom orders. Each now has a complete set of model weights.

You could keep four full sets of weights on the GPU, including the original. Or
you could keep one working set and a compact list of **changes** for each shop.
That list is called a **delta**. A delta records exactly how to reach a particular
fine-tune from the original.

When the shoe shop's batch finishes, the server needs the appliance shop's weights.
For each weight it removes the first shop's change and adds the second shop's change
before writing the result. It skips writing a full copy of the original in between.
Both lists of changes are already on the card.

The shops share the cost of storing the model. They also share a queue. If the
shoe shop starts a long reply, the appliance shop may have to wait. A second worker
can make sense for customers with a tight latency budget.

### How much memory could that save?

An [earlier experiment on a Tesla T4](https://github.com/sofffik/mlcodec/blob/ac0cc510f6e3cafdb0272d4629d078c6fbff12ac/benchmarks/results/server-0.2.12/colab_T4_versions_on_card.txt)
measured three fine-tunes of SmolLM2-360M trained with different learning rates.
The following budget adds up the reported sizes. It assumes the base and all three
versions are available on the same card.

| Weights available | Four full copies | One working copy and deltas |
|---|---:|---:|
| Original SmolLM2-360M | 720 MB | 720 MB |
| Pilot trained at 1e-5 | 720 MB | 89 MB |
| Pilot trained at 5e-5 | 720 MB | 157 MB |
| Pilot trained at 1e-4 | 720 MB | 198 MB |
| **Total, approximately** | **2,880 MB** | **1,164 MB** |

That saves about **1.72 GB, or 60% of weight storage**. Leave room for decoding
buffers, activations and the attention cache. The same experiment found that
Qwen2.5-Coder-0.5B needed a full copy beside Qwen2.5-0.5B. A similar model name
alone tells you very little about the savings.

### Where would you use it?

These are candidate workflows. The table describes how to test each idea.

| Workload | How to use one working model | What to measure |
|---|---|---|
| Checkpoint evaluation | Run the same held-out examples on every checkpoint, one checkpoint at a time. | Time for the entire sweep, including initial packing. |
| Offline transcription | Group recordings by language or accent, then load the corresponding speech fine-tune for each group. | Hours of audio processed per GPU hour and errors per language. |
| Factory inspection | Use a vision model tuned to the current product. Change versions when the line changes products. | Changeover time and missed defects for each product. |
| Release testing and rollback | Keep the current and candidate weights ready. Replay the same request sample through both, then restore the approved version. | Output parity with full checkpoints and time to return to service. |
| Local inference without a network | Prepare a base and deltas before deployment. Switch among compatible specialists on a workstation. | Peak device memory and cold-start time with the actual files. |
| Offline ensemble | Score the same data with several related fine-tunes in sequence and combine their predictions. | Quality gain per minute. Every member still runs a full forward pass. |

**Start with checkpoint evaluation.** The inputs are repeatable, the order of
versions is under your control, and you can compare every output against a
separately loaded checkpoint. For a single sweep, include the time spent
building the deltas. Repeated sweeps can reuse them.

### Which feature should you try first?

- **Two shops alternate on a CPU server.** Keep the smaller update and
  the direct difference between shops with [CompactPair](docs/compact.md).
  Either shop is one step from the other. One shop needs two steps to
  return to the original. [Time the whole request](docs/cpu.md) to
  choose how many CPU threads to dedicate to each stage.
- **A shop has a small adapter.** [Import a compatible LoRA](docs/lora.md)
  and measure how much memory the merged version takes. Keep the smaller
  adapter for distribution if space is tight.
- **Requests arrive one at a time.** The [local HTTP example](docs/http.md)
  uses a [queue with a timer](docs/online.md). The shop can get an answer
  even when the next customer has yet to arrive. A [serving policy](docs/serving.md)
  can reserve a full copy for the shop that causes the most switches.
- **A checkpoint barely fits in host RAM.** Try [packing it in chunks](docs/packing.md).
  Set the [CPU thread count](docs/native.md) separately for repeated switches.
- **Weekly training runs share most changes.** A [version tree](docs/graph.md)
  can store each update relative to another checkpoint. [Adaptive blocks](docs/blocks.md)
  can share repeated pieces across versions. Both experiments run in host
  memory. Compare their sizes with ordinary deltas on the same inputs.

### When to choose another approach

- **Only the facts differ across customers.** Try retrieval or a different
  prompt first. Keep access control and private data outside the weights.
- **You already have small LoRA adapters.** Compare with serving those
  adapters directly. This package merges supported adapters
  during registration and switches the complete weights during inference.
- **Two versions must generate at the same time.** A store mutates one model.
  Use separate workers when requests cannot wait for a switch.
- **Models differ in architecture, vocabulary or buffers.** Check compatibility
  explicitly. Only named parameters switch. A missing weight retains its base
  value. Audit the names and shapes before accepting a new checkpoint.
- **The task is training recovery.** Keep the optimizer state, random state and
  other training data in a full training checkpoint.

### A safe serving loop

1. Prepare compatible weights ahead of time. Compare each version with a full
   load on a fixed input set, including behavior after a switch back to the base.
2. Group work by version within a bounded wait time. Give one worker exclusive
   access to the model while it switches and processes the group.
3. Finish the previous generation and order GPU operations on the same stream
   or synchronize streams. Keep attention caches separate by request and version.
4. Switch once, serve the batch, and release the worker. Track queue time,
   time to the first token, and peak allocated memory for each version pair.

The library supplies the weight switch. The server owns scheduling, cache
isolation and request routing. Switching does not reduce the model's work per token.

## Part 2. The math

### Why one pass is enough

Take the raw 16 bits of one FP16 or BF16 weight as an unsigned integer $u$.
The transform below flips the low 15 bits of a negative value. The sign bit
stays in place, so applying the same transform twice restores every original bit.

$$
T(u) = u \mathbin{\mathrm{XOR}} \left(32767 \left\lfloor \frac{u}{32768}\right\rfloor\right),
\qquad T(T(u))=u.
$$

For a base pattern $b$ and version pattern $v$, compute the difference in
integers modulo $M=65536$. Store the signed representative in $[-32768,32767]$.

$$
d_v = ((T(v)-T(b)+32768)\bmod M)-32768.
$$

The working model currently holds version $A$. Its transformed value already
includes $d_A$. Subtract that change and add $d_B$.

$$
\begin{aligned}
T(A) - d_A + d_B
&\equiv T(b) + d_A - d_A + d_B \\
&\equiv T(b) + d_B \\
&\equiv T(B) \pmod{65536}.
\end{aligned}
$$

Apply $T$ once more to get the target bits. For the base, set its delta to zero.
The calculation uses integer operations throughout. Exactness is relative to the
weights **after casting to the base dtype**.

For example, the FP16 bits of $1.0$ are `0x3c00`, or 15360. Suppose $A$ is two
steps above the base and $B$ is one step below it. The switch computes
$15362-2+(-1)=15359$, or `0x3bff`. It writes only that result. Even the two zero
patterns stay distinct. Negative zero maps to 65535 and positive zero maps to 0,
one step apart modulo 65536.

### Why the deltas can be small

A narrow stream stores common changes. A reserved code means “take the next
value from the wider stream.” The implementation calls a sequence of these
streams a ladder. Each step preserves the order of values that overflow.

| Bits per entry | Changes stored directly | Reserved code |
|---:|---|---:|
| 1 | 0 | 1 |
| 2 | −1, 0, +1 | 3 |
| 4 | −7 through +7 | 15 |
| 8 | −127 through +127 | 128 |
| 16 | Every signed 16-bit difference | None |

For each block of 1,024 entries, a 32-bit offset points to the first overflow
value for that block. A parallel prefix sum within the block gives each
overflow its position. This lets GPU blocks work independently.

Let $n_j$ be the number of entries reaching level $j$ and $w_j$ its width.
Start with $n_1=N$ weights. The next count $n_{j+1}$ is the number outside the
range of $w_j$. For $k$ narrow levels followed by a 16-bit tail, the exact
packed size in bytes is

$$
D=\sum_{j=1}^{k}\left(
\left\lceil\frac{n_jw_j}{8}\right\rceil+
4\left\lceil\frac{n_j}{1024}\right\rceil
\right)+2n_{k+1}.
$$

Suppose 924 of 1,024 weights stay unchanged and 100 move by one step.
The 1-bit stream uses 128 bytes plus a 4-byte offset. The 2-bit stream uses
25 bytes plus a 4-byte offset. The tail is empty. That gives **161 bytes
instead of 2,048**. Headers and non-16-bit parameters are separate.

The packer estimates the cost of all 15 increasing combinations of 1, 2, 4
and 8 bits. The estimate omits the last byte's padding. If the best estimate
reaches a full copy, it stores the whole 16-bit delta.

### From packed bytes to a GPU budget

For $N$ 16-bit parameters and $K$ fine-tunes, the working weight buffer takes
$W=2N$ bytes. The memory used by those weights and their deltas is

$$
M_{\mathrm{packed}}=W+\sum_{i=1}^{K}D_i,
\qquad M_{\mathrm{full}}=(K+1)W.
$$

For a single active [exclusive pair](docs/cache.md) the two ordinary
deltas remain in host RAM. Its device weight storage is $W+D_{AB}$.
With a shared shortcut it is $W+D_A+D_B+D_{AB}$. The exclusive layout
uses a single level when it fits, so the two values of $D_{AB}$ can differ.
Count any other resident streams separately. Host RAM must accommodate all
registered streams.

The first term $W$ is the mutable working buffer. Switching back to the base
undoes the active delta. There is no second full 16-bit base buffer on the GPU.
`memory_bytes()` reports only the sum of the $D_i$. Budget separately for
extra parameters such as FP32 norms, decoding scratch space, activations, KV
caches and allocator overhead. The store also retains packed arrays in host RAM.

### How much can two shops save on CPU?

On a dedicated CPU worker the regular store retains both original deltas
even while a direct pair is live. The [compact layout](docs/compact.md)
retains the cheaper base edge. With 16-bit parameters only, the model
and packed streams therefore cost

$$
M_{\mathrm{compact}} = W + \min(D_A,D_B) + D_{AB}.
$$

The saving over the regular store with the same shortcut is
$\max(D_A,D_B)$. Compared with two full copies, the compact layout wins
when $\min(D_A,D_B)+D_{AB}<W$. For [two FP16 pilots](docs/results.md),
retaining the smaller base edge removed 332 MB. Constructing the compact
model still requires temporary space. Release the source store and any
other references to its model once the worker is ready.

### What gets faster?

A pass over the working weights reads $2N$ bytes and writes $2N$ bytes.
Going through the base moves $8N$ bytes of weight data. The direct kernel
moves $4N$. Both paths also read the deltas. Auxiliary levels may need their own
kernel launches and the direct path can keep two decoded overflow streams live.
`verify=True` adds a checksum scan and comparisons for any extra parameters.
The [CPU verification pass](docs/verification.md) groups values into 251
columns before applying their repeating multipliers. This keeps the same two sums with
small temporary storage. Total latency also depends on the prompt, the
forward pass and queueing.

For a batch of $q$ requests that share one switch taking $s$ milliseconds,
the switch contributes $s/q$ milliseconds of GPU time per request on average.
If a switch takes 8 ms and 32 requests share it, that is 0.25 ms of work each.
The first request can still wait the full 8 ms plus any queueing time. These
are illustrative numbers. Measure the 95th percentile of end-to-end latency.

For repeated evaluation, let $P$ be the one-time packing cost, $L$ the time
to load a full version, and $S$ the average switch time. With the same inference
work in both cases, prepacking pays off after $R$ changes when

$$
P+RS < RL
\quad\Longleftrightarrow\quad
R > \frac{P}{L-S}\qquad (L>S).
$$

If $L\le S$, switching can still save memory. It cannot repay the packing cost
through load time alone.

### When to prepare a pair

If two versions alternate often, store a single extra stream for the signed
16-bit difference $d_B-d_A$ modulo 65,536. Add it for A → B and subtract it for
B → A. This reads one delta stream per transition. Keep the original deltas for
other destinations and measure whether the saved work justifies the extra memory.

The [five-route comparison](docs/benchmark.md) measures this tradeoff separately
from the [layer overlap experiment](docs/streaming.md). A sequential pipeline can
prepare layer $i+1$ while computing layer $i$. Its speed depends on how much
bandwidth both operations need at once.

## Part 3. Where C++, Rust and Triton fit

| Work | Current choice | What would justify a change |
|---|---|---|
| Calculate deltas and pack bits on CPU | Optional C++ with NumPy fallback | Compare full `add()` latency and peak RAM on real checkpoints. Keep the byte-for-byte tests. |
| Switch GPU weights | Triton with PyTorch fallback | Test CUDA C++ if profiling shows register pressure, poor memory access or launch overhead. Compare on the same card and the same version pairs. |
| Read and validate `.mlcv` files | Memory mapping with optional [Rust validation](docs/rust.md) | Measure total load time and host memory before moving further parsing into Rust. Both readers verify offsets and sizes before GPU use. |
| Coordinate requests | [Bounded batching](docs/batching.md) and [trace-based selection](docs/serving.md) | Compare queue delay and switch counts before increasing the lookahead window. |

In one local CPU run, adding a synthetic fine-tune with 8,388,608 FP16 weights
took **247.73 ms with NumPy and 35.20 ms with the C++ extension**. Those are
medians of five warm runs with `verify=False`, one PyTorch CPU thread and
in-memory inputs. The benchmark uses sparse changes plus occasional large changes.
It measures preparation. GPU switch latency requires a separate hardware run.

```sh
python benchmarks/switch.py --device cpu --elements 8388608 --repeats 5
python benchmarks/switch.py --device cuda --elements 67108864 --repeats 25
```

For a deployment decision, repeat the test with actual checkpoints. Compare
direct switching, switching through the base, uploading full copies, and keeping
full models resident when they fit. Record peak GPU memory, cold-start time,
median and 95th-percentile switch latency, and time to the first token under
realistic traffic. Reject any run that changes a weight bit relative to the
target checkpoint at the serving dtype.
