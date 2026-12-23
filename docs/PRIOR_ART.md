# Prior art

What others published before, method by method, and how mlcodec differs. Written from a literature search in 2026-12; if something is
missing or wrong, please [open an issue](https://github.com/sofffik/mlcodec/issues).

## Weights, fine-tunes and checkpoints

| Method in mlcodec ([MATH.md](MATH.md) section) | Published before | What differs here |
| --- | --- | --- |
| Floats read as ordered integers (2) | fpzip; FM-Delta (NeurIPS 2024); ULPack (arXiv 2610.14184) | Nothing: a standard step |
| Difference coded by its bit length, in the context of the reference's exponent, with rANS (4.1-4.3, 7) | ULPack; FM-Delta codes the sign and the leading position | The base coder is the same construction as ULPack's |
| Sign change and size of the change in one symbol (4.5) | ULPack studies coding the sign change separately and does not adopt it | One joint symbol, used in the coder |
| Exponent coded, sign and mantissa stored raw, for one file alone (4.4) | ZipNN (arXiv 2411.05239); DFloat11 (arXiv 2504.11651); ZipServ (arXiv 2603.17435); ENEC (arXiv 2604.03298) | Nothing. All end near the same size |
| 16-bit values held in float32 (2.4) | pcodec (arXiv 2502.06112); ZipNN | Nothing |
| Bitmap of zeros, passes for unchanged values (5) | BitSnap (arXiv 2511.12376) stores a bitmask of changed entries. LMC (arXiv 2505.09810) groups bytes and uses Huffman codes | Other block forms, chosen per block |
| Dictionary for repeated low halves of numbers (5.3) | pcodec finds quantised low bits and dictionaries | Built from the changes that weight decay makes |
| Profile chosen per block by estimated load time (6) | Choosing a codec by size or by data statistics is common | The choice uses a model of the load time. We found no other coder that does |
| rANS (7) | J. Duda (arXiv 0902.0271); interleaved states are common practice | Nothing |
| Length-limited prefix codes (8) | Package-merge, Larmore and Hirschberg | Nothing |
| Block checksum (9) | The mixing step comes from wyhash (public domain), three constants from its earlier versions, five constants from xxHash64 | Eight lanes; only a check for damage |
| Optimizer state (10) | nvCOMP compresses it without a prediction; ExCP is lossy | Predicted from the previous checkpoint |
| Optimizer rules read from the data (10) | pcodec and ALP (SIGMOD 2024) find common multipliers; Brevis (arXiv 2608.02162) searches a small program per tensor | The rule is the training step's own multiplication, repeated in floating point |
| Replay of an optimizer step (11) | TierCheck (arXiv 2605.17821) replays stored updates after a failure; its authors state that the result is not strictly bit-exact | The arithmetic of the GPU kernel is repeated on the CPU and a correction makes the result exact |
| Tied tensors stored once | ZipLLM / BitX (arXiv 2505.06252) across a whole hub | Within one file |

## Numbers and tables

| Method | Published before | What differs here |
| --- | --- | --- |
| Whole numbers hidden in floats: reference + n x step (12) | pcodec finds multiples of a common base; ALP finds the decimal origin of doubles; MPEG-4 ALS uses a common multiplier; GRIB and CF pack weather data this way | Any step together with an offset, both found from the values; every float comes back exactly. See [HIDDEN_WHOLE_NUMBERS.md](HIDDEN_WHOLE_NUMBERS.md) |
| Whole numbers coded by bit length and a few leading bits, the rest raw (15) | A common scheme, used by ULPack and others | The choice of contexts |
| Median predictor, polynomial predictors (12, 15) | LOCO-I / JPEG-LS; Shorten and FLAC | Nothing |

## GGUF files

Developed independently by Sofia Budman. Two works came before:

- **ggufpacker** (llama.cpp discussion 25354, 2026-07) published the idea of storing a recipe instead of the quantised file.
- **"What You Sign Is Not What You Run"** (arXiv 2610.19498, 2026-10) is about checking where a file comes from. It derives quant files again
  bit for bit once the floating-point contraction setting and the recipe per tensor are known. It is the closest work to `gguf-verify`.

mlcodec needs no uploader binary and no recorded build, can keep the float source outside the container, and restores on a GPU with
the same bytes. The search itself follows ggml's quantiser (MIT).

| Related work | What it does |
| --- | --- |
| Hugging Face Xet | Stores identical chunks once |
| ZipLLM / BitX (arXiv 2505.06252), TensorDex (SOSP 2026) | Tensor deduplication across a hub, differences between similar tensors |
| WeightLab/gguf-compression (GitHub, 2026-12) | Codes one GGUF file on its own |
| QStore (arXiv 2505.04081) | Stores the full-precision model given its quantised one |

More: [credit and prior art of the GGUF module](GGUF_REPO.md#credit-and-prior-art).

## Many versions on one GPU

ZipServ and ENEC use fixed-width codes with overflow buffers, the closest relatives of the format in `mlcodec.versions` (14).

## Lossy methods

ExCP, Check-N-Run and DeltaZip make checkpoints and fine-tunes smaller by changing values. mlcodec never does.
