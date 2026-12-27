# Milestone 1 implementation contract

QuantLeak builds a C++20 executable with CMake 3.24 or newer. The
`quantleak_inference` target links the pinned llama.cpp library and owns all its
resources. The public header exposes request and result values. Each call owns a
fresh context and sampler. The default build uses CPU. The build exposes
`QUANTLEAK_ENABLE_CUDA` for future validation on a CUDA-capable machine.

## CLI

```text
quantleak generate --model FILE --prompt TEXT [--max-tokens N] [--seed N] [--context-length N]
quantleak --help
quantleak generate --help
```

Both required values must be nonempty. The model must be a regular file.
Options appear at most once. Numeric options take unsigned base-ten integers.
The default context length is 2048 and the supported range is 1–32768. The
default output limit is 64 and the supported range is 1–context length. The
default seed is 42. Seeds range from 0 to 4294967294 because llama.cpp reserves
4294967295 for entropy seeding. A templated prompt and output budget must fit
the configured context.

Use exit status 0 for generation and help, 2 for invocation errors, and 1
for model or generation failures. Help and generated text go to stdout.
Errors go to stderr. Return an error if the model file is missing or unreadable.
The CLI prints the generated text and terminates its output with a newline.
The reported token count excludes end-of-generation tokens.

## Verification

Keep CLI tests independent of model weights by linking the CLI to a fake
implementation of `quantleak::generate`. Use separate CTest entries for
model-free inference checks and for real inference with a supplied model.
Include token-limit, repeated-seed, and invalid model cases in those checks.

The development artifact is the official Apache-2.0 Qwen/Qwen3-0.6B-GGUF model
at revision `23749fefcc72300e3a2ad315e1317431b06b590a`. The file
`Qwen3-0.6B-Q8_0.gguf` (Q8_0) is 639,446,688 bytes and its publisher SHA-256 is
`9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`.
[Publisher repository](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a)
