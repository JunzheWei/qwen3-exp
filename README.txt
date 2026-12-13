This is a pretty minimal implementation of inference for Qwen 3 models sizes 4B and below in pure C with minimal dependencies.

NOTE: This is not written for windows.  If you're on linux or macOS, you can follow along, but if you're on windows, install WSL first and get into a linux environment before continuing.

Note that this was mainly tested and built for the official Qwen 3 4B model checkpoint.  Some of the other smaller Qwen 3 BF16 safetensors checkpoints *may* work, but even if they do, the quantization scheme used by this engine will probably severely lobotomize them, and this engine currently hard-codes a lot of token IDs for the chat templating.  If the smaller models use different token IDs, it will not work correctly.  Bottom line, it might work, but try at your own risk.

Assuming you have Git LFS installed, you can download the official Qwen 3 4B checkpoint with:

$ git clone https://huggingface.co/Qwen/Qwen3-4B

You will probably want to delete the .git dir after cloning.  It's huge and has nothing important in it.



You can compile the engine with the included Makefile (recommended):

$ make

This builds qwen3_engine_optimized with -O3 and OpenMP parallelization on
both Linux and macOS.  On macOS, libomp is not installed by default; install
it first with:

$ brew install libomp

The Makefile auto-detects Darwin vs Linux: on macOS it uses Homebrew libomp
(-lomp with -rpath), on Linux gcc -fopenmp links libgomp automatically.

If you prefer to compile by hand (slow, single-threaded):

$ cc qwen3_engine.c cJSON.c -lm -o qwen3_engine

Code style is Linux kernel style (see .clang-format; run clang-format -i
qwen3_engine.c to reformat).  Requires libomp for OpenMP on macOS.



After compiling, you can run the resulting executable with no arguments, or with `-h` or `--help` to get usage information.  Assuming you cloned the model weights into the same directory as the executable, you can start the engine with:

./qwen3_engine_optimized ./Qwen3-4B

It will load the weights (which will take a while), and then place you in a chat prompt.  Note that you will want to have around 6GB of free memory before trying to load the model; the weights and context will take around that much.

You can adjust the context length by using the -c command-line flag, and 2000 tokens of context is the default.  This is enough for short conversations, and doesn't take too much memory.  Of course, turning up the context length will demand more memory, so don't accidently try to use more memory than your system has.
